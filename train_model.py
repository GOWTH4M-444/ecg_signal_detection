"""Train the 1D-CNN on the de Chazal DS1 records, keep the best validation epoch, test once on DS2,
and save everything the dashboard needs.

Run once, in Colab (GPU) or on your own machine (CPU works but is slower):
    python train_model.py --data mit-bih-arrhythmia-database-1.0.0 --out artifacts --epochs 30 --patience 6
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from ecg_data import (ALL_RECS, DS1, DS2, EXCLUDED, FS, HALF, MODEL_CLASSES, VAL_RECS,
                      extract_beats, normalize, rr_features, rr_seconds, split_of)
from ecg_model import ECG1DCNN, predict_proba

K = len(MODEL_CLASSES)
CLASS_IDX = {c: i for i, c in enumerate(MODEL_CLASSES)}
AUG_SCALE = (0.9, 1.1)       # amplitude scale range, applied per beat
AUG_NOISE = 0.03             # Gaussian noise std, in z-score units
AUG_SHIFT = 5                # max horizontal shift in samples (about 14 ms at 360 Hz)
MIN_VAL_BEATS = 5            # a class joins the checkpoint score only if validation has this many beats


def build_index(data_dir):
    """Every AAMI-mappable beat in the 44 scored records, with its split, RR intervals and window."""
    meta, beats_all, rr_all = [], [], []
    for rec in ALL_RECS:
        res = extract_beats(data_dir, rec)
        if res is None:
            print(f"  {rec}: no MLII lead, skipped")
            continue
        beats, labels, pos = res
        prev_s, next_s = rr_seconds(pos)
        meta.append(pd.DataFrame({
            'record': rec, 'sample': pos, 'label': labels, 'split': split_of(rec),
            'rr_prev_s': prev_s, 'rr_next_s': next_s,
        }))
        beats_all.append(beats)
        rr_all.append(rr_features(pos))
        print(f"  {rec}: {len(pos)} beats")
    index = pd.concat(meta, ignore_index=True)
    return index, np.concatenate(beats_all), np.concatenate(rr_all)


def augment(xb):
    """Per-beat random amplitude scale, Gaussian noise and a small horizontal shift.
    xb: (B, 1, L) z-scored beats already on the training device."""
    B, _, L = xb.shape
    scale = torch.empty(B, 1, 1, device=xb.device).uniform_(*AUG_SCALE)
    x = xb * scale + torch.randn_like(xb) * AUG_NOISE
    shift = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (B, 1), device=xb.device)
    # Replicate-pad so shifted beats keep their edge values, then pick a shifted window per beat
    padded = F.pad(x, (AUG_SHIFT, AUG_SHIFT), mode='replicate')
    idx = (torch.arange(L, device=xb.device).unsqueeze(0) + AUG_SHIFT + shift).unsqueeze(1)  # (B, 1, L)
    return torch.gather(padded, 2, idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder with the WFDB files (100.hea, 100.dat, ...)')
    ap.add_argument('--out', default='artifacts')
    ap.add_argument('--epochs', type=int, default=30, help='maximum epochs')
    ap.add_argument('--patience', type=int, default=6, help='stop after this many epochs with no gain')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    print('Extracting beats:')
    index, beats, rr = build_index(args.data)
    X = normalize(beats)
    y_all = index['label'].map(CLASS_IDX).fillna(-1).astype(int).values   # -1 = Q, not modelled

    # Only the four modelled classes are used for training and scoring
    model_ok = index['label'].isin(MODEL_CLASSES).values
    tr = model_ok & (index['split'] == 'train').values
    va = model_ok & (index['split'] == 'val').values
    te = model_ok & (index['split'] == 'test').values

    counts = np.bincount(y_all[tr], minlength=K)
    # Square-root inverse-frequency weights, capped at 5, so rare classes count more without dominating N
    w = np.minimum(np.sqrt(tr.sum() / (K * counts)), 5.0).astype(np.float32)
    val_counts = np.bincount(y_all[va], minlength=K)
    sel = [i for i in range(K) if val_counts[i] >= MIN_VAL_BEATS]
    sel_names = [MODEL_CLASSES[i] for i in sel]
    print('train counts (N,S,V,F):', counts.tolist(), '| loss weights:', w.round(2).tolist())
    print('validation counts (N,S,V,F):', val_counts.tolist(), '| checkpoint score uses:', sel_names)
    print(f'augmentation: scale {AUG_SCALE}, noise std {AUG_NOISE}, shift +/-{AUG_SHIFT} samples')

    def loader(mask, shuffle):
        ds = TensorDataset(torch.as_tensor(X[mask]).unsqueeze(1),
                           torch.as_tensor(rr[mask]),
                           torch.as_tensor(y_all[mask], dtype=torch.long))
        return DataLoader(ds, batch_size=256, shuffle=shuffle)

    model = ECG1DCNN(n_rr=rr.shape[1], n_classes=K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device))
    tr_dl = loader(tr, shuffle=True)

    # The checkpoint is saved only when the validation score improves. Early stopping ends training
    # after `patience` epochs without improvement. DS2 is not touched here.
    best_score, best_epoch, best_state, bad_epochs = -1.0, 0, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, xr, yb in tr_dl:
            xb = augment(xb.to(device))
            xr, yb = xr.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, xr), yb)
            loss.backward()
            opt.step()
        sched.step()

        va_pred = predict_proba(model, X[va], rr[va], device).argmax(1)
        acc = float((va_pred == y_all[va]).mean())
        mf1_all = float(f1_score(y_all[va], va_pred, labels=range(K), average='macro', zero_division=0))
        score = float(f1_score(y_all[va], va_pred, labels=sel, average='macro', zero_division=0))
        history.append({'epoch': epoch, 'val_accuracy': acc,
                        'val_macro_f1': mf1_all, 'selection_f1': score})

        flag = ''
        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            flag = '  <- best so far'
        else:
            bad_epochs += 1
        print(f"epoch {epoch:2d}  val acc {acc:.4f}  val macro-F1 {mf1_all:.4f}  "
              f"checkpoint score {score:.4f}{flag}")
        if bad_epochs >= args.patience:
            print(f"early stopping: no gain for {args.patience} epochs")
            break

    model.load_state_dict(best_state)
    print(f"restored best checkpoint from epoch {best_epoch} (score {best_score:.4f})")
    torch.save({'state_dict': model.state_dict(), 'classes': MODEL_CLASSES,
                'half': HALF, 'fs': FS}, os.path.join(args.out, 'model.pt'))

    # Held-out evaluation on DS2 with the restored best weights
    proba = predict_proba(model, X[te], rr[te], device)
    y_te = y_all[te]
    pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_te, pred, labels=range(K), zero_division=0)
    present = [i for i in range(K) if s[i] > 0]
    cm = confusion_matrix(y_te, pred, labels=range(K))
    q_test = int(((index['split'] == 'test') & (index['label'] == 'Q')).sum())

    test = {
        'beats': int(te.sum()),
        'accuracy': float((pred == y_te).mean()),
        'baseline_always_N': float((y_te == CLASS_IDX['N']).mean()),
        'macro_f1_present_classes': float(np.mean([f[i] for i in present])),
        'per_class': {MODEL_CLASSES[i]: {'precision': float(p[i]), 'recall': float(r[i]),
                                         'f1': float(f[i]), 'support': int(s[i])} for i in range(K)},
        'confusion_matrix': cm.tolist(),
        'confusion_labels': MODEL_CLASSES,
        'excluded_Q_beats': q_test,
    }

    pred_df = index.loc[te, ['record', 'sample', 'label']].rename(columns={'label': 'true'}).reset_index(drop=True)
    pred_df['pred'] = [MODEL_CLASSES[i] for i in pred]
    for i, c in enumerate(MODEL_CLASSES):
        pred_df[f'p_{c}'] = proba[:, i].round(5)
    pred_df.to_csv(os.path.join(args.out, 'predictions_ds2.csv'), index=False)

    metrics = {
        'model': {'architecture': '1D-CNN on the 200-sample beat, RR features (4) through their own branch',
                  'classes': MODEL_CLASSES, 'window_samples': 2 * HALF, 'sampling_hz': FS,
                  'rr_features': ['prev/ref', 'next/ref', 'mean/ref', 'prev/next'],
                  'loss_weights': dict(zip(MODEL_CLASSES, w.round(3).tolist())),
                  'epochs_max': args.epochs, 'epochs_run': len(history),
                  'best_epoch': best_epoch, 'early_stopping_patience': args.patience,
                  'checkpoint_selection': {'metric': f'macro-F1 over classes with >= {MIN_VAL_BEATS} validation beats',
                                           'classes': sel_names, 'best_score': float(best_score)},
                  'augmentation': {'amplitude_scale': list(AUG_SCALE), 'noise_std': AUG_NOISE,
                                   'max_shift_samples': AUG_SHIFT}},
        'split': {'train_records': [r for r in DS1 if r not in VAL_RECS],
                  'val_records': VAL_RECS, 'test_records': DS2, 'excluded_records': EXCLUDED},
        'train_counts': dict(zip(MODEL_CLASSES, counts.tolist())),
        'val_counts': dict(zip(MODEL_CLASSES, val_counts.tolist())),
        'test': test,
        'history': history,
    }
    with open(os.path.join(args.out, 'metrics.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2)

    index.to_csv(os.path.join(args.out, 'beat_index.csv'), index=False)

    templates = {}
    for c in MODEL_CLASSES + ['Q']:
        sel_c = (index['label'] == c).values
        if sel_c.any():
            templates[f'mean_{c}'] = X[sel_c].mean(0)
            templates[f'std_{c}'] = X[sel_c].std(0)
    np.savez(os.path.join(args.out, 'templates.npz'), **templates)

    print('\nDS2 test accuracy:', round(test['accuracy'], 4),
          '| always-N baseline:', round(test['baseline_always_N'], 4))
    print('DS2 macro-F1 (classes present):', round(test['macro_f1_present_classes'], 4))
    for c in MODEL_CLASSES:
        pc = test['per_class'][c]
        print(f"  {c}: precision {pc['precision']:.3f}  recall {pc['recall']:.3f}  "
              f"F1 {pc['f1']:.3f}  support {pc['support']}")
    print('Saved to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
