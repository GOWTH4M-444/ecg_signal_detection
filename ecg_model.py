"""1D-CNN that classifies a beat from its waveform plus its RR-interval features."""
import numpy as np
import torch
import torch.nn as nn


class ECG1DCNN(nn.Module):
    def __init__(self, n_rr=4, n_classes=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        # The timing features get their own small branch, so the 128 waveform features don't drown them out
        self.rr_branch = nn.Sequential(nn.Linear(n_rr, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(128 + 16, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x_beat, x_rr):
        h = self.conv(x_beat).squeeze(-1)
        r = self.rr_branch(x_rr)
        return self.head(torch.cat([h, r], dim=1))


@torch.no_grad()
def predict_proba(model, beats_norm, rr, device="cpu", batch=1024):
    """beats_norm: (n, 200) z-scored beats. rr: (n, 4) RR features.
    Returns an (n, n_classes) array of class probabilities."""
    model.eval()
    n_classes = model.head[-1].out_features
    if len(beats_norm) == 0:
        return np.empty((0, n_classes), dtype=np.float32)
    out = []
    for i in range(0, len(beats_norm), batch):
        xb = torch.as_tensor(beats_norm[i:i + batch]).unsqueeze(1).to(device)
        xr = torch.as_tensor(rr[i:i + batch], dtype=torch.float32).to(device)
        out.append(torch.softmax(model(xb, xr), dim=1).cpu().numpy())
    return np.concatenate(out)


def load_model(path, device="cpu"):
    """Load a checkpoint saved by train_model.py. Returns (model, class_names)."""
    ckpt = torch.load(path, map_location=device)
    model = ECG1DCNN(n_classes=len(ckpt["classes"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]
