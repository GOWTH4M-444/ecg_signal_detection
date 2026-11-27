"""ECG Arrhythmia Lab: an interactive dashboard for the MIT-BIH Arrhythmia Database.

Run from the folder that holds app.py, the artifacts/ folder and the raw WFDB folder:
    streamlit run app.py
Override the locations with environment variables if your folders live elsewhere:
    MITDB_DIR=/path/to/mit-bih-arrhythmia-database-1.0.0 ECG_ARTIFACTS=/path/to/artifacts streamlit run app.py
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecg_data import (FS, HALF, MODEL_CLASSES, TIME_MS, extract_beats, load_signal,
                      normalize, rr_features, rr_from_seconds, rr_seconds, split_of)
from ecg_model import load_model, predict_proba

DATA_DIR = os.environ.get("MITDB_DIR", "mit-bih-arrhythmia-database-1.0.0")
ART_DIR = os.environ.get("ECG_ARTIFACTS", "artifacts")
ALL_CLASSES = MODEL_CLASSES + ['Q']
CLASS_NAMES = {'N': 'Normal', 'S': 'Supraventricular', 'V': 'Ventricular',
               'F': 'Fusion', 'Q': 'Unknown / paced'}
COLORS = {'N': '#2E86AB', 'S': '#F6AE2D', 'V': '#E63946', 'F': '#9D4EDD', 'Q': '#8D99AE'}
REQUIRED = ['model.pt', 'metrics.json', 'beat_index.csv', 'predictions_ds2.csv', 'templates.npz']

st.set_page_config(page_title="ECG Arrhythmia Lab", page_icon="🫀", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 60%, #2c5364 100%);
    border: 1px solid #2c5364; border-radius: 14px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #9ad0ec !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; }
</style>
""", unsafe_allow_html=True)

missing = [f for f in REQUIRED if not os.path.exists(os.path.join(ART_DIR, f))]
if missing:
    st.error(f"Missing in '{ART_DIR}': {', '.join(missing)}. Run train_model.py first.")
    st.stop()


def rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def need_raw():
    if not os.path.isdir(DATA_DIR):
        st.error(f"Raw data folder '{DATA_DIR}' not found. Unzip mitdb-1_0_0.zip next to app.py, "
                 "or set the MITDB_DIR environment variable.")
        return False
    return True


def split_note(rec):
    return {'train': 'Seen in training (DS1)',
            'val': 'Validation patient (DS1, not trained on)',
            'test': 'Unseen patient (DS2, test set)'}.get(split_of(rec), 'Not used')


# ---------- cached loaders ----------

@st.cache_data
def load_index():
    df = pd.read_csv(os.path.join(ART_DIR, 'beat_index.csv'))
    df['record'] = df['record'].astype(str).str.zfill(3)
    return df


@st.cache_data
def load_predictions():
    df = pd.read_csv(os.path.join(ART_DIR, 'predictions_ds2.csv'))
    df['record'] = df['record'].astype(str).str.zfill(3)
    return df


@st.cache_data
def load_metrics():
    with open(os.path.join(ART_DIR, 'metrics.json')) as fh:
        return json.load(fh)


@st.cache_data
def load_templates():
    z = np.load(os.path.join(ART_DIR, 'templates.npz'))
    return {c: (z[f'mean_{c}'], z[f'std_{c}']) for c in ALL_CLASSES if f'mean_{c}' in z.files}


@st.cache_resource
def get_model():
    return load_model(os.path.join(ART_DIR, 'model.pt'))


@st.cache_data
def record_signal(rec):
    loaded = load_signal(DATA_DIR, rec)
    return None if loaded is None else loaded[0]


@st.cache_data
def record_beats(rec):
    """(beats, labels, positions) for one record, or None if it has no MLII lead."""
    return extract_beats(DATA_DIR, rec)


@st.cache_data
def record_predictions(rec):
    """Model output for every beat of one record, computed from the raw signal."""
    res = record_beats(rec)
    if res is None:
        return None
    beats, labels, pos = res
    model, classes = get_model()
    proba = predict_proba(model, normalize(beats), rr_features(pos))
    df = pd.DataFrame({'sample': pos, 'true': labels})
    df['pred'] = np.array(classes)[proba.argmax(1)]
    for j, c in enumerate(classes):
        df[f'p_{c}'] = proba[:, j]
    return df


beat_index = load_index()
metrics = load_metrics()
RECORDS = sorted(beat_index['record'].unique())


# ---------- pages ----------

def page_overview():
    t = metrics['test']
    st.title("ECG Arrhythmia Lab")
    st.caption("Beat-level arrhythmia classification on the MIT-BIH Arrhythmia Database, "
               "scored on patients the model never trained on.")

    cols = st.columns(5)
    cols[0].metric("Records", len(RECORDS))
    cols[1].metric("Annotated beats", f"{len(beat_index):,}")
    cols[2].metric("Non-normal beats", f"{(beat_index['label'] != 'N').mean():.1%}")
    cols[3].metric("Test accuracy (DS2)", f"{t['accuracy']:.1%}")
    cols[4].metric("Test macro-F1 (DS2)", f"{t['macro_f1_present_classes']:.2f}")

    left, right = st.columns([3, 2])
    with left:
        counts = beat_index['label'].value_counts().reindex(ALL_CLASSES).fillna(0).astype(int)
        fig = go.Figure(go.Bar(
            x=[f"{c} · {CLASS_NAMES[c]}" for c in ALL_CLASSES], y=counts.values,
            marker_color=[COLORS[c] for c in ALL_CLASSES],
            text=[f"{v:,}" for v in counts.values], textposition='outside'))
        fig.update_layout(title="Beats by class (log scale)", yaxis_type='log',
                          height=400, margin=dict(t=60, b=20))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        sc = beat_index['split'].value_counts()
        fig = go.Figure(go.Pie(
            labels=['Train (DS1)', 'Validation (DS1)', 'Test (DS2)'],
            values=[sc.get('train', 0), sc.get('val', 0), sc.get('test', 0)],
            hole=0.55, marker=dict(colors=['#2E86AB', '#8D99AE', '#E63946'])))
        fig.update_layout(title="Beats by split (patient-level)", height=400, margin=dict(t=60, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Beat composition by record")
    comp = (beat_index.groupby(['record', 'label']).size().unstack(fill_value=0)
            .reindex(columns=ALL_CLASSES, fill_value=0).sort_index())
    ticks = [f"{r}*" if split_of(r) == 'test' else r for r in comp.index]
    fig = go.Figure()
    for c in ALL_CLASSES:
        fig.add_bar(x=ticks, y=comp[c].values, name=c, marker_color=COLORS[c])
    fig.update_layout(barmode='stack', height=420, xaxis_title="Record (* = DS2 test patient)",
                      yaxis_title="Beats")
    st.plotly_chart(fig, use_container_width=True)

    sp = metrics['split']
    with st.expander("Patient split used for this model"):
        st.markdown(
            f"- **Train:** {len(sp['train_records'])} DS1 records (all DS1 except the validation patients)\n"
            f"- **Validation (checkpoint selection and early stopping):** {', '.join(sp['val_records'])}\n"
            f"- **Test (final scores):** {len(sp['test_records'])} DS2 records, never used for training or selection\n"
            f"- **Excluded (AAMI standard, paced beats):** {', '.join(sp['excluded_records'])}\n"
            f"- **Modelled classes:** N, S, V, F. Q (unknown or paced; {t['excluded_Q_beats']} test beats) "
            "is shown in the charts but not scored."
        )


def page_explorer():
    st.header("Record Explorer")
    if not need_raw():
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    rec = c1.selectbox("Record", RECORDS, key='exp_rec')
    win = c2.select_slider("Window (s)", options=[2, 4, 6, 10, 20], value=10)
    sig = record_signal(rec)
    pred = record_predictions(rec)
    duration = len(sig) / FS
    start = c3.slider("Start (s)", 0.0, float(duration - win), 0.0, step=1.0)
    st.caption(split_note(rec))

    lo, hi = int(start * FS), min(int((start + win) * FS), len(sig))
    w = pred[(pred['sample'] >= lo) & (pred['sample'] < hi)].reset_index(drop=True)
    mm = w[w['true'].isin(MODEL_CLASSES) & (w['pred'] != w['true'])]

    fig = go.Figure()
    fig.add_scatter(x=np.arange(lo, hi) / FS, y=sig[lo:hi], mode='lines', name='MLII',
                    line=dict(color='#94a3b8', width=1.3), hoverinfo='skip')
    for c in ALL_CLASSES:
        d = w[w['true'] == c]
        if len(d):
            fig.add_scatter(x=d['sample'] / FS, y=sig[d['sample'].values], mode='markers+text',
                            text=d['pred'], textposition='top center',
                            marker=dict(color=COLORS[c], size=11, line=dict(width=1, color='white')),
                            name=f"annotated {c}")
    if len(mm):
        fig.add_scatter(x=mm['sample'] / FS, y=sig[mm['sample'].values], mode='markers',
                        marker=dict(symbol='x', color='red', size=14, line=dict(width=2, color='red')),
                        name='model disagrees')
    fig.update_layout(height=430, xaxis_title='Time (s)', yaxis_title='mV',
                      legend=dict(orientation='h', y=1.1), margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Labels above each beat are the model's predictions. Red crosses mark beats the model gets wrong.")

    scored = w[w['true'].isin(MODEL_CLASSES)]
    m = st.columns(4)
    m[0].metric("Beats in window", len(w))
    m[1].metric("Beat rate", f"{len(w) * 60 / win:.0f} bpm")
    m[2].metric("Accuracy in window", f"{(scored['pred'] == scored['true']).mean():.1%}"
                if len(scored) else "n/a")
    m[3].metric("Model disagreements", len(mm))

    with st.expander("Beat-by-beat predictions in this window"):
        table = w.assign(time_s=(w['sample'] / FS).round(2))[
            ['time_s', 'true', 'pred'] + [f'p_{c}' for c in MODEL_CLASSES]].round(3)
        st.dataframe(table, hide_index=True, use_container_width=True)


def page_rhythm():
    st.header("Rhythm Lab")
    st.caption("Heart-rate variability and RR-interval patterns for one record. "
               "Descriptive analytics, not a diagnosis.")
    rec = st.selectbox("Record", RECORDS, key='rhy_rec')
    st.caption(split_note(rec))
    d = beat_index[beat_index['record'] == rec].sort_values('sample').reset_index(drop=True)

    fig = go.Figure()
    for c in ALL_CLASSES:
        s = d[(d['label'] == c) & d['rr_prev_s'].notna()]
        fig.add_scatter(x=s['sample'] / FS / 60, y=s['rr_prev_s'] * 1000, mode='markers',
                        marker=dict(color=COLORS[c], size=4), name=c)
    fig.update_layout(title="RR tachogram: interval before each beat", xaxis_title="Time (min)",
                      yaxis_title="RR (ms)", height=330)
    st.plotly_chart(fig, use_container_width=True)

    # Normal-to-normal intervals: both beats annotated N
    samples = d['sample'].values.astype(float)
    labels = d['label'].values
    nn_pair = (labels[1:] == 'N') & (labels[:-1] == 'N')
    idx = np.where(nn_pair)[0]
    nn = (np.diff(samples) / FS * 1000)[idx]
    diffs = np.diff(nn)[np.diff(idx) == 1]   # successive NN intervals that share a beat

    m = st.columns(5)
    m[0].metric("Mean heart rate", f"{60000 / nn.mean():.0f} bpm" if len(nn) else "n/a")
    m[1].metric("SDNN", f"{nn.std(ddof=1):.0f} ms" if len(nn) > 1 else "n/a")
    m[2].metric("RMSSD", f"{np.sqrt(np.mean(diffs ** 2)):.0f} ms" if len(diffs) else "n/a")
    m[3].metric("pNN50", f"{np.mean(np.abs(diffs) > 50):.1%}" if len(diffs) else "n/a")
    m[4].metric("N-to-N intervals", f"{len(nn):,}")
    st.caption("SDNN, RMSSD and pNN50 use standard formulas on normal-to-normal intervals in this record. "
               "Clinical HRV uses standardised 24-hour recordings, so these values are not directly comparable.")

    left, right = st.columns(2)
    with left:
        p = d[d['rr_prev_s'].notna() & d['rr_next_s'].notna()]
        fig = go.Figure()
        for c in ALL_CLASSES:
            s = p[p['label'] == c]
            fig.add_scatter(x=s['rr_prev_s'] * 1000, y=s['rr_next_s'] * 1000, mode='markers',
                            marker=dict(color=COLORS[c], size=4, opacity=0.6), name=c)
        vals = np.concatenate([p['rr_prev_s'].values, p['rr_next_s'].values]) * 1000
        lo, hi = np.percentile(vals, [0.5, 99.5])
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(dash='dash', color='#94a3b8'),
                        name='identity', hoverinfo='skip')
        fig.update_layout(title="Poincaré plot: RR(n) vs RR(n+1)", xaxis_title="RR before (ms)",
                          yaxis_title="RR after (ms)", height=420)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Histogram(x=60000 / nn, nbinsx=60, marker_color='#2E86AB'))
        fig.update_layout(title="Heart-rate distribution (N-to-N)", xaxis_title="Beats per minute",
                          yaxis_title="Count", height=420)
        st.plotly_chart(fig, use_container_width=True)

    d['five_min'] = d['sample'] // (FS * 300)
    burden = d.groupby('five_min')['label'].apply(lambda s: (s != 'N').mean() * 100)
    fig = go.Figure(go.Bar(x=burden.index * 5, y=burden.values, marker_color='#E63946'))
    fig.update_layout(title="Non-normal beat burden per 5-minute block", xaxis_title="Minute",
                      yaxis_title="% non-N beats", height=300)
    st.plotly_chart(fig, use_container_width=True)


def page_morphology():
    st.header("Beat Morphology")
    st.caption("Average waveform of each class (z-scored beats), shown with ±1 standard deviation.")
    tpl = load_templates()
    classes_av = list(tpl.keys())
    counts = beat_index['label'].value_counts()
    fig = make_subplots(rows=1, cols=len(classes_av), horizontal_spacing=0.05,
                        subplot_titles=[f"{c} · {CLASS_NAMES[c]} (n={counts.get(c, 0):,})"
                                        for c in classes_av])
    for j, c in enumerate(classes_av, start=1):
        m, s = tpl[c]
        fig.add_scatter(x=TIME_MS, y=m + s, mode='lines', line=dict(width=0),
                        showlegend=False, hoverinfo='skip', row=1, col=j)
        fig.add_scatter(x=TIME_MS, y=m - s, mode='lines', line=dict(width=0), fill='tonexty',
                        fillcolor=rgba(COLORS[c], 0.2), showlegend=False, hoverinfo='skip', row=1, col=j)
        fig.add_scatter(x=TIME_MS, y=m, mode='lines', line=dict(color=COLORS[c], width=2.5),
                        showlegend=False, row=1, col=j)
    fig.update_layout(height=360)
    fig.update_xaxes(title_text='ms from R-peak')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Morphology matcher")
    st.caption("Correlates one beat with each class average, so you can see which typical shape it resembles.")
    if not need_raw():
        return
    rec = st.selectbox("Record", RECORDS, key='morph_rec')
    beats, labels, pos = record_beats(rec)
    pred = record_predictions(rec)
    only_abn = st.checkbox("Show only non-normal beats", value=True)
    choices = [k for k in range(len(pos)) if not only_abn or labels[k] != 'N']
    if not choices:
        st.info("No non-normal beats in this record.")
        return
    k = st.selectbox("Beat", choices,
                     format_func=lambda n: f"beat {n} · {pos[n] / FS:.1f} s · annotated {labels[n]}")
    b = normalize(beats[k:k + 1])[0]
    corr = {c: float(np.corrcoef(b, tpl[c][0])[0, 1]) for c in classes_av}

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for c in classes_av:
            fig.add_scatter(x=TIME_MS, y=tpl[c][0], mode='lines',
                            line=dict(color=COLORS[c], width=1.5, dash='dot'), name=f"{c} average")
        fig.add_scatter(x=TIME_MS, y=b, mode='lines', line=dict(color='#00B4D8', width=3), name='this beat')
        fig.update_layout(title=f"Beat {k} against the class averages", xaxis_title='ms from R-peak',
                          yaxis_title='z-score', height=380)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Bar(x=list(corr.keys()), y=list(corr.values()),
                               marker_color=[COLORS[c] for c in corr],
                               text=[f"{v:.2f}" for v in corr.values()], textposition='outside'))
        fig.update_layout(title="Correlation with each class average", yaxis=dict(range=[-1, 1.15]), height=380)
        st.plotly_chart(fig, use_container_width=True)
        best = max(corr, key=corr.get)
        st.write(f"**Closest average:** {best} · **Model prediction:** {pred.iloc[k]['pred']} · "
                 f"**Annotation:** {labels[k]}")


def page_model():
    st.header("Model Lab")
    t = metrics['test']
    pc = t['per_class']
    st.caption(f"Scored on {t['beats']:,} beats from {len(metrics['split']['test_records'])} "
               "DS2 patients the model never trained on.")

    weak = [c for c in MODEL_CLASSES if pc[c]['support'] > 0 and pc[c]['f1'] < 0.5]
    if weak:
        st.warning(f"Weak classes on the held-out patients: {', '.join(weak)} (F1 below 0.5). "
                   "Treat these as limitations of the current model, not finished performance.")

    m = st.columns(4)
    m[0].metric("Accuracy", f"{t['accuracy']:.1%}")
    m[1].metric("Always-N baseline", f"{t['baseline_always_N']:.1%}")
    m[2].metric("Macro-F1", f"{t['macro_f1_present_classes']:.2f}")
    m[3].metric("Unscored Q beats", t['excluded_Q_beats'])

    table = pd.DataFrame([{'Class': f"{c} · {CLASS_NAMES[c]}",
                           'Precision': round(pc[c]['precision'], 3),
                           'Recall': round(pc[c]['recall'], 3),
                           'F1': round(pc[c]['f1'], 3),
                           'Beats': pc[c]['support']} for c in MODEL_CLASSES])
    st.dataframe(table, hide_index=True, use_container_width=True)

    st.subheader("Confusion matrix")
    view = st.radio("View", ["Counts", "Row-normalised (recall per class)"], horizontal=True)
    cm = np.array(t['confusion_matrix'], dtype=float)
    if view == "Counts":
        z = cm
        text = [[f"{int(v):,}" for v in row] for row in cm]
    else:
        z = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        text = [[f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=[f"pred {c}" for c in MODEL_CLASSES],
                               y=[f"true {c}" for c in MODEL_CLASSES],
                               text=text, texttemplate="%{text}", colorscale='Blues', showscale=False))
    fig.update_yaxes(autorange='reversed')
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    pdf = load_predictions()
    pdf['correct'] = pdf['true'] == pdf['pred']
    pdf['confidence'] = pdf[[f'p_{c}' for c in MODEL_CLASSES]].max(axis=1)

    per_rec = pdf.groupby('record').agg(accuracy=('correct', 'mean'),
                                        beats=('correct', 'size')).reset_index()
    fig = go.Figure(go.Bar(
        x=per_rec['record'], y=per_rec['accuracy'],
        text=[f"{v:.0%}" for v in per_rec['accuracy']], textposition='outside',
        marker=dict(color=per_rec['accuracy'], colorscale='RdYlGn', cmin=0, cmax=1),
        customdata=per_rec['beats'],
        hovertemplate="record %{x}<br>accuracy %{y:.1%}<br>%{customdata} beats<extra></extra>"))
    fig.update_layout(title="Accuracy per DS2 patient", yaxis=dict(range=[0, 1.15], tickformat='.0%'),
                      height=360)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_histogram(x=pdf.loc[pdf['correct'], 'confidence'], name='correct', nbinsx=40,
                          opacity=0.75, marker_color='#2E86AB')
        fig.add_histogram(x=pdf.loc[~pdf['correct'], 'confidence'], name='wrong', nbinsx=40,
                          opacity=0.75, marker_color='#E63946')
        fig.update_layout(barmode='overlay', title="Model confidence: correct vs wrong",
                          xaxis_title="Top-class probability", height=360)
        st.plotly_chart(fig, use_container_width=True)
        ok_conf = pdf.loc[pdf['correct'], 'confidence'].mean()
        bad_conf = pdf.loc[~pdf['correct'], 'confidence'].mean()
        st.caption(f"Mean confidence: {ok_conf:.2f} when correct, {bad_conf:.2f} when wrong.")
    with right:
        st.markdown("**Most common mistakes**")
        conf = (pdf[~pdf['correct']].groupby(['true', 'pred']).size()
                .sort_values(ascending=False).head(6).reset_index(name='beats'))
        conf['mistake'] = conf['true'] + ' → ' + conf['pred']
        st.dataframe(conf[['mistake', 'beats']], hide_index=True, use_container_width=True)

    mi = metrics['model']
    st.subheader("Training")
    st.caption(f"Checkpoint: epoch {mi['best_epoch']} of {mi['epochs_run']} run (best checkpoint score). "
               f"Early stopping uses a patience of {mi['early_stopping_patience']} epochs. "
               "The DS2 test patients were not used for any of these choices.")
    hist = pd.DataFrame(metrics['history'])
    fig = go.Figure()
    fig.add_scatter(x=hist['epoch'], y=hist['val_accuracy'], mode='lines+markers', name='val accuracy')
    fig.add_scatter(x=hist['epoch'], y=hist['val_macro_f1'], mode='lines+markers',
                    name='val macro-F1 (all classes)')
    fig.add_scatter(x=hist['epoch'], y=hist['selection_f1'], mode='lines+markers',
                    name='checkpoint score')
    fig.add_vline(x=mi['best_epoch'], line_dash='dash', annotation_text='chosen checkpoint')
    fig.update_layout(title="Training log (validation patients)", xaxis_title="Epoch", height=340)
    st.plotly_chart(fig, use_container_width=True)


def page_live():
    st.header("Live Predictor")
    st.caption("Classify one beat: pick a beat from the dataset, or upload your own 200-sample beat.")
    model, classes = get_model()
    tab1, tab2 = st.tabs(["From the dataset", "Upload a beat"])

    with tab1:
        if not need_raw():
            return
        rec = st.selectbox("Record", RECORDS, key='live_rec')
        beats, labels, pos = record_beats(rec)
        pred = record_predictions(rec)
        i = st.slider("Beat number", 1, len(pos) - 2, 1)
        row = pred.iloc[i]
        st.caption(split_note(rec))

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure(go.Scatter(x=TIME_MS, y=beats[i], mode='lines',
                                       line=dict(color='#00B4D8', width=2.5)))
            fig.add_vline(x=0, line_dash='dot', line_color='#94a3b8')
            fig.update_layout(title=f"Beat {i} (R-peak at 0 ms)", xaxis_title='ms from R-peak',
                              yaxis_title='mV', height=320)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.metric("Model prediction", f"{row['pred']} · {CLASS_NAMES[row['pred']]}")
            st.metric("Annotated class", f"{row['true']} · {CLASS_NAMES.get(row['true'], '')}")
            probs = [float(row[f'p_{c}']) for c in MODEL_CLASSES]
            fig = go.Figure(go.Bar(x=MODEL_CLASSES, y=probs, marker_color=[COLORS[c] for c in MODEL_CLASSES],
                                   text=[f"{v:.1%}" for v in probs], textposition='outside'))
            fig.update_layout(title="Class probabilities", yaxis=dict(range=[0, 1.15]), height=260,
                              margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("What if the RR interval changed?")
        prev_s, next_s = rr_seconds(pos)
        ref = float(np.median(np.diff(pos)) / FS)
        grid = np.linspace(0.35, 1.45, 56)
        rr_grid = rr_from_seconds(grid, np.full_like(grid, next_s[i]), ref)
        beat_rep = np.repeat(normalize(beats[i:i + 1]), len(grid), axis=0)
        Pg = predict_proba(model, beat_rep, rr_grid)
        fig = go.Figure()
        for j, c in enumerate(classes):
            fig.add_scatter(x=grid * 1000, y=Pg[:, j], mode='lines', name=c,
                            line=dict(color=COLORS[c], width=3))
        fig.add_vline(x=prev_s[i] * 1000, line_dash='dash', annotation_text='actual previous RR')
        fig.update_layout(xaxis_title='Previous RR interval (ms), next RR held fixed',
                          yaxis_title='Probability', height=340)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Premature beats usually follow a short RR interval. This shows how much that one "
                   "feature moves the prediction for this beat.")

    with tab2:
        if os.path.isdir(DATA_DIR):
            ex_beats, ex_labels, _ = record_beats('100')
            k0 = int(np.where(ex_labels == 'N')[0][0])
            st.download_button("Download an example beat (record 100, normal)",
                               pd.DataFrame({'MLII': ex_beats[k0]}).to_csv(index=False),
                               file_name="example_beat.csv", mime="text/csv")
        st.write("Upload a CSV containing one beat: 200 samples at 360 Hz, centred on the R-peak "
                 "(100 samples before and 100 after). A column named MLII is used if present, "
                 "otherwise the first numeric column.")
        up = st.file_uploader("Beat CSV", type=['csv'])
        r1, r2, r3 = st.columns(3)
        prev_rr = r1.number_input("Previous RR (s)", min_value=0.2, max_value=3.0, value=0.80, step=0.01)
        next_rr = r2.number_input("Next RR (s)", min_value=0.2, max_value=3.0, value=0.80, step=0.01)
        typical_rr = r3.number_input("Typical RR for this person (s)", min_value=0.2, max_value=3.0,
                                     value=0.80, step=0.01,
                                     help="Median RR of the recording. 0.80 s is about 75 beats per minute.")
        if up is None:
            st.info("Upload a file to classify it.")
            return

        df = pd.read_csv(up)
        numeric = df.select_dtypes('number')
        if 'MLII' in df.columns:
            x = pd.to_numeric(df['MLII'], errors='coerce')
        elif numeric.shape[1]:
            x = numeric.iloc[:, 0]
        else:
            st.error("No numeric column found in this file.")
            return
        x = x.dropna().values.astype(np.float32)
        if len(x) < 2 * HALF:
            st.error(f"Need at least {2 * HALF} samples; this file has {len(x)}.")
            return
        if len(x) > 2 * HALF:
            s0 = (len(x) - 2 * HALF) // 2
            x = x[s0:s0 + 2 * HALF]
            st.caption(f"The file has {len(df)} rows. The central 200 samples are used.")

        rr_vec = rr_from_seconds([prev_rr], [next_rr], typical_rr)
        P = predict_proba(model, normalize(x[None, :]), rr_vec)[0]
        j = int(P.argmax())
        c1, c2 = st.columns(2)
        c1.metric("Predicted class", f"{classes[j]} · {CLASS_NAMES[classes[j]]}")
        c2.metric("Confidence", f"{P[j]:.1%}")
        fig = go.Figure(go.Bar(x=classes, y=P, marker_color=[COLORS[c] for c in classes],
                               text=[f"{v:.1%}" for v in P], textposition='outside'))
        fig.update_layout(title="Class probabilities", yaxis=dict(range=[0, 1.15]), height=300)
        st.plotly_chart(fig, use_container_width=True)
        fig = go.Figure(go.Scatter(x=TIME_MS, y=x, mode='lines', line=dict(color='#00B4D8', width=2.5)))
        fig.update_layout(title="Your beat", xaxis_title='ms from R-peak', yaxis_title='amplitude', height=280)
        st.plotly_chart(fig, use_container_width=True)


PAGES = {
    "Overview": page_overview,
    "Record Explorer": page_explorer,
    "Rhythm Lab": page_rhythm,
    "Beat Morphology": page_morphology,
    "Model Lab": page_model,
    "Live Predictor": page_live,
}

st.sidebar.title("🫀 ECG Arrhythmia Lab")
st.sidebar.caption("MIT-BIH Arrhythmia Database · 1D-CNN with RR intervals")
choice = st.sidebar.radio("Go to", list(PAGES.keys()))
st.sidebar.divider()
st.sidebar.info("Research and learning tool. Not a medical device and not for clinical decisions.")
PAGES[choice]()
