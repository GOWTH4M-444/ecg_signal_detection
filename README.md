# ECG Arrhythmia Lab

Beat-level arrhythmia classification on the MIT-BIH Arrhythmia Database. A 1D-CNN reads each heartbeat's waveform and its RR-interval timing features, and a Streamlit dashboard lets you explore the data, the model's predictions, and its mistakes.

> **Research and learning project.** This is not a medical device and must not be used for clinical decisions.

## Features

- **Overview:** class balance, patient split, and beat composition per record.
- **Record Explorer:** an ECG strip with the model's prediction on every beat. Its mistakes are marked.
- **Rhythm Lab:** RR tachogram, Poincaré plot, heart-rate variability (SDNN, RMSSD, pNN50) on normal-to-normal intervals, and non-normal beat burden per 5 minutes.
- **Beat Morphology:** average waveform per class, and a matcher that correlates any beat with each class average.
- **Model Lab:** accuracy, per-class precision, recall and F1, confusion matrix (counts or row-normalised), accuracy per patient, confidence analysis, and the training log.
- **Live Predictor:** classify any beat from the dataset, sweep the previous RR interval to see how it changes the prediction, or upload your own 200-sample beat as a CSV.

## Method

- **Data:** 44 of the 48 records. Records 102, 104, 107 and 217 are excluded for paced beats, following the AAMI standard. The signal is the MLII lead, sampled at 360 Hz.
- **Beats:** one 200-sample window (100 samples on each side of the R-peak) per annotation that maps to an AAMI class.
- **Classes:** N, S, V and F. Q (unknown or paced) is labelled in the charts but not modelled.
- **Split:** the de Chazal et al. (2004) inter-patient split. DS1 is used for training, and DS2 is used once for testing. Five DS1 records (106, 114, 118, 220, 230) are held out as validation patients and never trained on.
- **Input features:** each waveform is z-scored per beat. Four RR features are added: previous RR, next RR, and their mean, each divided by the record's median RR, plus the timing ratio previous/next.
- **Model:** three convolutional layers with global average pooling read the waveform. The four RR features pass through their own `Linear(4, 16) → ReLU` branch. The two outputs are concatenated and passed to a small MLP head.
- **Training:** Adam (learning rate 1e-3, weight decay 1e-4), a cosine learning-rate schedule, batch size 256, and class-weighted cross-entropy (square-root inverse frequency, capped at 5).
- **Augmentation** (training batches only): amplitude scaled by 0.9–1.1, Gaussian noise with σ = 0.03, and shifts of up to ±5 samples with edge replication.
- **Checkpoint and early stopping:** the checkpoint is the epoch with the best validation macro-F1, computed over classes with at least 5 validation beats. Training stops after 6 epochs without improvement. The best weights are restored before the one DS2 evaluation.

## Project layout

```
ecg-arrhythmia-lab/
├── app.py              Streamlit dashboard
├── train_model.py      training, evaluation, and artifact export
├── ecg_data.py         WFDB reading, beat extraction, RR features (shared)
├── ecg_model.py        1D-CNN and prediction helpers (shared)
├── requirements.txt
├── tests/
│   └── test_ecg_data.py
├── .github/workflows/ci.yml
├── .gitattributes
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch is the largest dependency. A CPU build is enough for the dashboard, and the training script also runs on CPU, just more slowly:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Get the data

Download the MIT-BIH Arrhythmia Database v1.0.0 from PhysioNet (https://physionet.org/content/mitdb/1.0.0/) and unzip it in the project root, so the folder `mit-bih-arrhythmia-database-1.0.0/` sits next to `app.py`. The data is not stored in this repository.

## Train

```bash
python train_model.py --data mit-bih-arrhythmia-database-1.0.0 --out artifacts --epochs 30 --patience 6
```

This writes the following to `artifacts/`:

| File | Contents |
|---|---|
| `model.pt` | best model weights |
| `metrics.json` | DS2 test metrics, training history, and split details |
| `beat_index.csv` | every scored beat with its record, label, split and RR intervals |
| `predictions_ds2.csv` | per-beat predictions and probabilities on DS2 |
| `templates.npz` | average beat per class |

A GPU makes training much faster. Google Colab's free T4 GPU works, and the same commands run there.

## Run the dashboard

```bash
streamlit run app.py
```

The dashboard reads the data folder and `artifacts/` from the project root by default. To use other locations, set `MITDB_DIR` and `ECG_ARTIFACTS`:

```bash
MITDB_DIR=/path/to/mit-bih-arrhythmia-database-1.0.0 ECG_ARTIFACTS=/path/to/artifacts streamlit run app.py
```

## Run the tests

```bash
python -m pytest -q
```

Most tests run without the dataset. The record-100 regression test is skipped if the data folder is missing. The same tests run in GitHub Actions on every push.

## Results

Test results are written to `artifacts/metrics.json` by each training run, and the Model Lab page displays them. This README doesn't list numbers, because they depend on the training run. Record the DS2 accuracy, macro-F1 and per-class F1 for your run here.

## Known limitations

- The Live Predictor takes a beat that is already cut around the R-peak. It doesn't detect R-peaks in raw recordings.
- S and F are the hardest classes. They have few training beats and come from few patients, so expect weaker scores there.
- Validation uses a small number of patients, so checkpoint selection is noisy.
- Everything is trained and tested on MIT-BIH recordings from the late 1970s. Performance on other ECG devices, lead placements, or patient populations is unknown.

## Data and citations

- MIT-BIH Arrhythmia Database v1.0.0, PhysioNet. Check the database page for its license and terms.
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 2001.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 2000.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 2004.
- ANSI/AAMI EC57: testing and reporting performance of arrhythmia detection and classification algorithms. The class grouping (N, S, V, F, Q) follows this standard.

## Disclaimer

This software is for research and education. It is not a medical device. Its output must not be used to diagnose, monitor, or treat any patient.
