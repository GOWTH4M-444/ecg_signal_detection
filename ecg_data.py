"""Shared data layer for training and the dashboard.

Reads the PhysioNet MIT-BIH Arrhythmia Database (WFDB files: .hea, .dat, .atr),
extracts one 200-sample window per annotated beat, and builds RR-interval features.
train_model.py and app.py both import from here, so preprocessing is identical.
"""
import os

import numpy as np
import wfdb

FS = 360                                   # sampling rate of the database, Hz
HALF = 100                                 # samples on each side of the R-peak (200-sample beat)
MODEL_CLASSES = ['N', 'S', 'V', 'F']       # Q (unknown or paced) is not modelled
TIME_MS = (np.arange(2 * HALF) - HALF) / FS * 1000   # x-axis for beat plots, in ms around the R-peak

# AAMI EC57 grouping of the MIT-BIH beat annotations
AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',   # normal and bundle branch block
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',             # supraventricular ectopic
    'V': 'V', 'E': 'V',                                 # ventricular ectopic
    'F': 'F',                                           # fusion
    'Q': 'Q', '/': 'Q', 'f': 'Q',                       # unknown, paced, fusion of paced and normal
}

# de Chazal et al. (2004) inter-patient split
DS1 = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119', '122', '124',
       '201', '203', '205', '207', '208', '209', '215', '220', '223', '230']
DS2 = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '202', '210', '212',
       '213', '214', '219', '221', '222', '228', '231', '232', '233', '234']
ALL_RECS = DS1 + DS2

# Validation patients, taken from DS1. Used for checkpoint selection and early stopping, never for training.
# 118 (96 S beats) and 220 (94 S beats) were added so the S score rests on about 200 beats, not 12.
VAL_RECS = ['106', '114', '230', '118', '220']

# Paced records excluded by the AAMI standard. 102 and 104 also lack an MLII lead;
# 107 and 217 have MLII but are excluded for their paced beats.
EXCLUDED = ['102', '104', '107', '217']


def split_of(rec):
    """Which role a record plays: train, val, test (DS2), or excluded."""
    if rec in EXCLUDED:
        return 'excluded'
    if rec in VAL_RECS:
        return 'val'
    if rec in DS1:
        return 'train'
    if rec in DS2:
        return 'test'
    return 'unknown'


def load_signal(data_dir, rec):
    """MLII signal in mV, annotation samples and symbols. Returns None if the record has no MLII lead."""
    path = os.path.join(data_dir, rec)
    header = wfdb.rdrecord(path)
    if 'MLII' not in header.sig_name:
        return None
    sig = np.nan_to_num(header.p_signal[:, header.sig_name.index('MLII')]).astype(np.float32)
    ann = wfdb.rdann(path, 'atr')
    return sig, ann.sample, ann.symbol


def extract_beats(data_dir, rec):
    """One 200-sample window per annotation that maps to an AAMI class.
    Returns (beats, labels, positions), or None if the record has no MLII lead."""
    loaded = load_signal(data_dir, rec)
    if loaded is None:
        return None
    sig, samples, symbols = loaded
    pos, labels = [], []
    for p, s in zip(samples, symbols):
        if s in AAMI and HALF <= p <= len(sig) - HALF:
            pos.append(p)
            labels.append(AAMI[s])
    pos = np.asarray(pos, dtype=np.int64)
    if len(pos) == 0:
        return np.empty((0, 2 * HALF), np.float32), np.asarray(labels, dtype=object), pos
    beats = np.stack([sig[p - HALF:p + HALF] for p in pos]).astype(np.float32)
    return beats, np.asarray(labels, dtype=object), pos


def normalize(beats):
    """Z-score each beat on its own, which removes gain and baseline differences between records."""
    mu = beats.mean(axis=1, keepdims=True)
    sd = beats.std(axis=1, keepdims=True)
    return ((beats - mu) / (sd + 1e-8)).astype(np.float32)


def rr_from_seconds(prev_s, next_s, ref_s):
    """RR feature matrix (n, 4) from previous and next RR in seconds, scaled by a reference RR in seconds.
    Columns: previous / ref, next / ref, mean / ref, and the timing ratio previous / next.
    A premature beat has a short previous RR and a long next RR, so its timing ratio is low."""
    prev_s = np.asarray(prev_s, dtype=np.float32)
    next_s = np.asarray(next_s, dtype=np.float32)
    mean_s = (prev_s + next_s) / 2
    return np.stack([prev_s / ref_s,
                     next_s / ref_s,
                     mean_s / ref_s,
                     prev_s / (next_s + 1e-8)], axis=1).astype(np.float32)


def rr_features(pos):
    """RR features for every beat in one record, scaled by that record's median RR."""
    n = len(pos)
    if n < 3:
        return np.ones((n, 4), dtype=np.float32)
    rr = np.diff(pos) / FS
    prev_s = np.concatenate([[rr[0]], rr])
    next_s = np.concatenate([rr, [rr[-1]]])
    return rr_from_seconds(prev_s, next_s, np.median(rr))


def rr_seconds(pos):
    """Previous and next RR interval in seconds for each beat. NaN at the record edges."""
    rr = np.diff(pos) / FS
    prev_s = np.concatenate([[np.nan], rr])
    next_s = np.concatenate([rr, [np.nan]])
    return prev_s, next_s
