"""Tests for the data layer. Most run without the dataset.

The one regression test that reads a real record is skipped when the data folder is missing.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ecg_data import (AAMI, ALL_RECS, DS1, DS2, EXCLUDED, FS, HALF,  # noqa: E402
                      MODEL_CLASSES, VAL_RECS, extract_beats, normalize,
                      rr_features, rr_from_seconds, rr_seconds, split_of)

DATA_DIR = os.environ.get("MITDB_DIR", os.path.join(ROOT, "mit-bih-arrhythmia-database-1.0.0"))


def test_ds1_and_ds2_are_disjoint_and_cover_44_records():
    assert len(DS1) == 22 and len(DS2) == 22
    assert not set(DS1) & set(DS2)
    assert len(ALL_RECS) == 44


def test_excluded_records_are_not_scored():
    assert set(EXCLUDED) == {'102', '104', '107', '217'}
    assert not set(EXCLUDED) & set(ALL_RECS)


def test_validation_records_come_from_ds1():
    assert set(VAL_RECS) <= set(DS1)


def test_split_of_assigns_roles():
    assert split_of('102') == 'excluded'
    assert split_of('100') == 'test'
    assert split_of('106') == 'val'
    assert split_of('101') == 'train'


def test_aami_mapping_covers_model_classes_and_q():
    assert {AAMI[s] for s in ['N', 'L', 'R', 'A', 'a', 'V', 'E', 'F', '/']} == {'N', 'S', 'V', 'F', 'Q'}
    assert set(AAMI.values()) <= set(MODEL_CLASSES + ['Q'])


def test_rr_features_shape_and_synthetic_values():
    pos = np.array([0, 300, 900, 1200])        # RR = 0.833 s, 1.667 s, 0.833 s
    f = rr_features(pos)
    assert f.shape == (4, 4)
    # Timing ratio previous/next: 1, 0.5, 2, 1 (a short RR followed by a long RR gives a low ratio)
    np.testing.assert_allclose(f[:, 3], [1.0, 0.5, 2.0, 1.0], rtol=1e-5)


def test_regular_rhythm_gives_all_ones():
    pos = np.arange(0, FS * 10, FS)            # one beat per second
    np.testing.assert_allclose(rr_features(pos), 1.0, rtol=1e-5)


def test_short_inputs_are_neutral():
    assert rr_features(np.array([], dtype=np.int64)).shape == (0, 4)
    np.testing.assert_allclose(rr_features(np.array([0, 360])), 1.0)


def test_rr_from_seconds_matches_rr_features_for_interior_beats():
    pos = np.array([0, 300, 900, 1200, 1560])
    prev_s, next_s = rr_seconds(pos)
    ref = np.median(np.diff(pos) / FS)
    via_seconds = rr_from_seconds(prev_s[1:-1], next_s[1:-1], ref)
    np.testing.assert_allclose(via_seconds, rr_features(pos)[1:-1], rtol=1e-5)


def test_normalize_gives_zero_mean_unit_std():
    beats = np.random.default_rng(0).normal(5.0, 3.0, size=(10, 2 * HALF))
    out = normalize(beats)
    np.testing.assert_allclose(out.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(out.std(axis=1), 1.0, atol=1e-4)


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason="MIT-BIH data folder not present")
def test_record_100_beat_count_regression():
    beats, labels, pos = extract_beats(DATA_DIR, '100')
    assert beats.shape[1] == 2 * HALF
    assert len(labels) == 2271                 # matches the earlier CSV-based pipeline
