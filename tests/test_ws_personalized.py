"""Unit tests for personalized Within-Subject script (zero-leakage scaling & splits)."""

from __future__ import annotations

import numpy as np

from train_within_subject_personalized import (
    build_blocked_5fold_splits,
    build_chrono_80_20_split,
    build_train_fixed_record,
    build_trial_5fold_splits,
)


def test_chrono_80_20_and_blocked_5fold_guard_bands():
    fs = 64.0
    n = int(800 * fs)
    guard = int(8 * fs)

    tr, va, te = build_chrono_80_20_split(n, fs, guard_sec=8.0, win_sec=8.0)
    assert va[0] - tr[0][1] == guard
    assert te[0] - va[1] == guard
    assert te[1] == n

    folds = build_blocked_5fold_splits(n, fs, n_blocks=5, guard_sec=8.0, win_sec=8.0)
    assert len(folds) == 5
    for tr_spans, v_span, te_span in folds:
        for a, b in tr_spans:
            assert b <= te_span[0] - guard or a >= te_span[1] + guard
            assert b <= v_span[0] - guard or a >= v_span[1] + guard


def test_trial_5fold_disjoint():
    fs = 64.0
    n_trials = 50
    t_len = int(4 * fs)
    targets = np.repeat(np.arange(n_trials, dtype=np.float32)[:, None] * 2.0, t_len, axis=0)
    targets = np.concatenate([targets, targets], axis=1)
    splits = build_trial_5fold_splits(targets, fs, n_folds=5)
    assert len(splits) == 5
    for tr, va, te in splits:
        assert set(tr).isdisjoint(set(te))
        assert set(va).isdisjoint(set(te))
        assert set(tr).isdisjoint(set(va))


def test_train_fixed_scale_zero_leakage_from_test():
    rng = np.random.default_rng(0)
    n = 2000
    qdc_a = [rng.normal(0.0, 100.0, size=(n, 2)).astype(np.float32) for _ in range(3)]
    qdc_b = [arr.copy() for arr in qdc_a]
    for arr in qdc_b:
        arr[1200:] *= 50.0  # Massively corrupt test tail

    common = {
        "subject_id": "S1",
        "hp_feats": [],
        "head_pose_dc": None,
        "targets": np.zeros((n, 2), dtype=np.float32),
        "control_signal": np.ones(n, dtype=np.int64),
        "steady_mask": np.ones(n, dtype=bool),
        "fs": 64.0,
        "pd": 62.0,
        "dist_screen": 0.60,
    }
    rec_a = build_train_fixed_record({**common, "qdc": qdc_a}, [(0, 1000)])
    rec_b = build_train_fixed_record({**common, "qdc": qdc_b}, [(0, 1000)])
    assert np.array_equal(rec_a.features[:1000], rec_b.features[:1000])
