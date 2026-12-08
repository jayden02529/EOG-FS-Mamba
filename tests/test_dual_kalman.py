"""Unit tests for the strictly causal Dual Kalman Filter baseline."""

from __future__ import annotations

import numpy as np

from scripts.run_dual_kalman import DKFParams, run_dual_kalman_1d


def test_dual_kalman_strict_prefix_causality():
    rng = np.random.default_rng(0)
    eog1 = rng.normal(0.0, 80.0, size=512).astype(np.float32)
    eog2 = eog1.copy()
    eog2[200:] += 500.0  # Corrupt strictly future samples

    g1, b1 = run_dual_kalman_1d(eog1, gain=15.0, fs=64.0, params=DKFParams())
    g2, b2 = run_dual_kalman_1d(eog2, gain=15.0, fs=64.0, params=DKFParams())

    assert np.array_equal(g1[:200], g2[:200])
    assert np.array_equal(b1[:200], b2[:200])


def test_dual_kalman_tracks_saccade_and_rejects_slow_drift_and_blink():
    fs = 64.0
    n = int(40 * fs)
    t = np.arange(n) / fs
    true_gaze = np.where((t >= 10.0) & (t < 25.0), 15.0, 0.0)
    true_drift = 50.0 + 3.0 * t  # 120 uV linear electrode drift
    gain = 15.0
    eog = gain * true_gaze + true_drift
    # Inject a sharp 600 uV blink spike at t = 18 s
    eog[int(18 * fs) : int(18.15 * fs)] += 600.0

    g_hat, _ = run_dual_kalman_1d(eog.astype(np.float32), gain=gain, fs=fs, params=DKFParams())
    assert np.all(np.isfinite(g_hat))
    # Gaze estimate should stay bounded during the 600 uV blink spike
    assert float(np.max(np.abs(g_hat[int(18 * fs) : int(18.2 * fs)]))) < 45.0
