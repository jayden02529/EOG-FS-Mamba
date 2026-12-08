"""Unit tests for the strictly causal Joint/Dual Kalman Filter baseline."""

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


def test_dual_kalman_tracks_saccades_rejects_drift_and_flat_blink_peak():
    fs = 64.0
    n = int(60 * fs)
    t = np.arange(n) / fs
    # Realistic alternating saccade/fixation sequence
    true_gaze = np.zeros(n, dtype=np.float64)
    for start, end, val in [(5, 10, 15.0), (10, 15, -15.0), (20, 26, 20.0), (30, 36, -20.0), (42, 48, 12.0)]:
        true_gaze[(t >= start) & (t < end)] = val
    true_drift = 50.0 + 4.0 * t  # 240 uV slow linear electrode drift
    gain = 15.0
    eog = gain * true_gaze + true_drift

    # Inject realistic Gaussian blink with a flat peak (dy == 0 at peak!) at t = 23 s
    blink = 700.0 * np.exp(-0.5 * ((t - 23.0) / 0.04) ** 2)
    eog = eog + blink

    g_hat, _ = run_dual_kalman_1d(eog.astype(np.float32), gain=gain, fs=fs, params=DKFParams())
    assert np.all(np.isfinite(g_hat))

    # Must not spike on the 700 uV blink peak
    blink_win = (t >= 22.8) & (t <= 23.3)
    assert float(np.max(np.abs(g_hat[blink_win] - 20.0))) < 10.0

    # Must track gaze accurately with positive high R^2 despite 240 uV drift
    non_blink = ~blink_win
    rmse = float(np.sqrt(np.mean((g_hat[non_blink] - true_gaze[non_blink]) ** 2)))
    ss_res = float(np.sum((g_hat[non_blink] - true_gaze[non_blink]) ** 2))
    ss_tot = float(np.sum((true_gaze[non_blink] - np.mean(true_gaze[non_blink])) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert rmse < 4.5, f"KF RMSE too high on synthetic drift+blink test: {rmse:.2f} deg"
    assert r2 > 0.80, f"KF R^2 too low on synthetic drift+blink test: {r2:.3f}"
