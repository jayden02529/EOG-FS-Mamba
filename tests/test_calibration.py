"""Unit tests for lightweight subject calibration (eval_calibration.py)."""

from __future__ import annotations

import numpy as np
import torch

from data.dataset import SubjectRecord
from eval_calibration import (
    apply_affine,
    compute_eval_slice_metrics,
    fine_tune_on_calibration_prefix,
    fit_affine_2x2_ridge,
    fit_scale_bias_ridge,
    get_supervised_tta_parameters,
    select_calibration_mask,
)
from models.fs_mamba_v2 import FSMambaV2


def test_scale_bias_and_affine_recovery():
    rng = np.random.default_rng(0)
    pred = rng.normal(0.0, 10.0, size=(2000, 2)).astype(np.float32)

    # Diagonal transform recovery
    true_A_diag = np.array([[1.25, 0.0], [0.0, 0.85]])
    true_b = np.array([1.5, -2.0])
    target_diag = apply_affine(pred, true_A_diag, true_b)
    A_hat, b_hat = fit_scale_bias_ridge(pred, target_diag, ridge_alpha=1e-3)
    assert np.allclose(A_hat, true_A_diag, atol=1e-2)
    assert np.allclose(b_hat, true_b, atol=1e-2)

    # Full 2x2 affine with cross-axis rotation recovery
    true_A_full = np.array([[1.15, -0.12], [0.10, 0.90]])
    target_full = apply_affine(pred, true_A_full, true_b)
    A_full, b_full = fit_affine_2x2_ridge(pred, target_full, ridge_alpha=1e-3)
    assert np.allclose(A_full, true_A_full, atol=1e-2)
    assert np.allclose(b_full, true_b, atol=1e-2)


def test_closed_form_zero_leakage_from_eval_region():
    rng = np.random.default_rng(1)
    n = 1000
    cal_end = 200
    pred_a = rng.normal(0.0, 8.0, size=(n, 2)).astype(np.float32)
    target_a = pred_a * 1.1 + np.array([0.8, -0.5], dtype=np.float32)

    pred_b = pred_a.copy()
    target_b = target_a.copy()
    # Massively corrupt everything after cal_end
    pred_b[cal_end:] = rng.normal(50.0, 30.0, size=(n - cal_end, 2)).astype(np.float32)
    target_b[cal_end:] = rng.normal(-50.0, 30.0, size=(n - cal_end, 2)).astype(np.float32)

    A1, b1 = fit_affine_2x2_ridge(pred_a[:cal_end], target_a[:cal_end], ridge_alpha=10.0)
    A2, b2 = fit_affine_2x2_ridge(pred_b[:cal_end], target_b[:cal_end], ridge_alpha=10.0)
    assert np.array_equal(A1, A2)
    assert np.array_equal(b1, b2)


def test_neural_calibration_prefix_causality_and_param_subset():
    torch.manual_seed(42)
    model = FSMambaV2(in_channels=8, d_model=16, n_slow_layers=1, d_state=8, force_pytorch=True, vel_slice=(6, 8))
    tta_params = get_supervised_tta_parameters(model)
    total_params = sum(p.numel() for p in model.parameters())
    tuned_params = sum(p.numel() for p in tta_params)
    assert 0 < tuned_params < total_params

    rng = np.random.default_rng(7)
    n = 256
    cal_end = 96
    feats = rng.normal(0.0, 1.0, size=(n, 8)).astype(np.float32)
    targets_a = rng.normal(0.0, 10.0, size=(n, 2)).astype(np.float32)
    targets_b = targets_a.copy()
    targets_b[cal_end:] += 100.0  # Corrupt targets strictly after calibration end

    cs = np.ones(n, dtype=np.int64)
    steady = np.ones(n, dtype=bool)
    rec_a = SubjectRecord("S1", feats, targets_a, cs, steady, fs=64.0, pd=62.0, dist_screen=0.60, n_qdc_scales=3)
    rec_b = SubjectRecord("S1", feats, targets_b, cs, steady, fs=64.0, pd=62.0, dist_screen=0.60, n_qdc_scales=3)

    cfg = {
        "geom_norm": False,
        "rt_ms": 250.0,
        "late_transition_weight": 0.30,
        "cs3_weight": 0.5,
        "gaze_loss": "euc_mix",
        "v_axis_weight": 1.0,
        "full_stream": True,
    }
    pred_a, _, n_tuned = fine_tune_on_calibration_prefix(
        model, rec_a, cal_end, cfg, torch.device("cpu"),
        tier="tta_subset", steps=3, lr=5e-4, anchor_weight=0.1, seed=42,
    )
    pred_b, _, _ = fine_tune_on_calibration_prefix(
        model, rec_b, cal_end, cfg, torch.device("cpu"),
        tier="tta_subset", steps=3, lr=5e-4, anchor_weight=0.1, seed=42,
    )
    assert n_tuned == tuned_params
    assert np.allclose(pred_a, pred_b, atol=1e-6)


def test_select_calibration_mask_and_eval_slice_metrics():
    n = 300
    cs = np.ones(n, dtype=np.int64)
    cs[250:] = 3
    steady = np.ones(n, dtype=bool)
    steady[:20] = False
    mask = select_calibration_mask(cs[:100], steady[:100])
    assert int(mask.sum()) == 80

    pred = np.zeros((n, 2), dtype=np.float32)
    target = np.ones((n, 2), dtype=np.float32)
    m = compute_eval_slice_metrics(pred, target, cs, steady, eval_start_idx=120)
    assert np.isfinite(m["steady_2d_rmse"])
    assert np.isfinite(m["early_2d_rmse"])
    assert np.isfinite(m["late_2d_rmse"])
    assert np.isfinite(m["cs3_2d_rmse"])
