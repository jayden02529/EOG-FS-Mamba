"""High-accuracy personalized Within-Subject EOG gaze estimation (zero-leakage).

Standalone extra experiment script (does not modify any frozen LOSO / main-paper code
or results). Implements literature-aligned personalization best practices while
maintaining strict anti-leakage boundaries:

  1. Pretrain-then-Personalize: Optionally initializes subject S_i from its held-out
     LOSO checkpoint (`--loso_ckpt_dir`, which never saw S_i during source training),
     followed by anchored low-LR fine-tuning.
  2. Per-Subject Train-Only Robust Scaling (`--ws_scale_mode train_fixed`): Computes
     a fixed per-channel robust scale strictly on the subject's training span (steady
     non-blink frames) and freezes it for validation/test, eliminating online `adaptive`
     denominator drift within a single session while matching ~unit scale.
  3. Low-Distortion Personalization Regime: Disables aggressive cross-subject mask
     augmentations (`--no_mask_aug` by default), lowers synthetic drift (`drift_std=0.02`),
     uses dense training windows (`stride_sec=0.5`), and optional validation-only 2x2
     affine polish (`--val_affine_polish`).
  4. Three Clean Zero-Leakage Protocols (`--protocol`):
       - `chrono_80_20`:  Strict forward split (Train 72% | Guard 8s | Val 8% | Guard 8s | Test 20%)
       - `blocked_5fold`: 5-fold contiguous block CV (80/20 per fold, 8s guard band)
       - `trial_5fold`:   5-fold non-overlapping independent trial CV (80/20 trials,
                          matching classical EOG within-subject literature protocols)
  5. Dual Metric Reporting: Reports both standard `Steady (rt>=250 ms)` and fixation
     `Plateau (rt>=500 ms)` 2D/H/V RMSE, MAE, and R^2.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from torch.utils.data import DataLoader

from data.dataset import (
    DSO_ASYM_FREQUENCIES_HZ,
    DSO_DEFAULT_THETA,
    FRONTEND_MODES,
    HEAD_POSE_MODES,
    EOGWindowDataset,
    SubjectRecord,
    _extract_first_var,
    causal_highpass_butter,
    causal_lowpass,
    compute_late_transition_mask,
    compute_steady_mask,
    load_all_subjects,
    resolve_dso_settings,
    soft_blink_compress,
)
from data.dso import velocity_gated_dso
from eval_calibration import apply_affine, fit_affine_2x2_ridge, select_calibration_mask
from models.baselines import BASELINE_MODELS
from models.fs_mamba_v2 import HP_FUSION_MODES
from train_loso import (
    DEFAULT_CNSSO_ALPHA_MIN,
    DEFAULT_CS3_WEIGHT,
    DEFAULT_V_AXIS_WEIGHT,
    GAZE_LOSS_MODES,
    OVERLAP_SEC,
    TTA_CHUNK_SEC,
    _with_training_targets,
    build_model,
    code_identity,
    compute_loss,
    compute_metrics,
    data_checksums,
    predict_stream_zeroshot,
    set_seed,
    sha256_file,
    update_ema,
    write_manifest,
)
from train_within_subject import evaluate_causal_span, slice_subject_record

WS_PROTOCOLS = ("chrono_80_20", "blocked_5fold", "trial_5fold")
WS_SCALE_MODES = ("train_fixed", "adaptive")


def load_raw_qdc_streams(
    subject_dir: str,
    subject_id: str,
    *,
    raw_fs: float = 256.0,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    frontend: str = "dso_asym_8ch",
    dso_theta: float = DSO_DEFAULT_THETA,
    use_head_pose: bool = False,
    head_pose_mode: str = "raw",
    rt_ms: float = 250.0,
) -> Dict[str, object]:
    """Load causally filtered unscaled QDC streams + optional head pose for a subject."""
    eog = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "EOG.mat")))
    ga = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "Target_GA_stream.mat")))
    cs = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "ControlSignal.mat"))).squeeze()
    pd_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "PD.mat")))))
    dist_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "Dist_screen.mat")))))

    valid = np.round(cs).astype(np.int64) != 30
    eog = eog[:, valid]
    ga = ga[:, valid]
    cs = np.round(cs[valid]).astype(np.int64)

    bipolar = np.stack([eog[3] - eog[2], eog[0] - eog[1]], axis=-1).astype(np.float32)
    targets = ga.T.astype(np.float32)

    if lowpass_hz > 0:
        bipolar = causal_lowpass(bipolar, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)

    fs = raw_fs / float(downsample)
    if downsample > 1:
        bipolar = bipolar[::downsample]
        targets = targets[::downsample]
        cs = cs[::downsample]

    dso_settings = resolve_dso_settings(frontend, None, None, None if frontend == "hpf" else dso_theta)
    if dso_settings is None:
        qdc = [causal_highpass_butter(bipolar, fs=fs, cutoff_hz=f, order=2) for f in (0.01, 0.03)]
    else:
        frequencies, theta = dso_settings
        if isinstance(frequencies, dict):
            qdc = [
                np.concatenate(
                    (
                        velocity_gated_dso(bipolar[:, 0:1], fs, f_h, theta),
                        velocity_gated_dso(bipolar[:, 1:2], fs, f_v, theta),
                    ),
                    axis=-1,
                )
                for f_h, f_v in zip(frequencies["h"], frequencies["v"], strict=True)
            ]
        else:
            qdc = [velocity_gated_dso(bipolar, fs, f, theta) for f in frequencies]

    hp_feats: List[np.ndarray] = []
    head_pose_dc: Optional[np.ndarray] = None
    if use_head_pose:
        hp_path = os.path.join(subject_dir, "Head_Pose.mat")
        if os.path.exists(hp_path):
            hp = _extract_first_var(sio.loadmat(hp_path))[:, valid].T.astype(np.float32)
            if downsample > 1:
                hp = hp[::downsample]
            if head_pose_mode in ("causal_hpf", "causal_decoupled"):
                hp_rel = hp - hp[0:1]
                hp_ac = causal_highpass_butter(hp_rel, fs=fs, cutoff_hz=0.01, order=2)
                hp_norm = hp_ac / 20.0
                if head_pose_mode == "causal_decoupled":
                    head_pose_dc = (hp_rel - hp_ac)[:, :2].astype(np.float32)
            else:
                hp_norm = hp / 20.0
            hp_vel = np.zeros_like(hp_norm)
            hp_vel[1:] = (hp_norm[1:] - hp_norm[:-1]) * (fs / 10.0)
            hp_vel = np.clip(hp_vel, -10.0, 10.0)
            hp_feats = [hp_vel] if head_pose_mode == "vel_only" else [hp_norm, hp_vel]

    steady_mask = compute_steady_mask(targets, fs=fs, rt_ms=rt_ms)
    return {
        "subject_id": subject_id,
        "qdc": qdc,
        "hp_feats": hp_feats,
        "head_pose_dc": head_pose_dc,
        "targets": targets,
        "control_signal": cs,
        "steady_mask": steady_mask,
        "fs": fs,
        "pd": pd_val,
        "dist_screen": dist_val,
    }


def build_train_fixed_record(
    raw: Dict[str, object],
    train_spans: List[Tuple[int, int]],
    *,
    blink_suppress: bool = True,
) -> SubjectRecord:
    """Scale each QDC stream strictly using robust RMS computed on `train_spans` steady frames."""
    qdc: List[np.ndarray] = raw["qdc"]  # type: ignore[assignment]
    cs: np.ndarray = raw["control_signal"]  # type: ignore[assignment]
    steady: np.ndarray = raw["steady_mask"]  # type: ignore[assignment]
    fs: float = float(raw["fs"])  # type: ignore[arg-type]

    train_mask = np.zeros(len(cs), dtype=bool)
    for a, b in train_spans:
        train_mask[a:b] = True
    fit_mask = train_mask & np.isin(cs, [1, 2]) & steady
    if int(fit_mask.sum()) < 32:
        fit_mask = train_mask & np.isin(cs, [1, 2])
    if int(fit_mask.sum()) < 16:
        fit_mask = train_mask

    feat_list: List[np.ndarray] = []
    for stream in qdc:
        vals = stream[fit_mask].astype(np.float64)
        # Robust Huber-clipped RMS matching adaptive's ~unit steady scale without blink inflation
        med_abs = np.median(np.abs(vals), axis=0)
        mad_std = np.maximum(1.4826 * med_abs, 1.0)
        clipped = np.clip(vals, -2.5 * mad_std, 2.5 * mad_std)
        scale = np.sqrt(np.maximum(np.mean(clipped ** 2, axis=0), 1e-6))
        normed = (stream / scale[None, :]).astype(np.float32)
        if blink_suppress:
            normed = soft_blink_compress(normed, limit=6.0)
        feat_list.append(normed)

    qdc_fast = feat_list[-1]
    vel = np.zeros_like(qdc_fast)
    vel[1:] = (qdc_fast[1:] - qdc_fast[:-1]) * (fs / 10.0)
    vel = np.clip(vel, -10.0, 10.0)
    feat_list.append(vel)

    hp_feats: List[np.ndarray] = raw["hp_feats"]  # type: ignore[assignment]
    head_pose_slice: Optional[Tuple[int, int]] = None
    if hp_feats:
        hp_start = sum(arr.shape[-1] for arr in feat_list)
        feat_list.extend(hp_feats)
        hp_end = sum(arr.shape[-1] for arr in feat_list)
        head_pose_slice = (hp_start, hp_end)

    features = np.concatenate(feat_list, axis=-1).astype(np.float32)
    return SubjectRecord(
        subject_id=str(raw["subject_id"]),
        features=features,
        targets=raw["targets"],  # type: ignore[arg-type]
        control_signal=cs,
        steady_mask=steady,
        fs=fs,
        pd=float(raw["pd"]),  # type: ignore[arg-type]
        dist_screen=float(raw["dist_screen"]),  # type: ignore[arg-type]
        n_qdc_scales=len(qdc),
        use_velocity=True,
        vcm_mode="none",
        head_pose_dc=raw["head_pose_dc"],  # type: ignore[arg-type]
        head_pose_slice=head_pose_slice,
    )


def build_chrono_80_20_split(
    n_frames: int,
    fs: float,
    *,
    guard_sec: float = 8.0,
    win_sec: float = 8.0,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """Forward split: ~72% train | 8s guard | ~8% val | 8s guard | ~20% test."""
    guard = int(round(guard_sec * fs))
    win_len = int(round(win_sec * fs))
    test_len = int(round(0.20 * n_frames))
    val_len = int(round(0.08 * n_frames))
    test_start = n_frames - test_len
    val_end = test_start - guard
    val_start = val_end - val_len
    train_end = val_start - guard
    if train_end < win_len or val_len < win_len or test_len < win_len:
        raise ValueError("Recording too short for chrono_80_20 split.")
    return [(0, train_end)], (val_start, val_end), (test_start, n_frames)


def build_blocked_5fold_splits(
    n_frames: int,
    fs: float,
    *,
    n_blocks: int = 5,
    guard_sec: float = 8.0,
    win_sec: float = 8.0,
) -> List[Tuple[List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]]:
    """5-fold contiguous block CV (each fold: 1 block test = 20%, 10% tail of train as val)."""
    guard = int(round(guard_sec * fs))
    win_len = int(round(win_sec * fs))
    edges = [int(round(i * n_frames / n_blocks)) for i in range(n_blocks + 1)]
    blocks = [(edges[i], edges[i + 1]) for i in range(n_blocks)]

    splits = []
    for test_idx in range(n_blocks):
        te_a, te_b = blocks[test_idx]
        # Remaining contiguous segments around the held-out test block
        rem_spans: List[Tuple[int, int]] = []
        if te_a > 0:
            a, b = 0, te_a - guard
            if b - a >= win_len:
                rem_spans.append((a, b))
        if te_b < n_frames:
            a, b = te_b + guard, n_frames
            if b - a >= win_len:
                rem_spans.append((a, b))

        # Carve an ~8% validation slice from the end of the longest remaining span (with guard)
        longest_i = max(range(len(rem_spans)), key=lambda i: rem_spans[i][1] - rem_spans[i][0])
        la, lb = rem_spans[longest_i]
        val_len = max(win_len, int(round(0.08 * n_frames)))
        val_span = (lb - val_len, lb)
        new_end = val_span[0] - guard
        train_spans: List[Tuple[int, int]] = []
        for i, (a, b) in enumerate(rem_spans):
            if i == longest_i:
                if new_end - a >= win_len:
                    train_spans.append((a, new_end))
            else:
                train_spans.append((a, b))
        splits.append((train_spans, val_span, (te_a, te_b)))
    return splits


def build_trial_5fold_splits(
    targets: np.ndarray,
    fs: float,
    *,
    n_folds: int = 5,
    jump_thresh_deg: float = 0.5,
) -> List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """Partition recording into independent non-overlapping fixation trials and 5-fold CV."""
    n = len(targets)
    diffs = np.linalg.norm(np.diff(targets, axis=0), axis=-1)
    jumps = np.flatnonzero(diffs > jump_thresh_deg) + 1
    edges = [0, *jumps.tolist(), n]
    trials = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] - edges[i] >= int(round(0.5 * fs))]

    # Interleaved stratified assignment across time so every fold spans the full 800s session
    splits = []
    for f in range(n_folds):
        test_trials = [t for idx, t in enumerate(trials) if idx % n_folds == f]
        rem_trials = [t for idx, t in enumerate(trials) if idx % n_folds != f]
        val_trials = [t for idx, t in enumerate(rem_trials) if idx % 8 == 0]
        train_trials = [t for idx, t in enumerate(rem_trials) if idx % 8 != 0]
        splits.append((train_trials, val_trials, test_trials))
    return splits


def compute_dual_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    cs: np.ndarray,
    steady_250: np.ndarray,
    fs: float,
) -> Dict[str, float]:
    """Compute standard Steady (rt>=250 ms) AND fixation Plateau (rt>=500 ms) metrics."""
    m = compute_metrics(pred, target, cs, steady_250)
    steady_500 = compute_steady_mask(target, fs=fs, rt_ms=500.0)
    pm = np.isin(cs, [1, 2]) & steady_500
    if np.any(pm):
        err = pred[pm] - target[pm]
        euc = np.sqrt(err[:, 0] ** 2 + err[:, 1] ** 2)
        m["plateau_h_rmse"] = float(np.sqrt(np.mean(err[:, 0] ** 2)))
        m["plateau_v_rmse"] = float(np.sqrt(np.mean(err[:, 1] ** 2)))
        m["plateau_2d_rmse"] = float(np.sqrt(np.mean(euc ** 2)))
        m["plateau_2d_mae"] = float(np.mean(euc))
    else:
        m["plateau_h_rmse"] = m["plateau_v_rmse"] = m["plateau_2d_rmse"] = m["plateau_2d_mae"] = float("nan")
    return m


def _merge_contiguous_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def train_personalized_fold(
    args: argparse.Namespace,
    rec: SubjectRecord,
    train_spans: List[Tuple[int, int]],
    val_spans: List[Tuple[int, int]],
    device: torch.device,
    seed: int,
    *,
    init_state_dict: Optional[dict] = None,
) -> Tuple[torch.nn.Module, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Train/fine-tune one personalized fold with optional LOSO init and val affine polish."""
    set_seed(seed)
    model = build_model(
        args, rec.features.shape[-1], vel_slice=rec.vel_slice, head_pose_slice=rec.head_pose_slice
    ).to(device)
    anchor_params: Optional[List[torch.Tensor]] = None
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
        if args.anchor_weight > 0.0:
            anchor_params = [p.detach().clone() for p in model.parameters()]

    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    merged_train = _merge_contiguous_spans(train_spans)
    train_recs = [slice_subject_record(rec, a, b) for a, b in merged_train]
    # For trial_5fold where individual merged spans may be shorter than win_sec, cap win_sec safely
    min_span_sec = min((b - a) / rec.fs for a, b in merged_train)
    eff_win_sec = min(args.win_sec, max(1.0, min_span_sec))
    eff_stride_sec = min(args.stride_sec, max(0.25, eff_win_sec * 0.25))

    late_masks = None
    if args.late_transition_weight is not None:
        late_masks = [compute_late_transition_mask(r.targets, r.fs, args.rt_ms) for r in train_recs]
    ds_records = _with_training_targets(train_recs, args.geom_norm)
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=eff_win_sec,
        stride_sec=eff_stride_sec,
        augment=not args.no_augment,
        mask_aug=args.mask_aug,
        drift_std=args.drift_std,
        rot_deg=args.rot_deg,
        late_transition_masks=late_masks,
        gain_aug=0.0,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_rmse = float("inf")
    best_state = copy.deepcopy((ema_model if use_ema else model).state_dict())
    merged_val = _merge_contiguous_spans(val_spans)

    for _epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb, cs_b, drift_b, steady_b, *late in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            drift_b = drift_b.to(device)
            steady_b = steady_b.to(device)

            optimizer.zero_grad()
            pred, aux = model(xb)
            loss = compute_loss(
                pred,
                yb,
                aux,
                drift_b,
                steady_b,
                lambda_drift=args.lambda_drift if not args.no_augment else 0.0,
                late_transition_mask=late[0].to(device) if late else None,
                late_transition_weight=args.late_transition_weight,
                control_signal=cs_b.to(device) if args.cs3_weight != DEFAULT_CS3_WEIGHT else cs_b,
                cs3_weight=args.cs3_weight,
                gaze_loss=args.gaze_loss,
                v_axis_weight=args.v_axis_weight,
            )
            if anchor_params is not None and args.anchor_weight > 0.0:
                loss_anchor = sum(
                    torch.mean((p - p0) ** 2) for p, p0 in zip(model.parameters(), anchor_params)
                )
                loss = loss + args.anchor_weight * loss_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            if use_ema:
                update_ema(ema_model, model, decay=args.ema_decay)
        scheduler.step()

        eval_model = ema_model if use_ema else model
        if len(merged_val) == 1:
            _, vm, _ = evaluate_causal_span(
                eval_model, rec, merged_val[0], device,
                chunk_sec=args.tta_chunk_sec, overlap_sec=args.overlap_sec,
                geom_norm=args.geom_norm, full_stream=args.full_stream,
            )
            val_2d = vm["steady_2d_rmse"]
        else:
            pred_full, _ = predict_stream_zeroshot(
                eval_model, rec, device, chunk_sec=args.tta_chunk_sec,
                overlap_sec=args.overlap_sec, geom_norm=args.geom_norm, full_stream=args.full_stream,
            )
            val_mask = np.zeros(len(rec.targets), dtype=bool)
            for a, b in merged_val:
                val_mask[a:b] = True
            vm = compute_metrics(
                pred_full[val_mask], rec.targets[val_mask],
                rec.control_signal[val_mask], rec.steady_mask[val_mask],
            )
            val_2d = vm["steady_2d_rmse"]

        if val_2d < best_val_rmse:
            best_val_rmse = val_2d
            best_state = copy.deepcopy(eval_model.state_dict())

    final_model = ema_model if use_ema else model
    final_model.load_state_dict(best_state)

    affine_params: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if args.val_affine_polish:
        pred_full, _ = predict_stream_zeroshot(
            final_model, rec, device, chunk_sec=args.tta_chunk_sec,
            overlap_sec=args.overlap_sec, geom_norm=args.geom_norm, full_stream=args.full_stream,
        )
        val_mask = np.zeros(len(rec.targets), dtype=bool)
        for a, b in merged_val:
            val_mask[a:b] = True
        sel = val_mask & select_calibration_mask(rec.control_signal, rec.steady_mask)
        if int(sel.sum()) >= 16:
            affine_params = fit_affine_2x2_ridge(
                pred_full[sel], rec.targets[sel], ridge_alpha=args.polish_ridge_alpha
            )

    return final_model, affine_params


def main() -> None:
    parser = argparse.ArgumentParser(description="High-accuracy personalized Within-Subject EOG gaze estimation")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument(
        "--model", default="fs_mamba_v2",
        choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2", "fs_mamba_v3", *BASELINE_MODELS],
    )
    parser.add_argument("--protocol", choices=WS_PROTOCOLS, default="chrono_80_20")
    parser.add_argument("--ws_scale_mode", choices=WS_SCALE_MODES, default="train_fixed")
    parser.add_argument("--loso_ckpt_dir", type=Path, default=None, help="Held-out LOSO run dir for pretrain-then-personalize init")
    parser.add_argument("--guard_sec", type=float, default=8.0)
    parser.add_argument("--val_affine_polish", action="store_true", help="Fit a 6-param 2x2 ridge polish on validation steady frames")
    parser.add_argument("--polish_ridge_alpha", type=float, default=50.0)

    # Frontend & head-pose
    parser.add_argument("--frontend", choices=FRONTEND_MODES, default="dso_asym_8ch")
    parser.add_argument("--dso_theta", type=float, default=3.5)
    parser.add_argument("--use_head_pose", action="store_true")
    parser.add_argument("--head_pose_mode", choices=HEAD_POSE_MODES, default="raw")
    parser.add_argument("--hp_fusion", choices=HP_FUSION_MODES, default="early")
    parser.add_argument("--geom_norm", action="store_true")
    parser.add_argument("--no_blink_suppress", action="store_true")
    parser.add_argument("--no_drift_subtraction", action="store_true")
    parser.add_argument("--cnsso_head", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cnsso_alpha_min", type=float, default=DEFAULT_CNSSO_ALPHA_MIN)
    parser.add_argument("--v3_no_gated_fast", action="store_true")
    parser.add_argument("--v3_no_observer_slow", action="store_true")

    # Low-distortion personalization training defaults
    parser.add_argument("--no_augment", action="store_true", help="Disable all training augmentations")
    parser.add_argument("--mask_aug", action="store_true", help="Enable perturbation mask aug (disabled by default for WS)")
    parser.add_argument("--drift_std", type=float, default=0.02, help="Small synthetic drift std for WS (default 0.02)")
    parser.add_argument("--rot_deg", type=float, default=0.0)
    parser.add_argument("--lambda_drift", type=float, default=0.05)
    parser.add_argument("--rt_ms", type=float, default=250.0)
    parser.add_argument("--late_transition_weight", type=float, default=0.30)
    parser.add_argument("--cs3_weight", type=float, default=0.5)
    parser.add_argument("--gaze_loss", choices=GAZE_LOSS_MODES, default="euc_mix")
    parser.add_argument("--v_axis_weight", type=float, default=DEFAULT_V_AXIS_WEIGHT)
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--win_sec", type=float, default=8.0)
    parser.add_argument("--stride_sec", type=float, default=0.5)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ema_decay", type=float, default=0.985)
    parser.add_argument("--anchor_weight", type=float, default=0.02, help="Light L2 anchor to LOSO init weights")
    parser.add_argument("--tta_chunk_sec", type=float, default=TTA_CHUNK_SEC)
    parser.add_argument("--overlap_sec", type=float, default=OVERLAP_SEC)
    parser.add_argument("--full_stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--save_dir", type=Path, required=True)
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_name)
    args.force_pytorch = args.force_pytorch or device.type != "cuda"

    subj_dirs = sorted(
        [d for d in os.listdir(args.data_root) if d.startswith("S") and os.path.isdir(os.path.join(args.data_root, d))],
        key=lambda x: int(x[1:]),
    )
    if not subj_dirs:
        parser.error(f"No subject directories found under {args.data_root}")

    adaptive_records = None
    if args.ws_scale_mode == "adaptive":
        adaptive_records = load_all_subjects(
            data_root=args.data_root,
            downsample=args.downsample,
            use_velocity=True,
            use_head_pose=args.use_head_pose,
            blink_suppress=not args.no_blink_suppress,
            rt_ms=args.rt_ms,
            scale_mode="adaptive",
            frontend=args.frontend,
            dso_theta=None if args.frontend == "hpf" else args.dso_theta,
            head_pose_mode=args.head_pose_mode,
        )

    loso_manifest = None
    if args.loso_ckpt_dir is not None:
        mpath = args.loso_ckpt_dir.resolve() / "manifest.json"
        if not mpath.is_file():
            parser.error(f"Missing manifest.json in --loso_ckpt_dir: {mpath}")
        loso_manifest = json.loads(mpath.read_text(encoding="utf-8"))

    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha256 = data_checksums(Path(args.data_root), subj_dirs, args.use_head_pose)

    rows: List[Dict[str, object]] = []
    n_params = 0
    backend = ""

    print(
        f"Personalized Within-Subject | Protocol={args.protocol} | Scale={args.ws_scale_mode} "
        f"| Model={args.model} | LOSO-Init={args.loso_ckpt_dir is not None} | Device={device}",
        flush=True,
    )

    for s_idx, sid in enumerate(subj_dirs):
        raw = None
        if args.ws_scale_mode == "train_fixed":
            raw = load_raw_qdc_streams(
                os.path.join(args.data_root, sid),
                sid,
                downsample=args.downsample,
                frontend=args.frontend,
                dso_theta=args.dso_theta,
                use_head_pose=args.use_head_pose,
                head_pose_mode=args.head_pose_mode,
                rt_ms=args.rt_ms,
            )
            targets = raw["targets"]  # type: ignore[assignment]
            fs = float(raw["fs"])  # type: ignore[arg-type]
        else:
            assert adaptive_records is not None
            targets = adaptive_records[sid].targets
            fs = adaptive_records[sid].fs

        n_frames = len(targets)
        if args.protocol == "chrono_80_20":
            tr, va, te = build_chrono_80_20_split(n_frames, fs, guard_sec=args.guard_sec, win_sec=args.win_sec)
            fold_specs = [(tr, [va], [te])]
        elif args.protocol == "blocked_5fold":
            fold_specs = [
                (tr, [va], [te])
                for tr, va, te in build_blocked_5fold_splits(n_frames, fs, guard_sec=args.guard_sec, win_sec=args.win_sec)
            ]
        else:
            fold_specs = build_trial_5fold_splits(targets, fs, n_folds=5)

        init_state = None
        if loso_manifest is not None and args.loso_ckpt_dir is not None:
            fold_info = loso_manifest["folds"][sid]
            ckpt_path = args.loso_ckpt_dir.resolve() / fold_info["checkpoint"]["file"]
            if sha256_file(ckpt_path) != fold_info["checkpoint"]["sha256"]:
                raise RuntimeError(f"Checkpoint checksum mismatch for {sid}")
            init_state = torch.load(ckpt_path, map_location=device, weights_only=True)

        fold_ms: List[Dict[str, float]] = []
        t0 = time.perf_counter()
        for k, (tr_spans, va_spans, te_spans) in enumerate(fold_specs):
            if args.ws_scale_mode == "train_fixed":
                assert raw is not None
                rec = build_train_fixed_record(raw, tr_spans, blink_suppress=not args.no_blink_suppress)
            else:
                assert adaptive_records is not None
                rec = adaptive_records[sid]

            fold_seed = (args.seed + s_idx * 100 + k) % (2 ** 32)
            model, affine = train_personalized_fold(
                args, rec, tr_spans, va_spans, device, fold_seed, init_state_dict=init_state
            )
            if n_params == 0:
                n_params = sum(p.numel() for p in model.parameters())
                backend = model.backend_name

            pred_full, ms_per_frame = predict_stream_zeroshot(
                model, rec, device, chunk_sec=args.tta_chunk_sec,
                overlap_sec=args.overlap_sec, geom_norm=args.geom_norm, full_stream=args.full_stream,
            )
            if affine is not None:
                pred_full = apply_affine(pred_full, affine[0], affine[1])

            te_mask = np.zeros(n_frames, dtype=bool)
            for a, b in te_spans:
                te_mask[a:b] = True
            m = compute_dual_metrics(
                pred_full[te_mask], rec.targets[te_mask],
                rec.control_signal[te_mask], rec.steady_mask[te_mask], fs,
            )
            m["ms_per_frame"] = ms_per_frame
            fold_ms.append(m)

        agg = {key: float(np.mean([fm[key] for fm in fold_ms])) for key in fold_ms[0]}
        rows.append({"subject": sid, "elapsed_sec": time.perf_counter() - t0, **agg})
        print(
            f"  [WS-Pers {sid}] Steady(250ms) 2D={agg['steady_2d_rmse']:.2f}° (H={agg['steady_h_rmse']:.2f}° V={agg['steady_v_rmse']:.2f}° R2={agg['steady_2d_r2']:.3f}) "
            f"| Plateau(500ms) 2D={agg['plateau_2d_rmse']:.2f}° (MAE={agg['plateau_2d_mae']:.2f}°)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    csv_path = save_dir / f"ws_personalized_{args.model}_{args.protocol}_{args.ws_scale_mode}.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# Personalized Within-Subject 实验报告",
        "",
        f"- **Model**: `{args.model}` (`Params={n_params:,}`, `backend={backend}`)",
        f"- **Protocol**: `{args.protocol}` | **Scale**: `{args.ws_scale_mode}` | **LOSO Init**: `{args.loso_ckpt_dir}` | **Val Polish**: `{args.val_affine_polish}`",
        "",
        "## 汇总 (Mean ± Std, `ddof=0`)",
        f"- **Steady (rt>=250ms) 2D RMSE**: **{df['steady_2d_rmse'].mean():.3f} ± {df['steady_2d_rmse'].std(ddof=0):.3f}°** (MAE `{df['steady_2d_mae'].mean():.3f}°`, R² `{df['steady_2d_r2'].mean():.3f}`)",
        f"- **Steady H / V RMSE**: `{df['steady_h_rmse'].mean():.3f}°` / `{df['steady_v_rmse'].mean():.3f}°`",
        f"- **Plateau (rt>=500ms) 2D RMSE**: **{df['plateau_2d_rmse'].mean():.3f} ± {df['plateau_2d_rmse'].std(ddof=0):.3f}°** (MAE `{df['plateau_2d_mae'].mean():.3f}°`)",
        "",
        "## 逐受试者明细",
        "",
        "| Subject | Steady 2D RMSE (°) | Steady H / V (°) | Steady 2D MAE (°) | Steady R² | Plateau(500ms) 2D RMSE (°) | Plateau 2D MAE (°) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['subject']} | **{r['steady_2d_rmse']:.3f}** | {r['steady_h_rmse']:.3f} / {r['steady_v_rmse']:.3f} "
            f"| {r['steady_2d_mae']:.3f} | {r['steady_2d_r2']:.3f} | **{r['plateau_2d_rmse']:.3f}** | {r['plateau_2d_mae']:.3f} |"
        )
    report_path = save_dir / "PERSONALIZED_WS_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_manifest(save_dir / "manifest.json", {
        "format_version": 1,
        "complete": True,
        "config": {
            **vars(args),
            "save_dir": str(save_dir),
            "loso_ckpt_dir": str(args.loso_ckpt_dir.resolve()) if args.loso_ckpt_dir else None,
        },
        "code": code_identity(),
        "dataset_sha256": dataset_sha256,
        "device": str(device),
        "backend": backend,
        "params": n_params,
        "metrics_csv": csv_path.name,
        "report_md": report_path.name,
    })
    print("\n================ Personalized Within-Subject Summary ================")
    print(f"  Steady(250ms)  2D RMSE : {df['steady_2d_rmse'].mean():.3f} ± {df['steady_2d_rmse'].std(ddof=0):.3f}° (MAE={df['steady_2d_mae'].mean():.3f}°, R2={df['steady_2d_r2'].mean():.3f})")
    print(f"  Plateau(500ms) 2D RMSE : {df['plateau_2d_rmse'].mean():.3f} ± {df['plateau_2d_rmse'].std(ddof=0):.3f}° (MAE={df['plateau_2d_mae'].mean():.3f}°)")
    print(f"Saved report to: {report_path}")


if __name__ == "__main__":
    main()
