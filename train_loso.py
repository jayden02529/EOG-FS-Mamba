"""Leave-one-subject-out training and predict-first online TTA for EOG regression."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import (
    FRONTEND_MODES,
    HEAD_POSE_MODES,
    QDC_DRIFT_GAINS,
    SCALE_MODES,
    VCM_MODES,
    EOGWindowDataset,
    SubjectRecord,
    compute_late_transition_mask,
    load_all_subjects,
    resolve_dso_settings,
)
from models.baselines import BASELINE_MODELS, build_baseline_model
from models.fs_mamba_v1 import FSMambaV1
from models.fs_mamba_v2 import FSMambaV2, HP_FUSION_MODES
from models.mamba_v0 import MambaV0


REF_DIST_M = 0.60
GAZE_LOSS_MODES = ("smooth_l1", "rmse_mix", "euc_mix")
V3_ABLATION_KEYS = ("v3_no_gated_fast", "v3_no_observer_slow")
TTA_CHUNK_SEC = 8.0
OVERLAP_SEC = 4.0
DEFAULT_CS3_WEIGHT = 1.0
DEFAULT_V_AXIS_WEIGHT = 1.0
DEFAULT_CNSSO_ALPHA_MIN = 0.01
MIN_TTA_FRAMES = 16
MIN_CALM_FRAMES = 8
CALM_SPEED = 1.2


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_canonical_angle(deg: np.ndarray, dist_m: float, ref_dist_m: float = REF_DIST_M) -> np.ndarray:
    rad = np.deg2rad(np.clip(deg, -80.0, 80.0))
    return np.rad2deg(np.arctan(np.tan(rad) * (dist_m / ref_dist_m))).astype(np.float32)


def from_canonical_angle(deg: np.ndarray, dist_m: float, ref_dist_m: float = REF_DIST_M) -> np.ndarray:
    rad = np.deg2rad(np.clip(deg, -80.0, 80.0))
    return np.rad2deg(np.arctan(np.tan(rad) * (ref_dist_m / dist_m))).astype(np.float32)


def build_model(
    args: argparse.Namespace,
    in_channels: int,
    *,
    vel_slice: Optional[Tuple[int, int]] = None,
    head_pose_slice: Optional[Tuple[int, int]] = None,
) -> nn.Module:
    if args.model == "mamba_v0":
        return MambaV0(
            in_channels=in_channels,
            d_model=args.d_model,
            n_layers=args.n_layers,
            d_state=args.d_state,
            dropout=args.dropout,
            force_pytorch=args.force_pytorch,
        )
    if args.model == "fs_mamba_v1":
        return FSMambaV1(
            in_channels=in_channels,
            d_model=args.d_model,
            n_slow_layers=args.n_layers,
            d_state=args.d_state,
            dropout=args.dropout,
            force_pytorch=args.force_pytorch,
        )
    if args.model in ("fs_mamba_v2", "fs_mamba_v3"):
        model_type = FSMambaV2
        branch_options = {}
        if args.model == "fs_mamba_v3":
            from models.fs_mamba_v3 import FSMambaV3

            model_type = FSMambaV3
            branch_options = {
                "use_gated_fast": not getattr(args, "v3_no_gated_fast", False),
                "use_observer_slow": not getattr(args, "v3_no_observer_slow", False),
            }
        else:
            branch_options = {
                "use_cnsso_head": getattr(args, "cnsso_head", False),
                "cnsso_alpha_min": getattr(args, "cnsso_alpha_min", DEFAULT_CNSSO_ALPHA_MIN),
                "head_pose_slice": head_pose_slice if getattr(args, "hp_fusion", "early") == "dual_stream" else None,
                "no_fast_branch": getattr(args, "no_fast_branch", False),
                "no_vel_gate": getattr(args, "no_vel_gate", False),
            }
        return model_type(
            in_channels=in_channels,
            d_model=args.d_model,
            n_slow_layers=args.n_layers,
            d_state=args.d_state,
            dropout=args.dropout,
            force_pytorch=args.force_pytorch,
            drift_subtraction=not getattr(args, "no_drift_subtraction", False),
            vel_slice=vel_slice,
            **branch_options,
        )
    if args.model in BASELINE_MODELS:
        return build_baseline_model(
            args.model,
            in_channels=in_channels,
            d_model=args.d_model,
            n_layers=args.n_layers,
            dropout=args.dropout,
        )
    raise ValueError(f"Unknown model: {args.model}")


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    syn_drift: torch.Tensor,
    steady_mask: torch.Tensor,
    lambda_vel: float = 0.15,
    lambda_drift: float = 0.1,
    transition_weight: float = 0.15,
    *,
    late_transition_mask: Optional[torch.Tensor] = None,
    late_transition_weight: Optional[float] = None,
    control_signal: Optional[torch.Tensor] = None,
    cs3_weight: float = DEFAULT_CS3_WEIGHT,
    gaze_loss: str = "smooth_l1",
    v_axis_weight: float = DEFAULT_V_AXIS_WEIGHT,
) -> torch.Tensor:
    """Physics-consistent multi-objective loss with reaction-time transition downweighting."""
    w = steady_mask + (1.0 - steady_mask) * transition_weight
    w_gaze = w
    if late_transition_weight is not None and late_transition_mask is not None:
        w_gaze = w + (1.0 - steady_mask) * late_transition_mask * (late_transition_weight - transition_weight)
    gaze_eps = 1e-6
    if cs3_weight != DEFAULT_CS3_WEIGHT and control_signal is not None:
        cs3 = control_signal == 3
        if cs3_weight <= np.sqrt(torch.finfo(w_gaze.dtype).max):
            w_gaze = torch.where(cs3, w_gaze * cs3_weight, w_gaze)
        elif (cs3 & (w_gaze != 0)).any():
            # Divide both numerator and denominator by the same factor before summing.
            w_gaze = torch.where(cs3, w_gaze, w_gaze * (1.0 / cs3_weight))
            gaze_eps /= cs3_weight
    if gaze_loss == "smooth_l1" and v_axis_weight == DEFAULT_V_AXIS_WEIGHT:
        per_elem_gaze = F.smooth_l1_loss(pred, target, beta=1.0, reduction="none").mean(dim=-1)
    else:
        if not np.isfinite(v_axis_weight) or v_axis_weight <= 0.0:
            raise ValueError("v_axis_weight must be finite and positive.")
        # The mixed objectives include squares that can overflow in low precision.
        gaze_pred = pred.float() if pred.dtype in (torch.float16, torch.bfloat16) else pred
        gaze_target = target.float() if target.dtype in (torch.float16, torch.bfloat16) else target
        w_h = 2.0 / (1.0 + v_axis_weight)
        w_v = 2.0 * (v_axis_weight / (1.0 + v_axis_weight))
        axis_w = gaze_pred.new_tensor([w_h, w_v])
        if gaze_loss == "smooth_l1":
            smooth = F.smooth_l1_loss(gaze_pred, gaze_target, beta=1.0, reduction="none")
            per_elem_gaze = (smooth * axis_w).mean(dim=-1)
        elif gaze_loss == "rmse_mix":
            smooth = F.smooth_l1_loss(gaze_pred, gaze_target, beta=0.25, reduction="none")
            # Fold the equal mixture and two-axis mean into the weights before squaring.
            error = (gaze_pred - gaze_target) * (0.5 * axis_w.sqrt())
            per_elem_gaze = ((0.25 * smooth) * axis_w + error.square()).sum(dim=-1)
        elif gaze_loss == "euc_mix":
            smooth = F.smooth_l1_loss(gaze_pred, gaze_target, beta=0.5, reduction="none")
            s_l1 = (smooth * axis_w).mean(dim=-1)
            error = (gaze_pred - gaze_target) * axis_w.sqrt()
            # Keep the original 0.01-degree smoothing floor and avoid squaring large errors.
            scale = error.detach().abs().amax(dim=-1).clamp_min(0.01)
            scaled_error = error / scale.unsqueeze(-1)
            euc = scale * torch.sqrt(scaled_error.square().sum(dim=-1) + (0.01 / scale).square())
            per_elem_gaze = 0.5 * s_l1 + 0.5 * euc
        else:
            raise ValueError(f"Unknown gaze_loss {gaze_loss!r}; expected {', '.join(GAZE_LOSS_MODES)}.")
    loss_gaze = (per_elem_gaze * w_gaze).sum() / (w_gaze.sum() + gaze_eps)

    dp = pred[:, 1:] - pred[:, :-1]
    dt = target[:, 1:] - target[:, :-1]
    w_vel = w[:, 1:] * w[:, :-1]
    per_elem_vel = F.smooth_l1_loss(dp, dt, beta=0.5, reduction="none").mean(dim=-1)
    loss_vel = (per_elem_vel * w_vel).sum() / (w_vel.sum() + 1e-6)

    loss = loss_gaze + lambda_vel * loss_vel

    if lambda_drift > 0.0 and "drift_hat" in aux:
        drift_hat = aux["drift_hat"]
        loss_drift_sup = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2)
        loss_drift_smooth = torch.mean((drift_hat[:, 1:] - drift_hat[:, :-1]) ** 2)
        loss = loss + lambda_drift * (loss_drift_sup + 5.0 * loss_drift_smooth)

    return loss


def _r2_score(pred: np.ndarray, target: np.ndarray) -> float:
    ss_res = float(np.sum((pred - target) ** 2))
    ss_tot = float(np.sum((target - np.mean(target, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-8)


def compute_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    cs: np.ndarray,
    steady_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute H/V/2D MAE/RMSE/CC/R² across All/Non-blink/Steady + 4 chronological segments."""
    out: Dict[str, float] = {}
    masks = {
        "all": np.ones(len(cs), dtype=bool),
        "nonblink": np.isin(cs, [1, 2]),
        "steady": np.isin(cs, [1, 2]) & steady_mask,
    }
    for tag, m in masks.items():
        p = pred[m]
        t = target[m]
        err = p - t
        h_mae = float(np.mean(np.abs(err[:, 0])))
        h_rmse = float(np.sqrt(np.mean(err[:, 0] ** 2)))
        v_mae = float(np.mean(np.abs(err[:, 1])))
        v_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
        euc = np.sqrt(err[:, 0] ** 2 + err[:, 1] ** 2)
        euc_mae = float(np.mean(euc))
        euc_rmse = float(np.sqrt(np.mean(euc ** 2)))

        h_cc = float(np.corrcoef(p[:, 0], t[:, 0])[0, 1]) if np.std(p[:, 0]) > 1e-6 else 0.0
        v_cc = float(np.corrcoef(p[:, 1], t[:, 1])[0, 1]) if np.std(p[:, 1]) > 1e-6 else 0.0

        out[f"{tag}_h_mae"] = h_mae
        out[f"{tag}_h_rmse"] = h_rmse
        out[f"{tag}_h_cc"] = h_cc
        out[f"{tag}_h_r2"] = _r2_score(p[:, 0:1], t[:, 0:1])
        out[f"{tag}_v_mae"] = v_mae
        out[f"{tag}_v_rmse"] = v_rmse
        out[f"{tag}_v_cc"] = v_cc
        out[f"{tag}_v_r2"] = _r2_score(p[:, 1:2], t[:, 1:2])
        out[f"{tag}_2d_mae"] = euc_mae
        out[f"{tag}_2d_rmse"] = euc_rmse
        out[f"{tag}_2d_r2"] = _r2_score(p, t)

    # 4 chronological quarters (0-200s, 200-400s, 400-600s, 600-800s) for long-term stability
    n = len(cs)
    q = n // 4
    steady_all = np.isin(cs, [1, 2]) & steady_mask
    for s_idx in range(4):
        a = s_idx * q
        b = n if s_idx == 3 else (s_idx + 1) * q
        sm = steady_all[a:b]
        if np.any(sm):
            err_s = pred[a:b][sm] - target[a:b][sm]
            out[f"seg{s_idx + 1}_2d_rmse"] = float(np.sqrt(np.mean(err_s[:, 0] ** 2 + err_s[:, 1] ** 2)))
        else:
            out[f"seg{s_idx + 1}_2d_rmse"] = float("nan")
    return out


def velocity_magnitude(x: torch.Tensor, vel_slice: Optional[Tuple[int, int]]) -> torch.Tensor:
    if vel_slice is None:
        return torch.zeros_like(x[..., 0])
    start, stop = vel_slice
    return torch.linalg.vector_norm(x[..., start:stop], dim=-1)


def calm_frames(x: torch.Tensor, vel_slice: Optional[Tuple[int, int]]) -> torch.Tensor:
    return velocity_magnitude(x, vel_slice) < CALM_SPEED


def frames_per_chunk(seconds: float, fs: float) -> int:
    return max(1, int(round(seconds * fs)))


class NoCalmSourceChunks(RuntimeError):
    """The source-training data cannot supply the requested TTA prior."""


@torch.no_grad()
def collect_source_feature_stats(
    model: nn.Module,
    train_records: List[SubjectRecord],
    device: torch.device,
    chunk_sec: float = TTA_CHUNK_SEC,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pool latent features from unlabeled calm frames in source-training chunks."""
    model.eval()
    sum_f = None
    sum_f2 = None
    count = 0

    for rec in train_records:
        vel_slice = rec.vel_slice
        x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
        chunk_len = frames_per_chunk(chunk_sec, rec.fs)
        n = x_full.shape[1]
        for start in range(0, n, chunk_len):
            end = min(n, start + chunk_len)
            if end - start < MIN_TTA_FRAMES:
                continue
            x_chunk = x_full[:, start:end]
            mask = calm_frames(x_chunk, vel_slice)[0]
            if mask.sum().item() < MIN_CALM_FRAMES:
                continue
            _, aux = model(x_chunk)
            if "feat" not in aux:
                continue
            # MPS does not support float64. Accumulate detached source moments on CPU.
            f_sel = aux["feat"][0, mask].cpu().double()
            if sum_f is None:
                sum_f = f_sel.sum(dim=0)
                sum_f2 = (f_sel ** 2).sum(dim=0)
            else:
                sum_f = sum_f + f_sel.sum(dim=0)
                sum_f2 = sum_f2 + (f_sel ** 2).sum(dim=0)
            count += int(f_sel.shape[0])

    if sum_f is None or count == 0:
        raise NoCalmSourceChunks("Source TTA cache has no eligible calm feature chunks.")
    mean = sum_f / count
    var = (sum_f2 / count - mean.square()).clamp_min(1e-5)
    return mean.to(device=device, dtype=torch.float32), var.sqrt().to(device=device, dtype=torch.float32)


@torch.no_grad()
def predict_stream_zeroshot(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    chunk_sec: float = TTA_CHUNK_SEC,
    overlap_sec: float = OVERLAP_SEC,
    geom_norm: bool = False,
    *,
    full_stream: bool = False,
) -> Tuple[np.ndarray, float]:
    """Strictly causal streaming inference (overlap-discard or full continuous pass)."""
    model.eval()
    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    n = x_full.shape[1]
    if full_stream:
        t0 = time.perf_counter()
        p_full, _ = model(x_full)
        pred_arr = p_full.squeeze(0).cpu().numpy()
        elapsed = time.perf_counter() - t0
    else:
        chunk_len = frames_per_chunk(chunk_sec, rec.fs)
        overlap_len = int(round(min(overlap_sec, n / rec.fs) * rec.fs))
        preds = []

        t0 = time.perf_counter()
        for start in range(0, n, chunk_len):
            end = min(n, start + chunk_len)
            ctx_start = max(0, start - overlap_len)
            p_ctx, _ = model(x_full[:, ctx_start:end])
            p_out = p_ctx[:, start - ctx_start :]
            preds.append(p_out.squeeze(0).cpu().numpy())
        elapsed = time.perf_counter() - t0
        pred_arr = np.concatenate(preds, axis=0)
    if geom_norm:
        pred_arr = from_canonical_angle(pred_arr, rec.dist_screen)
    if rec.head_pose_dc is not None:
        pred_arr = pred_arr - rec.head_pose_dc
    return pred_arr, (elapsed / n) * 1000.0


def predict_stream_online_tta(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    tta_mode: str = "full",
    source_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    chunk_sec: float = TTA_CHUNK_SEC,
    overlap_sec: float = OVERLAP_SEC,
    tta_lr: float = 2e-4,
    tta_steps: int = 1,
    anchor_weight: float = 0.1,
    pullback_alpha: float = 0.05,
    geom_norm: bool = False,
    *,
    warmup_chunks: int = 4,
    tta_seed: int = 42,
    full_stream: bool = False,
) -> Tuple[np.ndarray, float]:
    """Predict each chunk before updating unlabeled moments or model parameters."""
    if tta_mode in ("none", "stat"):
        return predict_stream_zeroshot(
            model, rec, device, chunk_sec=chunk_sec, overlap_sec=overlap_sec, geom_norm=geom_norm,
            full_stream=full_stream,
        )
    if full_stream:
        raise ValueError("--full_stream is only supported with --tta_mode none or stat.")

    adapted = copy.deepcopy(model).to(device)
    adapted.eval()
    tta_params = adapted.get_tta_parameters()
    adapted.requires_grad_(False)
    for p in tta_params:
        p.requires_grad_(True)

    source_anchor = [p.detach().clone() for p in tta_params]
    optimizer = torch.optim.Adam(tta_params, lr=tta_lr)
    # A CPU generator keeps perturbations independent of training RNG and supports MPS.
    perturb_rng = torch.Generator().manual_seed(tta_seed)
    src_mean, src_std = (None, None)
    if source_stats is not None:
        src_mean, src_std = (stat.detach().to(device) for stat in source_stats)
    run_mean = src_mean
    run_var = src_std.square() if src_std is not None else None
    vel_slice = rec.vel_slice
    drift_gains = QDC_DRIFT_GAINS[rec.n_qdc_scales]

    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    chunk_len = frames_per_chunk(chunk_sec, rec.fs)
    n = x_full.shape[1]
    overlap_len = int(round(min(overlap_sec, n / rec.fs) * rec.fs))
    preds = []

    t0 = time.perf_counter()
    for step_idx, start in enumerate(range(0, n, chunk_len)):
        end = min(n, start + chunk_len)
        ctx_start = max(0, start - overlap_len)
        with torch.no_grad():
            p_ctx, _ = adapted(x_full[:, ctx_start:end])
            preds.append(p_ctx[:, start - ctx_start :].squeeze(0).cpu().numpy())

        x_chunk = x_full[:, start:end]
        length = x_chunk.shape[1]
        if length < MIN_TTA_FRAMES:
            continue

        vel_mag = velocity_magnitude(x_chunk, vel_slice)
        calm_mask = vel_mag[0] < CALM_SPEED
        align_moments = src_mean is not None and calm_mask.sum().item() >= MIN_CALM_FRAMES
        mom_alpha = max(1.0 / (step_idx + 5), 0.03)
        if step_idx < warmup_chunks:
            if align_moments:
                with torch.no_grad():
                    _, aux = adapted(x_chunk)
                    if "feat" in aux:
                        feat = aux["feat"][0, calm_mask]
                        run_mean = run_mean.lerp(feat.mean(dim=0), mom_alpha)
                        run_var = run_var.lerp(feat.var(dim=0, unbiased=False) + 1e-5, mom_alpha)
            continue

        next_moments = None
        t_lin = torch.linspace(0.0, 1.0, length, device=device).view(1, length, 1)
        fix_mask = (vel_mag[:, 1:] < 0.8).unsqueeze(-1)
        for _ in range(tta_steps):
            optimizer.zero_grad()

            offset, slope = torch.randn(2, 1, 1, 2, generator=perturb_rng, device="cpu").to(device) * 0.15
            pert = offset + slope * t_lin
            x_pert = x_chunk.clone()
            for pair, gain in enumerate(drift_gains):
                first = 2 * pair
                x_pert[..., first:first + 2] += gain * pert
            p_orig, aux_orig = adapted(x_chunk)
            p_pert, _ = adapted(x_pert)

            loss_cons = F.smooth_l1_loss(p_pert, p_orig.detach(), beta=0.5)
            loss_moment = p_orig.new_zeros(())
            if align_moments and "feat" in aux_orig:
                feat = aux_orig["feat"][0, calm_mask]
                est_mean = run_mean.lerp(feat.mean(dim=0), mom_alpha)
                est_var = run_var.lerp(feat.var(dim=0, unbiased=False) + 1e-5, mom_alpha)
                next_moments = est_mean.detach(), est_var.detach()
                loss_moment = F.smooth_l1_loss(est_mean, src_mean, beta=0.2) + F.smooth_l1_loss(
                    est_var.sqrt(), src_std, beta=0.2
                )

            loss_smooth = torch.mean(fix_mask * ((p_orig[:, 1:] - p_orig[:, :-1]) ** 2))
            loss_anchor = sum(torch.mean((p - p0) ** 2) for p, p0 in zip(tta_params, source_anchor))
            loss_tta = 0.5 * loss_moment + 0.5 * loss_cons + 0.05 * loss_smooth + anchor_weight * loss_anchor
            if "drift_hat" in aux_orig:
                dh = aux_orig["drift_hat"]
                loss_tta = loss_tta + 0.1 * torch.mean((dh[:, 1:] - dh[:, :-1]) ** 2)

            loss_tta.backward()
            torch.nn.utils.clip_grad_norm_(tta_params, max_norm=1.0)
            optimizer.step()

        # Cache the detached pre-update estimates once per chunk, then pull back the weights.
        with torch.no_grad():
            if next_moments is not None:
                run_mean, run_var = next_moments
            if pullback_alpha > 0.0:
                for p, p0 in zip(tta_params, source_anchor):
                    p.lerp_(p0, pullback_alpha)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_frame = elapsed * 1000.0 / n
    pred_arr = np.concatenate(preds, axis=0)
    if geom_norm:
        pred_arr = from_canonical_angle(pred_arr, rec.dist_screen)
    if rec.head_pose_dc is not None:
        pred_arr = pred_arr - rec.head_pose_dc
    return pred_arr, ms_per_frame


def _with_training_targets(records: List[SubjectRecord], geom_norm: bool) -> List[SubjectRecord]:
    out: List[SubjectRecord] = []
    for r in records:
        targets = r.targets
        if r.head_pose_dc is not None:
            targets = (targets + r.head_pose_dc).astype(np.float32)
        if geom_norm:
            targets = to_canonical_angle(targets, r.dist_screen)
        out.append(replace(r, targets=targets))
    return out


def train_one_fold(
    args: argparse.Namespace,
    train_records: List[SubjectRecord],
    val_records: List[SubjectRecord],
    device: torch.device,
) -> nn.Module:
    in_channels = train_records[0].features.shape[-1]
    model = build_model(
        args, in_channels, vel_slice=train_records[0].vel_slice, head_pose_slice=train_records[0].head_pose_slice,
    ).to(device)
    lambda_drift = getattr(args, "lambda_drift", 0.1)
    lambda_vel = getattr(args, "lambda_vel", 0.15)
    val_chunk_sec = getattr(args, "tta_chunk_sec", TTA_CHUNK_SEC)
    overlap_sec = getattr(args, "overlap_sec", OVERLAP_SEC)
    full_stream = getattr(args, "full_stream", False)
    cs3_weight = getattr(args, "cs3_weight", DEFAULT_CS3_WEIGHT)
    gaze_loss = getattr(args, "gaze_loss", "smooth_l1")
    v_axis_weight = getattr(args, "v_axis_weight", DEFAULT_V_AXIS_WEIGHT)
    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    late_transition_weight = getattr(args, "late_transition_weight", None)
    late_transition_masks = None
    if late_transition_weight is not None:
        late_transition_masks = [
            compute_late_transition_mask(rec.targets, rec.fs, args.rt_ms) for rec in train_records
        ]
    ds_records = _with_training_targets(train_records, args.geom_norm)
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=not getattr(args, "no_augment", False),
        mask_aug=not args.no_mask_aug,
        rot_deg=args.rot_deg,
        late_transition_masks=late_transition_masks,
        gain_aug=getattr(args, "gain_aug", 0.0),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_rmse = float("inf")
    best_state = copy.deepcopy((ema_model if use_ema else model).state_dict())
    val_names = "+".join(r.subject_id for r in val_records)

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        total_loss = 0.0
        for xb, yb, cs_b, drift_b, steady_b, *late in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            drift_b = drift_b.to(device)
            steady_b = steady_b.to(device)

            optimizer.zero_grad()
            pred, aux = model(xb)
            loss = compute_loss(
                pred, yb, aux, drift_b, steady_b, lambda_vel=lambda_vel, lambda_drift=lambda_drift,
                late_transition_mask=late[0].to(device) if late else None,
                late_transition_weight=late_transition_weight,
                control_signal=cs_b.to(device) if cs3_weight != DEFAULT_CS3_WEIGHT else cs_b,
                cs3_weight=cs3_weight,
                gaze_loss=gaze_loss,
                v_axis_weight=v_axis_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            if use_ema:
                update_ema(ema_model, model, decay=args.ema_decay)
            total_loss += loss.item() * len(xb)
        scheduler.step()

        eval_model = ema_model if use_ema else model
        val_ms = []
        for vr in val_records:
            vp, _ = predict_stream_zeroshot(
                eval_model, vr, device, chunk_sec=val_chunk_sec, overlap_sec=overlap_sec,
                geom_norm=args.geom_norm, full_stream=full_stream,
            )
            val_ms.append(compute_metrics(vp, vr.targets, vr.control_signal, vr.steady_mask))

        mean_h = float(np.mean([m["steady_h_rmse"] for m in val_ms]))
        mean_v = float(np.mean([m["steady_v_rmse"] for m in val_ms]))
        mean_2d = float(np.mean([m["steady_2d_rmse"] for m in val_ms]))
        mean_all_2d = float(np.mean([m["all_2d_rmse"] for m in val_ms]))

        if mean_2d < best_val_rmse:
            best_val_rmse = mean_2d
            best_state = copy.deepcopy(eval_model.state_dict())

        avg_loss = total_loss / max(1, len(train_ds))
        ep_sec = time.perf_counter() - t_ep
        print(
            f"    Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:.1f}s) | loss={avg_loss:.4f} "
            f"| val({val_names}) Steady H={mean_h:.2f}° V={mean_v:.2f}° "
            f"(2D={mean_2d:.2f}°) | All 2D={mean_all_2d:.2f}°",
            flush=True,
        )

    final_model = ema_model if use_ema else model
    final_model.load_state_dict(best_state)
    return final_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict) -> None:
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp_path.replace(path)


def data_checksums(data_root: Path, subject_ids: List[str], use_head_pose: bool) -> dict:
    required = ("EOG.mat", "Target_GA_stream.mat", "ControlSignal.mat", "PD.mat", "Dist_screen.mat")
    checksums = {}
    for sid in subject_ids:
        subject_dir = data_root / sid
        files = {name: sha256_file(subject_dir / name) for name in required}
        head_pose = subject_dir / "Head_Pose.mat"
        if use_head_pose and head_pose.is_file():
            files[head_pose.name] = sha256_file(head_pose)
        checksums[sid] = files
    return checksums


def code_identity() -> dict:
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    files = (
        "train_loso.py", "data/dataset.py", "data/dso.py",
        "models/mamba_v0.py", "models/fs_mamba_v1.py", "models/fs_mamba_v2.py", "models/fs_mamba_v3.py",
        "models/baselines.py",
    )
    return {"git_commit": commit, "sha256": {name: sha256_file(root / name) for name in files}}


def source_stats_code_matches(source_hashes: dict, current_hashes: dict, model: str) -> bool:
    if source_hashes == current_hashes:
        return True

    # Before gain/VCM support, the default preprocessing and source moments were identical.
    legacy_hashes = {
        **current_hashes,
        "train_loso.py": "4ea33a170a256784e7015d694209e31f40c71fdfbff72f1b6aba4e7904b5cb25",
        "data/dataset.py": "cbf4ce548f48845f572b3ab6de9a0ff2b9c0361f3e540dcbb60cd4fba685ee0d",
    }
    if source_hashes == legacy_hashes:
        return True
    if model == "fs_mamba_v3":
        return False

    # c9f4521 predates the V3 source file.
    del legacy_hashes["models/fs_mamba_v3.py"]
    legacy_hashes["train_loso.py"] = "ff10a36330847573fd2d7eedb39c493259b5a016a1346a123fc847219eed4d60"
    return source_hashes == legacy_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="EOG Continuous Gaze Estimation - LOSO & Causal Online TTA")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Dataset_Stationary or Dataset_NonStationary")
    parser.add_argument(
        "--model",
        default="fs_mamba_v2",
        choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2", "fs_mamba_v3", *BASELINE_MODELS],
    )
    parser.add_argument(
        "--v3_no_gated_fast", action="store_true", help="Use the original fast TCN with fs_mamba_v3",
    )
    parser.add_argument(
        "--v3_no_observer_slow", action="store_true", help="Use the original slow Mamba blocks with fs_mamba_v3",
    )
    parser.add_argument(
        "--cnsso_head", action=argparse.BooleanOptionalAction, default=None,
        help="Enable the causal 2D Complementary Neural State-Space Observer (CN-SSO) head on fs_mamba_v2 (default False, inherited on replay)",
    )
    parser.add_argument(
        "--cnsso_alpha_min", type=float, default=None,
        help=f"Lower bound on CN-SSO anchor gain alpha_t in (0, 1] (default {DEFAULT_CNSSO_ALPHA_MIN}, inherited on replay)",
    )
    parser.add_argument("--frontend", choices=FRONTEND_MODES, default="hpf", help="Causal EOG frontend")
    parser.add_argument(
        "--vcm_mode", choices=VCM_MODES,
        help="Append a zero or causal high-pass vertical common-mode channel (default none, inherited on replay)",
    )
    parser.add_argument("--dso_f_slow", type=float, help="Override the slowest symmetric DSO leak frequency (Hz)")
    parser.add_argument("--dso_f_fast", type=float, help="Override the fastest symmetric DSO leak frequency (Hz)")
    parser.add_argument("--dso_theta", type=float, help="Override the DSO velocity-gate threshold multiplier")
    parser.add_argument("--tta_mode", type=str, default="full", choices=["none", "stat", "full"])
    parser.add_argument("--scale_mode", choices=SCALE_MODES, help="Input scale for source training and validation")
    parser.add_argument("--eval_scale_mode", choices=SCALE_MODES, help="Override scaling for the test stream only")
    parser.add_argument("--geom_norm", action="store_true", help="Normalize gaze targets using Dist_screen")
    parser.add_argument("--no_mask_aug", action="store_true", help="Disable physics-aware perturbation masks during training (for ablation)")
    parser.add_argument("--rot_deg", type=float, default=8.0, help="Max random EOG H/V crosstalk rotation augmentation in degrees (0 to disable)")
    parser.add_argument(
        "--gain_aug", type=float,
        help="Training H/V gain perturbation half-range (default 0.0, inherited on replay)",
    )
    parser.add_argument("--ema_decay", type=float, default=0.985, help="EMA weight smoothing decay (0 to disable)")
    parser.add_argument("--num_val", type=int, default=1, help="Number of held-out training subjects for validation")
    parser.add_argument("--use_head_pose", action="store_true", help="Include Head_Pose features (for Dataset_NonStationary)")
    parser.add_argument(
        "--head_pose_mode", choices=HEAD_POSE_MODES,
        help="Causal Head_Pose preprocessing: raw, causal_hpf (0.01 Hz detrended pose + vel), vel_only, or causal_decoupled (AC pose/vel into model + exact -DC rigid-body compensation) (default raw, inherited on replay)",
    )
    parser.add_argument(
        "--hp_fusion", choices=HP_FUSION_MODES,
        help="Head_Pose fusion architecture on fs_mamba_v2: early (shared concat) or dual_stream (independent causal kinematic encoder + zero-init Gated FiLM) (default early, inherited on replay)",
    )
    parser.add_argument("--no_blink_suppress", action="store_true", help="Disable zero-delay soft blink compression (for ablation)")
    parser.add_argument("--lambda_vel", type=float, default=0.15, help="Weight of the velocity consistency loss")
    parser.add_argument("--lambda_drift", type=float, default=0.1, help="Weight of the supervised drift loss")
    parser.add_argument("--no_drift_subtraction", action="store_true", help="Disable v2/v3 angle subtraction while keeping the drift head")
    parser.add_argument("--no_fast_branch", action="store_true", help="Ablation: disable Fast TCN branch in fs_mamba_v2")
    parser.add_argument("--no_vel_gate", action="store_true", help="Ablation: fix Fast-Slow fusion gate to 0.5 in fs_mamba_v2")
    parser.add_argument("--no_augment", action="store_true", help="Ablation: disable all training augmentations")
    parser.add_argument("--rt_ms", type=float, default=250.0, help="Physiological reaction-time transition window (ms)")
    parser.add_argument(
        "--late_transition_weight", type=float, default=None,
        help="Gaze loss weight on the second half of the reaction-time window (disabled by default)",
    )
    parser.add_argument(
        "--cs3_weight", type=float,
        help=f"Training gaze loss multiplier for CS=3 (default {DEFAULT_CS3_WEIGHT}, inherited on replay)",
    )
    parser.add_argument(
        "--gaze_loss", choices=GAZE_LOSS_MODES,
        help="Gaze loss (default smooth_l1, inherited on replay). "
             "rmse_mix blends Smooth L1 and squared error, euc_mix blends Smooth L1 and Euclidean error.",
    )
    parser.add_argument(
        "--v_axis_weight", type=float,
        help=f"Relative V-axis weight vs H-axis in gaze loss (default {DEFAULT_V_AXIS_WEIGHT}, inherited on replay)",
    )
    parser.add_argument("--downsample", type=int, default=4, help="Downsample factor from 256 Hz (4 -> 64 Hz)")
    parser.add_argument("--win_sec", type=float, default=8.0, help="Training window length in seconds")
    parser.add_argument("--stride_sec", type=float, default=2.0, help="Training window stride in seconds")
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tta_lr", type=float, default=2e-4)
    parser.add_argument("--tta_steps", type=int, default=1)
    parser.add_argument("--tta_chunk_sec", type=float, default=TTA_CHUNK_SEC, help="Output chunk length in seconds")
    parser.add_argument(
        "--overlap_sec", type=float,
        help=f"Past context per prediction chunk in seconds (default {OVERLAP_SEC}, inherited unless overridden on replay)",
    )
    parser.add_argument(
        "--full_stream", action=argparse.BooleanOptionalAction, default=None,
        help="Score one causal forward pass without chunk resets (none/stat only, inherited on replay)",
    )
    parser.add_argument("--warmup_chunks", type=int, default=4, help="Initial chunks with moment updates only")
    parser.add_argument("--anchor_weight", type=float, default=0.1)
    parser.add_argument("--pullback_alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true", help="Force pure PyTorch Mamba even if mamba-ssm is installed")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--save_dir", type=str, default="results")
    parser.add_argument("--eval_only", action="store_true", help="Replay a completed training run without retraining")
    parser.add_argument("--ckpt_dir", type=Path, help="Training run directory containing checkpoints and manifest.json")
    args = parser.parse_args()
    is_v3 = args.model == "fs_mamba_v3"
    if not is_v3 and (args.v3_no_gated_fast or args.v3_no_observer_slow):
        parser.error("--v3_no_gated_fast and --v3_no_observer_slow require --model fs_mamba_v3.")

    try:
        dso_settings = resolve_dso_settings(args.frontend, args.dso_f_slow, args.dso_f_fast, args.dso_theta)
    except ValueError as error:
        parser.error(str(error))
    dso_config = None
    if dso_settings is not None:
        frequencies, theta = dso_settings
        args.dso_theta = theta
        if isinstance(frequencies, dict):
            leak_frequencies = {axis: list(values) for axis, values in frequencies.items()}
            args.leak_frequencies_hz = leak_frequencies
        else:
            args.dso_f_slow, args.dso_f_fast = frequencies[0], frequencies[-1]
            leak_frequencies = list(frequencies)
        dso_config = {"leak_frequencies_hz": leak_frequencies, "theta": theta}

    if args.eval_only != (args.ckpt_dir is not None):
        parser.error("--eval_only and --ckpt_dir must be used together.")
    if (
        not np.isfinite(args.tta_chunk_sec) or args.tta_chunk_sec <= 0.0
        or args.warmup_chunks < 0 or args.tta_steps < 0
        or not 0.0 <= args.pullback_alpha <= 1.0
        or not np.isfinite([args.tta_lr, args.anchor_weight, args.lambda_drift]).all()
        or min(args.tta_lr, args.anchor_weight, args.lambda_drift) < 0.0
    ):
        parser.error("Invalid TTA settings or drift-loss weight.")
    if args.no_drift_subtraction and args.model not in ("fs_mamba_v2", "fs_mamba_v3"):
        parser.error("--no_drift_subtraction applies to fs_mamba_v2 and fs_mamba_v3.")
    if args.late_transition_weight is not None and (
        not np.isfinite(args.late_transition_weight) or args.late_transition_weight < 0.0
    ):
        parser.error("--late_transition_weight must be finite and non-negative.")
    if not np.isfinite(args.rot_deg) or args.rot_deg < 0.0:
        parser.error("--rot_deg must be finite and non-negative.")

    save_dir = Path(args.save_dir).resolve()
    ckpt_dir = args.ckpt_dir.resolve() if args.ckpt_dir is not None else None
    source_manifest = None
    source_config = {}
    if ckpt_dir is not None:
        if ckpt_dir == save_dir:
            parser.error("Replay must use a separate --save_dir to preserve the source run.")
        source_path = ckpt_dir / "manifest.json"
        if not source_path.is_file():
            parser.error(f"No training manifest at {source_path}. Train once with the updated pipeline.")
        source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
        if source_manifest.get("format_version") != 1 or not source_manifest.get("complete") or source_manifest.get("replay_of"):
            parser.error("--ckpt_dir must refer to a completed training run.")
        source_config = source_manifest["config"]
        source_config = {**source_config, "frontend": source_config.get("frontend", "hpf")}
        replay_keys = (
            "model", "frontend", "d_model", "n_layers", "d_state", "dropout", "num_val", "downsample", "rt_ms",
            "use_head_pose", "no_blink_suppress", "geom_norm", "no_drift_subtraction",
        )
        if args.frontend in ("dso_asym_8ch", "aeg_dso_asym_8ch"):
            replay_keys += ("leak_frequencies_hz",)
        if is_v3:
            replay_keys += V3_ABLATION_KEYS
        mismatches = [key for key in replay_keys if source_config.get(key) != getattr(args, key)]
        if mismatches:
            parser.error(f"Replay arguments differ from the source training run: {', '.join(mismatches)}.")
        if source_manifest.get("dso_settings") != dso_config:
            parser.error("Replay DSO settings differ from the source training run.")
        if args.scale_mode is not None and args.scale_mode != source_manifest["source_scale_mode"]:
            parser.error("Source scaling is fixed by the checkpoint. Use --eval_scale_mode for a test-only override.")
        source_weight = source_config.get("late_transition_weight")
        if args.late_transition_weight is not None and args.late_transition_weight != source_weight:
            parser.error("--late_transition_weight must match the checkpoint's training weight during replay.")
        args.late_transition_weight = source_weight
        source_rot_deg = source_config.get("rot_deg", 8.0)
        if args.rot_deg != 8.0 and args.rot_deg != source_rot_deg:
            parser.error("--rot_deg must match the checkpoint's training rotation during replay.")
        args.rot_deg = source_rot_deg

    source_cs3_weight = source_config.get("cs3_weight", DEFAULT_CS3_WEIGHT)
    if args.cs3_weight is None:
        args.cs3_weight = source_cs3_weight
    source_gain_aug = source_config.get("gain_aug", 0.0)
    if args.gain_aug is None:
        args.gain_aug = source_gain_aug
    source_vcm_mode = source_config.get("vcm_mode", "none")
    if args.vcm_mode is None:
        args.vcm_mode = source_vcm_mode
    source_head_pose_mode = source_config.get("head_pose_mode", "raw")
    if args.head_pose_mode is None:
        args.head_pose_mode = source_head_pose_mode
    source_hp_fusion = source_config.get("hp_fusion", "early")
    if args.hp_fusion is None:
        args.hp_fusion = source_hp_fusion
    source_cnsso_head = source_config.get("cnsso_head", False)
    if args.cnsso_head is None:
        args.cnsso_head = source_cnsso_head
    source_cnsso_alpha_min = source_config.get("cnsso_alpha_min", DEFAULT_CNSSO_ALPHA_MIN)
    if args.cnsso_alpha_min is None:
        args.cnsso_alpha_min = source_cnsso_alpha_min
    source_gaze_loss = source_config.get("gaze_loss", "smooth_l1")
    if args.gaze_loss is None:
        args.gaze_loss = source_gaze_loss
    source_v_axis_weight = source_config.get("v_axis_weight", DEFAULT_V_AXIS_WEIGHT)
    if args.v_axis_weight is None:
        args.v_axis_weight = source_v_axis_weight
    if args.overlap_sec is None:
        args.overlap_sec = source_config.get("overlap_sec", OVERLAP_SEC)
    if args.full_stream is None:
        args.full_stream = source_config.get("full_stream", False)
    for option in ("overlap_sec", "cs3_weight"):
        value = getattr(args, option)
        if not np.isfinite(value) or value < 0.0:
            parser.error(f"--{option} must be finite and non-negative.")
    if (
        not isinstance(args.gain_aug, (int, float)) or isinstance(args.gain_aug, bool)
        or not 0.0 <= args.gain_aug < 1.0
    ):
        parser.error("--gain_aug must satisfy 0.0 <= gain_aug < 1.0.")
    if args.vcm_mode not in VCM_MODES:
        parser.error(f"--vcm_mode must be one of {', '.join(VCM_MODES)}.")
    if args.head_pose_mode not in HEAD_POSE_MODES:
        parser.error(f"--head_pose_mode must be one of {', '.join(HEAD_POSE_MODES)}.")
    if args.head_pose_mode != "raw" and not args.use_head_pose:
        parser.error("--head_pose_mode requires --use_head_pose.")
    if args.hp_fusion not in HP_FUSION_MODES:
        parser.error(f"--hp_fusion must be one of {', '.join(HP_FUSION_MODES)}.")
    if args.hp_fusion != "early" and not args.use_head_pose:
        parser.error("--hp_fusion dual_stream requires --use_head_pose.")
    if args.hp_fusion != "early" and args.model != "fs_mamba_v2":
        parser.error("--hp_fusion dual_stream requires --model fs_mamba_v2.")
    if not isinstance(args.cnsso_head, bool):
        parser.error("The source manifest's cnsso_head setting must be boolean.")
    if args.cnsso_head and args.model != "fs_mamba_v2":
        parser.error("--cnsso_head requires --model fs_mamba_v2.")
    if (
        not isinstance(args.cnsso_alpha_min, (int, float)) or isinstance(args.cnsso_alpha_min, bool)
        or not np.isfinite(args.cnsso_alpha_min) or not (0.0 < args.cnsso_alpha_min <= 1.0)
    ):
        parser.error("--cnsso_alpha_min must satisfy 0.0 < cnsso_alpha_min <= 1.0.")
    if args.gaze_loss not in GAZE_LOSS_MODES:
        parser.error(f"--gaze_loss must be one of {', '.join(GAZE_LOSS_MODES)}.")
    if (
        not isinstance(args.v_axis_weight, (int, float)) or isinstance(args.v_axis_weight, bool)
        or not np.isfinite(args.v_axis_weight) or args.v_axis_weight <= 0.0
    ):
        parser.error("--v_axis_weight must be finite and positive.")
    if not isinstance(args.full_stream, bool):
        parser.error("The source manifest's full_stream setting must be boolean.")
    if args.full_stream and args.tta_mode == "full":
        parser.error("Use --tta_mode none or stat with --full_stream, or select --no-full_stream.")
    if source_manifest is not None and args.cs3_weight != source_cs3_weight:
        parser.error("--cs3_weight must match the checkpoint's training weight during replay.")
    if source_manifest is not None and args.gain_aug != source_gain_aug:
        parser.error("--gain_aug must match the checkpoint's training augmentation during replay.")
    if source_manifest is not None and args.vcm_mode != source_vcm_mode:
        parser.error("--vcm_mode must match the checkpoint's input channels during replay.")
    if source_manifest is not None and args.head_pose_mode != source_head_pose_mode:
        parser.error("--head_pose_mode must match the checkpoint's input channels during replay.")
    if source_manifest is not None and args.hp_fusion != source_hp_fusion:
        parser.error("--hp_fusion must match the checkpoint's training architecture during replay.")
    if source_manifest is not None and args.cnsso_head != source_cnsso_head:
        parser.error("--cnsso_head must match the checkpoint's training architecture during replay.")
    if source_manifest is not None and args.cnsso_alpha_min != source_cnsso_alpha_min:
        parser.error("--cnsso_alpha_min must match the checkpoint's training architecture during replay.")
    if source_manifest is not None and args.gaze_loss != source_gaze_loss:
        parser.error("--gaze_loss must match the checkpoint's training loss during replay.")
    if source_manifest is not None and args.v_axis_weight != source_v_axis_weight:
        parser.error("--v_axis_weight must match the checkpoint's training axis weight during replay.")

    default_scale = "fixed" if args.tta_mode == "none" else "adaptive"
    source_scale_mode = source_manifest["source_scale_mode"] if source_manifest else args.scale_mode or default_scale
    eval_scale_mode = args.eval_scale_mode or source_scale_mode
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_name)
    args.force_pytorch = args.force_pytorch or device.type != "cuda"
    set_seed(args.seed)
    print(f"Loading {args.data_root} | Frontend={args.frontend} | Source scale={source_scale_mode} | Test scale={eval_scale_mode}", flush=True)
    data_options = dict(
        data_root=args.data_root,
        downsample=args.downsample,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        blink_suppress=not args.no_blink_suppress,
        rt_ms=args.rt_ms,
        frontend=args.frontend,
        dso_f_slow=args.dso_f_slow,
        dso_f_fast=args.dso_f_fast,
        dso_theta=args.dso_theta,
        vcm_mode=args.vcm_mode,
        head_pose_mode=args.head_pose_mode,
    )
    records = load_all_subjects(**data_options, scale_mode=source_scale_mode)
    test_records = records if eval_scale_mode == source_scale_mode else load_all_subjects(**data_options, scale_mode=eval_scale_mode)
    subject_ids = list(records)
    if len(subject_ids) < 3:
        parser.error("LOSO with held-out validation requires at least three subjects.")
    in_ch = records[subject_ids[0]].features.shape[-1]
    vel_slice = records[subject_ids[0]].vel_slice
    head_pose_slice = records[subject_ids[0]].head_pose_slice
    if any(rec.features.shape[-1] != in_ch or rec.head_pose_slice != head_pose_slice for rec in records.values()):
        parser.error("Subject feature widths differ. Check that requested head-pose files are present.")
    if args.hp_fusion == "dual_stream" and head_pose_slice is None:
        parser.error("--hp_fusion dual_stream requires Head_Pose.mat in every subject directory.")
    dataset_sha256 = data_checksums(Path(args.data_root), subject_ids, args.use_head_pose)
    if source_manifest is not None and dataset_sha256 != source_manifest["dataset_sha256"]:
        parser.error("Replay data do not match the source run's subject files.")

    probe = build_model(args, in_ch, vel_slice=vel_slice, head_pose_slice=head_pose_slice)
    if is_v3:
        probe.to(device)  # Observer dispatch is based on the device holding its weights.
    n_params = sum(p.numel() for p in probe.parameters())
    backend = probe.backend_name
    print(
        f"Device={device} | Model={args.model} | Backend={probe.backend_name} "
        f"| Params={n_params:,} | TTA={args.tta_mode} | Subjects={len(subject_ids)}",
        flush=True,
    )
    del probe

    save_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    geom_tag = "_geom" if args.geom_norm else ""
    mask_tag = "_nomask" if args.no_mask_aug else ""
    frontend_tag = "" if args.frontend == "hpf" else f"_{args.frontend}"
    late_tag = "" if args.late_transition_weight is None else f"_ltw-{args.late_transition_weight}"
    rot_tag = "" if args.rot_deg == 8.0 else f"_rot-{args.rot_deg:g}"
    stream_tag = "_fullstream" if args.full_stream else ("" if args.overlap_sec == OVERLAP_SEC else f"_ov-{args.overlap_sec:g}")
    cs3_tag = "" if args.cs3_weight == DEFAULT_CS3_WEIGHT else f"_cs3-{args.cs3_weight:g}"
    loss_tag = "" if args.gaze_loss == "smooth_l1" else f"_loss-{args.gaze_loss}"
    vw_tag = "" if args.v_axis_weight == DEFAULT_V_AXIS_WEIGHT else f"_vw-{args.v_axis_weight:g}"
    fast_tag = "_no-gated-fast" if args.v3_no_gated_fast else ""
    slow_tag = "_no-observer-slow" if args.v3_no_observer_slow else ""
    gain_tag = "" if args.gain_aug == 0.0 else f"_gaug-{args.gain_aug:g}"
    vcm_tag = "" if args.vcm_mode == "none" else f"_vcm-{args.vcm_mode}"
    scale_tag = "_sc-sff" if source_scale_mode == "shared_fast_frozen" else ""
    hp_tag = "" if (not args.use_head_pose or args.head_pose_mode == "raw") else f"_hp-{args.head_pose_mode}"
    hpfusion_tag = "" if args.hp_fusion == "early" else f"_hpfus-{args.hp_fusion}"
    cnsso_tag = (
        ""
        if not args.cnsso_head
        else ("_cnsso" if args.cnsso_alpha_min == DEFAULT_CNSSO_ALPHA_MIN else f"_cnsso-a{args.cnsso_alpha_min:g}")
    )
    csv_path = save_dir / (
        f"loso_{args.model}_tta-{args.tta_mode}{geom_tag}{mask_tag}{frontend_tag}{scale_tag}{late_tag}{rot_tag}"
        f"{stream_tag}{cs3_tag}{loss_tag}{vw_tag}{fast_tag}{slow_tag}{gain_tag}{vcm_tag}{hp_tag}{hpfusion_tag}{cnsso_tag}.csv"
    )
    manifest_path = save_dir / "manifest.json"
    config = {**vars(args), "ckpt_dir": str(ckpt_dir) if ckpt_dir else None}
    if not is_v3:
        for key in V3_ABLATION_KEYS:
            del config[key]
    manifest = {
        "format_version": 1,
        "complete": False,
        "replay_of": str(ckpt_dir) if ckpt_dir else None,
        "config": config,
        "code": code_identity(),
        "dataset_sha256": dataset_sha256,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "backend": backend,
        "params": n_params,
        "source_scale_mode": source_scale_mode,
        "eval_scale_mode": eval_scale_mode,
        "dso_settings": dso_config,
        "metrics_csv": csv_path.name,
        "folds": {},
    }
    use_cached_prior = (
        source_manifest is not None
        and source_manifest["backend"] == backend
        and source_stats_code_matches(source_manifest["code"]["sha256"], manifest["code"]["sha256"], args.model)
    )
    write_manifest(manifest_path, manifest)

    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        n_val = max(1, min(args.num_val, len(rem) - 1))
        val_sids = [rem[(fold_idx + k) % len(rem)] for k in range(n_val)]
        train_sids = [s for s in rem if s not in val_sids]

        print(
            f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | Val={'+'.join(val_sids)} | Train={len(train_sids)} subjects",
            flush=True,
        )
        train_recs = [records[s] for s in train_sids]
        val_recs = [records[s] for s in val_sids]
        fold_seed = (args.seed + fold_idx) % 2**32
        file_stem = f"{args.model}_fold-{test_sid}"
        split = {"train": train_sids, "val": val_sids, "test": test_sid}
        source_fold = None
        if source_manifest is not None:
            source_fold = source_manifest["folds"].get(test_sid)
            if source_fold is None or source_fold["split"] != split:
                raise RuntimeError(f"Replay split differs for {test_sid}.")
            checkpoint = source_fold["checkpoint"]
            ckpt_path = ckpt_dir / checkpoint["file"]
            if sha256_file(ckpt_path) != checkpoint["sha256"]:
                raise RuntimeError(f"Checkpoint checksum differs for {test_sid}: {ckpt_path}")
            model = build_model(args, in_ch, vel_slice=vel_slice, head_pose_slice=head_pose_slice).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        else:
            set_seed(fold_seed)
            model = train_one_fold(args=args, train_records=train_recs, val_records=val_recs, device=device)
            ckpt_path = save_dir / f"{file_stem}.pt"
            torch.save(model.state_dict(), ckpt_path)
            checkpoint = {"file": ckpt_path.name, "sha256": sha256_file(ckpt_path)}

        source_stats = None
        prior = source_fold.get("source_stats") if source_fold is not None else None
        if args.tta_mode == "full" and use_cached_prior and prior is not None and prior["chunk_sec"] == args.tta_chunk_sec:
            stats_path = ckpt_dir / prior["file"]
            if sha256_file(stats_path) != prior["sha256"]:
                raise RuntimeError(f"Source moment checksum differs for {test_sid}: {stats_path}")
            with np.load(stats_path) as cached:
                source_stats = tuple(torch.from_numpy(cached[key]).to(device) for key in ("mean", "std"))
            prior = {**prior, "from_training_run": True}
        elif args.tta_mode == "full" or (args.tta_mode == "stat" and source_fold is None):
            try:
                source_stats = collect_source_feature_stats(model, train_recs, device, chunk_sec=args.tta_chunk_sec)
            except NoCalmSourceChunks:
                if args.tta_mode == "full":
                    raise
                print("    No eligible source calm chunks; skipping optional TTA cache.", flush=True)
            if source_stats is not None:
                stats_path = save_dir / f"{file_stem}_source_stats.npz"
                mean, std = source_stats
                np.savez(stats_path, mean=mean.cpu().numpy(), std=std.cpu().numpy())
                prior = {"file": stats_path.name, "sha256": sha256_file(stats_path), "chunk_sec": args.tta_chunk_sec}
        else:
            prior = None

        test_record = test_records[test_sid]
        pred, ms_per_frame = predict_stream_online_tta(
            model=model,
            rec=test_record,
            device=device,
            tta_mode=args.tta_mode,
            source_stats=source_stats,
            chunk_sec=args.tta_chunk_sec,
            overlap_sec=args.overlap_sec,
            tta_lr=args.tta_lr,
            tta_steps=args.tta_steps,
            anchor_weight=args.anchor_weight,
            pullback_alpha=args.pullback_alpha,
            geom_norm=args.geom_norm,
            warmup_chunks=args.warmup_chunks,
            tta_seed=fold_seed,
            full_stream=args.full_stream,
        )
        metrics = compute_metrics(
            pred,
            test_record.targets,
            test_record.control_signal,
            test_record.steady_mask,
        )
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)
        prediction_path = save_dir / f"{file_stem}_predictions.npz"
        np.savez_compressed(
            prediction_path, pred=pred, target=test_record.targets, control_signal=test_record.control_signal,
            steady_mask=test_record.steady_mask, fs=test_record.fs,
        )
        manifest["folds"][test_sid] = {
            "split": split,
            "seed": fold_seed,
            "checkpoint": checkpoint,
            "source_stats": prior,
            "predictions": prediction_path.name,
            "ms_per_frame": ms_per_frame,
        }

        print(
            f"  --> Test {test_sid} (Steady)   | H_RMSE={metrics['steady_h_rmse']:.2f}° (CC={metrics['steady_h_cc']:.3f}, R2={metrics['steady_h_r2']:.3f}) "
            f"| V_RMSE={metrics['steady_v_rmse']:.2f}° (CC={metrics['steady_v_cc']:.3f}, R2={metrics['steady_v_r2']:.3f}) "
            f"| 2D_RMSE={metrics['steady_2d_rmse']:.2f}° (R2={metrics['steady_2d_r2']:.3f})",
            flush=True,
        )
        print(
            f"  --> Test {test_sid} (0-800s)   | Q1={metrics['seg1_2d_rmse']:.2f}° Q2={metrics['seg2_2d_rmse']:.2f}° "
            f"Q3={metrics['seg3_2d_rmse']:.2f}° Q4={metrics['seg4_2d_rmse']:.2f}° | {ms_per_frame:.3f} ms/frame",
            flush=True,
        )

        pd.DataFrame(rows).to_csv(csv_path, index=False)
        write_manifest(manifest_path, manifest)

    manifest["complete"] = True
    write_manifest(manifest_path, manifest)
    df = pd.DataFrame(rows)
    print("\n==================== LOSO Summary (Mean ± Std) ====================", flush=True)
    for col in [
        "steady_h_mae", "steady_h_rmse", "steady_h_cc", "steady_h_r2",
        "steady_v_mae", "steady_v_rmse", "steady_v_cc", "steady_v_r2",
        "steady_2d_mae", "steady_2d_rmse", "steady_2d_r2",
        "seg1_2d_rmse", "seg2_2d_rmse", "seg3_2d_rmse", "seg4_2d_rmse",
        "nonblink_h_rmse", "nonblink_v_rmse", "nonblink_2d_rmse",
        "all_h_rmse", "all_v_rmse",
        "all_2d_mae", "all_2d_rmse", "all_2d_r2", "ms_per_frame",
    ]:
        print(f"  {col:18s}: {df[col].mean():.3f} ± {df[col].std(ddof=0):.3f}", flush=True)
    print(f"Saved results to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
