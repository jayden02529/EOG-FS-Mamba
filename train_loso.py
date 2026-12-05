"""Leave-One-Subject-Out (LOSO) training and Regression-Oriented Causal Online TTA.

Module 3 Upgrades:
  1. Source-Free Feature Moment Caching (mean & std of steady-state latent features on source).
  2. Regression-Oriented Strictly Causal Online TTA (4s micro-chunks, Predict-First Adapt-After):
       - Causal Feature Moment Alignment (aligns low-velocity test stream latent moments to source).
       - Drift Perturbation Consistency + Fixation Local Smoothness.
       - CoTTA-style Source Weight Anchor & EMA Pullback (prevents 800s catastrophic forgetting).
  3. 0-800s Quarter-Segment Long-Term Stability Metrics (seg1..seg4 Steady 2D RMSE).
  4. Toggleable Physics-Aware Perturbation Masks (`--no_mask_aug` for ablation).
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import EOGWindowDataset, SubjectRecord, load_all_subjects
from models.fs_mamba_v1 import FSMambaV1
from models.fs_mamba_v2 import FSMambaV2
from models.mamba_v0 import MambaV0


REF_DIST_M = 0.60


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


def build_model(args: argparse.Namespace, in_channels: int) -> nn.Module:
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
    if args.model == "fs_mamba_v2":
        return FSMambaV2(
            in_channels=in_channels,
            d_model=args.d_model,
            n_slow_layers=args.n_layers,
            d_state=args.d_state,
            dropout=args.dropout,
            force_pytorch=args.force_pytorch,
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
) -> torch.Tensor:
    """Physics-consistent multi-objective loss with reaction-time transition downweighting."""
    w = steady_mask + (1.0 - steady_mask) * transition_weight
    per_elem_gaze = F.smooth_l1_loss(pred, target, beta=1.0, reduction="none").mean(dim=-1)
    loss_gaze = (per_elem_gaze * w).sum() / (w.sum() + 1e-6)

    dp = pred[:, 1:] - pred[:, :-1]
    dt = target[:, 1:] - target[:, :-1]
    w_vel = w[:, 1:] * w[:, :-1]
    per_elem_vel = F.smooth_l1_loss(dp, dt, beta=0.5, reduction="none").mean(dim=-1)
    loss_vel = (per_elem_vel * w_vel).sum() / (w_vel.sum() + 1e-6)

    loss = loss_gaze + lambda_vel * loss_vel

    if "drift_hat" in aux:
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


@torch.no_grad()
def collect_source_feature_stats(
    model: nn.Module,
    train_records: List[SubjectRecord],
    device: torch.device,
    chunk_sec: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cache lightweight source-domain steady-state latent feature mean & std (Source-Free TTA prior)."""
    model.eval()
    sum_f = None
    sum_f2 = None
    count = 0

    for rec in train_records:
        x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
        steady_nb = np.isin(rec.control_signal, [1, 2]) & rec.steady_mask
        chunk_len = int(round(chunk_sec * rec.fs))
        n = x_full.shape[1]
        for start in range(0, n, chunk_len):
            end = min(n, start + chunk_len)
            _, aux = model(x_full[:, start:end])
            if "feat" not in aux:
                continue
            feat = aux["feat"].squeeze(0)  # (L, D)
            m = torch.from_numpy(steady_nb[start:end]).to(device)
            if m.sum() == 0:
                continue
            f_sel = feat[m].double()
            if sum_f is None:
                sum_f = f_sel.sum(dim=0)
                sum_f2 = (f_sel ** 2).sum(dim=0)
            else:
                sum_f = sum_f + f_sel.sum(dim=0)
                sum_f2 = sum_f2 + (f_sel ** 2).sum(dim=0)
            count += int(f_sel.shape[0])

    if sum_f is None or count == 0:
        raise RuntimeError("Failed to collect source feature statistics.")
    mean = (sum_f / count).float()
    var = torch.clamp((sum_f2 / count) - (sum_f / count) ** 2, min=1e-5).float()
    return mean.detach(), torch.sqrt(var).detach()


@torch.no_grad()
def predict_stream_zeroshot(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    chunk_sec: float = 8.0,
    overlap_sec: float = 4.0,
    geom_norm: bool = False,
) -> Tuple[np.ndarray, float]:
    """Strictly causal overlap-discard streaming inference."""
    model.eval()
    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    chunk_len = int(round(chunk_sec * rec.fs))
    overlap_len = int(round(overlap_sec * rec.fs))
    n = x_full.shape[1]
    preds = []

    t0 = time.perf_counter()
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        ctx_start = max(0, start - overlap_len)
        p_ctx, _ = model(x_full[:, ctx_start:end])
        p_out = p_ctx[:, start - ctx_start :]
        preds.append(p_out.squeeze(0).cpu().numpy())
    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / n) * 1000.0
    pred_arr = np.concatenate(preds, axis=0)
    if geom_norm:
        pred_arr = from_canonical_angle(pred_arr, rec.dist_screen)
    return pred_arr, ms_per_frame


def predict_stream_online_tta(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    tta_mode: str = "full",
    source_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    chunk_sec: float = 4.0,
    overlap_sec: float = 4.0,
    tta_lr: float = 5e-4,
    tta_steps: int = 1,
    anchor_weight: float = 0.05,
    pullback_alpha: float = 0.02,
    geom_norm: bool = False,
) -> Tuple[np.ndarray, float]:
    """Regression-Oriented Strictly Causal Online TTA (Source-Free, Zero Test Labels).

    At each 4s streaming micro-chunk:
      1. Predicts current chunk FIRST using current adapted weights (strict causality).
      2. Updates lightweight Norm/Gate/Drift-proj/Bias parameters using:
           - Causal Feature Moment Alignment (test running mean/std -> cached source stats)
           - Slow Drift Perturbation Consistency
           - Fixation Smoothness + Drift Smoothness
           - CoTTA-style Source Weight Anchor & gentle EMA pullback (anti-forgetting)
    """
    if tta_mode in ("none", "stat"):
        return predict_stream_zeroshot(
            model, rec, device, chunk_sec=chunk_sec, overlap_sec=overlap_sec, geom_norm=geom_norm
        )

    adapted = copy.deepcopy(model).to(device)
    adapted.eval()

    tta_params = adapted.get_tta_parameters()
    for p in adapted.parameters():
        p.requires_grad = False
    for p in tta_params:
        p.requires_grad = True

    source_anchor = [p.detach().clone() for p in tta_params]
    optimizer = torch.optim.Adam(tta_params, lr=tta_lr)

    src_mean, src_std = source_stats if source_stats is not None else (None, None)
    run_mean: Optional[torch.Tensor] = src_mean.clone() if src_mean is not None else None
    run_var: Optional[torch.Tensor] = (src_std ** 2).clone() if src_std is not None else None

    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    chunk_len = int(round(chunk_sec * rec.fs))
    overlap_len = int(round(overlap_sec * rec.fs))
    n = x_full.shape[1]
    preds = []

    t0 = time.perf_counter()
    for step_idx, start in enumerate(range(0, n, chunk_len)):
        end = min(n, start + chunk_len)
        ctx_start = max(0, start - overlap_len)
        x_ctx = x_full[:, ctx_start:end]

        # 1. Strictly causal prediction BEFORE adapting on this chunk
        with torch.no_grad():
            p_ctx, _ = adapted(x_ctx)
            preds.append(p_ctx[:, start - ctx_start :].squeeze(0).cpu().numpy())

        # 2. Unsupervised Causal Online TTA update for future chunks
        x_chunk = x_full[:, start:end]
        if x_chunk.shape[1] < 16:
            continue

        # Velocity-based low-artifact mask (excludes extreme blink/saccade spikes from moment stats)
        if x_chunk.shape[-1] >= 6:
            vel_mag = torch.norm(x_chunk[:, :, 4:6], dim=-1)  # (1, L)
        elif x_chunk.shape[-1] >= 4:
            vel_mag = torch.norm(x_chunk[:, :, 2:4], dim=-1)
        else:
            vel_mag = torch.zeros(1, x_chunk.shape[1], device=device)

        calm_mask = vel_mag[0] < 1.2
        if calm_mask.sum() < 8:
            calm_mask = torch.ones_like(calm_mask, dtype=torch.bool)

        for _ in range(tta_steps):
            optimizer.zero_grad()

            L = x_chunk.shape[1]
            t_lin = torch.linspace(0.0, 1.0, L, device=device).view(1, L, 1)
            pert = torch.randn(1, 1, 2, device=device) * 0.15 + torch.randn(1, 1, 2, device=device) * 0.15 * t_lin
            x_pert = x_chunk.clone()
            x_pert[:, :, 0:2] = x_pert[:, :, 0:2] + pert
            if x_chunk.shape[-1] >= 4:
                x_pert[:, :, 2:4] = x_pert[:, :, 2:4] + 0.35 * pert

            p_orig, aux_orig = adapted(x_chunk)
            p_pert, _ = adapted(x_pert)

            # (a) Drift perturbation consistency
            loss_cons = F.smooth_l1_loss(p_pert, p_orig.detach(), beta=0.5)

            # (b) Source-Free Causal Feature Moment Alignment (no scale collapse!)
            loss_moment = torch.tensor(0.0, device=device)
            if src_mean is not None and "feat" in aux_orig:
                feat_calm = aux_orig["feat"][0][calm_mask]  # (M, D)
                cur_mean = feat_calm.mean(dim=0)
                cur_var = feat_calm.var(dim=0, unbiased=False) + 1e-5
                # Causal EMA blend with past running moments (variable step for fast cold-start)
                mom_alpha = max(1.0 / (step_idx + 2.0), 0.15)
                est_mean = (1.0 - mom_alpha) * run_mean.detach() + mom_alpha * cur_mean
                est_var = (1.0 - mom_alpha) * run_var.detach() + mom_alpha * cur_var
                loss_moment = F.smooth_l1_loss(est_mean, src_mean, beta=0.2) + F.smooth_l1_loss(
                    torch.sqrt(est_var), src_std, beta=0.2
                )

            # (c) Fixation local smoothness
            fix_mask = (vel_mag[:, 1:] < 0.8).float().unsqueeze(-1)
            loss_smooth = torch.mean(fix_mask * ((p_orig[:, 1:] - p_orig[:, :-1]) ** 2))

            # (d) Anti-forgetting anchor toward source weights
            loss_anchor = sum(torch.mean((p - p0) ** 2) for p, p0 in zip(tta_params, source_anchor))

            loss_tta = 0.5 * loss_moment + 0.5 * loss_cons + 0.05 * loss_smooth + anchor_weight * loss_anchor
            if "drift_hat" in aux_orig:
                dh = aux_orig["drift_hat"]
                loss_tta = loss_tta + 0.1 * torch.mean((dh[:, 1:] - dh[:, :-1]) ** 2)

            loss_tta.backward()
            torch.nn.utils.clip_grad_norm_(tta_params, max_norm=1.0)
            optimizer.step()

            # Update causal running moments & CoTTA-style gentle pullback toward source anchor
            with torch.no_grad():
                if src_mean is not None and "feat" in aux_orig:
                    mom_alpha = max(1.0 / (step_idx + 2.0), 0.15)
                    run_mean = (1.0 - mom_alpha) * run_mean + mom_alpha * cur_mean.detach()
                    run_var = (1.0 - mom_alpha) * run_var + mom_alpha * cur_var.detach()
                if pullback_alpha > 0.0:
                    for p, p0 in zip(tta_params, source_anchor):
                        p.data.mul_(1.0 - pullback_alpha).add_(p0.data, alpha=pullback_alpha)

    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / n) * 1000.0
    pred_arr = np.concatenate(preds, axis=0)
    if geom_norm:
        pred_arr = from_canonical_angle(pred_arr, rec.dist_screen)
    return pred_arr, ms_per_frame


def _with_canonical_targets(records: List[SubjectRecord]) -> List[SubjectRecord]:
    out = []
    for r in records:
        out.append(
            SubjectRecord(
                subject_id=r.subject_id,
                features=r.features,
                targets=to_canonical_angle(r.targets, r.dist_screen),
                control_signal=r.control_signal,
                steady_mask=r.steady_mask,
                fs=r.fs,
                pd=r.pd,
                dist_screen=r.dist_screen,
            )
        )
    return out


def train_one_fold(
    args: argparse.Namespace,
    train_records: List[SubjectRecord],
    val_records: List[SubjectRecord],
    device: torch.device,
) -> nn.Module:
    in_channels = train_records[0].features.shape[-1]
    model = build_model(args, in_channels).to(device)
    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    ds_records = _with_canonical_targets(train_records) if args.geom_norm else train_records
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=True,
        mask_aug=not args.no_mask_aug,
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
        for xb, yb, _, drift_b, steady_b in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            drift_b = drift_b.to(device)
            steady_b = steady_b.to(device)

            optimizer.zero_grad()
            pred, aux = model(xb)
            loss = compute_loss(pred, yb, aux, drift_b, steady_b)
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
            vp, _ = predict_stream_zeroshot(eval_model, vr, device, geom_norm=args.geom_norm)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="EOG Continuous Gaze Estimation - LOSO & Causal Online TTA")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Dataset_Stationary or Dataset_NonStationary")
    parser.add_argument("--model", type=str, default="fs_mamba_v2", choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2"])
    parser.add_argument("--tta_mode", type=str, default="full", choices=["none", "stat", "full"])
    parser.add_argument("--geom_norm", action="store_true", help="Normalize gaze targets using Dist_screen")
    parser.add_argument("--no_mask_aug", action="store_true", help="Disable physics-aware perturbation masks during training (for ablation)")
    parser.add_argument("--ema_decay", type=float, default=0.985, help="EMA weight smoothing decay (0 to disable)")
    parser.add_argument("--num_val", type=int, default=1, help="Number of held-out training subjects for validation")
    parser.add_argument("--use_head_pose", action="store_true", help="Include Head_Pose features (for Dataset_NonStationary)")
    parser.add_argument("--no_blink_suppress", action="store_true", help="Disable zero-delay soft blink compression (for ablation)")
    parser.add_argument("--rt_ms", type=float, default=250.0, help="Physiological reaction-time transition window (ms)")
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
    parser.add_argument("--tta_lr", type=float, default=5e-4)
    parser.add_argument("--tta_steps", type=int, default=1)
    parser.add_argument("--tta_chunk_sec", type=float, default=4.0, help="Streaming micro-chunk length (s) for online TTA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true", help="Force pure PyTorch Mamba even if mamba-ssm is installed")
    parser.add_argument("--save_dir", type=str, default="results")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    os.makedirs(args.save_dir, exist_ok=True)

    use_online_scale = args.tta_mode in ("stat", "full")
    blink_suppress = not args.no_blink_suppress
    mask_aug = not args.no_mask_aug
    print(
        f"Loading subjects from {args.data_root} (downsample={args.downsample}, "
        f"online_scale={use_online_scale}, blink_suppress={blink_suppress}, "
        f"mask_aug={mask_aug}, geom_norm={args.geom_norm}, ema_decay={args.ema_decay})...",
        flush=True,
    )
    records = load_all_subjects(
        data_root=args.data_root,
        downsample=args.downsample,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        online_scale_norm=use_online_scale,
        blink_suppress=blink_suppress,
        rt_ms=args.rt_ms,
    )
    subject_ids = list(records.keys())
    in_ch = records[subject_ids[0]].features.shape[-1]

    probe = build_model(args, in_ch).to(device)
    n_params = sum(p.numel() for p in probe.parameters())
    print(
        f"Device={device} | Model={args.model} | Backend={probe.backend_name} "
        f"| Params={n_params:,} | TTA={args.tta_mode} | Subjects={len(subject_ids)}",
        flush=True,
    )
    del probe

    rows = []
    geom_tag = "_geom" if args.geom_norm else ""
    mask_tag = "_nomask" if args.no_mask_aug else ""
    csv_path = os.path.join(args.save_dir, f"loso_{args.model}_tta-{args.tta_mode}{geom_tag}{mask_tag}.csv")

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
        model = train_one_fold(args=args, train_records=train_recs, val_records=val_recs, device=device)

        ckpt_path = os.path.join(args.save_dir, f"{args.model}_fold-{test_sid}.pt")
        torch.save(model.state_dict(), ckpt_path)

        # Cache lightweight Source-Free feature moments on training subjects ONLY
        source_stats = (
            collect_source_feature_stats(model, train_recs, device) if args.tta_mode == "full" else None
        )

        pred, ms_per_frame = predict_stream_online_tta(
            model=model,
            rec=records[test_sid],
            device=device,
            tta_mode=args.tta_mode,
            source_stats=source_stats,
            chunk_sec=args.tta_chunk_sec,
            tta_lr=args.tta_lr,
            tta_steps=args.tta_steps,
            geom_norm=args.geom_norm,
        )
        metrics = compute_metrics(
            pred,
            records[test_sid].targets,
            records[test_sid].control_signal,
            records[test_sid].steady_mask,
        )
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)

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

    df = pd.DataFrame(rows)
    print("\n==================== LOSO Summary (Mean ± Std) ====================", flush=True)
    for col in [
        "steady_h_mae", "steady_h_rmse", "steady_h_cc", "steady_h_r2",
        "steady_v_mae", "steady_v_rmse", "steady_v_cc", "steady_v_r2",
        "steady_2d_mae", "steady_2d_rmse", "steady_2d_r2",
        "seg1_2d_rmse", "seg2_2d_rmse", "seg3_2d_rmse", "seg4_2d_rmse",
        "nonblink_h_rmse", "nonblink_v_rmse",
        "all_h_rmse", "all_v_rmse",
        "all_2d_mae", "all_2d_rmse", "all_2d_r2", "ms_per_frame",
    ]:
        print(f"  {col:18s}: {df[col].mean():.3f} ± {df[col].std(ddof=0):.3f}", flush=True)
    print(f"Saved results to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
