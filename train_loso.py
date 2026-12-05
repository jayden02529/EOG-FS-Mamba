"""Leave-One-Subject-Out (LOSO) training and Online Causal TTA evaluation for EOG gaze estimation.

Example usage:
  # Module 2 ablation: FS-Mamba v2 + viewing-distance geometry norm + EMA + Online TTA
  python -u train_loso.py --data_root /content/data/Dataset_Stationary \
      --model fs_mamba_v2 --geom_norm --tta_mode full --save_dir /content/results_m2
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from typing import Dict, List, Tuple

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


REF_DIST_M = 0.60  # Canonical reference eye-to-screen distance (60 cm)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_canonical_angle(deg: np.ndarray, dist_m: float, ref_dist_m: float = REF_DIST_M) -> np.ndarray:
    """Map gaze angle (deg) at subject's eye-screen distance `dist_m` to canonical `ref_dist_m`."""
    rad = np.deg2rad(np.clip(deg, -80.0, 80.0))
    return np.rad2deg(np.arctan(np.tan(rad) * (dist_m / ref_dist_m))).astype(np.float32)


def from_canonical_angle(deg: np.ndarray, dist_m: float, ref_dist_m: float = REF_DIST_M) -> np.ndarray:
    """Inverse map canonical angle (deg) at `ref_dist_m` back to subject's real `dist_m`."""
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
    """Exponential moving average weight update for stable cross-subject generalization."""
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
    w = steady_mask + (1.0 - steady_mask) * transition_weight  # (B, L)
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
        # Enforce low-frequency smoothness on predicted residual drift
        loss_drift_smooth = torch.mean((drift_hat[:, 1:] - drift_hat[:, :-1]) ** 2)
        if "raw_gaze" in aux:
            # FS-Mamba v2: drift_hat is in angle space, regularize magnitude + smoothness
            loss_drift_mag = torch.mean(drift_hat ** 2) * 0.01
            loss = loss + lambda_drift * (loss_drift_mag + 5.0 * loss_drift_smooth)
        else:
            # FS-Mamba v1: auxiliary drift head supervises normalized synthetic drift
            loss_drift_sup = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2)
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
    """Compute Horizontal, Vertical, and 2D MAE/RMSE/CC/R² across All, Non-blink, and Steady."""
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

        h_r2 = _r2_score(p[:, 0:1], t[:, 0:1])
        v_r2 = _r2_score(p[:, 1:2], t[:, 1:2])
        r2_2d = _r2_score(p, t)

        out[f"{tag}_h_mae"] = h_mae
        out[f"{tag}_h_rmse"] = h_rmse
        out[f"{tag}_h_cc"] = h_cc
        out[f"{tag}_h_r2"] = h_r2
        out[f"{tag}_v_mae"] = v_mae
        out[f"{tag}_v_rmse"] = v_rmse
        out[f"{tag}_v_cc"] = v_cc
        out[f"{tag}_v_r2"] = v_r2
        out[f"{tag}_2d_mae"] = euc_mae
        out[f"{tag}_2d_rmse"] = euc_rmse
        out[f"{tag}_2d_r2"] = r2_2d
    return out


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
    chunk_sec: float = 8.0,
    overlap_sec: float = 4.0,
    tta_lr: float = 5e-4,
    tta_steps: int = 1,
    anchor_weight: float = 0.05,
    geom_norm: bool = False,
) -> Tuple[np.ndarray, float]:
    """Strictly causal Online Test-Time Adaptation (Source-Free, Zero Test Labels)."""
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

    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    chunk_len = int(round(chunk_sec * rec.fs))
    overlap_len = int(round(overlap_sec * rec.fs))
    n = x_full.shape[1]
    preds = []

    t0 = time.perf_counter()
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        ctx_start = max(0, start - overlap_len)
        x_ctx = x_full[:, ctx_start:end]

        # 1. Strictly causal prediction BEFORE adapting on this chunk
        with torch.no_grad():
            p_ctx, _ = adapted(x_ctx)
            preds.append(p_ctx[:, start - ctx_start :].squeeze(0).cpu().numpy())

        # 2. Unsupervised Online TTA update for future chunks
        x_chunk = x_full[:, start:end]
        if x_chunk.shape[1] < 16:
            continue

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

            loss_cons = F.smooth_l1_loss(p_pert, p_orig.detach(), beta=0.5)

            if x_chunk.shape[-1] >= 6:
                vel_mag = torch.norm(x_chunk[:, :, 4:6], dim=-1)
            elif x_chunk.shape[-1] >= 4:
                vel_mag = torch.norm(x_chunk[:, :, 2:4], dim=-1)
            else:
                vel_mag = torch.zeros_like(p_orig[:, :, 0])
            fix_mask = (vel_mag[:, 1:] < 0.8).float().unsqueeze(-1)
            loss_smooth = torch.mean(fix_mask * ((p_orig[:, 1:] - p_orig[:, :-1]) ** 2))

            loss_anchor = sum(torch.mean((p - p0) ** 2) for p, p0 in zip(tta_params, source_anchor))

            loss_tta = loss_cons + 0.1 * loss_smooth + anchor_weight * loss_anchor
            if "drift_hat" in aux_orig:
                dh = aux_orig["drift_hat"]
                loss_tta = loss_tta + 0.1 * torch.mean((dh[:, 1:] - dh[:, :-1]) ** 2)

            loss_tta.backward()
            torch.nn.utils.clip_grad_norm_(tta_params, max_norm=1.0)
            optimizer.step()

    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / n) * 1000.0
    pred_arr = np.concatenate(preds, axis=0)
    if geom_norm:
        pred_arr = from_canonical_angle(pred_arr, rec.dist_screen)
    return pred_arr, ms_per_frame


def _with_canonical_targets(records: List[SubjectRecord]) -> List[SubjectRecord]:
    """Create shallow copies with targets mapped to canonical REF_DIST_M for geometry-normalized training."""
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

        # Evaluate EMA model (or raw model) across held-out training validation subject(s)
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
    parser = argparse.ArgumentParser(description="EOG Continuous Gaze Estimation - LOSO & Online Causal TTA")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Dataset_Stationary or Dataset_NonStationary")
    parser.add_argument("--model", type=str, default="fs_mamba_v2", choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2"])
    parser.add_argument("--tta_mode", type=str, default="full", choices=["none", "stat", "full"])
    parser.add_argument("--geom_norm", action="store_true", help="Normalize gaze targets using known eye-screen distance (Dist_screen)")
    parser.add_argument("--ema_decay", type=float, default=0.99, help="EMA weight smoothing decay (0 to disable)")
    parser.add_argument("--num_val", type=int, default=2, help="Number of held-out training subjects for validation (1 or 2)")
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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tta_lr", type=float, default=5e-4)
    parser.add_argument("--tta_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true", help="Force pure PyTorch Mamba even if mamba-ssm is installed")
    parser.add_argument("--save_dir", type=str, default="results")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    os.makedirs(args.save_dir, exist_ok=True)

    use_online_scale = args.tta_mode in ("stat", "full")
    blink_suppress = not args.no_blink_suppress
    print(
        f"Loading subjects from {args.data_root} (downsample={args.downsample}, "
        f"online_scale={use_online_scale}, blink_suppress={blink_suppress}, "
        f"geom_norm={args.geom_norm}, ema_decay={args.ema_decay}, rt_ms={args.rt_ms})...",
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
    csv_path = os.path.join(args.save_dir, f"loso_{args.model}_tta-{args.tta_mode}{geom_tag}.csv")

    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        n_val = max(1, min(args.num_val, len(rem) - 1))
        val_sids = [rem[(fold_idx + k) % len(rem)] for k in range(n_val)]
        train_sids = [s for s in rem if s not in val_sids]

        print(
            f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | Val={'+'.join(val_sids)} | Train={len(train_sids)} subjects",
            flush=True,
        )
        model = train_one_fold(
            args=args,
            train_records=[records[s] for s in train_sids],
            val_records=[records[s] for s in val_sids],
            device=device,
        )

        ckpt_path = os.path.join(args.save_dir, f"{args.model}_fold-{test_sid}.pt")
        torch.save(model.state_dict(), ckpt_path)

        pred, ms_per_frame = predict_stream_online_tta(
            model=model,
            rec=records[test_sid],
            device=device,
            tta_mode=args.tta_mode,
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
            f"  --> Test {test_sid} (Steady)   | H_MAE={metrics['steady_h_mae']:.2f}° H_RMSE={metrics['steady_h_rmse']:.2f}° "
            f"(CC={metrics['steady_h_cc']:.3f}, R2={metrics['steady_h_r2']:.3f}) "
            f"| V_MAE={metrics['steady_v_mae']:.2f}° V_RMSE={metrics['steady_v_rmse']:.2f}° "
            f"(CC={metrics['steady_v_cc']:.3f}, R2={metrics['steady_v_r2']:.3f}) "
            f"| 2D_RMSE={metrics['steady_2d_rmse']:.2f}° (R2={metrics['steady_2d_r2']:.3f})",
            flush=True,
        )
        print(
            f"  --> Test {test_sid} (All)      | H_RMSE={metrics['all_h_rmse']:.2f}° V_RMSE={metrics['all_v_rmse']:.2f}° "
            f"| 2D_RMSE={metrics['all_2d_rmse']:.2f}° (R2={metrics['all_2d_r2']:.3f}) | {ms_per_frame:.3f} ms/frame",
            flush=True,
        )

        pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print("\n==================== LOSO Summary (Mean ± Std) ====================", flush=True)
    for col in [
        "steady_h_mae", "steady_h_rmse", "steady_h_cc", "steady_h_r2",
        "steady_v_mae", "steady_v_rmse", "steady_v_cc", "steady_v_r2",
        "steady_2d_mae", "steady_2d_rmse", "steady_2d_r2",
        "nonblink_h_mae", "nonblink_h_rmse",
        "nonblink_v_mae", "nonblink_v_rmse",
        "all_h_rmse", "all_v_rmse",
        "all_2d_mae", "all_2d_rmse", "all_2d_r2", "ms_per_frame",
    ]:
        print(f"  {col:18s}: {df[col].mean():.3f} ± {df[col].std(ddof=0):.3f}", flush=True)
    print(f"Saved results to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
