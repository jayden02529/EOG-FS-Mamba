"""Leave-One-Subject-Out (LOSO) training and Online Causal TTA evaluation for EOG gaze estimation.

Example usage:
  python train_loso.py --data_root /content/data/Dataset_Stationary --model fs_mamba_v1 --tta_mode full
  python train_loso.py --data_root /Volumes/拯救者/EOG/Dataset_Stationary --model mamba_v0 --tta_mode none --epochs 15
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
from models.mamba_v0 import MambaV0


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    raise ValueError(f"Unknown model: {args.model}")


def compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    syn_drift: torch.Tensor,
    lambda_vel: float = 0.2,
    lambda_drift: float = 0.1,
) -> torch.Tensor:
    """Physics-consistent multi-objective loss:
    Smooth L1 gaze regression + first-order velocity consistency + explicit drift supervision.
    """
    loss_gaze = F.smooth_l1_loss(pred, target, beta=1.0)

    # First-order velocity consistency
    dp = pred[:, 1:] - pred[:, :-1]
    dt = target[:, 1:] - target[:, :-1]
    loss_vel = F.smooth_l1_loss(dp, dt, beta=0.5)

    loss = loss_gaze + lambda_vel * loss_vel

    if "drift_hat" in aux:
        drift_hat = aux["drift_hat"]
        # Supervise injected synthetic slow drift + enforce temporal smoothness on predicted drift
        loss_drift_sup = F.smooth_l1_loss(drift_hat, syn_drift, beta=0.2)
        loss_drift_smooth = torch.mean((drift_hat[:, 1:] - drift_hat[:, :-1]) ** 2)
        loss = loss + lambda_drift * (loss_drift_sup + 5.0 * loss_drift_smooth)

    return loss


def compute_metrics(pred: np.ndarray, target: np.ndarray, cs: np.ndarray) -> Dict[str, float]:
    """Compute Horizontal, Vertical, and 2D Euclidean MAE/RMSE/CC for both All and Non-blink."""
    out: Dict[str, float] = {}
    masks = {
        "all": np.ones(len(cs), dtype=bool),
        "nonblink": np.isin(cs, [1, 2]),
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
        out[f"{tag}_v_mae"] = v_mae
        out[f"{tag}_v_rmse"] = v_rmse
        out[f"{tag}_v_cc"] = v_cc
        out[f"{tag}_2d_mae"] = euc_mae
        out[f"{tag}_2d_rmse"] = euc_rmse
    return out


@torch.no_grad()
def predict_stream_zeroshot(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    chunk_sec: float = 16.0,
) -> Tuple[np.ndarray, float]:
    """Strictly causal inference over a full subject stream in non-overlapping chunks."""
    model.eval()
    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)  # (1, N, C)
    chunk_len = int(round(chunk_sec * rec.fs))
    n = x_full.shape[1]
    preds = []

    t0 = time.perf_counter()
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        p, _ = model(x_full[:, start:end])
        preds.append(p.squeeze(0).cpu().numpy())
    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / n) * 1000.0
    return np.concatenate(preds, axis=0), ms_per_frame


def predict_stream_online_tta(
    model: nn.Module,
    rec: SubjectRecord,
    device: torch.device,
    tta_mode: str = "full",
    chunk_sec: float = 8.0,
    tta_lr: float = 5e-4,
    tta_steps: int = 1,
    anchor_weight: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """Strictly causal Online Test-Time Adaptation (Source-Free, Zero Test Labels).

    At each streaming chunk:
      1. First predicts the current chunk using the current adapted model (strict causality).
      2. Then (for `tta_mode == 'full'`) adapts lightweight Norm/Gate/Adapter parameters
         using unsupervised drift-perturbation consistency + local smoothness + source anchoring.
    """
    if tta_mode in ("none", "stat"):
        # Note: `stat` mode applies causal online scale normalization in dataset loading.
        return predict_stream_zeroshot(model, rec, device, chunk_sec=chunk_sec)

    adapted = copy.deepcopy(model).to(device)
    adapted.eval()

    tta_params = adapted.get_tta_parameters()
    for p in adapted.parameters():
        p.requires_grad = False
    for p in tta_params:
        p.requires_grad = True

    # Snapshot source weights for anti-forgetting anchor regularization
    source_anchor = [p.detach().clone() for p in tta_params]
    optimizer = torch.optim.Adam(tta_params, lr=tta_lr)

    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    chunk_len = int(round(chunk_sec * rec.fs))
    n = x_full.shape[1]
    preds = []

    t0 = time.perf_counter()
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        x_chunk = x_full[:, start:end]

        # 1. Strictly causal prediction BEFORE adapting on this chunk
        with torch.no_grad():
            p_cur, _ = adapted(x_chunk)
            preds.append(p_cur.squeeze(0).cpu().numpy())

        # 2. Unsupervised Online TTA update for future chunks
        if x_chunk.shape[1] < 16:
            continue

        for _ in range(tta_steps):
            optimizer.zero_grad()

            # Synthetic slow drift perturbation consistency (invariance to baseline drift)
            L = x_chunk.shape[1]
            t_lin = torch.linspace(0.0, 1.0, L, device=device).view(1, L, 1)
            pert = torch.randn(1, 1, 2, device=device) * 0.15 + torch.randn(1, 1, 2, device=device) * 0.15 * t_lin
            x_pert = x_chunk.clone()
            x_pert[:, :, :2] = x_pert[:, :, :2] + pert

            p_orig, aux_orig = adapted(x_chunk)
            p_pert, _ = adapted(x_pert)

            # Consistency: gaze output must remain invariant under added slow baseline drift
            loss_cons = F.smooth_l1_loss(p_pert, p_orig.detach(), beta=0.5)

            # Local temporal smoothness on low-velocity (fixation) frames
            vel_mag = torch.norm(x_chunk[:, :, 2:4], dim=-1) if x_chunk.shape[-1] >= 4 else torch.zeros_like(p_orig[:, :, 0])
            fix_mask = (vel_mag[:, 1:] < 0.8).float().unsqueeze(-1)
            loss_smooth = torch.mean(fix_mask * ((p_orig[:, 1:] - p_orig[:, :-1]) ** 2))

            # Anti-forgetting anchor toward source weights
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
    return np.concatenate(preds, axis=0), ms_per_frame


def train_one_fold(
    args: argparse.Namespace,
    train_records: List[SubjectRecord],
    val_record: SubjectRecord,
    device: torch.device,
) -> nn.Module:
    in_channels = train_records[0].features.shape[-1]
    model = build_model(args, in_channels).to(device)

    train_ds = EOGWindowDataset(
        train_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb, _, drift_b in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            drift_b = drift_b.to(device)

            optimizer.zero_grad()
            pred, aux = model(xb)
            loss = compute_loss(pred, yb, aux, drift_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
        scheduler.step()

        # Subject-level validation on held-out training subject (never touches test subject)
        val_pred, _ = predict_stream_zeroshot(model, val_record, device)
        val_metrics = compute_metrics(val_pred, val_record.targets, val_record.control_signal)
        val_rmse = val_metrics["all_2d_rmse"]

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            avg_loss = total_loss / max(1, len(train_ds))
            print(
                f"    Epoch {epoch:02d}/{args.epochs:02d} | train_loss={avg_loss:.4f} "
                f"| val({val_record.subject_id}) 2D_RMSE={val_rmse:.2f}°"
            )

    model.load_state_dict(best_state)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="EOG Continuous Gaze Estimation - LOSO & Online Causal TTA")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Dataset_Stationary or Dataset_NonStationary")
    parser.add_argument("--model", type=str, default="fs_mamba_v1", choices=["mamba_v0", "fs_mamba_v1"])
    parser.add_argument("--tta_mode", type=str, default="full", choices=["none", "stat", "full"])
    parser.add_argument("--use_head_pose", action="store_true", help="Include Head_Pose features (for Dataset_NonStationary)")
    parser.add_argument("--downsample", type=int, default=4, help="Downsample factor from 256 Hz (4 -> 64 Hz)")
    parser.add_argument("--win_sec", type=float, default=8.0, help="Training window length in seconds")
    parser.add_argument("--stride_sec", type=float, default=2.0, help="Training window stride in seconds")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=25)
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
    print(f"Loading subjects from {args.data_root} (downsample={args.downsample}, online_scale={use_online_scale})...")
    records = load_all_subjects(
        data_root=args.data_root,
        downsample=args.downsample,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        online_scale_norm=use_online_scale,
    )
    subject_ids = list(records.keys())
    in_ch = records[subject_ids[0]].features.shape[-1]

    # Log backend & parameter count once
    probe = build_model(args, in_ch).to(device)
    n_params = sum(p.numel() for p in probe.parameters())
    print(
        f"Device={device} | Model={args.model} | Backend={probe.backend_name} "
        f"| Params={n_params:,} | TTA={args.tta_mode} | Subjects={len(subject_ids)}"
    )
    del probe

    rows = []
    csv_path = os.path.join(args.save_dir, f"loso_{args.model}_tta-{args.tta_mode}.csv")

    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        val_sid = rem[fold_idx % len(rem)]
        train_sids = [s for s in rem if s != val_sid]

        print(f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | Val={val_sid} | Train={len(train_sids)} subjects")
        model = train_one_fold(
            args=args,
            train_records=[records[s] for s in train_sids],
            val_record=records[val_sid],
            device=device,
        )

        # Save fold checkpoint (Colab disconnect-safe)
        ckpt_path = os.path.join(args.save_dir, f"{args.model}_fold-{test_sid}.pt")
        torch.save(model.state_dict(), ckpt_path)

        pred, ms_per_frame = predict_stream_online_tta(
            model=model,
            rec=records[test_sid],
            device=device,
            tta_mode=args.tta_mode,
            tta_lr=args.tta_lr,
            tta_steps=args.tta_steps,
        )
        metrics = compute_metrics(pred, records[test_sid].targets, records[test_sid].control_signal)
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)

        print(
            f"  --> Test {test_sid} (All)      | H_MAE={metrics['all_h_mae']:.2f}° H_RMSE={metrics['all_h_rmse']:.2f}° "
            f"| V_MAE={metrics['all_v_mae']:.2f}° V_RMSE={metrics['all_v_rmse']:.2f}° "
            f"| 2D_MAE={metrics['all_2d_mae']:.2f}° | {ms_per_frame:.3f} ms/frame"
        )
        print(
            f"  --> Test {test_sid} (NonBlink) | H_MAE={metrics['nonblink_h_mae']:.2f}° H_RMSE={metrics['nonblink_h_rmse']:.2f}° "
            f"| V_MAE={metrics['nonblink_v_mae']:.2f}° V_RMSE={metrics['nonblink_v_rmse']:.2f}° "
            f"| 2D_MAE={metrics['nonblink_2d_mae']:.2f}°"
        )

        # Flush CSV after every fold
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print("\n==================== LOSO Summary (Mean ± Std) ====================")
    for col in [
        "all_h_mae", "all_h_rmse", "all_h_cc",
        "all_v_mae", "all_v_rmse", "all_v_cc",
        "all_2d_mae", "all_2d_rmse",
        "nonblink_h_mae", "nonblink_h_rmse",
        "nonblink_v_mae", "nonblink_v_rmse",
        "nonblink_2d_mae", "ms_per_frame",
    ]:
        print(f"  {col:18s}: {df[col].mean():.3f} ± {df[col].std(ddof=0):.3f}")
    print(f"Saved results to: {csv_path}")


if __name__ == "__main__":
    main()
