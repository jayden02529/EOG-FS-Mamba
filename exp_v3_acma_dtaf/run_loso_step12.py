"""Standalone LOSO runner for Step 1 (ACMA) & Step 2 (DTAF DSO-MoE) ablations.

Defaults match the sealed FS-Mamba v2 anchor protocol exactly:
  - frontend=dso_asym_8ch, scale_mode=adaptive, tta_mode=stat, full_stream=True
  - gaze_loss=euc_mix, cs3_weight=0.5, late_transition_weight=0.3, rot_deg=0.0
  - ema_decay=0.985, win_sec=8.0, stride_sec=2.0, epochs=25, lr=1e-3

Usage on Colab (from repo root):
  # Step 1 only (ACMA causal coherence):
  python -m exp_v3_acma_dtaf.run_loso_step12 --data_root <Dataset_Stationary> \
      --use_acma_coherence --save_dir results_v3_acma_dtaf/step1_acma_s42

  # Step 2 only (DTAF physical DSO-MoE router):
  python -m exp_v3_acma_dtaf.run_loso_step12 --data_root <Dataset_Stationary> \
      --use_dso_moe --save_dir results_v3_acma_dtaf/step2_dsomoe_s42

  # Step 1 + Step 2 joint:
  python -m exp_v3_acma_dtaf.run_loso_step12 --data_root <Dataset_Stationary> \
      --use_acma_coherence --use_dso_moe --save_dir results_v3_acma_dtaf/step12_joint_s42
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import (
    EOGWindowDataset,
    SubjectRecord,
    compute_late_transition_mask,
    load_all_subjects,
)
from exp_v3_acma_dtaf.modules import FSMambaV2Step12, router_balance_loss
from train_loso import (
    compute_loss,
    compute_metrics,
    predict_stream_zeroshot,
    set_seed,
    update_ema,
)


def _with_hp_dc_targets(records: List[SubjectRecord]) -> List[SubjectRecord]:
    out: List[SubjectRecord] = []
    for r in records:
        if r.head_pose_dc is not None:
            out.append(replace(r, targets=(r.targets + r.head_pose_dc).astype(np.float32)))
        else:
            out.append(r)
    return out


def train_one_fold(
    args: argparse.Namespace,
    train_records: List[SubjectRecord],
    val_records: List[SubjectRecord],
    device: torch.device,
) -> FSMambaV2Step12:
    in_ch = train_records[0].features.shape[-1]
    hp_slice = train_records[0].head_pose_slice if args.use_head_pose and args.hp_fusion == "dual_stream" else None
    model = FSMambaV2Step12(
        in_channels=in_ch,
        d_model=args.d_model,
        n_slow_layers=args.n_layers,
        d_state=args.d_state,
        dropout=args.dropout,
        force_pytorch=args.force_pytorch,
        drift_subtraction=True,
        vel_slice=train_records[0].vel_slice,
        head_pose_slice=hp_slice,
        use_acma_coherence=args.use_acma_coherence,
        acma_embed_order=args.acma_embed_order,
        acma_win_frames=args.acma_win_frames,
        use_dso_moe=args.use_dso_moe,
        moe_temperature=args.moe_temperature,
    ).to(device)

    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    late_masks = [compute_late_transition_mask(r.targets, r.fs, args.rt_ms) for r in train_records]
    ds_records = _with_hp_dc_targets(train_records)
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=True,
        mask_aug=not args.no_mask_aug,
        rot_deg=args.rot_deg,
        late_transition_masks=late_masks,
        gain_aug=0.0,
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
        for xb, yb, cs_b, drift_b, steady_b, late_b in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            cs_b = cs_b.to(device)
            drift_b = drift_b.to(device)
            steady_b = steady_b.to(device)
            late_b = late_b.to(device)

            optimizer.zero_grad()
            pred, aux = model(xb)
            loss = compute_loss(
                pred,
                yb,
                aux,
                drift_b,
                steady_b,
                lambda_drift=args.lambda_drift,
                late_transition_mask=late_b,
                late_transition_weight=args.late_transition_weight,
                control_signal=cs_b,
                cs3_weight=args.cs3_weight,
                gaze_loss=args.gaze_loss,
            )
            if args.use_dso_moe and args.lambda_router_bal > 0.0 and "dso_router_h" in aux:
                loss = loss + args.lambda_router_bal * router_balance_loss(
                    aux["dso_router_h"], aux["dso_router_v"]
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
            vp, _ = predict_stream_zeroshot(eval_model, vr, device, full_stream=True)
            val_ms.append(compute_metrics(vp, vr.targets, vr.control_signal, vr.steady_mask))

        mean_h = float(np.mean([m["steady_h_rmse"] for m in val_ms]))
        mean_v = float(np.mean([m["steady_v_rmse"] for m in val_ms]))
        mean_2d = float(np.mean([m["steady_2d_rmse"] for m in val_ms]))

        if mean_2d < best_val_rmse:
            best_val_rmse = mean_2d
            best_state = copy.deepcopy(eval_model.state_dict())

        print(
            f"    Epoch {epoch:02d}/{args.epochs:02d} ({time.perf_counter() - t_ep:.1f}s) "
            f"| loss={total_loss / max(1, len(train_ds)):.4f} "
            f"| val({val_names}) Steady H={mean_h:.2f}° V={mean_v:.2f}° (2D={mean_2d:.2f}°)",
            flush=True,
        )

    final_model = ema_model if use_ema else model
    final_model.load_state_dict(best_state)
    return final_model


@torch.no_grad()
def inspect_test_aux(model: FSMambaV2Step12, rec: SubjectRecord, device: torch.device) -> dict:
    """Extract full-stream ACMA coherence & DSO router weights for visualization."""
    model.eval()
    x_full = torch.from_numpy(rec.features).unsqueeze(0).to(device)
    _, aux = model(x_full)
    saved = {}
    for key in ("acma_coherence", "dso_router_h", "dso_router_v"):
        if key in aux:
            saved[key] = aux[key].squeeze(0).cpu().numpy()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone LOSO runner for Step 1 (ACMA) & Step 2 (DSO-MoE)")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    # Step 1 & Step 2 toggles
    parser.add_argument("--use_acma_coherence", action="store_true", help="Enable Step 1 causal delay-PCA r_t")
    parser.add_argument("--acma_embed_order", type=int, default=3)
    parser.add_argument("--acma_win_frames", type=int, default=20)
    parser.add_argument("--use_dso_moe", action="store_true", help="Enable Step 2 physical DSO-MoE scale router")
    parser.add_argument("--moe_temperature", type=float, default=1.0)
    parser.add_argument("--lambda_router_bal", type=float, default=0.005)
    # Sealed anchor protocol defaults
    parser.add_argument("--use_head_pose", action="store_true")
    parser.add_argument("--head_pose_mode", type=str, default="causal_decoupled")
    parser.add_argument("--hp_fusion", type=str, default="early", choices=["early", "dual_stream"])
    parser.add_argument("--no_mask_aug", action="store_true")
    parser.add_argument("--rot_deg", type=float, default=0.0)
    parser.add_argument("--gaze_loss", type=str, default="euc_mix")
    parser.add_argument("--cs3_weight", type=float, default=0.5)
    parser.add_argument("--late_transition_weight", type=float, default=0.3)
    parser.add_argument("--lambda_drift", type=float, default=0.1)
    parser.add_argument("--ema_decay", type=float, default=0.985)
    parser.add_argument("--rt_ms", type=float, default=250.0)
    parser.add_argument("--win_sec", type=float, default=8.0)
    parser.add_argument("--stride_sec", type=float, default=2.0)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()

    save_dir = Path(args.save_dir).resolve()
    if "results_final_summary" in save_dir.parts:
        raise ValueError("Refusing to write inside sealed results_final_summary directory.")
    save_dir.mkdir(parents=True, exist_ok=True)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_name)
    args.force_pytorch = args.force_pytorch or device.type != "cuda"
    set_seed(args.seed)

    hp_mode = args.head_pose_mode if args.use_head_pose else "raw"
    records = load_all_subjects(
        data_root=args.data_root,
        downsample=4,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        blink_suppress=True,
        rt_ms=args.rt_ms,
        frontend="dso_asym_8ch",
        scale_mode="adaptive",
        head_pose_mode=hp_mode,
    )
    subject_ids = list(records)
    in_ch = records[subject_ids[0]].features.shape[-1]
    vel_slice = records[subject_ids[0]].vel_slice
    hp_slice = records[subject_ids[0]].head_pose_slice if args.use_head_pose and args.hp_fusion == "dual_stream" else None

    probe = FSMambaV2Step12(
        in_channels=in_ch,
        d_model=args.d_model,
        n_slow_layers=args.n_layers,
        d_state=args.d_state,
        dropout=args.dropout,
        force_pytorch=args.force_pytorch,
        vel_slice=vel_slice,
        head_pose_slice=hp_slice,
        use_acma_coherence=args.use_acma_coherence,
        acma_embed_order=args.acma_embed_order,
        acma_win_frames=args.acma_win_frames,
        use_dso_moe=args.use_dso_moe,
        moe_temperature=args.moe_temperature,
    )
    n_params = sum(p.numel() for p in probe.parameters())
    print(
        f"Device={device} | Backend={probe.backend_name} | Params={n_params:,} "
        f"| ACMA={args.use_acma_coherence} | DSO-MoE={args.use_dso_moe} | Subjects={len(subject_ids)}",
        flush=True,
    )
    del probe

    rows = []
    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        val_sids = [rem[fold_idx % len(rem)]]
        train_sids = [s for s in rem if s not in val_sids]

        print(f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | Val={val_sids[0]} | Train={len(train_sids)}", flush=True)
        fold_seed = (args.seed + fold_idx) % 2**32
        set_seed(fold_seed)

        model = train_one_fold(args, [records[s] for s in train_sids], [records[s] for s in val_sids], device)
        torch.save(model.state_dict(), save_dir / f"step12_fold-{test_sid}.pt")

        test_rec = records[test_sid]
        pred, ms_per_frame = predict_stream_zeroshot(model, test_rec, device, full_stream=True)
        metrics = compute_metrics(pred, test_rec.targets, test_rec.control_signal, test_rec.steady_mask)
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)

        aux_np = inspect_test_aux(model, test_rec, device)
        np.savez_compressed(
            save_dir / f"step12_fold-{test_sid}_predictions.npz",
            pred=pred,
            target=test_rec.targets,
            control_signal=test_rec.control_signal,
            steady_mask=test_rec.steady_mask,
            fs=test_rec.fs,
            **aux_np,
        )
        print(
            f"  --> Test {test_sid} Steady | H={metrics['steady_h_rmse']:.2f}° V={metrics['steady_v_rmse']:.2f}° "
            f"2D={metrics['steady_2d_rmse']:.2f}° (R2={metrics['steady_2d_r2']:.3f}) | {ms_per_frame:.4f} ms/f",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(save_dir / "loso_step12_metrics.csv", index=False)

    df = pd.DataFrame(rows)
    summary = {
        "config": vars(args),
        "params": n_params,
        "steady_2d_rmse_mean": float(df["steady_2d_rmse"].mean()),
        "steady_2d_rmse_std": float(df["steady_2d_rmse"].std(ddof=0)),
        "steady_h_rmse_mean": float(df["steady_h_rmse"].mean()),
        "steady_v_rmse_mean": float(df["steady_v_rmse"].mean()),
        "steady_2d_r2_mean": float(df["steady_2d_r2"].mean()),
        "ms_per_frame_mean": float(df["ms_per_frame"].mean()),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    anchor = 7.004 if args.use_head_pose else 6.963
    delta = summary["steady_2d_rmse_mean"] - anchor
    print("\n==================== Step 1-2 LOSO Summary ====================", flush=True)
    print(f"  Steady 2D RMSE : {summary['steady_2d_rmse_mean']:.3f} ± {summary['steady_2d_rmse_std']:.3f}° (vs anchor {anchor:.3f}°, Δ={delta:+.3f}°)", flush=True)
    print(f"  Steady H / V   : {summary['steady_h_rmse_mean']:.3f}° / {summary['steady_v_rmse_mean']:.3f}° | R²={summary['steady_2d_r2_mean']:.3f}", flush=True)
    print(f"  Saved to       : {save_dir}", flush=True)


if __name__ == "__main__":
    main()
