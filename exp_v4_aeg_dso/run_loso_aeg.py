"""Standalone LOSO runner for Experiment v4: AEG-DSO + sealed FS-Mamba v2.

Backend (`models.fs_mamba_v2.FSMambaV2`, 26,636 params) and training/evaluation
protocol are 100% identical to the sealed anchor (`6.963°` Stationary /
`7.004°` Non-Stationary). Only the causal DSO frontend state machine is
upgraded with zero-parameter H-only calm-excursion drift recovery.

Usage on Colab (from repo root):
  # Config A: H-only k_slip=1.5, boost_gain=5.0
  python -m exp_v4_aeg_dso.run_loso_aeg --data_root <Dataset_Stationary> \
      --k_slip 1.5 --boost_gain 5.0 --save_dir <Drive>/results_v4_aeg_dso/h_k1p5_b5_s42

  # Config B: H-only k_slip=1.5, boost_gain=8.0
  python -m exp_v4_aeg_dso.run_loso_aeg --data_root <Dataset_Stationary> \
      --k_slip 1.5 --boost_gain 8.0 --save_dir <Drive>/results_v4_aeg_dso/h_k1p5_b8_s42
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
)
from exp_v4_aeg_dso.aeg_dso import load_all_subjects_aeg
from models.baselines import BASELINE_MODELS
from train_loso import (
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
) -> torch.nn.Module:
    in_ch = train_records[0].features.shape[-1]
    hp_slice = train_records[0].head_pose_slice if args.use_head_pose and args.hp_fusion == "dual_stream" else None
    model = build_model(
        args,
        in_channels=in_ch,
        vel_slice=train_records[0].vel_slice,
        head_pose_slice=hp_slice,
    ).to(device)

    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    late_masks = [compute_late_transition_mask(r.targets, r.fs, args.rt_ms) for r in train_records]
    ds_records = _with_hp_dc_targets(train_records)
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=not args.no_augment,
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
                lambda_vel=args.lambda_vel,
                lambda_drift=args.lambda_drift,
                late_transition_mask=late_b,
                late_transition_weight=args.late_transition_weight,
                control_signal=cs_b,
                cs3_weight=args.cs3_weight,
                gaze_loss=args.gaze_loss,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone LOSO runner for AEG-DSO + arbitrary backbone")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default="fs_mamba_v2",
        choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2", "fs_mamba_v3", *BASELINE_MODELS],
    )
    # AEG-DSO parameters
    parser.add_argument("--k_slip", type=float, default=1.5)
    parser.add_argument("--boost_gain", type=float, default=5.0)
    parser.add_argument("--alpha_max", type=float, default=0.08)
    parser.add_argument("--apply_v", action="store_true", help="Also apply AEG to V-axis (default: H-only)")
    parser.add_argument("--scale_mode", type=str, default="adaptive")
    # Sealed anchor protocol defaults
    parser.add_argument("--use_head_pose", action="store_true")
    parser.add_argument("--head_pose_mode", type=str, default="causal_decoupled")
    parser.add_argument("--hp_fusion", type=str, default="early", choices=["early", "dual_stream"])
    parser.add_argument("--no_mask_aug", action="store_true")
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--no_drift_subtraction", action="store_true")
    parser.add_argument("--no_fast_branch", action="store_true")
    parser.add_argument("--no_vel_gate", action="store_true")
    parser.add_argument("--rot_deg", type=float, default=0.0)
    parser.add_argument("--gaze_loss", type=str, default="euc_mix")
    parser.add_argument("--cs3_weight", type=float, default=0.5)
    parser.add_argument("--late_transition_weight", type=float, default=0.3)
    parser.add_argument("--lambda_vel", type=float, default=0.15)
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
    parser.add_argument("--resume", action="store_true", help="Skip folds with existing .pt and _predictions.npz")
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
    records = load_all_subjects_aeg(
        data_root=args.data_root,
        k_slip=args.k_slip,
        boost_gain=args.boost_gain,
        alpha_max=args.alpha_max,
        apply_h=True,
        apply_v=args.apply_v,
        downsample=4,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        blink_suppress=True,
        rt_ms=args.rt_ms,
        scale_mode=args.scale_mode,
        head_pose_mode=hp_mode,
    )
    subject_ids = list(records)
    in_ch = records[subject_ids[0]].features.shape[-1]
    vel_slice = records[subject_ids[0]].vel_slice
    hp_slice = records[subject_ids[0]].head_pose_slice if args.use_head_pose and args.hp_fusion == "dual_stream" else None

    probe = build_model(args, in_channels=in_ch, vel_slice=vel_slice, head_pose_slice=hp_slice)
    n_params = sum(p.numel() for p in probe.parameters())
    backend_name = probe.backend_name
    print(
        f"Device={device} | Model={args.model} | Backend={backend_name} | Params={n_params:,} "
        f"| AEG-DSO(k={args.k_slip}, b={args.boost_gain}, apply_v={args.apply_v}, scale={args.scale_mode}) "
        f"| Subjects={len(subject_ids)}",
        flush=True,
    )
    del probe

    dataset_sha256 = data_checksums(Path(args.data_root), subject_ids, args.use_head_pose)
    manifest_path = save_dir / "manifest.json"
    manifest = {
        "format_version": 1,
        "complete": False,
        "replay_of": None,
        "config": {
            **vars(args),
            "frontend": "aeg_dso_asym_8ch",
            "downsample": 4,
            "num_val": 1,
            "geom_norm": False,
            "no_blink_suppress": False,
            "full_stream": True,
            "tta_mode": "none",
            "vcm_mode": "none",
            "cnsso_head": False,
        },
        "code": code_identity(),
        "dataset_sha256": dataset_sha256,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "backend": backend_name,
        "params": n_params,
        "source_scale_mode": args.scale_mode,
        "eval_scale_mode": args.scale_mode,
        "metrics_csv": "loso_aeg_metrics.csv",
        "folds": {},
    }
    write_manifest(manifest_path, manifest)

    rows = []
    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        val_sids = [rem[fold_idx % len(rem)]]
        train_sids = [s for s in rem if s not in val_sids]
        split = {"train": train_sids, "val": val_sids, "test": test_sid}
        fold_seed = (args.seed + fold_idx) % 2**32
        ckpt_path = save_dir / f"aeg_fold-{test_sid}.pt"
        pred_path = save_dir / f"aeg_fold-{test_sid}_predictions.npz"
        test_rec = records[test_sid]

        if args.resume and ckpt_path.is_file() and pred_path.is_file():
            print(f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | RESUMED from existing files", flush=True)
            with np.load(pred_path) as cached:
                pred = cached["pred"]
            ms_per_frame = float("nan")
        else:
            print(f"\n[Fold {fold_idx + 1}/{len(subject_ids)}] Test={test_sid} | Val={val_sids[0]} | Train={len(train_sids)}", flush=True)
            set_seed(fold_seed)
            model = train_one_fold(args, [records[s] for s in train_sids], [records[s] for s in val_sids], device)
            torch.save(model.state_dict(), ckpt_path)
            pred, ms_per_frame = predict_stream_zeroshot(model, test_rec, device, full_stream=True)
            np.savez_compressed(
                pred_path,
                pred=pred,
                target=test_rec.targets,
                control_signal=test_rec.control_signal,
                steady_mask=test_rec.steady_mask,
                fs=test_rec.fs,
            )

        metrics = compute_metrics(pred, test_rec.targets, test_rec.control_signal, test_rec.steady_mask)
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)
        manifest["folds"][test_sid] = {
            "split": split,
            "seed": fold_seed,
            "checkpoint": {"file": ckpt_path.name, "sha256": sha256_file(ckpt_path)},
            "predictions": pred_path.name,
            "ms_per_frame": ms_per_frame,
        }
        print(
            f"  --> Test {test_sid} Steady | H={metrics['steady_h_rmse']:.2f}° V={metrics['steady_v_rmse']:.2f}° "
            f"2D={metrics['steady_2d_rmse']:.2f}° (R2={metrics['steady_2d_r2']:.3f}) | {ms_per_frame:.4f} ms/f",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(save_dir / "loso_aeg_metrics.csv", index=False)
        write_manifest(manifest_path, manifest)

    manifest["complete"] = True
    write_manifest(manifest_path, manifest)
    df = pd.DataFrame(rows)
    summary = {
        "config": vars(args),
        "params": n_params,
        "steady_2d_rmse_mean": float(df["steady_2d_rmse"].mean()),
        "steady_2d_rmse_std_ddof0": float(df["steady_2d_rmse"].std(ddof=0)),
        "steady_2d_rmse_std_ddof1": float(df["steady_2d_rmse"].std(ddof=1)),
        "steady_2d_rmse_std": float(df["steady_2d_rmse"].std(ddof=0)),
        "all_2d_rmse_mean": float(df["all_2d_rmse"].mean()),
        "steady_h_rmse_mean": float(df["steady_h_rmse"].mean()),
        "steady_v_rmse_mean": float(df["steady_v_rmse"].mean()),
        "steady_2d_r2_mean": float(df["steady_2d_r2"].mean()),
        "ms_per_frame_mean": float(df["ms_per_frame"].mean()),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    anchor = 7.004 if args.use_head_pose else 6.963
    delta = summary["steady_2d_rmse_mean"] - anchor
    print("\n==================== AEG-DSO LOSO Summary ====================", flush=True)
    print(f"  Steady 2D RMSE : {summary['steady_2d_rmse_mean']:.3f} ± {summary['steady_2d_rmse_std']:.3f}° (vs anchor {anchor:.3f}°, Δ={delta:+.3f}°)", flush=True)
    print(f"  Steady H / V   : {summary['steady_h_rmse_mean']:.3f}° / {summary['steady_v_rmse_mean']:.3f}° | R²={summary['steady_2d_r2_mean']:.3f}", flush=True)
    print(f"  Saved to       : {save_dir}", flush=True)


if __name__ == "__main__":
    main()
