"""Within-subject continuous EOG gaze estimation with strict zero-leakage temporal splits.

Supports two anti-leakage protocols:
  1. `chronological` (default): Forward split per subject
       Train [0, 60%) -> Guard (8 s) -> Val [60%+g, 70%+g) -> Guard (8 s) -> Test [70%+2g, 100%)
  2. `blocked_cv`: K-fold (default K=5) contiguous chronological block cross-validation
       with `guard_sec` trimmed from every training boundary adjacent to val/test.

Optionally loads a frozen LOSO run (`--loso_ckpt_dir`) to score the exact same test
slice(s) per subject and quantify the cross-subject domain gap:
    Delta_domain = RMSE_LOSO_SameSlice - RMSE_WithinSubject
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch
from torch.utils.data import DataLoader

from data.dataset import (
    FRONTEND_MODES,
    HEAD_POSE_MODES,
    SCALE_MODES,
    VCM_MODES,
    EOGWindowDataset,
    SubjectRecord,
    compute_late_transition_mask,
    load_all_subjects,
    resolve_dso_settings,
)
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
    update_ema,
    write_manifest,
)

PROTOCOLS = ("chronological", "blocked_cv")


def slice_subject_record(rec: SubjectRecord, start: int, end: int) -> SubjectRecord:
    """Return a contiguous slice [start:end] of a SubjectRecord."""
    return replace(
        rec,
        features=rec.features[start:end],
        targets=rec.targets[start:end],
        control_signal=rec.control_signal[start:end],
        steady_mask=rec.steady_mask[start:end],
        head_pose_dc=rec.head_pose_dc[start:end] if rec.head_pose_dc is not None else None,
    )


def build_chronological_split(
    n_frames: int,
    fs: float,
    *,
    train_frac: float = 0.60,
    val_frac: float = 0.10,
    guard_sec: float = 8.0,
    win_sec: float = 8.0,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """Return (train_spans, val_span, test_span) with strict guard bands."""
    guard = int(round(guard_sec * fs))
    win_len = int(round(win_sec * fs))

    train_end = int(round(train_frac * n_frames))
    val_start = train_end + guard
    val_end = val_start + int(round(val_frac * n_frames))
    test_start = val_end + guard
    test_end = n_frames

    if train_end < win_len:
        raise ValueError(f"Training span ({train_end}) shorter than window ({win_len}).")
    if val_end - val_start < win_len:
        raise ValueError(f"Validation span ({val_end - val_start}) shorter than window ({win_len}).")
    if test_end - test_start < win_len:
        raise ValueError(f"Test span ({test_end - test_start}) shorter than window ({win_len}).")
    return [(0, train_end)], (val_start, val_end), (test_start, test_end)


def build_blocked_cv_splits(
    n_frames: int,
    fs: float,
    *,
    n_blocks: int = 5,
    guard_sec: float = 8.0,
    win_sec: float = 8.0,
) -> List[Tuple[List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]]:
    """Return K-fold contiguous block splits with guard bands trimmed from train boundaries."""
    if n_blocks < 3:
        raise ValueError("n_blocks must be >= 3 for train/val/test blocked CV.")
    guard = int(round(guard_sec * fs))
    win_len = int(round(win_sec * fs))

    edges = [int(round(i * n_frames / n_blocks)) for i in range(n_blocks + 1)]
    blocks = [(edges[i], edges[i + 1]) for i in range(n_blocks)]

    splits = []
    for test_idx in range(n_blocks):
        val_idx = (test_idx + 1) % n_blocks
        train_indices = [i for i in range(n_blocks) if i not in (test_idx, val_idx)]
        train_set = set(train_indices)

        train_spans: List[Tuple[int, int]] = []
        for idx in train_indices:
            a, b = blocks[idx]
            if idx > 0 and (idx - 1) not in train_set:
                a += guard
            if idx < n_blocks - 1 and (idx + 1) not in train_set:
                b -= guard
            if b - a >= win_len:
                train_spans.append((a, b))
        if not train_spans:
            raise ValueError(f"No valid training spans left in fold {test_idx} after guard trimming.")
        splits.append((train_spans, blocks[val_idx], blocks[test_idx]))
    return splits


def evaluate_causal_span(
    model: torch.nn.Module,
    rec: SubjectRecord,
    span: Tuple[int, int],
    device: torch.device,
    *,
    chunk_sec: float,
    overlap_sec: float,
    geom_norm: bool,
    full_stream: bool,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    """Run strictly causal inference up to span[1] and score strictly on [span[0]:span[1]]."""
    start, end = span
    prefix_rec = slice_subject_record(rec, 0, end)
    pred_prefix, ms_per_frame = predict_stream_zeroshot(
        model,
        prefix_rec,
        device,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
        geom_norm=geom_norm,
        full_stream=full_stream,
    )
    pred_span = pred_prefix[start:end]
    metrics = compute_metrics(
        pred_span,
        rec.targets[start:end],
        rec.control_signal[start:end],
        rec.steady_mask[start:end],
    )
    cs3 = rec.control_signal[start:end] == 3
    if np.any(cs3):
        err3 = pred_span[cs3] - rec.targets[start:end][cs3]
        metrics["cs3_2d_rmse"] = float(np.sqrt(np.mean(err3[:, 0] ** 2 + err3[:, 1] ** 2)))
    else:
        metrics["cs3_2d_rmse"] = float("nan")
    return pred_span, metrics, ms_per_frame


def train_within_subject_split(
    args: argparse.Namespace,
    rec: SubjectRecord,
    train_spans: List[Tuple[int, int]],
    val_span: Tuple[int, int],
    device: torch.device,
    seed: int,
) -> torch.nn.Module:
    """Train one within-subject split on non-overlapping train_spans and select best EMA on val_span."""
    set_seed(seed)
    in_channels = rec.features.shape[-1]
    model = build_model(
        args, in_channels, vel_slice=rec.vel_slice, head_pose_slice=rec.head_pose_slice
    ).to(device)
    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None

    train_recs = [slice_subject_record(rec, a, b) for a, b in train_spans]
    late_masks = None
    if args.late_transition_weight is not None:
        late_masks = [compute_late_transition_mask(r.targets, r.fs, args.rt_ms) for r in train_recs]
    ds_records = _with_training_targets(train_recs, args.geom_norm)
    train_ds = EOGWindowDataset(
        ds_records,
        win_sec=args.win_sec,
        stride_sec=args.stride_sec,
        augment=True,
        mask_aug=not args.no_mask_aug,
        rot_deg=args.rot_deg,
        late_transition_masks=late_masks,
        gain_aug=args.gain_aug,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_rmse = float("inf")
    best_state = copy.deepcopy((ema_model if use_ema else model).state_dict())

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
                lambda_drift=args.lambda_drift,
                late_transition_mask=late[0].to(device) if late else None,
                late_transition_weight=args.late_transition_weight,
                control_signal=cs_b.to(device) if args.cs3_weight != DEFAULT_CS3_WEIGHT else cs_b,
                cs3_weight=args.cs3_weight,
                gaze_loss=args.gaze_loss,
                v_axis_weight=args.v_axis_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            if use_ema:
                update_ema(ema_model, model, decay=args.ema_decay)
        scheduler.step()

        eval_model = ema_model if use_ema else model
        _, val_m, _ = evaluate_causal_span(
            eval_model,
            rec,
            val_span,
            device,
            chunk_sec=args.tta_chunk_sec,
            overlap_sec=args.overlap_sec,
            geom_norm=args.geom_norm,
            full_stream=args.full_stream,
        )
        if val_m["steady_2d_rmse"] < best_val_rmse:
            best_val_rmse = val_m["steady_2d_rmse"]
            best_state = copy.deepcopy(eval_model.state_dict())

    final_model = ema_model if use_ema else model
    final_model.load_state_dict(best_state)
    return final_model


def load_loso_same_slice_metrics(
    loso_ckpt_dir: Path,
    subject_id: str,
    test_spans: List[Tuple[int, int]],
) -> Optional[Dict[str, float]]:
    manifest_path = loso_ckpt_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold_info = manifest.get("folds", {}).get(subject_id)
    if fold_info is None:
        return None
    pred_path = loso_ckpt_dir / fold_info["predictions"]
    if not pred_path.is_file():
        return None
    with np.load(pred_path) as data:
        pred = data["pred"].astype(np.float32)
        target = data["target"].astype(np.float32)
        cs = data["control_signal"].astype(np.int64)
        steady = data["steady_mask"].astype(bool)

    per_span = [
        compute_metrics(pred[a:b], target[a:b], cs[a:b], steady[a:b])
        for a, b in test_spans
    ]
    return {k: float(np.mean([m[k] for m in per_span])) for k in per_span[0]}


def write_within_subject_report(
    report_path: Path,
    args: argparse.Namespace,
    df: pd.DataFrame,
    n_params: int,
    backend: str,
) -> None:
    lines = [
        "# Within-Subject 个体化上限实验报告",
        "",
        "## 1. 实验设置",
        f"- **模型**：`{args.model}`（`Params = {n_params:,}`，`backend = {backend}`）",
        f"- **前端与归一化**：`frontend={args.frontend}`, `scale_mode={args.scale_mode}`, `full_stream={args.full_stream}`",
        f"- **切分协议**：`protocol={args.protocol}`（`guard_sec={args.guard_sec:g} s`，`win_sec={args.win_sec:g} s`，`stride_sec={args.stride_sec:g} s`，`epochs={args.epochs}`）",
        f"- **受试者数**：`n = {len(df)}`",
        "",
        "## 2. 总体汇总（Mean ± Std，`ddof=0`）",
        "",
        "| 指标 | Within-Subject |",
        "| :--- | :---: |",
    ]
    for col in [
        "steady_2d_rmse", "steady_2d_mae", "steady_2d_r2",
        "steady_h_rmse", "steady_h_cc", "steady_h_r2",
        "steady_v_rmse", "steady_v_cc", "steady_v_r2",
        "nonblink_2d_rmse", "all_2d_rmse", "cs3_2d_rmse", "ms_per_frame",
    ]:
        if col in df.columns:
            lines.append(f"| `{col}` | {df[col].mean():.3f} ± {df[col].std(ddof=0):.3f} |")

    has_loso = "loso_same_slice_2d_rmse" in df.columns and df["loso_same_slice_2d_rmse"].notna().all()
    if has_loso:
        gap = df["loso_same_slice_2d_rmse"].to_numpy() - df["steady_2d_rmse"].to_numpy()
        n = len(gap)
        mean_gap = float(np.mean(gap))
        sd_gap = float(np.std(gap, ddof=1)) if n > 1 else 0.0
        t_stat, t_p = stats.ttest_rel(df["loso_same_slice_2d_rmse"], df["steady_2d_rmse"]) if n > 1 else (0.0, 1.0)
        try:
            _, w_p = stats.wilcoxon(df["loso_same_slice_2d_rmse"], df["steady_2d_rmse"])
        except ValueError:
            w_p = 1.0
        lines.extend([
            "",
            "## 3. 跨人域间隙分析（`LOSO-SameSlice − Within-Subject`）",
            f"- **LOSO-SameSlice Steady 2D RMSE**：`{df['loso_same_slice_2d_rmse'].mean():.3f} ± {df['loso_same_slice_2d_rmse'].std(ddof=0):.3f}°`",
            f"- **Within-Subject Steady 2D RMSE**：`{df['steady_2d_rmse'].mean():.3f} ± {df['steady_2d_rmse'].std(ddof=0):.3f}°`",
            f"- **跨人域间隙 `Δ_domain`**：**`{mean_gap:+.3f}°`**（Std `{sd_gap:.3f}°`，Paired t `p={t_p:.4e}`，Wilcoxon `p={w_p:.4f}`）",
        ])

    lines.extend([
        "",
        "## 4. 逐受试者明细",
        "",
        "| 受试者 | WS 2D RMSE (°) | WS H / V RMSE (°) | WS 2D R² | All 2D (°) |"
        + (" LOSO-SameSlice 2D (°) | Δ_domain (°) |" if has_loso else ""),
        "| :---: | :---: | :---: | :---: | :---: |" + (" :---: | :---: |" if has_loso else ""),
    ])
    for _, r in df.iterrows():
        base = (
            f"| {r['subject']} | **{r['steady_2d_rmse']:.3f}** "
            f"| {r['steady_h_rmse']:.3f} / {r['steady_v_rmse']:.3f} "
            f"| {r['steady_2d_r2']:.3f} | {r['all_2d_rmse']:.3f} |"
        )
        if has_loso:
            gap_i = r["loso_same_slice_2d_rmse"] - r["steady_2d_rmse"]
            base += f" {r['loso_same_slice_2d_rmse']:.3f} | {gap_i:+.3f} |"
        lines.append(base)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-subject EOG gaze estimation with strict guard-band splits")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Dataset_Stationary or Dataset_NonStationary")
    parser.add_argument(
        "--model",
        default="fs_mamba_v2",
        choices=["mamba_v0", "fs_mamba_v1", "fs_mamba_v2", "fs_mamba_v3", *BASELINE_MODELS],
    )
    parser.add_argument("--protocol", choices=PROTOCOLS, default="chronological")
    parser.add_argument("--train_frac", type=float, default=0.60, help="Train fraction for chronological split")
    parser.add_argument("--val_frac", type=float, default=0.10, help="Validation fraction for chronological split")
    parser.add_argument("--n_blocks", type=int, default=5, help="Number of contiguous blocks for blocked_cv")
    parser.add_argument("--guard_sec", type=float, default=8.0, help="Guard band (s) between adjacent train/val/test spans")
    parser.add_argument("--loso_ckpt_dir", type=Path, default=None, help="Optional LOSO run dir for same-slice domain-gap comparison")

    # Frozen anchor defaults
    parser.add_argument("--frontend", choices=FRONTEND_MODES, default="dso_asym_8ch")
    parser.add_argument("--dso_f_slow", type=float, default=None)
    parser.add_argument("--dso_f_fast", type=float, default=None)
    parser.add_argument("--dso_theta", type=float, default=3.5)
    parser.add_argument("--vcm_mode", choices=VCM_MODES, default="none")
    parser.add_argument("--scale_mode", choices=SCALE_MODES, default="adaptive")
    parser.add_argument("--use_head_pose", action="store_true")
    parser.add_argument("--head_pose_mode", choices=HEAD_POSE_MODES, default="raw")
    parser.add_argument("--hp_fusion", choices=HP_FUSION_MODES, default="early")
    parser.add_argument("--geom_norm", action="store_true")
    parser.add_argument("--no_mask_aug", action="store_true")
    parser.add_argument("--no_blink_suppress", action="store_true")
    parser.add_argument("--no_drift_subtraction", action="store_true")
    parser.add_argument("--cnsso_head", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cnsso_alpha_min", type=float, default=DEFAULT_CNSSO_ALPHA_MIN)
    parser.add_argument("--v3_no_gated_fast", action="store_true")
    parser.add_argument("--v3_no_observer_slow", action="store_true")

    parser.add_argument("--rot_deg", type=float, default=0.0)
    parser.add_argument("--gain_aug", type=float, default=0.0)
    parser.add_argument("--lambda_drift", type=float, default=0.1)
    parser.add_argument("--rt_ms", type=float, default=250.0)
    parser.add_argument("--late_transition_weight", type=float, default=0.30)
    parser.add_argument("--cs3_weight", type=float, default=0.5)
    parser.add_argument("--gaze_loss", choices=GAZE_LOSS_MODES, default="euc_mix")
    parser.add_argument("--v_axis_weight", type=float, default=DEFAULT_V_AXIS_WEIGHT)
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--win_sec", type=float, default=8.0)
    parser.add_argument("--stride_sec", type=float, default=1.0)
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ema_decay", type=float, default=0.985)
    parser.add_argument("--tta_chunk_sec", type=float, default=TTA_CHUNK_SEC)
    parser.add_argument("--overlap_sec", type=float, default=OVERLAP_SEC)
    parser.add_argument("--full_stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_pytorch", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--save_dir", type=Path, required=True)
    args = parser.parse_args()

    if args.frontend == "hpf":
        args.dso_theta = None
    resolve_dso_settings(args.frontend, args.dso_f_slow, args.dso_f_fast, args.dso_theta)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_name)
    args.force_pytorch = args.force_pytorch or device.type != "cuda"

    records = load_all_subjects(
        data_root=args.data_root,
        downsample=args.downsample,
        use_velocity=True,
        use_head_pose=args.use_head_pose,
        blink_suppress=not args.no_blink_suppress,
        rt_ms=args.rt_ms,
        scale_mode=args.scale_mode,
        frontend=args.frontend,
        dso_f_slow=args.dso_f_slow,
        dso_f_fast=args.dso_f_fast,
        dso_theta=args.dso_theta,
        vcm_mode=args.vcm_mode,
        head_pose_mode=args.head_pose_mode,
    )
    subject_ids = list(records)
    first_rec = records[subject_ids[0]]
    probe = build_model(
        args, first_rec.features.shape[-1], vel_slice=first_rec.vel_slice, head_pose_slice=first_rec.head_pose_slice
    )
    n_params = sum(p.numel() for p in probe.parameters())
    backend = probe.backend_name
    del probe

    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha256 = data_checksums(Path(args.data_root), subject_ids, args.use_head_pose)

    print(
        f"Within-Subject | Protocol={args.protocol} | Model={args.model} ({n_params:,} params, {backend}) "
        f"| Subjects={len(subject_ids)} | Device={device}",
        flush=True,
    )

    subj_rows: List[Dict[str, object]] = []
    block_rows: List[Dict[str, object]] = []
    manifest_subjects: Dict[str, object] = {}

    for s_idx, sid in enumerate(subject_ids):
        rec = records[sid]
        n_frames = len(rec.targets)
        if args.protocol == "chronological":
            splits = [
                build_chronological_split(
                    n_frames,
                    rec.fs,
                    train_frac=args.train_frac,
                    val_frac=args.val_frac,
                    guard_sec=args.guard_sec,
                    win_sec=args.win_sec,
                )
            ]
        else:
            splits = build_blocked_cv_splits(
                n_frames,
                rec.fs,
                n_blocks=args.n_blocks,
                guard_sec=args.guard_sec,
                win_sec=args.win_sec,
            )

        t_subj = time.perf_counter()
        fold_metrics: List[Dict[str, float]] = []
        test_spans: List[Tuple[int, int]] = []

        for k, (train_spans, val_span, test_span) in enumerate(splits):
            fold_seed = (args.seed + s_idx * 100 + k) % (2 ** 32)
            model = train_within_subject_split(args, rec, train_spans, val_span, device, fold_seed)
            pred_span, m, ms_per_frame = evaluate_causal_span(
                model,
                rec,
                test_span,
                device,
                chunk_sec=args.tta_chunk_sec,
                overlap_sec=args.overlap_sec,
                geom_norm=args.geom_norm,
                full_stream=args.full_stream,
            )
            m["ms_per_frame"] = ms_per_frame
            fold_metrics.append(m)
            test_spans.append(test_span)
            block_rows.append({
                "subject": sid,
                "fold": k,
                "test_start_sec": test_span[0] / rec.fs,
                "test_end_sec": test_span[1] / rec.fs,
                **m,
            })
            if args.protocol == "chronological":
                np.savez_compressed(
                    save_dir / f"{args.model}_ws-{sid}_predictions.npz",
                    pred=pred_span,
                    target=rec.targets[test_span[0] : test_span[1]],
                    control_signal=rec.control_signal[test_span[0] : test_span[1]],
                    steady_mask=rec.steady_mask[test_span[0] : test_span[1]],
                    fs=rec.fs,
                    test_span=np.array(test_span, dtype=np.int64),
                )

        agg = {key: float(np.mean([fm[key] for fm in fold_metrics])) for key in fold_metrics[0]}
        row: Dict[str, object] = {"subject": sid, **agg}

        if args.loso_ckpt_dir is not None:
            loso_m = load_loso_same_slice_metrics(args.loso_ckpt_dir.resolve(), sid, test_spans)
            if loso_m is not None:
                row["loso_same_slice_2d_rmse"] = loso_m["steady_2d_rmse"]
                row["loso_same_slice_h_rmse"] = loso_m["steady_h_rmse"]
                row["loso_same_slice_v_rmse"] = loso_m["steady_v_rmse"]
                row["domain_gap_2d_rmse"] = loso_m["steady_2d_rmse"] - agg["steady_2d_rmse"]

        subj_rows.append(row)
        manifest_subjects[sid] = {
            "n_frames": n_frames,
            "fs": rec.fs,
            "test_spans": [list(sp) for sp in test_spans],
            "elapsed_sec": time.perf_counter() - t_subj,
        }
        gap_str = (
            f" | LOSO-Slice={row['loso_same_slice_2d_rmse']:.2f}° (Δ_domain={row['domain_gap_2d_rmse']:+.2f}°)"
            if "loso_same_slice_2d_rmse" in row
            else ""
        )
        print(
            f"  [WS {sid}] Steady 2D={agg['steady_2d_rmse']:.2f}° (R2={agg['steady_2d_r2']:.3f}) "
            f"| H={agg['steady_h_rmse']:.2f}° V={agg['steady_v_rmse']:.2f}°{gap_str}",
            flush=True,
        )

    df = pd.DataFrame(subj_rows)
    csv_path = save_dir / f"within_subject_{args.model}_{args.protocol}.csv"
    df.to_csv(csv_path, index=False)
    if args.protocol == "blocked_cv":
        pd.DataFrame(block_rows).to_csv(save_dir / f"within_subject_{args.model}_blocks.csv", index=False)

    report_path = save_dir / "WITHIN_SUBJECT_REPORT.md"
    write_within_subject_report(report_path, args, df, n_params, backend)

    manifest = {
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
        "torch_version": str(torch.__version__),
        "backend": backend,
        "params": n_params,
        "metrics_csv": csv_path.name,
        "report_md": report_path.name,
        "subjects": manifest_subjects,
    }
    write_manifest(save_dir / "manifest.json", manifest)

    print("\n================ Within-Subject Summary (Mean ± Std) ================")
    print(f"  Steady 2D RMSE : {df['steady_2d_rmse'].mean():.3f} ± {df['steady_2d_rmse'].std(ddof=0):.3f}° (R2={df['steady_2d_r2'].mean():.3f})")
    print(f"  Steady H / V   : {df['steady_h_rmse'].mean():.3f}° / {df['steady_v_rmse'].mean():.3f}°")
    if "domain_gap_2d_rmse" in df.columns:
        print(f"  Domain Gap 2D  : {df['domain_gap_2d_rmse'].mean():+.3f}° (LOSO-Slice={df['loso_same_slice_2d_rmse'].mean():.3f}°)")
    print(f"Saved results to: {csv_path}")


if __name__ == "__main__":
    main()
