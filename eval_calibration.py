"""Lightweight subject calibration evaluation for frozen LOSO EOG-FS-Mamba checkpoints.

Evaluates a hierarchy of strictly causal, zero-leakage calibration tiers on a shared
post-calibration evaluation region [eval_start_sec, end] with an explicit guard band:

  - zero_shot  (Tier 0):  0 params, unmodified LOSO checkpoint predictions.
  - scale_bias (Tier 1a): 4 params, closed-form axis-independent ridge (scale + bias).
  - affine_2x2 (Tier 1b): 6 params, closed-form 2x2 affine ridge (A * y_hat + b, shrunk to I).
  - tta_subset (Tier 2):  ~2.6k params (~10%), supervised fine-tuning of lightweight
                          adapter/norm/head parameters with source-weight anchoring.
  - full_ft    (Tier 3):  100% params, full low-LR supervised fine-tuning with anchoring.

Tier 0 / 1a / 1b operate directly on saved `*_predictions.npz` inside `--ckpt_dir`
(no raw `.mat` files or GPU required). Tier 2 / 3 additionally require `--data_root`
matching the checkpoint's `dataset_sha256` manifest.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch

from data.dataset import compute_late_transition_mask, load_all_subjects
from train_loso import (
    DEFAULT_CNSSO_ALPHA_MIN,
    DEFAULT_CS3_WEIGHT,
    DEFAULT_V_AXIS_WEIGHT,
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
    write_manifest,
)

ALL_TIERS = ("zero_shot", "scale_bias", "affine_2x2", "tta_subset", "full_ft")
CLOSED_FORM_TIERS = ("zero_shot", "scale_bias", "affine_2x2")
NEURAL_TIERS = ("tta_subset", "full_ft")


def parse_float_list(raw: str) -> List[float]:
    values = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not values or any(not math.isfinite(v) or v < 0.0 for v in values):
        raise argparse.ArgumentTypeError("Expected a comma-separated list of non-negative finite numbers.")
    return sorted(set(values))


def parse_tier_list(raw: str) -> List[str]:
    tiers = [tok.strip() for tok in raw.split(",") if tok.strip()]
    invalid = [t for t in tiers if t not in ALL_TIERS]
    if not tiers or invalid:
        raise argparse.ArgumentTypeError(
            f"Unknown tier(s): {invalid}. Valid choices: {', '.join(ALL_TIERS)}."
        )
    # Preserve canonical order while deduplicating
    return [t for t in ALL_TIERS if t in tiers]


def count_target_jumps(targets: np.ndarray, jump_thresh_deg: float = 0.5) -> int:
    if len(targets) < 2:
        return 0
    diffs = np.linalg.norm(np.diff(targets, axis=0), axis=-1)
    return int(np.sum(diffs > jump_thresh_deg))


def select_calibration_mask(
    cs: np.ndarray,
    steady_mask: np.ndarray,
    min_steady: int = 16,
) -> np.ndarray:
    """Prefer steady non-blink frames; gracefully fall back only for ultra-short segments."""
    nonblink = np.isin(cs, [1, 2])
    steady_nb = nonblink & steady_mask
    if int(steady_nb.sum()) >= min_steady:
        return steady_nb
    if int(nonblink.sum()) >= 8:
        return nonblink
    return np.ones(len(cs), dtype=bool)


def fit_scale_bias_ridge(
    pred_cal: np.ndarray,
    target_cal: np.ndarray,
    ridge_alpha: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form axis-independent linear calibration shrunk toward identity (A=diag(1,1), b=0).

    Solves independently for c in {0, 1}:
      min_{da_c, b_c} sum_t (da_c * x_{t,c} + b_c - (y_{t,c} - x_{t,c}))^2
                      + (ridge_alpha * 100) * da_c^2 + ridge_alpha * b_c^2
    """
    A = np.eye(2, dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    if len(pred_cal) < 4:
        return A, b

    x = pred_cal.astype(np.float64)
    resid = target_cal.astype(np.float64) - x
    pen = np.diag([ridge_alpha * 100.0, ridge_alpha])
    ones = np.ones((len(x), 1), dtype=np.float64)
    for c in range(2):
        phi = np.concatenate([x[:, c : c + 1], ones], axis=1)  # (M, 2)
        lhs = phi.T @ phi + pen
        rhs = phi.T @ resid[:, c]
        sol = np.linalg.solve(lhs, rhs)
        A[c, c] = 1.0 + sol[0]
        b[c] = sol[1]
    return A, b


def fit_affine_2x2_ridge(
    pred_cal: np.ndarray,
    target_cal: np.ndarray,
    ridge_alpha: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form 2x2 affine calibration shrunk toward identity (A=I, b=0).

    Solves:
      min_{dA, b} sum_t || dA * x_t + b - (y_t - x_t) ||_2^2
                  + (ridge_alpha * 100) * ||dA||_F^2 + ridge_alpha * ||b||_2^2
    """
    A = np.eye(2, dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    if len(pred_cal) < 6:
        return A, b

    x = pred_cal.astype(np.float64)
    resid = target_cal.astype(np.float64) - x
    phi = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)  # (M, 3)
    pen = np.diag([ridge_alpha * 100.0, ridge_alpha * 100.0, ridge_alpha])
    lhs = phi.T @ phi + pen
    rhs = phi.T @ resid  # (3, 2)
    sol = np.linalg.solve(lhs, rhs)  # (3, 2): rows = [dA_col0, dA_col1, b]
    A = np.eye(2, dtype=np.float64) + sol[:2, :].T
    b = sol[2, :]
    return A, b


def apply_affine(pred: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (pred.astype(np.float64) @ A.T + b[None, :]).astype(np.float32)


def get_supervised_tta_parameters(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Select lightweight adapter/norm/head parameters for supervised Tier 2 calibration.

    Unlike unsupervised TTA (which freezes `tta_scale` to avoid collapse), supervised
    calibration enables `tta_scale` and `gaze_head` alongside `get_tta_parameters()`
    so individual subject gain and cross-axis projection can be adapted cleanly.
    """
    params: List[torch.nn.Parameter] = []
    seen = set()

    def _add(ps):
        for p in ps:
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)

    if hasattr(model, "get_tta_parameters"):
        _add(model.get_tta_parameters())
    if hasattr(model, "tta_scale") and isinstance(model.tta_scale, torch.nn.Parameter):
        _add([model.tta_scale])
    if hasattr(model, "gaze_head"):
        _add(model.gaze_head.parameters())
    return params


def fine_tune_on_calibration_prefix(
    base_model: torch.nn.Module,
    rec,
    cal_end_idx: int,
    cfg: dict,
    device: torch.device,
    *,
    tier: str,
    steps: int,
    lr: float,
    anchor_weight: float,
    seed: int,
) -> Tuple[np.ndarray, float, int]:
    """Strictly causal supervised fine-tuning on rec[:cal_end_idx], then full-stream eval."""
    set_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    model.eval()

    if tier == "tta_subset":
        tuned_params = get_supervised_tta_parameters(model)
    elif tier == "full_ft":
        tuned_params = list(model.parameters())
    else:
        raise ValueError(f"Unsupported neural tier: {tier}")

    model.requires_grad_(False)
    for p in tuned_params:
        p.requires_grad_(True)
    n_tuned = sum(p.numel() for p in tuned_params)
    anchor = [p.detach().clone() for p in tuned_params]

    geom_norm = bool(cfg.get("geom_norm", False))
    train_rec = _with_training_targets([rec], geom_norm)[0]

    x_cal = torch.from_numpy(train_rec.features[:cal_end_idx]).unsqueeze(0).to(device)
    y_cal = torch.from_numpy(train_rec.targets[:cal_end_idx]).unsqueeze(0).to(device)
    cs_cal = torch.from_numpy(train_rec.control_signal[:cal_end_idx]).unsqueeze(0).to(device)
    steady_cal = torch.from_numpy(train_rec.steady_mask[:cal_end_idx].astype(np.float32)).unsqueeze(0).to(device)
    zero_drift = torch.zeros_like(y_cal)

    ltw = cfg.get("late_transition_weight", None)
    late_cal = None
    if ltw is not None:
        late_np = compute_late_transition_mask(
            rec.targets[:cal_end_idx], rec.fs, float(cfg.get("rt_ms", 250.0))
        ).astype(np.float32)
        late_cal = torch.from_numpy(late_np).unsqueeze(0).to(device)

    cs3_weight = float(cfg.get("cs3_weight", DEFAULT_CS3_WEIGHT))
    gaze_loss = str(cfg.get("gaze_loss", "smooth_l1"))
    v_axis_weight = float(cfg.get("v_axis_weight", DEFAULT_V_AXIS_WEIGHT))

    optimizer = torch.optim.AdamW(tuned_params, lr=lr, weight_decay=0.0)
    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        pred_cal, aux = model(x_cal)
        loss_sup = compute_loss(
            pred_cal,
            y_cal,
            aux,
            zero_drift,
            steady_cal,
            lambda_drift=0.0,
            late_transition_mask=late_cal,
            late_transition_weight=ltw,
            control_signal=cs_cal,
            cs3_weight=cs3_weight,
            gaze_loss=gaze_loss,
            v_axis_weight=v_axis_weight,
        )
        loss_anchor = sum(torch.mean((p - p0) ** 2) for p, p0 in zip(tuned_params, anchor))
        loss = loss_sup + anchor_weight * loss_anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tuned_params, max_norm=1.0)
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    cal_ms = (time.perf_counter() - t0) * 1000.0

    pred_full, _ = predict_stream_zeroshot(
        model,
        rec,
        device,
        chunk_sec=float(cfg.get("tta_chunk_sec", TTA_CHUNK_SEC)),
        overlap_sec=float(cfg.get("overlap_sec", OVERLAP_SEC)),
        geom_norm=geom_norm,
        full_stream=bool(cfg.get("full_stream", True)),
    )
    return pred_full, cal_ms, n_tuned


def compute_eval_slice_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    cs: np.ndarray,
    steady_mask: np.ndarray,
    eval_start_idx: int,
) -> Dict[str, float]:
    """Score predictions strictly on the shared post-calibration slice [eval_start_idx:]."""
    p = pred[eval_start_idx:]
    t = target[eval_start_idx:]
    c = cs[eval_start_idx:]
    s = steady_mask[eval_start_idx:]

    m = compute_metrics(p, t, c, s)

    # Blink frames (CS=3)
    cs3_mask = c == 3
    if np.any(cs3_mask):
        err3 = p[cs3_mask] - t[cs3_mask]
        m["cs3_2d_rmse"] = float(np.sqrt(np.mean(err3[:, 0] ** 2 + err3[:, 1] ** 2)))
        m["cs3_v_rmse"] = float(np.sqrt(np.mean(err3[:, 1] ** 2)))
    else:
        m["cs3_2d_rmse"] = float("nan")
        m["cs3_v_rmse"] = float("nan")

    # Long-term stability: 3 chronological thirds across the shared evaluation region
    n = len(c)
    t_len = n // 3
    steady_nb = np.isin(c, [1, 2]) & s
    names = ("early", "mid", "late")
    for idx, tag in enumerate(names):
        a = idx * t_len
        b = n if idx == 2 else (idx + 1) * t_len
        sm = steady_nb[a:b]
        if np.any(sm):
            err = p[a:b][sm] - t[a:b][sm]
            m[f"{tag}_2d_rmse"] = float(np.sqrt(np.mean(err[:, 0] ** 2 + err[:, 1] ** 2)))
        else:
            m[f"{tag}_2d_rmse"] = float("nan")
    m["drift_late_minus_early"] = m["late_2d_rmse"] - m["early_2d_rmse"]
    return m


def paired_stats_vs_zero_shot(
    exp_vals: np.ndarray,
    base_vals: np.ndarray,
    *,
    lower_is_better: bool = True,
) -> Dict[str, float]:
    diff = exp_vals - base_vals
    n = len(diff)
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        se = sd / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
        t_stat, t_p = stats.ttest_rel(exp_vals, base_vals)
        dz = mean_d / sd
    else:
        ci_lo = ci_hi = mean_d
        t_stat, t_p, dz = 0.0, 1.0, 0.0

    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) >= 1:
        try:
            w_stat, w_p = stats.wilcoxon(exp_vals, base_vals, zero_method="wilcox")
        except ValueError:
            w_stat, w_p = float("nan"), 1.0
    else:
        w_stat, w_p = 0.0, 1.0

    improved = int(np.sum(diff < 0.0)) if lower_is_better else int(np.sum(diff > 0.0))
    return {
        "mean_delta": mean_d,
        "median_delta": med_d,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "cohens_dz": float(dz),
        "paired_t": float(t_stat),
        "paired_t_p": float(t_p),
        "wilcoxon_w": float(w_stat),
        "wilcoxon_p": float(w_p),
        "n_improved": improved,
        "n_subjects": n,
    }


def make_model_args_from_config(cfg: dict, device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        model=cfg["model"],
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        d_state=int(cfg["d_state"]),
        dropout=float(cfg["dropout"]),
        force_pytorch=bool(cfg.get("force_pytorch", False)) or device.type != "cuda",
        no_drift_subtraction=bool(cfg.get("no_drift_subtraction", False)),
        cnsso_head=bool(cfg.get("cnsso_head", False)),
        cnsso_alpha_min=float(cfg.get("cnsso_alpha_min", DEFAULT_CNSSO_ALPHA_MIN)),
        hp_fusion=str(cfg.get("hp_fusion", "early")),
        v3_no_gated_fast=bool(cfg.get("v3_no_gated_fast", False)),
        v3_no_observer_slow=bool(cfg.get("v3_no_observer_slow", False)),
    )


def format_p(p: float) -> str:
    if not math.isfinite(p):
        return "nan"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def write_markdown_report(
    report_path: Path,
    ckpt_dir: Path,
    manifest: dict,
    per_subj_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    eval_start_sec: float,
    guard_sec: float,
    ridge_alpha: float,
) -> None:
    n_subj = int(per_subj_df["subject"].nunique())
    lines = [
        "# 轻量被试校准实验报告（Lightweight Subject Calibration）",
        "",
        "## 1. 实验设置与零泄漏核验",
        f"- **源检查点目录**：`{ckpt_dir}`（`model={manifest['config']['model']}`, `frontend={manifest['config'].get('frontend', 'hpf')}`, `scale={manifest['source_scale_mode']}`, `params={manifest['params']:,}`）",
        f"- **受试者数**：`n = {n_subj}`",
        f"- **公共评估区**：所有校准时长统一在 **`[{eval_start_sec:g} s, end]`**（含 `{guard_sec:g} s` Guard Band）上计分，确保比较帧集合 100% 相同。",
        f"- **闭式岭回归先验**：`ridge_alpha = {ridge_alpha:g}`（向恒等变换 `A=I, b=0` 收缩，仅在校准段稳态非眨眼帧拟合）。",
        "",
        "## 2. 全档位校准总表（公共评估区，Mean ± Std，`ddof=0`）",
        "",
        "| Tier | 校准时长 (s) | 均跳变数 | 可调参数 | Steady 2D RMSE (°) | Δ2D vs 0s (°) | H / V RMSE (°) | Steady 2D R² | 改善人数 | Paired t (p) | Wilcoxon (p) | 校准耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| `{r['tier']}` | {r['cal_sec']:g} | {r['mean_cal_jumps']:.1f} | {int(r['n_tuned_params']):,} "
            f"| **{r['steady_2d_rmse_mean']:.3f} ± {r['steady_2d_rmse_std']:.3f}** "
            f"| {r['delta_2d_rmse']:+.3f} "
            f"| {r['steady_h_rmse_mean']:.3f} / {r['steady_v_rmse_mean']:.3f} "
            f"| {r['steady_2d_r2_mean']:.3f} "
            f"| {int(r['n_improved'])}/{int(r['n_subjects'])} "
            f"| {format_p(r['paired_t_p'])} | {format_p(r['wilcoxon_p'])} "
            f"| {r['cal_time_ms_mean']:.2f} |"
        )

    lines.extend([
        "",
        "## 3. 一次性校准的长时程抗漂移稳定性（公共评估区三等分：Early / Mid / Late）",
        "",
        "| Tier | 校准时长 (s) | Early 2D (°) | Mid 2D (°) | Late 2D (°) | Late − Early (°) | CS=3 2D (°) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in summary_df.iterrows():
        lines.append(
            f"| `{r['tier']}` | {r['cal_sec']:g} "
            f"| {r['early_2d_rmse_mean']:.3f} | {r['mid_2d_rmse_mean']:.3f} | {r['late_2d_rmse_mean']:.3f} "
            f"| {r['drift_late_minus_early_mean']:+.3f} | {r['cs3_2d_rmse_mean']:.3f} |"
        )

    # Per-subject breakdown at 30 s (or smallest non-zero cal_sec) for affine_2x2 vs zero_shot
    nonzero_secs = sorted(s for s in per_subj_df["cal_sec"].unique() if s > 0)
    focus_sec = 30.0 if 30.0 in nonzero_secs else (nonzero_secs[0] if nonzero_secs else 0.0)
    focus_tier = "affine_2x2" if "affine_2x2" in per_subj_df["tier"].values else per_subj_df["tier"].unique()[-1]
    if focus_sec > 0.0:
        z_df = per_subj_df[(per_subj_df["tier"] == "zero_shot") & (per_subj_df["cal_sec"] == 0.0)].set_index("subject")
        f_df = per_subj_df[(per_subj_df["tier"] == focus_tier) & (per_subj_df["cal_sec"] == focus_sec)].set_index("subject")
        lines.extend([
            "",
            f"## 4. 逐受试者明细（`{focus_tier}` @ `{focus_sec:g} s` vs `zero_shot`）",
            "",
            "| 受试者 | Zero-Shot 2D (H / V) | Calibrated 2D (H / V) | Δ2D (°) | ΔH (°) | ΔV (°) | Early→Late (°) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sid in z_df.index:
            zr = z_df.loc[sid]
            fr = f_df.loc[sid]
            lines.append(
                f"| {sid} | {zr['steady_2d_rmse']:.3f} ({zr['steady_h_rmse']:.2f}/{zr['steady_v_rmse']:.2f}) "
                f"| {fr['steady_2d_rmse']:.3f} ({fr['steady_h_rmse']:.2f}/{fr['steady_v_rmse']:.2f}) "
                f"| {fr['steady_2d_rmse'] - zr['steady_2d_rmse']:+.3f} "
                f"| {fr['steady_h_rmse'] - zr['steady_h_rmse']:+.3f} "
                f"| {fr['steady_v_rmse'] - zr['steady_v_rmse']:+.3f} "
                f"| {fr['early_2d_rmse']:.2f}→{fr['late_2d_rmse']:.2f} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight subject calibration on frozen LOSO checkpoints")
    parser.add_argument("--ckpt_dir", type=Path, required=True, help="Completed LOSO run directory containing manifest.json")
    parser.add_argument("--save_dir", type=Path, required=True, help="Output directory for calibration CSVs and report")
    parser.add_argument(
        "--data_root", type=Path, default=None,
        help="Path to Dataset_Stationary or Dataset_NonStationary (required only for neural tiers: tta_subset, full_ft)",
    )
    parser.add_argument(
        "--tiers", type=parse_tier_list, default=list(CLOSED_FORM_TIERS),
        help="Comma-separated tiers from: zero_shot,scale_bias,affine_2x2,tta_subset,full_ft (default: zero_shot,scale_bias,affine_2x2)",
    )
    parser.add_argument(
        "--cal_secs", type=parse_float_list, default=[0.0, 15.0, 30.0, 60.0, 120.0],
        help="Comma-separated calibration durations in seconds (default: 0,15,30,60,120)",
    )
    parser.add_argument("--guard_sec", type=float, default=8.0, help="Guard band (seconds) between max calibration end and eval start")
    parser.add_argument(
        "--eval_start_sec", type=float, default=None,
        help="Start of shared evaluation slice in seconds (default: max(cal_secs) + guard_sec)",
    )
    parser.add_argument("--ridge_alpha", type=float, default=10.0, help="Identity-shrinkage ridge penalty for Tier 1a/1b")
    parser.add_argument("--ft_steps", type=int, default=20, help="Optimization steps for Tier 2/3 neural fine-tuning")
    parser.add_argument("--tta_ft_lr", type=float, default=5e-4, help="Learning rate for Tier 2 (tta_subset)")
    parser.add_argument("--full_ft_lr", type=float, default=2e-4, help="Learning rate for Tier 3 (full_ft)")
    parser.add_argument("--anchor_weight", type=float, default=0.1, help="Source-weight L2 anchor weight for Tier 2/3")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--skip_sha_check", action="store_true", help="Skip dataset_sha256 verification when loading raw .mat files")
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir.resolve()
    save_dir = args.save_dir.resolve()
    manifest_path = ckpt_dir / "manifest.json"
    if not manifest_path.is_file():
        parser.error(f"Missing manifest.json in {ckpt_dir}")
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not source_manifest.get("complete"):
        parser.error(f"Source run in {ckpt_dir} is not marked complete.")

    tiers = args.tiers
    if "zero_shot" not in tiers:
        tiers = ["zero_shot", *tiers]
    cal_secs = args.cal_secs
    if 0.0 not in cal_secs:
        cal_secs = [0.0, *cal_secs]

    max_cal_sec = max(cal_secs)
    eval_start_sec = args.eval_start_sec if args.eval_start_sec is not None else (max_cal_sec + args.guard_sec)
    if eval_start_sec < max_cal_sec:
        parser.error(f"--eval_start_sec ({eval_start_sec}) must be >= max(cal_secs) ({max_cal_sec}).")

    need_neural = any(t in NEURAL_TIERS for t in tiers)
    if need_neural and args.data_root is None:
        parser.error("--data_root is required when running neural fine-tuning tiers (tta_subset, full_ft).")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_name)

    cfg = source_manifest["config"]
    folds = source_manifest["folds"]
    subject_ids = sorted(folds.keys(), key=lambda s: int(s[1:]) if s.startswith("S") and s[1:].isdigit() else s)

    records = None
    if need_neural:
        records = load_all_subjects(
            data_root=str(args.data_root),
            downsample=int(cfg.get("downsample", 4)),
            use_velocity=True,
            use_head_pose=bool(cfg.get("use_head_pose", False)),
            blink_suppress=not bool(cfg.get("no_blink_suppress", False)),
            rt_ms=float(cfg.get("rt_ms", 250.0)),
            scale_mode=source_manifest["eval_scale_mode"],
            frontend=str(cfg.get("frontend", "hpf")),
            dso_f_slow=cfg.get("dso_f_slow"),
            dso_f_fast=cfg.get("dso_f_fast"),
            dso_theta=cfg.get("dso_theta"),
            vcm_mode=str(cfg.get("vcm_mode", "none")),
            head_pose_mode=str(cfg.get("head_pose_mode", "raw")),
        )
        if not args.skip_sha_check:
            cur_sha = data_checksums(args.data_root, subject_ids, bool(cfg.get("use_head_pose", False)))
            if cur_sha != source_manifest["dataset_sha256"]:
                parser.error("Dataset SHA-256 mismatch against source manifest.json (use --skip_sha_check to override).")

    save_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    model_args = make_model_args_from_config(cfg, device) if need_neural else None

    for sid in subject_ids:
        fold_info = folds[sid]
        pred_path = ckpt_dir / fold_info["predictions"]
        with np.load(pred_path) as data:
            pred_zs = data["pred"].astype(np.float32)
            target = data["target"].astype(np.float32)
            cs = data["control_signal"].astype(np.int64)
            steady_mask = data["steady_mask"].astype(bool)
            fs = float(np.squeeze(data["fs"]))

        eval_start_idx = int(round(eval_start_sec * fs))
        if eval_start_idx >= len(target) - 64:
            raise ValueError(f"Subject {sid} is too short ({len(target)/fs:.1f}s) for eval_start_sec={eval_start_sec}s.")

        # Tier 0: Zero-Shot baseline at cal_sec = 0.0
        zs_metrics = compute_eval_slice_metrics(pred_zs, target, cs, steady_mask, eval_start_idx)
        rows.append({
            "subject": sid,
            "tier": "zero_shot",
            "cal_sec": 0.0,
            "cal_n_jumps": 0,
            "cal_n_steady_frames": 0,
            "n_tuned_params": 0,
            "cal_time_ms": 0.0,
            **zs_metrics,
        })

        base_model = None
        if need_neural:
            assert records is not None and model_args is not None
            rec = records[sid]
            ckpt_file = ckpt_dir / fold_info["checkpoint"]["file"]
            if sha256_file(ckpt_file) != fold_info["checkpoint"]["sha256"]:
                raise RuntimeError(f"Checkpoint checksum mismatch for {sid}: {ckpt_file}")
            base_model = build_model(
                model_args,
                rec.features.shape[-1],
                vel_slice=rec.vel_slice,
                head_pose_slice=rec.head_pose_slice,
            ).to(device)
            base_model.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))

        for cal_sec in cal_secs:
            if cal_sec <= 0.0:
                continue
            cal_end_idx = int(round(cal_sec * fs))
            cal_mask = select_calibration_mask(cs[:cal_end_idx], steady_mask[:cal_end_idx])
            n_jumps = count_target_jumps(target[:cal_end_idx])
            n_cal_frames = int(cal_mask.sum())

            for tier in tiers:
                if tier == "zero_shot":
                    continue
                if tier in ("scale_bias", "affine_2x2"):
                    t0 = time.perf_counter()
                    if tier == "scale_bias":
                        A, b = fit_scale_bias_ridge(
                            pred_zs[:cal_end_idx][cal_mask],
                            target[:cal_end_idx][cal_mask],
                            ridge_alpha=args.ridge_alpha,
                        )
                        n_tuned = 4
                    else:
                        A, b = fit_affine_2x2_ridge(
                            pred_zs[:cal_end_idx][cal_mask],
                            target[:cal_end_idx][cal_mask],
                            ridge_alpha=args.ridge_alpha,
                        )
                        n_tuned = 6
                    pred_cal_full = apply_affine(pred_zs, A, b)
                    cal_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    assert base_model is not None and records is not None
                    lr = args.tta_ft_lr if tier == "tta_subset" else args.full_ft_lr
                    pred_cal_full, cal_ms, n_tuned = fine_tune_on_calibration_prefix(
                        base_model,
                        records[sid],
                        cal_end_idx,
                        cfg,
                        device,
                        tier=tier,
                        steps=args.ft_steps,
                        lr=lr,
                        anchor_weight=args.anchor_weight,
                        seed=int(fold_info["seed"]),
                    )

                metrics = compute_eval_slice_metrics(pred_cal_full, target, cs, steady_mask, eval_start_idx)
                rows.append({
                    "subject": sid,
                    "tier": tier,
                    "cal_sec": cal_sec,
                    "cal_n_jumps": n_jumps,
                    "cal_n_steady_frames": n_cal_frames,
                    "n_tuned_params": n_tuned,
                    "cal_time_ms": cal_ms,
                    **metrics,
                })

    per_subj_df = pd.DataFrame(rows)
    per_subj_csv = save_dir / "calibration_per_subject.csv"
    per_subj_df.to_csv(per_subj_csv, index=False)

    # Aggregate summary & paired statistics against zero_shot
    zs_base = (
        per_subj_df[(per_subj_df["tier"] == "zero_shot") & (per_subj_df["cal_sec"] == 0.0)]
        .sort_values("subject")
    )
    zs_2d = zs_base["steady_2d_rmse"].to_numpy()

    summary_rows: List[Dict[str, object]] = []
    grouped_keys = [("zero_shot", 0.0)] + [
        (tier, sec) for tier in tiers if tier != "zero_shot" for sec in cal_secs if sec > 0.0
    ]
    for tier, sec in grouped_keys:
        sub = per_subj_df[(per_subj_df["tier"] == tier) & (per_subj_df["cal_sec"] == sec)].sort_values("subject")
        if sub.empty:
            continue
        st = paired_stats_vs_zero_shot(sub["steady_2d_rmse"].to_numpy(), zs_2d, lower_is_better=True)
        summary_rows.append({
            "tier": tier,
            "cal_sec": sec,
            "mean_cal_jumps": float(sub["cal_n_jumps"].mean()),
            "mean_cal_steady_frames": float(sub["cal_n_steady_frames"].mean()),
            "n_tuned_params": int(sub["n_tuned_params"].iloc[0]),
            "cal_time_ms_mean": float(sub["cal_time_ms"].mean()),
            "steady_2d_rmse_mean": float(sub["steady_2d_rmse"].mean()),
            "steady_2d_rmse_std": float(sub["steady_2d_rmse"].std(ddof=0)),
            "steady_h_rmse_mean": float(sub["steady_h_rmse"].mean()),
            "steady_v_rmse_mean": float(sub["steady_v_rmse"].mean()),
            "steady_2d_r2_mean": float(sub["steady_2d_r2"].mean()),
            "steady_h_r2_mean": float(sub["steady_h_r2"].mean()),
            "steady_v_r2_mean": float(sub["steady_v_r2"].mean()),
            "all_2d_rmse_mean": float(sub["all_2d_rmse"].mean()),
            "nonblink_2d_rmse_mean": float(sub["nonblink_2d_rmse"].mean()),
            "cs3_2d_rmse_mean": float(sub["cs3_2d_rmse"].mean()),
            "early_2d_rmse_mean": float(sub["early_2d_rmse"].mean()),
            "mid_2d_rmse_mean": float(sub["mid_2d_rmse"].mean()),
            "late_2d_rmse_mean": float(sub["late_2d_rmse"].mean()),
            "drift_late_minus_early_mean": float(sub["drift_late_minus_early"].mean()),
            "delta_2d_rmse": st["mean_delta"],
            "median_delta_2d_rmse": st["median_delta"],
            "ci95_lo": st["ci95_lo"],
            "ci95_hi": st["ci95_hi"],
            "cohens_dz": st["cohens_dz"],
            "paired_t_p": st["paired_t_p"],
            "wilcoxon_p": st["wilcoxon_p"],
            "n_improved": st["n_improved"],
            "n_subjects": st["n_subjects"],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = save_dir / "calibration_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    report_md = save_dir / "CALIBRATION_REPORT.md"
    write_markdown_report(
        report_md, ckpt_dir, source_manifest, per_subj_df, summary_df, eval_start_sec, args.guard_sec, args.ridge_alpha
    )

    out_manifest = {
        "format_version": 1,
        "complete": True,
        "source_ckpt_dir": str(ckpt_dir),
        "tiers": tiers,
        "cal_secs": cal_secs,
        "guard_sec": args.guard_sec,
        "eval_start_sec": eval_start_sec,
        "ridge_alpha": args.ridge_alpha,
        "ft_steps": args.ft_steps,
        "tta_ft_lr": args.tta_ft_lr,
        "full_ft_lr": args.full_ft_lr,
        "anchor_weight": args.anchor_weight,
        "device": str(device),
        "code": code_identity(),
        "outputs": {
            "per_subject_csv": per_subj_csv.name,
            "summary_csv": summary_csv.name,
            "report_md": report_md.name,
        },
    }
    write_manifest(save_dir / "manifest.json", out_manifest)

    print(f"\n=== Calibration Summary ({ckpt_dir.name}, eval >= {eval_start_sec:g}s) ===")
    for _, r in summary_df.iterrows():
        print(
            f"  {r['tier']:10s} @ {r['cal_sec']:5.1f}s | 2D={r['steady_2d_rmse_mean']:.3f}±{r['steady_2d_rmse_std']:.3f}° "
            f"(Δ={r['delta_2d_rmse']:+.3f}°, {int(r['n_improved'])}/{int(r['n_subjects'])}, p={format_p(r['paired_t_p'])}) "
            f"| H={r['steady_h_rmse_mean']:.3f}° V={r['steady_v_rmse_mean']:.3f}° R2={r['steady_2d_r2_mean']:.3f} "
            f"| Early→Late={r['early_2d_rmse_mean']:.2f}→{r['late_2d_rmse_mean']:.2f}° | {r['cal_time_ms_mean']:.2f} ms"
        )
    print(f"Saved report to: {report_md}")


if __name__ == "__main__":
    main()
