"""Round-2 Zero-Retraining Diagnostic & Audit Suite (L1-L8) for OculoMamba.

Runs identically on local Mac (CPU/MPS) or Google Colab (CPU/CUDA) without
modifying any sealed result directories. Produces:
  - <out_dir>/phase1_summary.json
  - <out_dir>/phase1_summary.md

Usage:
  python -m scripts.run_phase1_diagnostics \
      --repo_root . \
      --st_data_root <Dataset_Stationary> \
      --ns_data_root <Dataset_NonStationary> \
      --out_dir results_round2_supplement/phase1_diagnostics
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from data.dataset import (
    DSO_ASYM_FREQUENCIES_HZ,
    compute_late_transition_mask,
    load_all_subjects,
)
from exp_v4_aeg_dso.aeg_dso import (
    causal_online_scale_huber_aeg,
    velocity_gated_aeg_dso,
)
from models.baselines import CausalTransformer, UniGRU
from models.fs_mamba_v2 import FSMambaV2
from train_loso import predict_stream_zeroshot


SEEDS = (42, 1024, 2026)


def _discover_subjects_in_dir(run_dir: Path) -> List[str]:
    sids = set()
    for p in run_dir.glob("*_fold-S*_predictions.npz"):
        stem = p.name.split("_fold-", 1)[1].split("_predictions.npz", 1)[0]
        if stem.startswith("S") and stem[1:].isdigit():
            sids.add(stem)
    return sorted(sids, key=lambda s: int(s[1:]))


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    """Paired statistics on diff = a - b (negative means a < b, i.e., a is better)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_diff = float(np.mean(diff))
    sd_diff_ddof1 = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    t_stat, t_p = stats.ttest_rel(a, b) if n > 1 else (0.0, 1.0)
    try:
        w_stat, w_p = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
    except ValueError:
        w_stat, w_p = 0.0, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "sd_diff_ddof1": sd_diff_ddof1,
        "t_stat": float(t_stat),
        "t_p": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bh_fdr(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, (m / (rank + 1)) * float(p_values[idx]))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [float(x) for x in adj]


def _rmse_2d(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    err = pred[mask] - target[mask]
    return float(np.sqrt(np.mean(err[:, 0] ** 2 + err[:, 1] ** 2)))


def _r2_2d(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    p = pred[mask]
    t = target[mask]
    ss_res = float(np.sum((p - t) ** 2))
    ss_tot = float(np.sum((t - np.mean(t, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-8)


def _post_blink_settling_ms(
    pred: np.ndarray,
    target: np.ndarray,
    cs: np.ndarray,
    steady_mask: np.ndarray,
    fs: float,
    max_window_s: float = 2.0,
) -> float:
    """Median time (ms) after CS==3 blink segment end until 2D error <= 1.5 * steady 2D RMSE."""
    steady_nb = np.isin(cs, [1, 2]) & steady_mask
    thresh = 1.5 * _rmse_2d(pred, target, steady_nb)
    err_2d = np.linalg.norm(pred - target, axis=-1)
    is_blink = (cs == 3).astype(np.int8)
    ends = np.flatnonzero((is_blink[:-1] == 1) & (is_blink[1:] == 0)) + 1
    max_frames = int(round(max_window_s * fs))
    times_ms = []
    for e in ends:
        seg = err_2d[e : min(len(err_2d), e + max_frames)]
        hits = np.flatnonzero(seg <= thresh)
        if len(hits) > 0:
            times_ms.append((hits[0] / fs) * 1000.0)
        else:
            times_ms.append(max_window_s * 1000.0)
    return float(np.median(times_ms)) if times_ms else float("nan")


def _compute_full_stream_from_npz(npz_path: Path) -> Dict[str, float]:
    with np.load(npz_path) as d:
        pred = d["pred"]
        target = d["target"]
        cs = d["control_signal"]
        steady = d["steady_mask"].astype(bool)
        fs = float(d["fs"]) if "fs" in d else 64.0
    n = len(cs)
    nb = np.isin(cs, [1, 2])
    st_nb = nb & steady
    cs3 = cs == 3
    # Post-jump 0.15-0.30 s after target jump
    jumps = np.flatnonzero(np.linalg.norm(np.diff(target, axis=0), axis=-1) > 0.5) + 1
    last_jump = np.full(n, -10000, dtype=np.int64)
    last_jump[jumps] = jumps
    age_s = (np.arange(n) - np.maximum.accumulate(last_jump)) / fs
    post_jump = nb & (age_s >= 0.15) & (age_s < 0.30)

    t_st = target[st_nb]
    sd_2d = float(np.sqrt(np.mean(np.sum((t_st - np.mean(t_st, axis=0, keepdims=True)) ** 2, axis=-1))))

    return {
        "all_2d_rmse": _rmse_2d(pred, target, np.ones(n, dtype=bool)),
        "nonblink_2d_rmse": _rmse_2d(pred, target, nb),
        "steady_2d_rmse": _rmse_2d(pred, target, st_nb),
        "steady_2d_r2": _r2_2d(pred, target, st_nb),
        "cs3_2d_rmse": _rmse_2d(pred, target, cs3),
        "post_jump_2d_rmse": _rmse_2d(pred, target, post_jump),
        "post_blink_settling_ms": _post_blink_settling_ms(pred, target, cs, steady, fs),
        "steady_frac": float(np.mean(st_nb)),
        "subj_steady_sd_2d": sd_2d,
        "last20_steady_2d_rmse": _rmse_2d(pred[int(0.8 * n) :], target[int(0.8 * n) :], st_nb[int(0.8 * n) :]),
    }


def _find_fold_npz(run_dir: Path, sid: str) -> Optional[Path]:
    for pat in (f"aeg_fold-{sid}_predictions.npz", f"*_fold-{sid}_predictions.npz"):
        matches = list(run_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def run_l1_l4(repo_root: Path) -> Tuple[Dict, Dict]:
    """L1 (full-stream metrics) + L4 (unified NRMSE, R2, ddof=0/1 cross-seed SD)."""
    aeg_root = repo_root / "results_v3_v4_new_experiments_pack" / "results_v4_aeg_dso"
    l1: Dict = {}
    l4: Dict = {}

    for proto, prefix in (("ST", "h_k1p5_b5"), ("NS", "ns_h_k1p5_b5")):
        per_seed = {}
        pooled_t = []
        for s in SEEDS:
            rdir = aeg_root / f"{prefix}_s{s}"
            if not rdir.is_dir():
                continue
            sids = _discover_subjects_in_dir(rdir)
            if not sids:
                continue
            subj_metrics = {}
            for sid in sids:
                p = _find_fold_npz(rdir, sid)
                if p is None:
                    continue
                subj_metrics[sid] = _compute_full_stream_from_npz(p)
                if s == SEEDS[0]:
                    with np.load(p) as d:
                        m = np.isin(d["control_signal"], [1, 2]) & d["steady_mask"].astype(bool)
                        pooled_t.append(d["target"][m])
            if subj_metrics:
                first_sid = sids[0]
                per_seed[str(s)] = {
                    k: float(np.mean([subj_metrics[sid][k] for sid in sids]))
                    for k in subj_metrics[first_sid]
                }
                per_seed[str(s)]["n_subjects"] = len(sids)
                per_seed[str(s)]["per_subject_steady_2d"] = {
                    sid: subj_metrics[sid]["steady_2d_rmse"] for sid in sids
                }
                per_seed[str(s)]["per_subject_last20"] = {
                    sid: subj_metrics[sid]["last20_steady_2d_rmse"] for sid in sids
                }

        if per_seed:
            keys = [k for k in next(iter(per_seed.values())).keys() if not k.startswith("per_subject_")]
            agg = {}
            for k in keys:
                vals = np.array([per_seed[str(s)][k] for s in SEEDS if str(s) in per_seed], dtype=np.float64)
                agg[k] = {
                    "mean": float(np.mean(vals)),
                    "sd_ddof0": float(np.std(vals, ddof=0)),
                    "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
            l1[f"OculoMamba_{proto}"] = {"seeds": per_seed, "summary_3seed": agg}

            # Pooled SD_2D across all 18 subjects
            t_all = np.concatenate(pooled_t, axis=0)
            pooled_sd_2d = float(np.sqrt(np.mean(np.sum((t_all - np.mean(t_all, axis=0, keepdims=True)) ** 2, axis=-1))))
            subj_mean_sd_2d = agg["subj_steady_sd_2d"]["mean"]
            mean_rmse = agg["steady_2d_rmse"]["mean"]
            l4[f"OculoMamba_{proto}"] = {
                "steady_2d_rmse_3seed_mean": mean_rmse,
                "steady_2d_rmse_3seed_sd_ddof0": agg["steady_2d_rmse"]["sd_ddof0"],
                "steady_2d_rmse_3seed_sd_ddof1": agg["steady_2d_rmse"]["sd_ddof1"],
                "pooled_sd_2d": pooled_sd_2d,
                "subj_mean_sd_2d": subj_mean_sd_2d,
                "nrmse_pooled_sd": mean_rmse / pooled_sd_2d,
                "nrmse_subj_mean_sd": mean_rmse / subj_mean_sd_2d,
                "steady_2d_r2_3seed_mean": agg["steady_2d_r2"]["mean"],
            }

    return l1, l4


def run_l2(repo_root: Path, l1: Dict) -> Dict:
    """L2: Same-slice (last 20%) LOSO comparison for ST chrono_80_20."""
    out: Dict = {}
    st_ws_dir = repo_root / "results_final_summary" / "03_within_personalized"
    if not st_ws_dir.is_dir():
        return {"status": "missing_03_within_personalized"}

    # Grab OculoMamba 3-seed last-20% per-subject RMSE
    om = l1.get("OculoMamba_ST", {}).get("seeds", {})
    if om:
        st_sids = sorted(next(iter(om.values()))["per_subject_last20"].keys(), key=lambda s: int(s[1:]))
        om_last20 = np.array([
            np.mean([om[str(s)]["per_subject_last20"][sid] for s in SEEDS if str(s) in om])
            for sid in st_sids
        ])
        out["OculoMamba_ST_last20_mean"] = float(np.mean(om_last20))
        out["OculoMamba_ST_last20_per_subject"] = {sid: float(v) for sid, v in zip(st_sids, om_last20)}

    # Also check Base FS-Mamba s42 anchor if present
    anchor_root = repo_root / "results_final_summary" / "00_anchors"
    for cand in anchor_root.rglob("*fold-S1_predictions.npz") if anchor_root.is_dir() else []:
        rdir = cand.parent
        sids = _discover_subjects_in_dir(rdir)
        vals = [_compute_full_stream_from_npz(_find_fold_npz(rdir, sid))["last20_steady_2d_rmse"] for sid in sids]
        if vals:
            out[f"anchor_last20_{rdir.name}"] = {
                "n_subjects": len(sids),
                "mean": float(np.mean(vals)),
                "per_subject": {sid: float(v) for sid, v in zip(sids, vals)},
            }
    return out


def run_l3(repo_root: Path, st_data_root: Optional[Path]) -> Dict:
    """L3: Subject-level (n=18) CCDF test + Holm-Bonferroni/FDR on Table V CSVs."""
    out: Dict = {}
    # 1) Subject-level HEOG vs VEOG calm excursion rate |z| > 1.5
    if st_data_root and st_data_root.is_dir():
        recs = load_all_subjects(str(st_data_root), frontend="dso_asym_8ch", scale_mode="adaptive", blink_suppress=False)
        h_rates, v_rates = [], []
        for sid, rec in recs.items():
            vel_mag = np.linalg.norm(rec.features[:, 6:8], axis=-1)
            calm = np.isin(rec.control_signal, [1, 2]) & (vel_mag < 1.2)
            h_rates.append(float(np.mean(np.abs(rec.features[calm, 0]) > 1.5)))
            v_rates.append(float(np.mean(np.abs(rec.features[calm, 1]) > 1.5)))
        if len(h_rates) >= 3:
            out["subject_level_ccdf_gt1p5_ST"] = paired_stats(np.array(h_rates), np.array(v_rates))

    # 2) Holm-Bonferroni / BH-FDR on existing Table V calibration summary CSVs
    cal_dir = repo_root / "results_final_summary" / "04_calibration"
    if cal_dir.is_dir():
        p_records = []
        for csv_path in sorted(cal_dir.rglob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue
            for col in df.columns:
                if "p_val" in col.lower() or col.lower().endswith("_p") or col.lower() == "wilcoxon_p":
                    for i, v in enumerate(df[col].dropna().values):
                        p_records.append({"file": str(csv_path.relative_to(cal_dir)), "col": col, "row": i, "p": float(v)})
        if p_records:
            raw_p = [r["p"] for r in p_records]
            holm_p = holm_bonferroni(raw_p)
            fdr_p = bh_fdr(raw_p)
            for r, hp, fp in zip(p_records, holm_p, fdr_p):
                r["p_holm"] = hp
                r["p_bh_fdr"] = fp
            out["table_v_multiple_testing"] = {
                "n_tests": len(p_records),
                "n_sig_raw_0p05": sum(1 for r in p_records if r["p"] < 0.05),
                "n_sig_holm_0p05": sum(1 for r in p_records if r["p_holm"] < 0.05),
                "n_sig_fdr_0p05": sum(1 for r in p_records if r["p_bh_fdr"] < 0.05),
                "records": p_records,
            }
    return out


def run_l5(repo_root: Path, device: torch.device) -> Dict:
    """L5: 10-s eccentric fixation stress test across ALL 3 H bands + end-to-end OculoMamba."""
    fs = 64.0
    n_warmup = int(60 * fs)
    n_step = int(10 * fs)
    rng = np.random.default_rng(42)
    # Generate 60 s calibration warmup with realistic saccades (~150 uV std) then 10 s flat step
    t_warm = np.arange(n_warmup) / fs
    warm = (150.0 * np.sin(2.0 * np.pi * 0.4 * t_warm) + rng.normal(0, 15.0, size=n_warmup)).astype(np.float32)

    bands_out = {}
    for f_h in DSO_ASYM_FREQUENCIES_HZ["h"]:
        band_res = {}
        for k_sigma in (1.5, 2.0, 2.5):
            # Reference amplitude = k_sigma * 150 uV
            amp = k_sigma * 150.0
            sig = np.concatenate([warm, np.full(n_step, amp, dtype=np.float32)])[:, None]
            y_base = velocity_gated_aeg_dso(sig, fs, f_h, 3.5, k_slip=1.5, boost_gain=-1.0)[:, 0]
            y_aeg = velocity_gated_aeg_dso(sig, fs, f_h, 3.5, k_slip=1.5, boost_gain=5.0, alpha_max=0.08)[:, 0]
            y0_base = max(abs(float(y_base[n_warmup + 2])), 1e-6)
            y0_aeg = max(abs(float(y_aeg[n_warmup + 2])), 1e-6)
            band_res[f"{k_sigma}sigma"] = {
                f"t{sec}s": {
                    "base_retention_pct": float(100.0 * y_base[n_warmup + int(sec * fs) - 1] / y0_base),
                    "aeg_retention_pct": float(100.0 * y_aeg[n_warmup + int(sec * fs) - 1] / y0_aeg),
                }
                for sec in (1, 3, 5, 10)
            }
        bands_out[f"f_{f_h}Hz"] = band_res

    # End-to-end OculoMamba ST s42 across 18 folds on synthetic 2.5-sigma H step
    aeg_s42 = repo_root / "results_v3_v4_new_experiments_pack" / "results_v4_aeg_dso" / "h_k1p5_b5_s42"
    e2e_res = {}
    if aeg_s42.is_dir():
        amp = 2.5 * 150.0
        sig_h = np.concatenate([warm, np.full(n_step, amp, dtype=np.float32)])[:, None]
        sig_v = np.zeros_like(sig_h)
        qdc = [
            np.concatenate(
                (
                    velocity_gated_aeg_dso(sig_h, fs, f_h, 3.5, k_slip=1.5, boost_gain=5.0, alpha_max=0.08),
                    velocity_gated_aeg_dso(sig_v, fs, f_v, 3.5, k_slip=1.5, boost_gain=-1.0, alpha_max=0.08),
                ),
                axis=-1,
            )
            for f_h, f_v in zip(DSO_ASYM_FREQUENCIES_HZ["h"], DSO_ASYM_FREQUENCIES_HZ["v"])
        ]
        feats = [np.clip(6.0 * np.tanh(causal_online_scale_huber_aeg(q, fs=fs) / 6.0), -6.0, 6.0) for q in qdc]
        vel = np.zeros_like(feats[-1])
        vel[1:] = np.clip((feats[-1][1:] - feats[-1][:-1]) * (fs / 10.0), -10.0, 10.0)
        x_in = torch.from_numpy(np.concatenate([*feats, vel], axis=-1).astype(np.float32)).unsqueeze(0).to(device)

        ret_by_sec = {sec: [] for sec in (1, 3, 5, 10)}
        for sid in _discover_subjects_in_dir(aeg_s42):
            ckpt = aeg_s42 / f"aeg_fold-{sid}.pt"
            if not ckpt.is_file():
                continue
            model = FSMambaV2(in_channels=8, d_model=32, n_slow_layers=2, d_state=16, dropout=0.25, force_pytorch=(device.type != "cuda"), vel_slice=(6, 8)).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                pred, _ = model(x_in)
            p_h = pred[0, :, 0].cpu().numpy()
            p0 = float(p_h[n_warmup + int(0.5 * fs)])
            for sec in (1, 3, 5, 10):
                p_t = float(p_h[n_warmup + int(sec * fs) - 1])
                ret_by_sec[sec].append(100.0 * p_t / p0 if abs(p0) > 1e-3 else float("nan"))
        e2e_res = {f"t{sec}s_retention_pct_mean": float(np.nanmean(vals)) for sec, vals in ret_by_sec.items() if vals}

    return {"frontend_bands": bands_out, "end_to_end_2p5sigma_ST_s42": e2e_res}


def run_l7(repo_root: Path, ns_data_root: Optional[Path], device: torch.device) -> Dict:
    """L7: Zero-retraining ST->NS EOG-only transfer + NS head-pose HPF cutoff sensitivity."""
    out: Dict = {}
    if not (ns_data_root and ns_data_root.is_dir()):
        return {"status": "missing_ns_data_root"}

    aeg_root = repo_root / "results_v3_v4_new_experiments_pack" / "results_v4_aeg_dso"
    # (a) ST OculoMamba s42 -> NS EOG-only
    st_s42 = aeg_root / "h_k1p5_b5_s42"
    if st_s42.is_dir():
        ns_eog = load_all_subjects(str(ns_data_root), frontend="aeg_dso_asym_8ch", scale_mode="adaptive", use_head_pose=False)
        rmses = []
        for sid in sorted(ns_eog.keys(), key=lambda s: int(s[1:])):
            ckpt = st_s42 / f"aeg_fold-{sid}.pt"
            if not ckpt.is_file():
                continue
            model = FSMambaV2(in_channels=8, d_model=32, n_slow_layers=2, d_state=16, dropout=0.25, force_pytorch=(device.type != "cuda"), vel_slice=(6, 8)).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            pred, _ = predict_stream_zeroshot(model, ns_eog[sid], device, full_stream=True)
            m = np.isin(ns_eog[sid].control_signal, [1, 2]) & ns_eog[sid].steady_mask
            rmses.append(_rmse_2d(pred, ns_eog[sid].targets, m))
        if rmses:
            out["zero_shot_ST_to_NS_eog_only_s42"] = {"mean": float(np.mean(rmses)), "sd_ddof0": float(np.std(rmses, ddof=0))}

    # (b) NS head-pose HPF cutoff sensitivity on NS OculoMamba s42
    ns_s42 = aeg_root / "ns_h_k1p5_b5_s42"
    if ns_s42.is_dir():
        sweep = {}
        for fc in (0.005, 0.01, 0.02, 0.05):
            ns_recs = load_all_subjects(
                str(ns_data_root), frontend="aeg_dso_asym_8ch", scale_mode="adaptive",
                use_head_pose=True, head_pose_mode="causal_decoupled", hp_cutoff_hz=fc,
            )
            rmses = []
            for sid in sorted(ns_recs.keys(), key=lambda s: int(s[1:])):
                ckpt = ns_s42 / f"aeg_fold-{sid}.pt"
                if not ckpt.is_file() or sid not in ns_recs:
                    continue
                in_ch = ns_recs[sid].features.shape[-1]
                model = FSMambaV2(in_channels=in_ch, d_model=32, n_slow_layers=2, d_state=16, dropout=0.25, force_pytorch=(device.type != "cuda"), vel_slice=(6, 8)).to(device)
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                pred, _ = predict_stream_zeroshot(model, ns_recs[sid], device, full_stream=True)
                m = np.isin(ns_recs[sid].control_signal, [1, 2]) & ns_recs[sid].steady_mask
                rmses.append(_rmse_2d(pred, ns_recs[sid].targets, m))
            if rmses:
                sweep[f"fc_{fc}Hz"] = {"mean": float(np.mean(rmses)), "sd_ddof0": float(np.std(rmses, ddof=0))}
        out["ns_hp_hpf_cutoff_sweep_s42"] = sweep

    return out


def run_l8() -> Dict:
    """L8: Exact single-thread CPU latency & parameter/memory profile."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    x_st = torch.randn(1, 512, 8)
    x_ns = torch.randn(1, 512, 14)

    models = {
        "OculoMamba_ST": (FSMambaV2(in_channels=8, d_model=32, n_slow_layers=2, d_state=16, force_pytorch=True, vel_slice=(6, 8)), x_st),
        "OculoMamba_NS": (FSMambaV2(in_channels=14, d_model=32, n_slow_layers=2, d_state=16, force_pytorch=True, vel_slice=(6, 8)), x_ns),
        "UniGRU_ST": (UniGRU(in_channels=8, d_model=32, n_layers=2), x_st),
        "CausalTransformer_ST": (CausalTransformer(in_channels=8, d_model=32, n_layers=2), x_st),
    }
    res = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "num_threads_bench": 1,
        "models": {},
    }
    for name, (m, x) in models.items():
        m.eval()
        n_params = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            for _ in range(3):
                _ = m(x)
            t0 = time.perf_counter()
            n_rep = 10
            for _ in range(n_rep):
                _ = m(x)
            dt = (time.perf_counter() - t0) / n_rep
        res["models"][name] = {
            "params": int(n_params),
            "fp32_kib": float(n_params * 4 / 1024.0),
            "ms_per_frame_chunk512_1thread": float((dt / 512.0) * 1000.0),
        }
    torch.set_num_threads(prev_threads)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-2 Phase 1 Zero-Retraining Diagnostics (L1-L8)")
    parser.add_argument("--repo_root", type=Path, default=Path("."))
    parser.add_argument("--st_data_root", type=Path, default=None)
    parser.add_argument("--ns_data_root", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=Path("results_round2_supplement/phase1_diagnostics"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--skip_l5", action="store_true")
    parser.add_argument("--skip_l7", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_name = args.device
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(dev_name)

    st_root = args.st_data_root or (repo_root / "Dataset_Stationary")
    ns_root = args.ns_data_root or (repo_root / "Dataset_NonStationary")

    l1, l4 = run_l1_l4(repo_root)
    summary = {
        "L1_full_stream_metrics": l1,
        "L2_same_slice_last20": run_l2(repo_root, l1),
        "L3_subject_ccdf_and_holm": run_l3(repo_root, st_root if st_root.is_dir() else None),
        "L4_nrmse_and_sd_audit": l4,
        "L5_10s_fixation_all_bands": {} if args.skip_l5 else run_l5(repo_root, device),
        "L7_cross_protocol_and_hp_hpf": {} if args.skip_l7 else run_l7(repo_root, ns_root if ns_root.is_dir() else None, device),
        "L8_cpu_profile": run_l8(),
    }

    json_path = out_dir / "phase1_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact Markdown overview
    lines = ["# Round-2 Phase 1 Diagnostics Summary (L1–L8)", ""]
    for k, v in l4.items():
        lines.append(
            f"- **{k}**: Steady 2D = `{v['steady_2d_rmse_3seed_mean']:.3f}°` "
            f"(SD ddof=0 `{v['steady_2d_rmse_3seed_sd_ddof0']:.3f}°`, ddof=1 `{v['steady_2d_rmse_3seed_sd_ddof1']:.3f}°`), "
            f"NRMSE(pooled `{v['pooled_sd_2d']:.2f}°`) = `{v['nrmse_pooled_sd']:.3f}`, "
            f"NRMSE(subj_mean `{v['subj_mean_sd_2d']:.2f}°`) = `{v['nrmse_subj_mean_sd']:.3f}`, "
            f"R² = `{v['steady_2d_r2_3seed_mean']:.3f}`"
        )
    md_path = out_dir / "phase1_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Phase 1 diagnostics to {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
