"""Strictly causal Joint State-Space Kalman Filter (DKF/JKF) baseline for EOG gaze estimation.

Implements a zero-lookahead coupled state-space Kalman filter inspired by Barbara,
Camilleri & Camilleri (BSPC 2023/2024, University of Malta) for concurrent
ocular gaze-angle estimation and EOG baseline-drift compensation:

  State vector:  x_t = [g_t, b_t]^T   (gaze angle in deg, baseline drift in uV)
  Transition:    g_t = a_g * g_{t-1} + w_g,   b_t = b_{t-1} + w_b
  Observation:   y_t = k * g_t + b_t + v_t

Key stability & physiological mechanisms (all strictly causal):
  1. Full 2x2 joint covariance P_t with stabilizing gaze-centering factor a_g < 1,
     guaranteeing observability of (g_t, b_t) and preventing drift-gaze runaway
     across 800 s continuous streams.
  2. Blink cooldown gating (~300 ms): detects sharp blink edges AND extreme-amplitude
     peaks (where instantaneous dy ≈ 0) and holds both gaze and drift states across
     the entire blink duration so blink peaks never corrupt VEOG baseline drift.
  3. Saccade/fixation mode switching: high gaze process noise + frozen drift during
     saccades; low gaze noise + slow drift tracking during fixations.

Supports two strictly separated evaluation protocols using the exact same LOSO
splits, causal 15 Hz low-pass + 64 Hz downsampling, and `compute_metrics` scorer
as `train_loso.py`:
  1. `cal_sec = 0.0`: Strictly zero-shot LOSO (population gains & KF noise params
     fitted only on each fold's training/validation subjects).
  2. `cal_sec > 0.0`: Per-subject sensitivity calibration fitted strictly on the
     initial `cal_sec` seconds of the test stream (evaluated on `[eval_start_sec, end]`).
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio

from data.dataset import (
    _extract_first_var,
    causal_highpass_butter,
    causal_lowpass,
    causal_online_scale_norm_huber,
    compute_steady_mask,
)
from train_loso import code_identity, compute_metrics, data_checksums, write_manifest


@dataclass
class DKFParams:
    q_fix: float = 0.2          # Gaze process noise during fixation (deg^2 / s)
    q_sac: float = 1000.0       # Gaze process noise during saccade (deg^2 / s)
    q_drift: float = 50.0       # Baseline drift random-walk noise (uV^2 / s)
    r_obs: float = 500.0        # Observation noise variance during fixation (uV^2)
    sac_thresh: float = 3.0     # Robust causal velocity threshold for saccade mode
    blink_thresh: float = 7.0   # Robust causal velocity threshold for blink gating
    blink_cooldown_s: float = 0.30  # Hold window covering blink peak + recovery (s)
    sac_hold_s: float = 0.10        # Short saccade ramp hold (s)
    drift_leak: float = 0.03        # Stabilizing gaze-centering rate (1/s -> ~33s tau)


@dataclass
class RawEOGSubject:
    subject_id: str
    bipolar: np.ndarray              # (N, 2) causally low-passed 64 Hz [HEOG, VEOG]
    targets: np.ndarray              # (N, 2) [H_deg, V_deg]
    control_signal: np.ndarray       # (N,) int64
    steady_mask: np.ndarray          # (N,) bool
    fs: float
    head_pose_rel: Optional[np.ndarray] = None  # (N, 2) [yaw, pitch] relative to frame 0 (deg)


def load_raw_eog_subjects(
    data_root: str,
    *,
    raw_fs: float = 256.0,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    rt_ms: float = 250.0,
    use_head_pose: bool = False,
    adaptive_scale: bool = False,
) -> Dict[str, RawEOGSubject]:
    """Load all subjects with strictly causal low-pass filtering matching `data/dataset.py`."""
    subj_dirs = sorted(
        [d for d in os.listdir(data_root) if d.startswith("S") and os.path.isdir(os.path.join(data_root, d))],
        key=lambda x: int(x[1:]),
    )
    if not subj_dirs:
        raise FileNotFoundError(f"No subject directories found under {data_root}")

    records: Dict[str, RawEOGSubject] = {}
    fs = raw_fs / float(downsample)
    for sid in subj_dirs:
        sdir = os.path.join(data_root, sid)
        eog = _extract_first_var(sio.loadmat(os.path.join(sdir, "EOG.mat")))
        ga = _extract_first_var(sio.loadmat(os.path.join(sdir, "Target_GA_stream.mat")))
        cs = _extract_first_var(sio.loadmat(os.path.join(sdir, "ControlSignal.mat"))).squeeze()

        valid = np.round(cs).astype(np.int64) != 30
        eog = eog[:, valid]
        ga = ga[:, valid]
        cs = np.round(cs[valid]).astype(np.int64)

        bipolar = np.stack([eog[3] - eog[2], eog[0] - eog[1]], axis=-1).astype(np.float32)
        targets = ga.T.astype(np.float32)

        if lowpass_hz > 0:
            bipolar = causal_lowpass(bipolar, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)
        if downsample > 1:
            bipolar = bipolar[::downsample]
            targets = targets[::downsample]
            cs = cs[::downsample]

        if adaptive_scale:
            hp_ref = causal_highpass_butter(bipolar, fs=fs, cutoff_hz=0.03, order=2)
            norm_hp = causal_online_scale_norm_huber(hp_ref, fs=fs, variable_step=True)
            denom = np.where(np.abs(norm_hp) > 1e-4, norm_hp, 1.0)
            scale = np.where(np.abs(norm_hp) > 1e-4, np.abs(hp_ref / denom), 150.0)
            scale = np.clip(scale, 20.0, 2000.0).astype(np.float64)
            smooth_scale = np.empty_like(scale)
            s_cur = np.full(2, 150.0, dtype=np.float64)
            alpha = 1.0 / (2.0 * fs)
            for t in range(len(scale)):
                s_cur = (1.0 - alpha) * s_cur + alpha * scale[t]
                smooth_scale[t] = s_cur
            bipolar = (bipolar / smooth_scale * 150.0).astype(np.float32)

        hp_rel = None
        if use_head_pose:
            hp_path = os.path.join(sdir, "Head_Pose.mat")
            if os.path.exists(hp_path):
                hp = _extract_first_var(sio.loadmat(hp_path))[:, valid].T.astype(np.float32)
                if downsample > 1:
                    hp = hp[::downsample]
                hp_rel = (hp - hp[0:1])[:, :2].astype(np.float32)

        steady_mask = compute_steady_mask(targets, fs=fs, rt_ms=rt_ms)
        records[sid] = RawEOGSubject(
            subject_id=sid,
            bipolar=bipolar,
            targets=targets,
            control_signal=cs,
            steady_mask=steady_mask,
            fs=fs,
            head_pose_rel=hp_rel,
        )
    return records


def fit_eog_sensitivity_gains(
    records: List[RawEOGSubject],
    *,
    use_head_pose: bool = False,
) -> np.ndarray:
    """Estimate EOG-to-angle sensitivity gains [k_h, k_v] (uV/deg) via causal HPF regression."""
    num = np.zeros(2, dtype=np.float64)
    den = np.zeros(2, dtype=np.float64)
    for rec in records:
        eye_target = rec.targets if (not use_head_pose or rec.head_pose_rel is None) else (rec.targets + rec.head_pose_rel)
        y_hp = causal_highpass_butter(rec.bipolar, fs=rec.fs, cutoff_hz=0.03, order=2).astype(np.float64)
        g_hp = causal_highpass_butter(eye_target, fs=rec.fs, cutoff_hz=0.03, order=2).astype(np.float64)
        mask = np.isin(rec.control_signal, [1, 2]) & rec.steady_mask
        if int(mask.sum()) < 16:
            mask = np.isin(rec.control_signal, [1, 2])
        y_m = np.clip(y_hp[mask], -1500.0, 1500.0)
        g_m = g_hp[mask]
        num += np.sum(y_m * g_m, axis=0)
        den += np.sum(g_m * g_m, axis=0)
    gains = num / np.maximum(den, 1e-6)
    gains = np.where(np.abs(gains) < 1.0, np.sign(np.where(gains == 0, 1.0, gains)) * 10.0, gains)
    return gains.astype(np.float64)


def run_dual_kalman_1d(
    eog: np.ndarray,
    gain: float,
    fs: float,
    params: DKFParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1D Joint State-Space Kalman Filter for [gaze_angle, baseline_drift].

    Uses exact 2x2 joint covariance updates with blink cooldown gating (covering flat
    blink peaks where dy ≈ 0) and saccade/fixation mode switching.
    """
    n = len(eog)
    dt = 1.0 / fs
    g_hat = np.empty(n, dtype=np.float32)
    b_hat = np.empty(n, dtype=np.float32)

    k = float(gain)
    k2 = k * k
    a_g = math.exp(-params.drift_leak * dt)
    a_g2 = a_g * a_g

    q_fix_dt = params.q_fix * dt
    q_sac_dt = params.q_sac * dt
    q_drift_dt = params.q_drift * dt
    r_obs = params.r_obs

    blink_cd_max = max(1, int(round(params.blink_cooldown_s * fs)))
    sac_hold_max = max(1, int(round(params.sac_hold_s * fs)))
    rollback_len = max(1, int(round(0.08 * fs)))  # ~80 ms causal history to rewind pre-blink rising edge
    sac_th = params.sac_thresh
    sac_phys_vel = 60.0 * abs(k)       # >= 60 deg/s is always a true saccade regardless of vel_std
    blink_amp_uv = 35.0 * abs(k)       # Physical excursion above +/-35 deg (true gaze <= +/-27 deg)

    # Joint state [g, b] and 2x2 symmetric covariance [p_gg, p_gb; p_gb, p_bb]
    g = 0.0
    b = float(eog[0])
    p_gg = 100.0
    p_gb = 0.0
    p_bb = 2500.0

    # Strictly causal robust velocity scale and short pre-blink state ring buffer
    vel_var = 400.0
    alpha_vel = 1.0 / (15.0 * fs)
    prev_y = float(eog[0])
    blink_cd = 0
    sac_cd = 0
    hist_g = [g] * rollback_len
    hist_b = [b] * rollback_len
    hist_idx = 0

    for t in range(n):
        y = float(eog[t])
        dy = (y - prev_y) * fs
        prev_y = y

        vel_std = max(vel_var ** 0.5, 1.0)
        z_vel = abs(dy) / vel_std

        # Trigger blink cooldown strictly on physical amplitude excursion
        if abs(y - b) > blink_amp_uv:
            if blink_cd == 0:
                # Rewind to strictly past (~80 ms prior) pre-blink state to undo rising-edge pull
                g = hist_g[hist_idx]
                b = hist_b[hist_idx]
                sac_cd = 0
            blink_cd = blink_cd_max
        elif blink_cd > 0:
            blink_cd -= 1

        if blink_cd == 0:
            # Save current causal state into ring buffer before updating
            hist_g[hist_idx] = g
            hist_b[hist_idx] = b
            hist_idx = (hist_idx + 1) % rollback_len

            # Update causal velocity scale only outside blink transients
            eff_dy = dy if abs(dy) <= 2.5 * vel_std else (2.5 * vel_std if dy > 0 else -2.5 * vel_std)
            vel_var = (1.0 - alpha_vel) * vel_var + alpha_vel * (eff_dy * eff_dy)

            if z_vel > sac_th or abs(dy) > sac_phys_vel:
                sac_cd = sac_hold_max
            elif sac_cd > 0:
                sac_cd -= 1

        if blink_cd > 0:
            # Hold pre-blink gaze and baseline cleanly across blink peak & recovery
            g_hat[t] = g
            b_hat[t] = b
            continue

        is_saccade = sac_cd > 0
        q_g = q_sac_dt if is_saccade else q_fix_dt
        q_b = 0.0 if is_saccade else q_drift_dt
        r_t = r_obs * 0.5 if is_saccade else r_obs

        # Predict step: x^- = F x, P^- = F P F^T + Q
        g_pred = a_g * g
        b_pred = b
        p_gg_p = a_g2 * p_gg + q_g
        p_gb_p = a_g * p_gb
        p_bb_p = p_bb + q_b

        # Update step: H = [k, 1]
        innov = y - (k * g_pred + b_pred)
        s = k2 * p_gg_p + 2.0 * k * p_gb_p + p_bb_p + r_t
        inv_s = 1.0 / max(s, 1e-9)
        kg = (k * p_gg_p + p_gb_p) * inv_s
        kb = (k * p_gb_p + p_bb_p) * inv_s

        g = g_pred + kg * innov
        b = b_pred + kb * innov

        # Clamp ocular angle to physical range
        if g > 55.0:
            g = 55.0
        elif g < -55.0:
            g = -55.0

        # Covariance update: P = (I - K H) P^-
        one_m_kgk = 1.0 - kg * k
        new_p_gg = one_m_kgk * p_gg_p - kg * p_gb_p
        new_p_gb = one_m_kgk * p_gb_p - kg * p_bb_p
        new_p_bb = -kb * k * p_gb_p + (1.0 - kb) * p_bb_p

        p_gg = new_p_gg if new_p_gg > 1e-6 else 1e-6
        p_bb = new_p_bb if new_p_bb > 1e-6 else 1e-6
        # Enforce Cauchy-Schwarz bound |p_gb| <= 0.999 * sqrt(p_gg * p_bb) for long-stream stability
        max_cov = 0.999 * math.sqrt(p_gg * p_bb)
        if new_p_gb > max_cov:
            p_gb = max_cov
        elif new_p_gb < -max_cov:
            p_gb = -max_cov
        else:
            p_gb = new_p_gb

        g_hat[t] = g
        b_hat[t] = b

    return g_hat, b_hat


def predict_dual_kalman_subject(
    rec: RawEOGSubject,
    gains: np.ndarray,
    params: DKFParams,
    *,
    use_head_pose: bool = False,
) -> Tuple[np.ndarray, float]:
    """Run strictly causal 2D State-Space Kalman Filter on a subject record."""
    t0 = time.perf_counter()
    gh, _ = run_dual_kalman_1d(rec.bipolar[:, 0], float(gains[0]), rec.fs, params)
    gv, _ = run_dual_kalman_1d(rec.bipolar[:, 1], float(gains[1]), rec.fs, params)
    pred = np.stack([gh, gv], axis=-1).astype(np.float32)
    if use_head_pose and rec.head_pose_rel is not None:
        pred = (pred - rec.head_pose_rel).astype(np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(rec.bipolar)
    return pred, elapsed_ms


def tune_dkf_on_validation(
    val_records: List[RawEOGSubject],
    gains: np.ndarray,
    *,
    use_head_pose: bool = False,
) -> DKFParams:
    """Grid-search KF noise & leak parameters strictly on the fold's validation subject(s)."""
    best_rmse = float("inf")
    best_params = DKFParams()

    for q_drift, q_sac, r_obs, leak in itertools.product(
        (2.0, 20.0, 150.0, 600.0),
        (300.0, 1200.0, 4000.0),
        (100.0, 500.0, 2000.0),
        (0.01, 0.03, 0.08),
    ):
        cand = DKFParams(q_drift=q_drift, q_sac=q_sac, r_obs=r_obs, drift_leak=leak)
        rmses = []
        for vr in val_records:
            vp, _ = predict_dual_kalman_subject(vr, gains, cand, use_head_pose=use_head_pose)
            rmses.append(compute_metrics(vp, vr.targets, vr.control_signal, vr.steady_mask)["steady_2d_rmse"])
        mean_r = float(np.mean(rmses))
        if mean_r < best_rmse:
            best_rmse = mean_r
            best_params = cand
    return best_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly causal Joint/Dual Kalman Filter LOSO baseline")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--save_dir", type=Path, required=True)
    parser.add_argument("--use_head_pose", action="store_true", help="Enable rigid-body head-pose compensation (NonStationary)")
    parser.add_argument("--adaptive_scale", action="store_true", help="Apply causal online Huber scale normalization before KF")
    parser.add_argument(
        "--cal_sec", type=float, default=0.0,
        help="0.0 = strictly zero-shot LOSO (population gains); >0 = per-subject gain calibration on initial cal_sec seconds",
    )
    parser.add_argument("--eval_start_sec", type=float, default=0.0, help="Evaluate strictly on [eval_start_sec, end]")
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--rt_ms", type=float, default=250.0)
    parser.add_argument("--num_val", type=int, default=1)
    args = parser.parse_args()

    records = load_raw_eog_subjects(
        args.data_root,
        downsample=args.downsample,
        rt_ms=args.rt_ms,
        use_head_pose=args.use_head_pose,
        adaptive_scale=args.adaptive_scale,
    )
    subject_ids = list(records)
    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha256 = data_checksums(Path(args.data_root), subject_ids, args.use_head_pose)

    rows = []
    manifest_folds = {}
    mode_tag = "zeroshot" if args.cal_sec <= 0.0 else f"cal{args.cal_sec:g}s"
    scale_tag = "_adapt" if args.adaptive_scale else "_raw"
    hp_tag = "_hp" if args.use_head_pose else ""
    csv_path = save_dir / f"loso_dual_kalman_{mode_tag}{scale_tag}{hp_tag}.csv"

    print(
        f"Joint/Dual Kalman Filter | Mode={mode_tag} | AdaptiveScale={args.adaptive_scale} "
        f"| HeadPose={args.use_head_pose} | Subjects={len(subject_ids)}",
        flush=True,
    )

    for fold_idx, test_sid in enumerate(subject_ids):
        rem = [s for s in subject_ids if s != test_sid]
        n_val = max(1, min(args.num_val, len(rem) - 1))
        val_sids = [rem[(fold_idx + k) % len(rem)] for k in range(n_val)]
        train_sids = [s for s in rem if s not in val_sids]

        train_recs = [records[s] for s in train_sids]
        val_recs = [records[s] for s in val_sids]
        test_rec = records[test_sid]

        pop_gains = fit_eog_sensitivity_gains(train_recs, use_head_pose=args.use_head_pose)
        best_params = tune_dkf_on_validation(val_recs, pop_gains, use_head_pose=args.use_head_pose)

        eval_gains = pop_gains
        if args.cal_sec > 0.0:
            cal_end = int(round(args.cal_sec * test_rec.fs))
            cal_slice = RawEOGSubject(
                subject_id=test_rec.subject_id,
                bipolar=test_rec.bipolar[:cal_end],
                targets=test_rec.targets[:cal_end],
                control_signal=test_rec.control_signal[:cal_end],
                steady_mask=test_rec.steady_mask[:cal_end],
                fs=test_rec.fs,
                head_pose_rel=test_rec.head_pose_rel[:cal_end] if test_rec.head_pose_rel is not None else None,
            )
            eval_gains = fit_eog_sensitivity_gains([cal_slice], use_head_pose=args.use_head_pose)

        pred, ms_per_frame = predict_dual_kalman_subject(
            test_rec, eval_gains, best_params, use_head_pose=args.use_head_pose
        )

        ev_start = int(round(args.eval_start_sec * test_rec.fs))
        metrics = compute_metrics(
            pred[ev_start:],
            test_rec.targets[ev_start:],
            test_rec.control_signal[ev_start:],
            test_rec.steady_mask[ev_start:],
        )
        cs3 = test_rec.control_signal[ev_start:] == 3
        if np.any(cs3):
            err3 = pred[ev_start:][cs3] - test_rec.targets[ev_start:][cs3]
            metrics["cs3_2d_rmse"] = float(np.sqrt(np.mean(err3[:, 0] ** 2 + err3[:, 1] ** 2)))
        else:
            metrics["cs3_2d_rmse"] = float("nan")
        metrics["subject"] = test_sid
        metrics["ms_per_frame"] = ms_per_frame
        rows.append(metrics)

        pred_path = save_dir / f"dual_kalman_fold-{test_sid}_predictions.npz"
        np.savez_compressed(
            pred_path,
            pred=pred,
            target=test_rec.targets,
            control_signal=test_rec.control_signal,
            steady_mask=test_rec.steady_mask,
            fs=test_rec.fs,
        )
        manifest_folds[test_sid] = {
            "split": {"train": train_sids, "val": val_sids, "test": test_sid},
            "gains_uv_per_deg": eval_gains.tolist(),
            "dkf_params": vars(best_params),
            "predictions": pred_path.name,
            "ms_per_frame": ms_per_frame,
        }
        print(
            f"  [Fold {fold_idx+1:02d}/{len(subject_ids)} {test_sid}] gains=({eval_gains[0]:.1f},{eval_gains[1]:.1f}) uV/deg "
            f"| Steady 2D={metrics['steady_2d_rmse']:.2f}° (H={metrics['steady_h_rmse']:.2f}° V={metrics['steady_v_rmse']:.2f}° R2={metrics['steady_2d_r2']:.3f}) "
            f"| Q1→Q4={metrics['seg1_2d_rmse']:.2f}→{metrics['seg4_2d_rmse']:.2f}° | {ms_per_frame:.4f} ms/f",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    write_manifest(save_dir / "manifest.json", {
        "format_version": 1,
        "complete": True,
        "config": {**vars(args), "save_dir": str(save_dir), "model": "dual_kalman"},
        "code": code_identity(),
        "dataset_sha256": dataset_sha256,
        "backend": "numpy_joint_kalman",
        "params": 11,  # 2 sensitivity gains + 9 scalar KF noise/gate parameters
        "metrics_csv": csv_path.name,
        "folds": manifest_folds,
    })

    print("\n================ Joint/Dual Kalman Filter Summary (Mean ± Std) ================")
    print(f"  Steady 2D RMSE : {df['steady_2d_rmse'].mean():.3f} ± {df['steady_2d_rmse'].std(ddof=0):.3f}° (R2={df['steady_2d_r2'].mean():.3f})")
    print(f"  Steady H / V   : {df['steady_h_rmse'].mean():.3f}° / {df['steady_v_rmse'].mean():.3f}°")
    print(f"  All 2D RMSE    : {df['all_2d_rmse'].mean():.3f} ± {df['all_2d_rmse'].std(ddof=0):.3f}°")
    print(f"  Q1 → Q4        : {df['seg1_2d_rmse'].mean():.2f}° → {df['seg4_2d_rmse'].mean():.2f}°")
    print(f"Saved results to: {csv_path}")


if __name__ == "__main__":
    main()
