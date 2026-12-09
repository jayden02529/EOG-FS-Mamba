"""Strictly causal Axis-Asymmetric Excursion-Gated DSO (AEG-DSO) frontend.

Zero-parameter physical upgrade to `velocity_gated_dso`:
- During normal fixations (|y_pred| <= k_slip * y_std), saccades (w_fix -> 0),
  and blink cooldowns (cooldown > 0), the observer is bit-identical to the
  sealed `velocity_gated_dso`.
- Only when the channel is calm (leak_gate > 0.5, no saccade/blink) AND
  exhibits an abnormally large excursion (|y_pred| > k_slip * y_std, e.g., after
  an electrode slip or baseline step), it releases the 2.5 * y_std clamp and
  accelerates baseline leak proportionally to the excess excursion:
      alpha_eff = min(alpha_max, alpha_leak * (1 + boost_gain * (z - k_slip)))
- Applied asymmetrically to HEOG by default (`apply_v=False`), because VEOG
  contains post-blink physiological recovery tails where calm |y_pred| > 1.5 * y_std
  should remain Huber-clamped.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import scipy.io as sio

try:
    from numba import njit
except ImportError:  # Local Mac fallback without numba

    def njit(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator


from data.dataset import (
    DSO_ASYM_FREQUENCIES_HZ,
    DSO_DEFAULT_THETA,
    HEAD_POSE_MODES,
    SCALE_MODES,
    SubjectRecord,
    VCM_MODES,
    _extract_first_var,
    causal_highpass_butter,
    causal_lowpass,
    causal_online_scale_norm_huber,
    compute_steady_mask,
    soft_blink_compress,
)


@njit(cache=True)
def causal_online_scale_huber_aeg(
    x, fs, tau_std_s=60.0, init_std=150.0, init_weight_s=2.0, huber_k=2.5, variable_step=True,
):
    """Exact replica of sealed `data.dso.causal_online_scale_huber`."""
    n, c = x.shape
    alpha_min = 1.0 / max(tau_std_s * fs, 1.0)
    t0 = max(1.0, init_weight_s * fs)
    out = np.empty((n, c), dtype=np.float32)
    var = np.full(c, init_std * init_std, dtype=np.float64)
    for i in range(n):
        alpha = max(1.0 / (i + t0), alpha_min) if variable_step else alpha_min
        for j in range(c):
            val = float(x[i, j])
            std = np.sqrt(max(var[j], 1e-6))
            lim = huber_k * std
            eff = val
            if eff > lim:
                eff = lim
            elif eff < -lim:
                eff = -lim
            var[j] = (1.0 - alpha) * var[j] + alpha * eff * eff
            out[i, j] = np.float32(val / np.sqrt(max(var[j], 1e-6)))
    return out


@njit(cache=True)
def velocity_gated_aeg_dso(
    x,
    fs,
    f_leak,
    theta=3.5,
    tau_slope_s=5.0,
    tau_noise_s=10.0,
    blink_guard=True,
    slope_clip_uv_s=200.0,
    k_slip=1.5,
    boost_gain=5.0,
    alpha_max=0.08,
):
    """Strictly causal DSO with calm-excursion unclipped leak recovery.

    Setting `boost_gain < 0.0` (or `k_slip >= 1e9`) disables the AEG recovery
    branch and reproduces the sealed `velocity_gated_dso` bit-for-bit.
    """
    n, c = x.shape
    dt = 1.0 / fs
    alpha_leak = 1.0 - np.exp(-2.0 * np.pi * f_leak * dt)
    alpha_slope_min = 1.0 / max(tau_slope_s * fs, 1.0)
    t0_slope = 0.5 * fs
    alpha_noise_min = 1.0 / max(tau_noise_s * fs, 1.0)
    t0_noise = 1.0 * fs
    alpha_y_min = 1.0 / max(60.0 * fs, 1.0)
    t0_y = 2.0 * fs
    cooldown_len = int(round(0.25 * fs))
    enable_aeg = (boost_gain >= 0.0) and (k_slip < 1e6)

    out = np.empty((n, c), dtype=np.float32)
    b = np.empty(c, dtype=np.float64)
    slope = np.zeros(c, dtype=np.float64)
    r_var = np.full(c, 2.5 * 2.5, dtype=np.float64)
    y_var = np.full(c, 150.0 * 150.0, dtype=np.float64)
    cooldown = np.zeros(c, dtype=np.int32)
    fix_count = np.zeros(c, dtype=np.float64)

    for j in range(c):
        b[j] = float(x[0, j])
        out[0, j] = 0.0

    for i in range(1, n):
        a_n = max(1.0 / (i + t0_noise), alpha_noise_min)
        a_y = max(1.0 / (i + t0_y), alpha_y_min)
        for j in range(c):
            xi = float(x[i, j])
            dx = xi - float(x[i - 1, j])
            r = dx - slope[j] * dt
            r_abs = abs(r)

            r_std = np.sqrt(max(r_var[j], 0.25))
            r_eff = min(r_abs, 2.0 * r_std)
            r_var[j] = (1.0 - a_n) * r_var[j] + a_n * r_eff * r_eff

            thresh = theta * r_std
            ratio = r_abs / max(thresh, 1e-6)
            w_fix = 1.0 / (1.0 + ratio * ratio * ratio * ratio)

            if blink_guard:
                if r_abs > max(3.5 * thresh, 12.0):
                    cooldown[j] = cooldown_len
                elif cooldown[j] > 0:
                    cooldown[j] -= 1
                leak_gate = 0.0 if cooldown[j] > 0 else w_fix
                slope_gate = 0.0 if cooldown[j] > 0 else w_fix
            else:
                leak_gate = w_fix
                slope_gate = w_fix

            fix_count[j] += slope_gate
            a_s = max(1.0 / (fix_count[j] + t0_slope), alpha_slope_min) * slope_gate
            raw_s = dx / dt
            if raw_s > slope_clip_uv_s:
                raw_s = slope_clip_uv_s
            elif raw_s < -slope_clip_uv_s:
                raw_s = -slope_clip_uv_s
            slope[j] = (1.0 - a_s) * slope[j] + a_s * raw_s

            b_pred = b[j] + slope[j] * dt
            y_pred = xi - b_pred
            y_std = np.sqrt(max(y_var[j], 100.0))
            lim = 2.5 * y_std
            y_clip = y_pred
            if y_clip > lim:
                y_clip = lim
            elif y_clip < -lim:
                y_clip = -lim

            a_eff = alpha_leak
            y_for_leak = y_clip
            if enable_aeg and leak_gate > 0.5:
                z = abs(y_pred) / y_std
                if z > k_slip:
                    y_for_leak = y_pred
                    a_eff = min(alpha_max, alpha_leak * (1.0 + boost_gain * (z - k_slip)))

            b[j] = b_pred + a_eff * leak_gate * y_for_leak
            y = xi - b[j]

            y_eff = y
            if y_eff > lim:
                y_eff = lim
            elif y_eff < -lim:
                y_eff = -lim
            y_var[j] = (1.0 - a_y) * y_var[j] + a_y * y_eff * y_eff

            out[i, j] = np.float32(y)
    return out


def load_subject_record_aeg(
    subject_dir: str,
    subject_id: str,
    *,
    k_slip: float = 1.5,
    boost_gain: float = 5.0,
    alpha_max: float = 0.08,
    apply_h: bool = True,
    apply_v: bool = False,
    raw_fs: float = 256.0,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    use_velocity: bool = True,
    use_head_pose: bool = False,
    blink_suppress: bool = True,
    rt_ms: float = 250.0,
    scale_mode: str = "adaptive",
    vcm_mode: str = "none",
    head_pose_mode: str = "raw",
    dso_theta: float = DSO_DEFAULT_THETA,
) -> SubjectRecord:
    """Mirror of `data.dataset.load_subject_record` (`dso_asym_8ch`) using AEG-DSO."""
    if vcm_mode not in VCM_MODES:
        raise ValueError(f"Unknown vcm_mode {vcm_mode!r}.")
    if head_pose_mode not in HEAD_POSE_MODES:
        raise ValueError(f"Unknown head_pose_mode {head_pose_mode!r}.")
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"Unknown scale_mode {scale_mode!r}.")

    eog = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "EOG.mat")))
    ga = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "Target_GA_stream.mat")))
    cs = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "ControlSignal.mat"))).squeeze()
    pd_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "PD.mat")))))
    dist_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "Dist_screen.mat")))))

    valid_mask = np.round(cs).astype(np.int64) != 30
    eog = eog[:, valid_mask]
    ga = ga[:, valid_mask]
    cs = np.round(cs[valid_mask]).astype(np.int64)

    heog = eog[3] - eog[2]
    veog = eog[0] - eog[1]
    bipolar = np.stack([heog, veog], axis=-1).astype(np.float32)
    targets = ga.T.astype(np.float32)

    if lowpass_hz is not None and lowpass_hz > 0:
        bipolar = causal_lowpass(bipolar, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)

    fs = raw_fs / float(downsample)
    if downsample > 1:
        bipolar = bipolar[::downsample]
        targets = targets[::downsample]
        cs = cs[::downsample]

    b_h = boost_gain if apply_h else -1.0
    b_v = boost_gain if apply_v else -1.0

    qdc = [
        np.concatenate(
            (
                velocity_gated_aeg_dso(
                    bipolar[:, 0:1], fs, f_h, dso_theta,
                    k_slip=k_slip, boost_gain=b_h, alpha_max=alpha_max,
                ),
                velocity_gated_aeg_dso(
                    bipolar[:, 1:2], fs, f_v, dso_theta,
                    k_slip=k_slip, boost_gain=b_v, alpha_max=alpha_max,
                ),
            ),
            axis=-1,
        )
        for f_h, f_v in zip(DSO_ASYM_FREQUENCIES_HZ["h"], DSO_ASYM_FREQUENCIES_HZ["v"], strict=True)
    ]

    if scale_mode == "fixed":
        feat_list = [stream / 150.0 for stream in qdc]
    elif scale_mode == "shared_fast_frozen":
        from data.dso import causal_blink_cooldown_mask, causal_online_scale_std_frozen

        freeze_mask = causal_blink_cooldown_mask(bipolar, fs=fs, theta=dso_theta)
        shared_std = causal_online_scale_std_frozen(
            qdc[-1], fs=fs, freeze_mask=freeze_mask, variable_step=True,
        )
        feat_list = [(stream / shared_std).astype(np.float32) for stream in qdc]
    else:
        variable_step = scale_mode == "adaptive"
        feat_list = [causal_online_scale_huber_aeg(stream, fs=fs, variable_step=variable_step) for stream in qdc]

    if blink_suppress:
        feat_list = [soft_blink_compress(stream, limit=6.0) for stream in feat_list]

    if use_velocity:
        qdc_fast = feat_list[-1]
        vel = np.zeros_like(qdc_fast)
        vel[1:] = (qdc_fast[1:] - qdc_fast[:-1]) * (fs / 10.0)
        vel = np.clip(vel, -10.0, 10.0)
        feat_list.append(vel)

    if vcm_mode == "zero":
        feat_list.append(np.zeros((len(bipolar), 1), dtype=np.float32))
    elif vcm_mode == "causal":
        v_cm = (0.5 * (eog[0].astype(np.float64) + eog[1])).astype(np.float32)[:, None]
        if lowpass_hz is not None and lowpass_hz > 0:
            v_cm = causal_lowpass(v_cm, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)
        if downsample > 1:
            v_cm = v_cm[::downsample]
        v_cm = causal_highpass_butter(v_cm, fs=fs, cutoff_hz=0.5, order=2)
        if scale_mode == "fixed":
            v_cm = v_cm / 150.0
        else:
            v_cm = causal_online_scale_norm_huber(
                v_cm, fs=fs, variable_step=scale_mode in ("adaptive", "shared_fast_frozen")
            )
        feat_list.append(soft_blink_compress(v_cm, limit=6.0) if blink_suppress else v_cm)

    head_pose_dc: Optional[np.ndarray] = None
    head_pose_slice = None
    if use_head_pose:
        hp_path = os.path.join(subject_dir, "Head_Pose.mat")
        if os.path.exists(hp_path):
            hp_start = sum(arr.shape[-1] for arr in feat_list)
            hp = _extract_first_var(sio.loadmat(hp_path))[:, valid_mask].T.astype(np.float32)
            if downsample > 1:
                hp = hp[::downsample]
            if head_pose_mode in ("causal_hpf", "causal_decoupled"):
                hp_rel = hp - hp[0:1]
                hp_ac = causal_highpass_butter(hp_rel, fs=fs, cutoff_hz=0.01, order=2)
                hp_norm = hp_ac / 20.0
                if head_pose_mode == "causal_decoupled":
                    head_pose_dc = (hp_rel - hp_ac)[:, :2].astype(np.float32)
            else:
                hp_norm = hp / 20.0
            hp_vel = np.zeros_like(hp_norm)
            hp_vel[1:] = (hp_norm[1:] - hp_norm[:-1]) * (fs / 10.0)
            hp_vel = np.clip(hp_vel, -10.0, 10.0)
            if head_pose_mode == "vel_only":
                feat_list.append(hp_vel)
            else:
                feat_list.extend([hp_norm, hp_vel])
            hp_end = sum(arr.shape[-1] for arr in feat_list)
            head_pose_slice = (hp_start, hp_end)

    features = np.concatenate(feat_list, axis=-1).astype(np.float32)
    steady_mask = compute_steady_mask(targets, fs=fs, rt_ms=rt_ms)

    return SubjectRecord(
        subject_id=subject_id,
        features=features,
        targets=targets,
        control_signal=cs,
        steady_mask=steady_mask,
        fs=fs,
        pd=pd_val,
        dist_screen=dist_val,
        n_qdc_scales=len(qdc),
        use_velocity=use_velocity,
        vcm_mode=vcm_mode,
        head_pose_dc=head_pose_dc,
        head_pose_slice=head_pose_slice,
    )


def load_all_subjects_aeg(
    data_root: str,
    **kwargs,
) -> Dict[str, SubjectRecord]:
    """Load all subject folders (S1, S2, ...) sorted numerically with AEG-DSO."""
    subj_dirs = sorted(
        [d for d in os.listdir(data_root) if d.startswith("S") and os.path.isdir(os.path.join(data_root, d))],
        key=lambda x: int(x[1:]),
    )
    if not subj_dirs:
        raise FileNotFoundError(f"No subject directories (S1, S2, ...) found under: {data_root}")
    return {
        sid: load_subject_record_aeg(
            subject_dir=os.path.join(data_root, sid),
            subject_id=sid,
            **kwargs,
        )
        for sid in subj_dirs
    }


def verify_strict_causality(n: int = 2000, t_cut: int = 1234) -> float:
    """Verify prefix invariance (zero future leakage) of `velocity_gated_aeg_dso`."""
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 200.0, size=(n, 1)).astype(np.float32)
    x[800:] -= 650.0  # Inject synthetic electrode slip
    x_pert = x.copy()
    x_pert[t_cut:] += 1200.0
    y_ref = velocity_gated_aeg_dso(x, 64.0, 0.004, 3.5, k_slip=1.5, boost_gain=8.0)
    y_pert = velocity_gated_aeg_dso(x_pert, 64.0, 0.004, 3.5, k_slip=1.5, boost_gain=8.0)
    return float(np.max(np.abs(y_ref[:t_cut] - y_pert[:t_cut])))
