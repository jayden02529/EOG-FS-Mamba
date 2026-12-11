"""Causal HPF and DSO feature extraction for University of Malta EOG recordings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.signal import butter, lfilter, lfilter_zi
import torch
from torch.utils.data import Dataset


FRONTEND_MODES = ("hpf", "dso_6ch", "dso_8ch", "dso_asym_8ch", "aeg_dso_asym_8ch")
SCALE_MODES = ("fixed", "fixed_ema", "adaptive", "shared_fast_frozen")
VCM_MODES = ("none", "zero", "causal")
HEAD_POSE_MODES = ("raw", "causal_hpf", "vel_only", "causal_decoupled")
DSO_FREQUENCIES_HZ = {"dso_6ch": (0.008, 0.025), "dso_8ch": (0.004, 0.012, 0.035)}
DSO_ASYM_FREQUENCIES_HZ = {"h": (0.004, 0.012, 0.035), "v": (0.008, 0.025, 0.060)}
DSO_DEFAULT_THETA = 3.5
QDC_DRIFT_GAINS = {1: (1.0,), 2: (1.0, 0.35), 3: (1.0, 0.45, 0.15)}


def resolve_dso_settings(
    frontend: str,
    dso_f_slow: Optional[float] = None,
    dso_f_fast: Optional[float] = None,
    dso_theta: Optional[float] = None,
) -> Optional[Tuple[Tuple[float, ...] | Dict[str, Tuple[float, ...]], float]]:
    """Resolve DSO frequencies and gate threshold; HPF has no DSO settings."""
    if frontend not in FRONTEND_MODES:
        raise ValueError(f"Unknown frontend {frontend!r}; expected {', '.join(FRONTEND_MODES)}.")
    if frontend == "hpf":
        if any(value is not None for value in (dso_f_slow, dso_f_fast, dso_theta)):
            raise ValueError("DSO settings require a DSO frontend.")
        return None

    theta = DSO_DEFAULT_THETA if dso_theta is None else dso_theta
    if not np.isfinite(theta) or theta <= 0.0:
        raise ValueError("DSO frequencies and theta must be finite and positive.")
    if frontend in ("dso_asym_8ch", "aeg_dso_asym_8ch"):
        if dso_f_slow is not None or dso_f_fast is not None:
            raise ValueError(
                "--dso_f_slow and --dso_f_fast apply to symmetric DSO only. "
                f"{frontend} uses fixed per-axis frequencies."
            )
        return DSO_ASYM_FREQUENCIES_HZ.copy(), theta

    defaults = DSO_FREQUENCIES_HZ[frontend]
    frequencies = (
        defaults[0] if dso_f_slow is None else dso_f_slow,
        *defaults[1:-1],
        defaults[-1] if dso_f_fast is None else dso_f_fast,
    )
    if not all(np.isfinite(value) and value > 0.0 for value in frequencies):
        raise ValueError("DSO frequencies and theta must be finite and positive.")
    if any(slow >= fast for slow, fast in zip(frequencies, frequencies[1:])):
        raise ValueError("DSO frequencies must be strictly increasing.")
    return frequencies, theta


@dataclass
class SubjectRecord:
    subject_id: str
    features: np.ndarray        # (N, C) float32: [QDC H/V pairs, velocity H/V, optional VCM and head pose]
    targets: np.ndarray         # (N, 2) float32, [horizontal_deg, vertical_deg]
    control_signal: np.ndarray  # (N,) int64, 1=saccade1, 2=saccade2, 3=blink
    steady_mask: np.ndarray     # (N,) bool, True when >= rt_ms after any target jump
    fs: float
    pd: float
    dist_screen: float
    n_qdc_scales: int = 2
    use_velocity: bool = True
    vcm_mode: str = "none"
    head_pose_dc: Optional[np.ndarray] = None  # (N, 2) float32 causal slow [yaw, pitch] DC in degrees
    head_pose_slice: Optional[Tuple[int, int]] = None  # (start, stop) feature columns for head pose

    @property
    def vel_slice(self) -> Optional[Tuple[int, int]]:
        first = 2 * self.n_qdc_scales
        if self.use_velocity and self.features.shape[-1] >= first + 2:
            return first, first + 2
        return None


def _extract_first_var(mat_dict: dict) -> np.ndarray:
    for k, v in mat_dict.items():
        if not k.startswith("__"):
            return np.asarray(v)
    raise ValueError("No valid MATLAB variable found in .mat file.")


def causal_lowpass(x: np.ndarray, fs: float, cutoff_hz: float = 15.0, order: int = 2) -> np.ndarray:
    """Strictly causal Butterworth low-pass filter with steady-state zi initialization."""
    nyq = 0.5 * fs
    if cutoff_hz >= nyq:
        return x.astype(np.float32, copy=True)
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    zi = lfilter_zi(b, a)
    out = np.empty_like(x, dtype=np.float32)
    for c in range(x.shape[1]):
        y, _ = lfilter(b, a, x[:, c].astype(np.float64), zi=zi * float(x[0, c]))
        out[:, c] = y.astype(np.float32)
    return out


def causal_highpass_butter(x: np.ndarray, fs: float, cutoff_hz: float = 0.01, order: int = 2) -> np.ndarray:
    """Strictly causal 2nd-order Butterworth high-pass with lfilter_zi steady-state init."""
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="high")
    zi = lfilter_zi(b, a)
    out = np.empty_like(x, dtype=np.float32)
    for c in range(x.shape[1]):
        y, _ = lfilter(b, a, x[:, c].astype(np.float64), zi=zi * float(x[0, c]))
        out[:, c] = y.astype(np.float32)
    return out


def soft_blink_compress(x: np.ndarray, limit: float = 6.0) -> np.ndarray:
    """Zero-group-delay smooth saturation: linear for normal saccades, bounds extreme blink spikes."""
    return (limit * np.tanh(x / limit)).astype(np.float32)


def causal_online_scale_norm_huber(
    x: np.ndarray,
    fs: float,
    tau_std_s: float = 60.0,
    init_std: float = 150.0,
    init_weight_s: float = 2.0,
    huber_k: float = 2.5,
    *,
    variable_step: bool = True,
) -> np.ndarray:
    """Normalize by a causal Huber-weighted running scale.

    Both schedules use the same initial scale and steady step size. The variable
    schedule uses a larger step during cold start.
    """
    alpha_min = 1.0 / max(tau_std_s * fs, 1.0)
    t0 = max(1.0, init_weight_s * fs)
    n, c = x.shape
    out = np.empty((n, c), dtype=np.float32)
    var = np.full(c, init_std ** 2, dtype=np.float64)
    for i in range(n):
        alpha = max(1.0 / (i + t0), alpha_min) if variable_step else alpha_min
        val = x[i].astype(np.float64)
        std = np.sqrt(np.maximum(var, 1e-6))
        abs_val = np.abs(val)
        eff_val = np.where(abs_val <= huber_k * std, val, np.sign(val) * huber_k * std)
        var = (1.0 - alpha) * var + alpha * (eff_val * eff_val)
        out[i] = (val / np.sqrt(np.maximum(var, 1e-6))).astype(np.float32)
    return out


def compute_steady_mask(targets: np.ndarray, fs: float, rt_ms: float = 250.0, jump_thresh_deg: float = 0.5) -> np.ndarray:
    """Mark frames at least `rt_ms` after any stimulus target jump as steady-state fixation frames."""
    n = len(targets)
    mask = np.ones(n, dtype=bool)
    rt_samples = max(1, int(round((rt_ms / 1000.0) * fs)))
    diffs = np.linalg.norm(np.diff(targets, axis=0), axis=-1)
    jump_indices = np.where(diffs > jump_thresh_deg)[0] + 1
    for j in jump_indices:
        mask[j : min(n, j + rt_samples)] = False
    return mask


def compute_late_transition_mask(
    targets: np.ndarray, fs: float, rt_ms: float = 250.0, jump_thresh_deg: float = 0.5
) -> np.ndarray:
    """Select the second half of the transition after the most recent target jump."""
    rt_frames = max(1, int(round(rt_ms / 1000.0 * fs)))
    early_frames = max(0, int(round(0.5 * rt_ms / 1000.0 * fs)))
    jumps = np.flatnonzero(np.linalg.norm(np.diff(targets, axis=0), axis=-1) > jump_thresh_deg) + 1
    last_jump = np.full(len(targets), -rt_frames, dtype=np.int64)
    last_jump[jumps] = jumps
    age = np.arange(len(targets)) - np.maximum.accumulate(last_jump)
    return (age >= early_frames) & (age < rt_frames)


def load_subject_record(
    subject_dir: str,
    subject_id: str,
    raw_fs: float = 256.0,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    hp_slow_hz: float = 0.01,
    hp_fast_hz: float = 0.03,
    use_velocity: bool = True,
    use_head_pose: bool = False,
    online_scale_norm: bool = False,
    blink_suppress: bool = True,
    rt_ms: float = 250.0,
    *,
    scale_mode: Optional[str] = None,
    frontend: str = "hpf",
    dso_f_slow: Optional[float] = None,
    dso_f_fast: Optional[float] = None,
    dso_theta: Optional[float] = None,
    vcm_mode: str = "none",
    head_pose_mode: str = "raw",
    hp_cutoff_hz: float = 0.01,
) -> SubjectRecord:
    """Load and causally preprocess a University of Malta EOG subject.

    An explicit scale_mode overrides online_scale_norm. The modes are fixed
    division by 150, fixed-step Huber EMA (fixed_ema), and variable-step Huber EMA
    (adaptive).
    """
    if vcm_mode not in VCM_MODES:
        raise ValueError(f"Unknown vcm_mode {vcm_mode!r}; expected {', '.join(VCM_MODES)}.")
    if head_pose_mode not in HEAD_POSE_MODES:
        raise ValueError(f"Unknown head_pose_mode {head_pose_mode!r}; expected {', '.join(HEAD_POSE_MODES)}.")
    dso_settings = resolve_dso_settings(frontend, dso_f_slow, dso_f_fast, dso_theta)
    if scale_mode is None:
        scale_mode = "adaptive" if online_scale_norm else "fixed"
    elif scale_mode not in SCALE_MODES:
        raise ValueError(f"Unknown scale_mode {scale_mode!r}; expected {', '.join(SCALE_MODES)}.")

    eog = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "EOG.mat")))            # (4, N)
    ga = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "Target_GA_stream.mat")))  # (2, N)
    cs = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "ControlSignal.mat"))).squeeze()  # (N,)
    pd_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "PD.mat")))))
    dist_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "Dist_screen.mat")))))

    valid_mask = np.round(cs).astype(np.int64) != 30
    eog = eog[:, valid_mask]
    ga = ga[:, valid_mask]
    cs = np.round(cs[valid_mask]).astype(np.int64)

    heog = eog[3] - eog[2]
    veog = eog[0] - eog[1]
    bipolar = np.stack([heog, veog], axis=-1).astype(np.float32)  # (N, 2)
    targets = ga.T.astype(np.float32)                             # (N, 2)

    if lowpass_hz is not None and lowpass_hz > 0:
        bipolar = causal_lowpass(bipolar, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)

    fs = raw_fs / float(downsample)
    if downsample > 1:
        bipolar = bipolar[::downsample]
        targets = targets[::downsample]
        cs = cs[::downsample]

    if dso_settings is None:
        qdc = [
            causal_highpass_butter(bipolar, fs=fs, cutoff_hz=cutoff, order=2)
            for cutoff in (hp_slow_hz, hp_fast_hz)
        ]
        scale_huber = causal_online_scale_norm_huber
    else:
        from data.dso import causal_online_scale_huber, velocity_gated_dso

        frequencies, theta = dso_settings
        if frontend == "aeg_dso_asym_8ch":
            from exp_v4_aeg_dso.aeg_dso import velocity_gated_aeg_dso

            qdc = [
                np.concatenate(
                    (
                        velocity_gated_aeg_dso(
                            bipolar[:, 0:1], fs, f_h, theta,
                            k_slip=1.5, boost_gain=5.0, alpha_max=0.08,
                        ),
                        velocity_gated_aeg_dso(
                            bipolar[:, 1:2], fs, f_v, theta,
                            k_slip=1.5, boost_gain=-1.0, alpha_max=0.08,
                        ),
                    ),
                    axis=-1,
                )
                for f_h, f_v in zip(frequencies["h"], frequencies["v"], strict=True)
            ]
        elif isinstance(frequencies, dict):
            qdc = [
                np.concatenate(
                    (
                        velocity_gated_dso(bipolar[:, 0:1], fs, f_h, theta),
                        velocity_gated_dso(bipolar[:, 1:2], fs, f_v, theta),
                    ),
                    axis=-1,
                )
                for f_h, f_v in zip(frequencies["h"], frequencies["v"], strict=True)
            ]
        else:
            qdc = [velocity_gated_dso(bipolar, fs, frequency, theta) for frequency in frequencies]
        scale_huber = causal_online_scale_huber

    if scale_mode == "fixed":
        feat_list = [stream / 150.0 for stream in qdc]
    elif scale_mode == "shared_fast_frozen":
        from data.dso import causal_blink_cooldown_mask, causal_online_scale_std_frozen

        blink_theta = dso_settings[1] if dso_settings is not None else DSO_DEFAULT_THETA
        freeze_mask = causal_blink_cooldown_mask(bipolar, fs=fs, theta=blink_theta)
        shared_std = causal_online_scale_std_frozen(
            qdc[-1], fs=fs, freeze_mask=freeze_mask, variable_step=True,
        )
        feat_list = [(stream / shared_std).astype(np.float32) for stream in qdc]
    else:
        variable_step = scale_mode == "adaptive"
        feat_list = [scale_huber(stream, fs=fs, variable_step=variable_step) for stream in qdc]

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
            v_cm = scale_huber(v_cm, fs=fs, variable_step=scale_mode in ("adaptive", "shared_fast_frozen"))
        feat_list.append(soft_blink_compress(v_cm, limit=6.0) if blink_suppress else v_cm)

    head_pose_dc: Optional[np.ndarray] = None
    head_pose_slice: Optional[Tuple[int, int]] = None
    if use_head_pose:
        hp_path = os.path.join(subject_dir, "Head_Pose.mat")
        if os.path.exists(hp_path):
            hp_start = sum(arr.shape[-1] for arr in feat_list)
            hp = _extract_first_var(sio.loadmat(hp_path))[:, valid_mask].T.astype(np.float32)
            if downsample > 1:
                hp = hp[::downsample]
            if head_pose_mode in ("causal_hpf", "causal_decoupled"):
                hp_rel = hp - hp[0:1]
                hp_ac = causal_highpass_butter(hp_rel, fs=fs, cutoff_hz=hp_cutoff_hz, order=2)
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


def load_all_subjects(
    data_root: str,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    hp_slow_hz: float = 0.01,
    hp_fast_hz: float = 0.03,
    use_velocity: bool = True,
    use_head_pose: bool = False,
    online_scale_norm: bool = False,
    blink_suppress: bool = True,
    rt_ms: float = 250.0,
    *,
    scale_mode: Optional[str] = None,
    frontend: str = "hpf",
    dso_f_slow: Optional[float] = None,
    dso_f_fast: Optional[float] = None,
    dso_theta: Optional[float] = None,
    vcm_mode: str = "none",
    head_pose_mode: str = "raw",
    hp_cutoff_hz: float = 0.01,
) -> Dict[str, SubjectRecord]:
    """Load all subject folders (S1, S2, ...) sorted numerically."""
    subj_dirs = sorted(
        [d for d in os.listdir(data_root) if d.startswith("S") and os.path.isdir(os.path.join(data_root, d))],
        key=lambda x: int(x[1:]),
    )
    if not subj_dirs:
        raise FileNotFoundError(f"No subject directories (S1, S2, ...) found under: {data_root}")

    records: Dict[str, SubjectRecord] = {}
    for sid in subj_dirs:
        records[sid] = load_subject_record(
            subject_dir=os.path.join(data_root, sid),
            subject_id=sid,
            downsample=downsample,
            lowpass_hz=lowpass_hz,
            hp_slow_hz=hp_slow_hz,
            hp_fast_hz=hp_fast_hz,
            use_velocity=use_velocity,
            use_head_pose=use_head_pose,
            online_scale_norm=online_scale_norm,
            blink_suppress=blink_suppress,
            rt_ms=rt_ms,
            scale_mode=scale_mode,
            frontend=frontend,
            dso_f_slow=dso_f_slow,
            dso_f_fast=dso_f_fast,
            dso_theta=dso_theta,
            vcm_mode=vcm_mode,
            head_pose_mode=head_pose_mode,
            hp_cutoff_hz=hp_cutoff_hz,
        )
    return records


class EOGWindowDataset(Dataset):
    """Sliding-window dataset with physics-informed EOG augmentation."""

    def __init__(
        self,
        records: List[SubjectRecord],
        win_sec: float = 8.0,
        stride_sec: float = 2.0,
        augment: bool = False,
        mask_aug: bool = True,
        drift_std: float = 0.25,
        rot_deg: float = 8.0,
        *,
        late_transition_masks: Optional[List[np.ndarray]] = None,
        gain_aug: float = 0.0,
    ):
        if not 0.0 <= gain_aug < 1.0:
            raise ValueError("gain_aug must satisfy 0.0 <= gain_aug < 1.0.")
        self.records = records
        self.augment = augment
        self.mask_aug = mask_aug
        self.drift_std = drift_std
        self.rot_deg = rot_deg
        self.gain_aug = gain_aug
        self.late_transition_masks = late_transition_masks
        self.samples: List[Tuple[int, int, int]] = []

        for r_idx, rec in enumerate(records):
            win_len = int(round(win_sec * rec.fs))
            stride = max(1, int(round(stride_sec * rec.fs)))
            n = len(rec.targets)
            for start in range(0, n - win_len + 1, stride):
                self.samples.append((r_idx, start, start + win_len))

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentation(
        self, x: np.ndarray, fs: float, *, n_qdc_scales: int = 2, use_velocity: bool = True,
        vcm_mode: str = "none",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply rotation, axis gain, baseline drift and transient perturbations."""
        L, C = x.shape
        x_aug = x.copy()
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, None]
        qdc_pairs = [slice(start, start + 2) for start in range(0, 2 * min(n_qdc_scales, C // 2), 2)]
        velocity_start = 2 * n_qdc_scales
        has_velocity = use_velocity and C >= velocity_start + 2
        vcm_index = velocity_start + 2 * has_velocity

        # 1. Small-angle electrode crosstalk rotation across all EOG H/V pairs
        if self.rot_deg > 0.0:
            theta = np.deg2rad(np.random.uniform(-self.rot_deg, self.rot_deg))
            c_t, s_t = np.cos(theta), np.sin(theta)
            rot = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float32)
            for pair in qdc_pairs:
                x_aug[:, pair] = x_aug[:, pair] @ rot.T
            if has_velocity:
                vel = slice(velocity_start, velocity_start + 2)
                x_aug[:, vel] = x_aug[:, vel] @ rot.T

        if self.gain_aug > 0.0:
            axis_gain = np.random.uniform(1.0 - self.gain_aug, 1.0 + self.gain_aug, size=2).astype(np.float32)
            for pair in qdc_pairs:
                x_aug[:, pair] *= axis_gain
            if has_velocity:
                x_aug[:, velocity_start:velocity_start + 2] *= axis_gain
            if vcm_mode == "causal":
                x_aug[:, vcm_index] *= axis_gain[1]

        # 2. Synthetic slow baseline drift, attenuated in faster QDC streams.
        offset = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        slope = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        amp = np.random.normal(0.0, self.drift_std * 0.5, size=(1, 2)).astype(np.float32)
        phase = np.random.uniform(0.0, 2.0 * np.pi, size=(1, 2)).astype(np.float32)
        syn_drift = offset + slope * t + amp * np.sin(np.pi * t + phase)
        for pair, gain in zip(qdc_pairs, QDC_DRIFT_GAINS[n_qdc_scales]):
            x_aug[:, pair] += gain * syn_drift

        # 3. Physics-aware perturbation masks (optional, toggleable via --no_mask_aug)
        if self.mask_aug:
            # (a) Short temporal span masking (0.15-0.35s): teaches causal state-hold across brief artifacts
            if np.random.rand() < 0.35:
                n_spans = np.random.randint(1, 3)
                for _ in range(n_spans):
                    span_len = int(round(np.random.uniform(0.15, 0.35) * fs))
                    if 1 <= span_len < L:
                        s0 = np.random.randint(0, L - span_len)
                        x_aug[s0 : s0 + span_len, :] = np.random.normal(0.0, 0.05, size=(span_len, C)).astype(np.float32)

            # (b) Sub-band dropout masks one QDC pair. Keep the two-scale RNG sequence.
            if len(qdc_pairs) >= 2 and np.random.rand() < 0.15:
                pair = qdc_pairs[int(np.random.rand() * len(qdc_pairs))]
                x_aug[:, pair] = 0.0

            # (c) Synthetic VEOG blink spike injection (0.15-0.25s Gaussian pulse on vertical EOG)
            if np.random.rand() < 0.30:
                width_s = np.random.uniform(0.15, 0.25)
                sigma = max(1.0, (width_s * fs) / 4.0)
                center = np.random.uniform(0.1 * L, 0.9 * L)
                idx = np.arange(L, dtype=np.float32)
                blink_amp = float(np.random.uniform(1.5, 4.0) * np.random.choice([-1.0, 1.0]))
                pulse = blink_amp * np.exp(-0.5 * ((idx - center) / sigma) ** 2)
                for pair in qdc_pairs:
                    vertical = pair.start + 1
                    x_aug[:, vertical] = np.clip(x_aug[:, vertical] + pulse, -6.0, 6.0)
                if has_velocity:
                    dpulse = np.zeros_like(pulse)
                    dpulse[1:] = (pulse[1:] - pulse[:-1]) * (fs / 10.0)
                    vertical_velocity = velocity_start + 1
                    x_aug[:, vertical_velocity] = np.clip(x_aug[:, vertical_velocity] + dpulse, -10.0, 10.0)
                if vcm_mode == "causal":
                    x_aug[:, vcm_index] = np.clip(x_aug[:, vcm_index] + 0.8 * pulse, -6.0, 6.0)

        if vcm_mode == "zero":
            # Preserve the control channel even when span masking writes noise to every column.
            x_aug[:, vcm_index] = 0.0
        return x_aug, syn_drift

    def __getitem__(self, idx: int):
        r_idx, start, end = self.samples[idx]
        rec = self.records[r_idx]
        x = rec.features[start:end]
        y = rec.targets[start:end]
        cs = rec.control_signal[start:end]
        steady = rec.steady_mask[start:end].astype(np.float32)

        if self.augment:
            x, syn_drift = self._apply_augmentation(
                x, rec.fs, n_qdc_scales=rec.n_qdc_scales, use_velocity=rec.use_velocity, vcm_mode=rec.vcm_mode,
            )
        else:
            syn_drift = np.zeros((len(y), 2), dtype=np.float32)

        sample = (
            torch.from_numpy(x.copy()),
            torch.from_numpy(y.copy()),
            torch.from_numpy(cs.copy()),
            torch.from_numpy(syn_drift.copy()),
            torch.from_numpy(steady.copy()),
        )
        if self.late_transition_masks is None:
            return sample
        late = self.late_transition_masks[r_idx][start:end].astype(np.float32)
        return (*sample, torch.from_numpy(late))
