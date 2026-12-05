"""Data loading and strictly causal preprocessing for University of Malta EOG datasets.

Module 1 + Module 3 Pipeline (strictly causal, zero future lookahead):
  1. Bipolar channels: HEOG = E4 - E3, VEOG = E1 - E2.
  2. Causal 2nd-order Butterworth 15 Hz low-pass + downsampling (256 Hz -> 64 Hz).
  3. Dual-timescale 2nd-order causal Butterworth high-pass (lfilter_zi steady-state init):
       - Slow quasi-DC (0.01 Hz): preserves sustained fixation plateaus.
       - Fast quasi-DC (0.03 Hz): eliminates strong electrode polarization ramp drift (S5/S9).
  4. Zero-delay soft blink compression + Variable-Step Cold-Start Huber causal online
     scale normalization (fast 5-10s lock-in, then 60s steady tracking).
  5. Causal first-order velocity stream (drift-immune).
  6. Physics-aware training perturbation masks (temporal span mask, sub-band dropout,
     synthetic VEOG blink spike injection).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.signal import butter, lfilter, lfilter_zi
import torch
from torch.utils.data import Dataset


@dataclass
class SubjectRecord:
    subject_id: str
    features: np.ndarray        # (N, C) float32: [qdc_slow(2), qdc_fast(2), vel(2), (head_pose(6))]
    targets: np.ndarray         # (N, 2) float32, [horizontal_deg, vertical_deg]
    control_signal: np.ndarray  # (N,) int64, 1=saccade1, 2=saccade2, 3=blink
    steady_mask: np.ndarray     # (N,) bool, True when >= rt_ms after any target jump
    fs: float
    pd: float
    dist_screen: float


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
) -> SubjectRecord:
    """Load and causally preprocess a University of Malta EOG subject.

    An explicit scale_mode overrides online_scale_norm. The modes are fixed
    division by 150, fixed-step Huber EMA (fixed_ema), and variable-step Huber EMA
    (adaptive).
    """
    if scale_mode is None:
        scale_mode = "adaptive" if online_scale_norm else "fixed"
    elif scale_mode not in ("fixed", "fixed_ema", "adaptive"):
        raise ValueError(f"Unknown scale_mode {scale_mode!r}; expected fixed, fixed_ema, or adaptive.")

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

    qdc_slow = causal_highpass_butter(bipolar, fs=fs, cutoff_hz=hp_slow_hz, order=2)
    qdc_fast = causal_highpass_butter(bipolar, fs=fs, cutoff_hz=hp_fast_hz, order=2)

    if scale_mode == "fixed":
        qdc_slow_norm = qdc_slow / 150.0
        qdc_fast_norm = qdc_fast / 150.0
    else:
        variable_step = scale_mode == "adaptive"
        qdc_slow_norm = causal_online_scale_norm_huber(qdc_slow, fs=fs, variable_step=variable_step)
        qdc_fast_norm = causal_online_scale_norm_huber(qdc_fast, fs=fs, variable_step=variable_step)

    if blink_suppress:
        qdc_slow_norm = soft_blink_compress(qdc_slow_norm, limit=6.0)
        qdc_fast_norm = soft_blink_compress(qdc_fast_norm, limit=6.0)

    feat_list = [qdc_slow_norm, qdc_fast_norm]

    if use_velocity:
        vel = np.zeros_like(qdc_fast_norm)
        vel[1:] = (qdc_fast_norm[1:] - qdc_fast_norm[:-1]) * (fs / 10.0)
        vel = np.clip(vel, -10.0, 10.0)
        feat_list.append(vel)

    if use_head_pose:
        hp_path = os.path.join(subject_dir, "Head_Pose.mat")
        if os.path.exists(hp_path):
            hp = _extract_first_var(sio.loadmat(hp_path))[:, valid_mask].T.astype(np.float32)
            if downsample > 1:
                hp = hp[::downsample]
            hp_norm = hp / 20.0
            hp_vel = np.zeros_like(hp_norm)
            hp_vel[1:] = (hp_norm[1:] - hp_norm[:-1]) * (fs / 10.0)
            feat_list.extend([hp_norm, np.clip(hp_vel, -10.0, 10.0)])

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
        )
    return records


class EOGWindowDataset(Dataset):
    """Sliding-window dataset with physics-informed drift/rotation & perturbation-mask augmentation."""

    def __init__(
        self,
        records: List[SubjectRecord],
        win_sec: float = 8.0,
        stride_sec: float = 2.0,
        augment: bool = False,
        mask_aug: bool = True,
        drift_std: float = 0.25,
        rot_deg: float = 8.0,
    ):
        self.records = records
        self.augment = augment
        self.mask_aug = mask_aug
        self.drift_std = drift_std
        self.rot_deg = rot_deg
        self.samples: List[Tuple[int, int, int]] = []

        for r_idx, rec in enumerate(records):
            win_len = int(round(win_sec * rec.fs))
            stride = max(1, int(round(stride_sec * rec.fs)))
            n = len(rec.targets)
            for start in range(0, n - win_len + 1, stride):
                self.samples.append((r_idx, start, start + win_len))

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentation(self, x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Inject synthetic drift, electrode rotation, and 3 EOG physics-aware perturbation masks."""
        L, C = x.shape
        x_aug = x.copy()
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, None]

        # 1. Small-angle electrode crosstalk rotation across all EOG H/V pairs
        theta = np.deg2rad(np.random.uniform(-self.rot_deg, self.rot_deg))
        c_t, s_t = np.cos(theta), np.sin(theta)
        rot = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float32)
        x_aug[:, 0:2] = x_aug[:, 0:2] @ rot.T
        if C >= 4:
            x_aug[:, 2:4] = x_aug[:, 2:4] @ rot.T
        if C >= 6:
            x_aug[:, 4:6] = x_aug[:, 4:6] @ rot.T

        # 2. Synthetic slow baseline drift (stronger on 0.01 Hz slow stream, attenuated on 0.03 Hz fast stream)
        offset = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        slope = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        amp = np.random.normal(0.0, self.drift_std * 0.5, size=(1, 2)).astype(np.float32)
        phase = np.random.uniform(0.0, 2.0 * np.pi, size=(1, 2)).astype(np.float32)
        syn_drift = offset + slope * t + amp * np.sin(np.pi * t + phase)
        x_aug[:, 0:2] = x_aug[:, 0:2] + syn_drift
        if C >= 4:
            x_aug[:, 2:4] = x_aug[:, 2:4] + 0.35 * syn_drift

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

            # (b) Dual-scale sub-band dropout (15% prob): masks either 0.01 Hz slow OR 0.03 Hz fast pair
            if C >= 4 and np.random.rand() < 0.15:
                if np.random.rand() < 0.5:
                    x_aug[:, 0:2] = 0.0
                else:
                    x_aug[:, 2:4] = 0.0

            # (c) Synthetic VEOG blink spike injection (0.15-0.25s Gaussian pulse on vertical EOG)
            if np.random.rand() < 0.30:
                width_s = np.random.uniform(0.15, 0.25)
                sigma = max(1.0, (width_s * fs) / 4.0)
                center = np.random.uniform(0.1 * L, 0.9 * L)
                idx = np.arange(L, dtype=np.float32)
                blink_amp = float(np.random.uniform(1.5, 4.0) * np.random.choice([-1.0, 1.0]))
                pulse = blink_amp * np.exp(-0.5 * ((idx - center) / sigma) ** 2)
                x_aug[:, 1] = np.clip(x_aug[:, 1] + pulse, -6.0, 6.0)
                if C >= 4:
                    x_aug[:, 3] = np.clip(x_aug[:, 3] + pulse, -6.0, 6.0)
                if C >= 6:
                    dpulse = np.zeros_like(pulse)
                    dpulse[1:] = (pulse[1:] - pulse[:-1]) * (fs / 10.0)
                    x_aug[:, 5] = np.clip(x_aug[:, 5] + dpulse, -10.0, 10.0)

        return x_aug, syn_drift

    def __getitem__(self, idx: int):
        r_idx, start, end = self.samples[idx]
        rec = self.records[r_idx]
        x = rec.features[start:end]
        y = rec.targets[start:end]
        cs = rec.control_signal[start:end]
        steady = rec.steady_mask[start:end].astype(np.float32)

        if self.augment:
            x, syn_drift = self._apply_augmentation(x, rec.fs)
        else:
            syn_drift = np.zeros((len(y), 2), dtype=np.float32)

        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(y.copy()),
            torch.from_numpy(cs.copy()),
            torch.from_numpy(syn_drift.copy()),
            torch.from_numpy(steady.copy()),
        )
