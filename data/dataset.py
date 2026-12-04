"""Data loading and strictly causal preprocessing for University of Malta EOG datasets.

Supports:
  - Dataset_Stationary (10 subjects: S1-S10)
  - Dataset_NonStationary (8 subjects: S1-S8, optional 6DoF Head_Pose fusion)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.signal import butter, lfilter
import torch
from torch.utils.data import Dataset


@dataclass
class SubjectRecord:
    subject_id: str
    features: np.ndarray        # (N, C) float32
    targets: np.ndarray         # (N, 2) float32, [horizontal_deg, vertical_deg]
    control_signal: np.ndarray  # (N,) int64, 1=saccade1, 2=saccade2, 3=blink
    fs: float
    pd: float
    dist_screen: float


def _extract_first_var(mat_dict: dict) -> np.ndarray:
    for k, v in mat_dict.items():
        if not k.startswith("__"):
            return np.asarray(v)
    raise ValueError("No valid MATLAB variable found in .mat file.")


def causal_lowpass(x: np.ndarray, fs: float, cutoff_hz: float = 15.0, order: int = 2) -> np.ndarray:
    """Strictly causal Butterworth low-pass filter (lfilter, no future lookahead)."""
    nyq = 0.5 * fs
    if cutoff_hz >= nyq:
        return x.astype(np.float32, copy=True)
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return lfilter(b, a, x, axis=0).astype(np.float32)


def causal_ema_detrend(
    x: np.ndarray,
    fs: float,
    tau_mean_s: float = 30.0,
    clip_spike: Optional[float] = None,
) -> np.ndarray:
    """Strictly causal exponential moving average baseline removal.

    Args:
        x: (N, C) array.
        fs: Sampling rate in Hz.
        tau_mean_s: Time constant (seconds) for slow baseline tracking.
        clip_spike: If set, limits large transient deviations (e.g. blinks) from
            corrupting the running baseline estimate.
    """
    alpha = 1.0 / max(tau_mean_s * fs, 1.0)
    n, c = x.shape
    out = np.empty((n, c), dtype=np.float32)
    m = x[0].astype(np.float64).copy()
    for i in range(n):
        val = x[i].astype(np.float64)
        diff = val - m
        if clip_spike is not None:
            upd = np.clip(diff, -clip_spike, clip_spike)
            m = m + alpha * upd
        else:
            m = (1.0 - alpha) * m + alpha * val
        out[i] = (val - m).astype(np.float32)
    return out


def causal_online_scale_norm(
    x: np.ndarray,
    fs: float,
    tau_std_s: float = 60.0,
    init_std: float = 150.0,
    clip_spike: float = 800.0,
) -> np.ndarray:
    """Strictly causal blink-masked running RMS/std normalization (Statistical TTA)."""
    alpha = 1.0 / max(tau_std_s * fs, 1.0)
    n, c = x.shape
    out = np.empty((n, c), dtype=np.float32)
    var = np.full(c, init_std ** 2, dtype=np.float64)
    for i in range(n):
        val = x[i].astype(np.float64)
        clipped = np.clip(val, -clip_spike, clip_spike)
        var = (1.0 - alpha) * var + alpha * (clipped * clipped)
        std = np.sqrt(np.maximum(var, 1e-6))
        out[i] = (val / std).astype(np.float32)
    return out


def load_subject_record(
    subject_dir: str,
    subject_id: str,
    raw_fs: float = 256.0,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    tau_mean_s: float = 30.0,
    use_velocity: bool = True,
    use_head_pose: bool = False,
    online_scale_norm: bool = False,
) -> SubjectRecord:
    """Load and causally preprocess one subject folder from University of Malta EOG dataset."""
    eog = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "EOG.mat")))            # (4, N)
    ga = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "Target_GA_stream.mat")))  # (2, N)
    cs = _extract_first_var(sio.loadmat(os.path.join(subject_dir, "ControlSignal.mat"))).squeeze()  # (N,)
    pd_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "PD.mat")))))
    dist_val = float(np.squeeze(_extract_first_var(sio.loadmat(os.path.join(subject_dir, "Dist_screen.mat")))))

    # Filter out end-of-recording marker (ControlSignal == 30 at last sample)
    valid_mask = np.round(cs).astype(np.int64) != 30
    eog = eog[:, valid_mask]
    ga = ga[:, valid_mask]
    cs = np.round(cs[valid_mask]).astype(np.int64)

    # Standard bipolar channels: HEOG = E4 - E3, VEOG = E1 - E2
    heog = eog[3] - eog[2]
    veog = eog[0] - eog[1]
    bipolar = np.stack([heog, veog], axis=-1).astype(np.float32)  # (N, 2)
    targets = ga.T.astype(np.float32)                             # (N, 2)

    # Optional causal low-pass filtering before downsampling
    if lowpass_hz is not None and lowpass_hz > 0:
        bipolar = causal_lowpass(bipolar, fs=raw_fs, cutoff_hz=lowpass_hz, order=2)

    # Downsample
    fs = raw_fs / float(downsample)
    if downsample > 1:
        bipolar = bipolar[::downsample]
        targets = targets[::downsample]
        cs = cs[::downsample]

    # Causal quasi-DC baseline removal (preserves sustained fixation plateaus)
    qdc = causal_ema_detrend(bipolar, fs=fs, tau_mean_s=tau_mean_s, clip_spike=1200.0)
    if online_scale_norm:
        qdc_norm = causal_online_scale_norm(qdc, fs=fs, tau_std_s=60.0, init_std=150.0, clip_spike=800.0)
    else:
        # Fixed physical scaling (~150 uV typical dynamic range) to keep neural inputs well-conditioned
        qdc_norm = qdc / 150.0

    feat_list = [qdc_norm]

    if use_velocity:
        # Causal first-order difference (velocity stream), immune to slow baseline drift
        vel = np.zeros_like(qdc_norm)
        vel[1:] = (qdc_norm[1:] - qdc_norm[:-1]) * (fs / 10.0)
        vel = np.clip(vel, -10.0, 10.0)
        feat_list.append(vel)

    if use_head_pose:
        hp_path = os.path.join(subject_dir, "Head_Pose.mat")
        if os.path.exists(hp_path):
            hp = _extract_first_var(sio.loadmat(hp_path))[:, valid_mask].T.astype(np.float32)  # (N, 3)
            if downsample > 1:
                hp = hp[::downsample]
            hp_norm = hp / 20.0  # ~20 deg typical head range
            hp_vel = np.zeros_like(hp_norm)
            hp_vel[1:] = (hp_norm[1:] - hp_norm[:-1]) * (fs / 10.0)
            feat_list.extend([hp_norm, np.clip(hp_vel, -10.0, 10.0)])

    features = np.concatenate(feat_list, axis=-1).astype(np.float32)

    return SubjectRecord(
        subject_id=subject_id,
        features=features,
        targets=targets,
        control_signal=cs,
        fs=fs,
        pd=pd_val,
        dist_screen=dist_val,
    )


def load_all_subjects(
    data_root: str,
    downsample: int = 4,
    lowpass_hz: float = 15.0,
    tau_mean_s: float = 30.0,
    use_velocity: bool = True,
    use_head_pose: bool = False,
    online_scale_norm: bool = False,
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
            tau_mean_s=tau_mean_s,
            use_velocity=use_velocity,
            use_head_pose=use_head_pose,
            online_scale_norm=online_scale_norm,
        )
    return records


class EOGWindowDataset(Dataset):
    """Sliding-window dataset for training causal sequence models with physics-informed augmentation."""

    def __init__(
        self,
        records: List[SubjectRecord],
        win_sec: float = 8.0,
        stride_sec: float = 2.0,
        augment: bool = False,
        drift_std: float = 0.25,
        rot_deg: float = 8.0,
    ):
        self.records = records
        self.augment = augment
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

    def _apply_augmentation(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inject synthetic slow baseline drift & small-angle electrode crosstalk rotation.

        Returns:
            x_aug: Augmented input features (L, C).
            syn_drift: Ground-truth synthetic slow drift injected on quasi-DC channels (L, 2).
        """
        L, C = x.shape
        x_aug = x.copy()
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, None]

        # 1. Small-angle electrode crosstalk rotation (only on H/V EOG pair & velocity pair)
        theta = np.deg2rad(np.random.uniform(-self.rot_deg, self.rot_deg))
        c_t, s_t = np.cos(theta), np.sin(theta)
        rot = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float32)
        x_aug[:, :2] = x_aug[:, :2] @ rot.T
        if C >= 4:
            x_aug[:, 2:4] = x_aug[:, 2:4] @ rot.T

        # 2. Synthetic slow baseline drift (linear + low-freq sinusoid) on quasi-DC channels
        offset = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        slope = np.random.normal(0.0, self.drift_std, size=(1, 2)).astype(np.float32)
        amp = np.random.normal(0.0, self.drift_std * 0.5, size=(1, 2)).astype(np.float32)
        phase = np.random.uniform(0.0, 2.0 * np.pi, size=(1, 2)).astype(np.float32)
        syn_drift = offset + slope * t + amp * np.sin(np.pi * t + phase)
        x_aug[:, :2] = x_aug[:, :2] + syn_drift

        return x_aug, syn_drift

    def __getitem__(self, idx: int):
        r_idx, start, end = self.samples[idx]
        rec = self.records[r_idx]
        x = rec.features[start:end]
        y = rec.targets[start:end]
        cs = rec.control_signal[start:end]

        if self.augment:
            x, syn_drift = self._apply_augmentation(x)
        else:
            syn_drift = np.zeros((len(y), 2), dtype=np.float32)

        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(y.copy()),
            torch.from_numpy(cs.copy()),
            torch.from_numpy(syn_drift.copy()),
        )
