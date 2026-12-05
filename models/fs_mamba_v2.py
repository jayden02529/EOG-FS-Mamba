"""Fast-Slow Dual-Scale Causal Decoupled Mamba v2 (FS-Mamba v2).

Key Module 2 upgrades over v1:
  1. Explicit Input Specialization:
       - Fast Branch (Multi-Scale Causal TCN): operates strictly on drift-immune
         fast quasi-DC (0.03 Hz) + velocity stream [ch 2:6].
       - Slow Branch (Causal Mamba SSM): operates on dual-scale quasi-DC stream
         [ch 0:4] to track sustained fixation plateaus and residual slow drift.
  2. Saccade-Aware Adaptive Gated Fusion:
       - Gate is conditioned on [h_fast, h_slow, vel_mag] so saccadic jumps route
         through the fast branch while fixations/blinks leverage slow-branch stability.
  3. Explicit Physical Residual Drift Decoupling:
       - Slow branch estimates residual drift `drift_hat` in angle space and explicitly
         subtracts it from the fused gaze prediction: pred = (raw_gaze - drift_hat) * s + b.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fs_mamba_v1 import MultiScaleFastTCN
from models.mamba_v0 import CausalMambaBlock


class FSMambaV2(nn.Module):
    """Explicitly Decoupled Fast-Slow Causal Mamba with Residual Drift Subtraction."""

    def __init__(
        self,
        in_channels: int = 6,
        d_model: int = 32,
        n_slow_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.25,
        force_pytorch: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels

        # Channel routing for standard 6-channel EOG layout:
        #   [qdc_slow(0:2), qdc_fast(2:4), vel(4:6), (optional head_pose 6:)]
        if in_channels >= 6:
            extra_ch = in_channels - 6
            self.fast_idx = list(range(2, 6)) + list(range(6, in_channels))
            self.slow_idx = list(range(0, 4)) + list(range(6, in_channels))
            self.vel_slice = (4, 6)
        elif in_channels >= 4:
            self.fast_idx = list(range(2, in_channels))
            self.slow_idx = list(range(0, 2))
            self.vel_slice = (2, 4)
        else:
            self.fast_idx = list(range(in_channels))
            self.slow_idx = list(range(in_channels))
            self.vel_slice = None

        fast_in_ch = len(self.fast_idx)
        slow_in_ch = len(self.slow_idx)

        # Fast branch: drift-immune transient saccade dynamics
        self.fast_branch = MultiScaleFastTCN(fast_in_ch, d_model, dropout=dropout)

        # Slow branch: long-range quasi-DC gaze baseline & slow drift tracking
        self.slow_in = nn.Sequential(
            nn.Linear(slow_in_ch, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.slow_blocks = nn.ModuleList(
            [
                CausalMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    force_pytorch=force_pytorch,
                )
                for _ in range(n_slow_layers)
            ]
        )
        self.slow_norm = nn.LayerNorm(d_model)

        # Explicit residual drift head (small init so training starts cleanly near 0 drift)
        self.drift_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        nn.init.zeros_(self.drift_head[-1].weight)
        nn.init.zeros_(self.drift_head[-1].bias)

        # Saccade-aware adaptive gate conditioned on [h_fast, h_slow, vel_mag]
        self.gate_proj = nn.Linear(d_model * 2 + 1, d_model)

        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)

        # Lightweight Online TTA calibration adapter (identity-initialized)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "official_mamba_ssm" if self.slow_blocks[0].use_official else "pure_pytorch_mamba"

    def get_tta_parameters(self):
        """Lightweight parameters adapted during Online Causal TTA."""
        params = [self.tta_scale, self.tta_bias] + list(self.gate_proj.parameters())
        for m in self.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: (B, L, C) -> pred_gaze: (B, L, 2), aux: {'drift_hat': (B, L, 2), 'gate': (B, L, D)}"""
        x_fast = x[:, :, self.fast_idx]
        x_slow = x[:, :, self.slow_idx]

        h_fast = self.fast_branch(x_fast)

        h_slow = self.slow_in(x_slow)
        for blk in self.slow_blocks:
            h_slow = blk(h_slow)
        h_slow = self.slow_norm(h_slow)

        # Explicit residual drift estimate (in angle space)
        drift_hat = self.drift_head(h_slow)

        # Saccade velocity magnitude cue for adaptive fast/slow gating
        if self.vel_slice is not None:
            v0, v1 = self.vel_slice
            vel_mag = torch.norm(x[:, :, v0:v1], dim=-1, keepdim=True)
        else:
            vel_mag = torch.zeros_like(x[:, :, :1])

        gate = torch.sigmoid(self.gate_proj(torch.cat([h_fast, h_slow, vel_mag], dim=-1)))
        h_fused = gate * h_fast + (1.0 - gate) * h_slow

        # Explicit physical residual decoupling: subtract slow residual drift from fused gaze
        raw_gaze = self.gaze_head(self.out_norm(h_fused))
        decoupled_gaze = raw_gaze - drift_hat
        pred_gaze = decoupled_gaze * self.tta_scale + self.tta_bias

        return pred_gaze, {"drift_hat": drift_hat, "gate": gate, "raw_gaze": raw_gaze}
