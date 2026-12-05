"""Fast-Slow Dual-Scale Causal Decoupled Mamba v2 (FS-Mamba v2 - Fixed).

Design:
  1. Full-Channel Selective Awareness:
       - Both Fast Branch (Multi-Scale Causal TCN) and Slow Branch (Causal Mamba SSM)
         receive all input channels so Mamba's input-dependent step size `dt(x_t)` can
         use transient velocity cues to gate saccades vs. fixations/blinks.
  2. Saccade-Aware Adaptive Gated Fusion:
       - Gate is conditioned on `[h_fast, h_slow, vel_mag]`.
  3. Supervised Explicit Residual Drift Decoupling:
       - `drift_head` predicts normalized slow baseline drift (directly supervised by
         injected `syn_drift` + temporal smoothness) and maps it to angle space via
         `drift_to_angle` to explicitly subtract residual drift from `raw_gaze`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.fs_mamba_v1 import MultiScaleFastTCN
from models.mamba_v0 import CausalMambaBlock


class FSMambaV2(nn.Module):
    """Fast-Slow Causal Mamba with Velocity-Aware Gating & Supervised Residual Drift Subtraction."""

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
        *,
        drift_subtraction: bool = True,
        vel_slice: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.drift_subtraction = drift_subtraction

        if vel_slice is None:
            # Direct callers with legacy layouts can continue to omit the slice.
            if in_channels >= 6:
                vel_slice = (4, 6)
            elif in_channels >= 4:
                vel_slice = (2, 4)
        elif not (
            len(vel_slice) == 2
            and all(isinstance(index, int) for index in vel_slice)
            and 0 <= vel_slice[0] < vel_slice[1] <= in_channels
            and vel_slice[1] - vel_slice[0] == 2
        ):
            raise ValueError("vel_slice must select exactly two velocity channels within in_channels")
        self.vel_slice = vel_slice

        # Fast branch: multi-scale causal TCN over full input channels
        self.fast_branch = MultiScaleFastTCN(in_channels, d_model, dropout=dropout)

        # Slow branch: causal Mamba SSM over full input channels (preserves velocity-driven dt gating)
        self.slow_in = nn.Sequential(
            nn.Linear(in_channels, d_model),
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

        # Supervised drift head (predicts normalized slow drift) + zero-init projection to angle space
        self.drift_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        self.drift_to_angle = nn.Linear(2, 2, bias=False)
        nn.init.zeros_(self.drift_to_angle.weight)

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
        """Lightweight parameters adapted during Online Causal TTA (freeze scale to prevent collapse)."""
        params = [self.tta_bias] + list(self.gate_proj.parameters())
        if self.drift_subtraction:
            params.extend(self.drift_to_angle.parameters())
        for m in self.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: (B, L, C) -> pred_gaze: (B, L, 2), aux: {'drift_hat', 'gate', 'raw_gaze', 'feat'}"""
        h_fast = self.fast_branch(x)

        h_slow = self.slow_in(x)
        for blk in self.slow_blocks:
            h_slow = blk(h_slow)
        h_slow = self.slow_norm(h_slow)

        # Normalized slow baseline drift estimate (supervised by syn_drift)
        drift_hat = self.drift_head(h_slow)

        # Velocity magnitude cue for saccade-aware fast/slow gating
        if self.vel_slice is not None:
            v0, v1 = self.vel_slice
            vel_mag = torch.norm(x[:, :, v0:v1], dim=-1, keepdim=True)
        else:
            vel_mag = torch.zeros_like(x[:, :, :1])

        gate = torch.sigmoid(self.gate_proj(torch.cat([h_fast, h_slow, vel_mag], dim=-1)))
        h_fused = gate * h_fast + (1.0 - gate) * h_slow

        # Explicit residual drift subtraction in angle space
        feat = self.out_norm(h_fused)
        raw_gaze = self.gaze_head(feat)
        decoupled_gaze = raw_gaze
        if self.drift_subtraction:
            decoupled_gaze = raw_gaze - self.drift_to_angle(drift_hat)
        pred_gaze = decoupled_gaze * self.tta_scale + self.tta_bias

        return pred_gaze, {"drift_hat": drift_hat, "gate": gate, "raw_gaze": raw_gaze, "feat": feat}
