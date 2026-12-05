"""Fast-Slow Dual-Scale Causal Decoupled Mamba (FS-Mamba v1).

Architecture:
  - Fast Branch: Multi-scale dilated causal TCN capturing drift-immune saccadic jumps
    and suppressing blink transients.
  - Slow Branch: Streaming causal Mamba (official mamba-ssm with pure PyTorch fallback)
    tracking sustained gaze baselines + explicit slow drift auxiliary head.
  - Adaptive Gated Fusion + Lightweight Online TTA Calibration Adapter.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mamba_v0 import CausalMambaBlock


class FramewiseGroupNorm(nn.GroupNorm):
    """Normalize groups of channels independently at each time step."""

    def __init__(self, num_channels: int):
        # Keep at least two channels per group wherever the width permits it.
        num_groups = min(8, max(1, num_channels // 2))
        while num_channels % num_groups:
            num_groups -= 1
        super().__init__(num_groups=num_groups, num_channels=num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_channels == 1:
            # A single channel has no within-frame group variance.
            return x * self.weight.view(1, 1, 1) + self.bias.view(1, 1, 1)
        batch_size, channels, length = x.shape
        frames = x.transpose(1, 2).reshape(batch_size * length, channels, 1)
        normalized = super().forward(frames)
        return normalized.reshape(batch_size, length, channels).transpose(1, 2)


class CausalConv1dBlock(nn.Module):
    """Strictly causal dilated 1D convolution block (left padding only)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation)
        self.norm = FramewiseGroupNorm(out_ch)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, L) -> (B, out_ch, L)"""
        x = F.pad(x, (self.pad, 0))
        x = self.conv(x)
        x = F.silu(self.norm(x))
        return self.dropout(x)


class MultiScaleFastTCN(nn.Module):
    """Multi-scale causal TCN branch for transient saccade dynamics and blink suppression."""

    def __init__(self, in_ch: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        branch_ch = d_model // 2
        self.b1 = CausalConv1dBlock(in_ch, branch_ch, kernel_size=3, dilation=1, dropout=dropout)
        self.b2 = CausalConv1dBlock(in_ch, branch_ch, kernel_size=5, dilation=2, dropout=dropout)
        self.b3 = CausalConv1dBlock(in_ch, branch_ch, kernel_size=5, dilation=4, dropout=dropout)
        self.fuse = nn.Sequential(
            nn.Conv1d(branch_ch * 3, d_model, kernel_size=1),
            FramewiseGroupNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, in_ch) -> (B, L, d_model)"""
        xt = x.transpose(1, 2)
        h = torch.cat([self.b1(xt), self.b2(xt), self.b3(xt)], dim=1)
        return self.fuse(h).transpose(1, 2)


class FSMambaV1(nn.Module):
    """Fast-Slow Dual-Scale Causal Decoupled Mamba for Continuous EOG Gaze Estimation."""

    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 64,
        n_slow_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        force_pytorch: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels

        # Fast branch: takes all input channels (especially velocity stream)
        self.fast_branch = MultiScaleFastTCN(in_channels, d_model, dropout=dropout)

        # Slow branch: takes all input channels (especially quasi-DC stream) -> Mamba SSM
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

        # Explicit baseline drift auxiliary head (predicts slow drift on quasi-DC H/V channels)
        self.drift_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )

        # Adaptive gated fusion of fast and slow representations
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)

        # Lightweight online TTA calibration adapter (identity-initialized)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "official_mamba_ssm" if self.slow_blocks[0].use_official else "pure_pytorch_mamba"

    def get_tta_parameters(self):
        """Parameters updated during Online Causal TTA (Norms + gate_proj + bias; freeze scale)."""
        params = [self.tta_bias] + list(self.gate_proj.parameters())
        for m in self.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: (B, L, C) -> pred_gaze: (B, L, 2), aux: {'drift_hat', 'gate', 'feat'}"""
        h_fast = self.fast_branch(x)

        h_slow = self.slow_in(x)
        for blk in self.slow_blocks:
            h_slow = blk(h_slow)
        h_slow = self.slow_norm(h_slow)

        drift_hat = self.drift_head(h_slow)

        gate = torch.sigmoid(self.gate_proj(torch.cat([h_fast, h_slow], dim=-1)))
        h_fused = gate * h_fast + (1.0 - gate) * h_slow

        feat = self.out_norm(h_fused)
        raw_gaze = self.gaze_head(feat)
        pred_gaze = raw_gaze * self.tta_scale + self.tta_bias

        return pred_gaze, {"drift_hat": drift_hat, "gate": gate, "feat": feat}
