"""Base Causal Mamba (v0) with automatic dual-backend support:
  1. Official CUDA-accelerated `mamba_ssm.Mamba` on Linux/Colab GPU when installed.
  2. Pure PyTorch strictly causal Selective SSM (`PurePyTorchMamba`) fallback for macOS/Windows/CPU.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba as _OfficialMamba
    HAS_OFFICIAL_MAMBA = True
except Exception:
    _OfficialMamba = None
    HAS_OFFICIAL_MAMBA = False


class PurePyTorchMamba(nn.Module):
    """Strictly causal Selective State Space Model (S6) implemented in pure PyTorch.

    Matches the `(B, L, D) -> (B, L, D)` signature of `mamba_ssm.Mamba` so code
    runs identically on macOS/Windows without CUDA compilation.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank or max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # S4D-Real style initialization for A (negative diagonal for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, L, d_model) -> (B, L, d_model)"""
        B, L, _ = u.shape
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # Strictly causal depthwise conv1d
        x = self.conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x = F.silu(x)

        # Input-dependent selective parameters (dt, B, C)
        x_dbl = self.x_proj(x)
        dt, B_sel, C_sel = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        # Discretize: dA = exp(dt * A), dB_u = dt * B * x
        dA = torch.exp(torch.einsum("bld,dn->bldn", dt, A))
        dB_x = torch.einsum("bld,bln,bld->bldn", dt, B_sel, x)

        # Strictly causal parallel associative scan (Hillis-Steele, O(log L) GPU ops)
        a_cur = dA
        b_cur = dB_x
        step = 1
        while step < L:
            b_tail = a_cur[:, step:] * b_cur[:, :-step] + b_cur[:, step:]
            a_tail = a_cur[:, step:] * a_cur[:, :-step]
            b_cur = torch.cat([b_cur[:, :step], b_tail], dim=1)
            a_cur = torch.cat([a_cur[:, :step], a_tail], dim=1)
            step *= 2
        y = torch.einsum("bldn,bln->bld", b_cur, C_sel)  # (B, L, d_inner)

        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z)
        return self.out_proj(y)


class CausalMambaBlock(nn.Module):
    """Pre-Norm residual Mamba block with automatic official/PyTorch backend selection."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        force_pytorch: bool = False,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.use_official = HAS_OFFICIAL_MAMBA and (not force_pytorch) and torch.cuda.is_available()
        if self.use_official:
            self.mamba = _OfficialMamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.mamba = PurePyTorchMamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x)))


class MambaV0(nn.Module):
    """Lightweight end-to-end causal Mamba baseline for continuous 2D EOG gaze estimation."""

    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 64,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        force_pytorch: bool = False,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                CausalMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    force_pytorch=force_pytorch,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

        # Lightweight TTA affine adapter (identity-initialized)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "official_mamba_ssm" if self.blocks[0].use_official else "pure_pytorch_mamba"

    def get_tta_parameters(self):
        """Return lightweight parameters to adapt during Online TTA (Norms + bias; freeze scale)."""
        params = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """x: (B, L, C) -> pred_gaze: (B, L, 2), aux: {'feat': (B, L, D)}"""
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        feat = self.out_norm(h)
        raw_out = self.head(feat)
        pred = raw_out * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}
