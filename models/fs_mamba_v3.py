"""Fast-slow causal Mamba with gated depthwise convolutions and an observation-gated SSM."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fs_mamba_v1 import FramewiseGroupNorm
from models.fs_mamba_v2 import FSMambaV2
from models.mamba_v0 import PurePyTorchMamba

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_fn
except Exception:
    _selective_scan_fn = None


class _ObserverMamba(PurePyTorchMamba):
    """A Mamba mixer with partitioned poles and reliability-scaled state updates."""

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int, force_pytorch: bool):
        if d_state < 2:
            raise ValueError("The observer requires d_state >= 2 for fast and slow states.")
        super().__init__(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.force_pytorch = force_pytorch
        self.n_slow_states = min(d_state - 1, max(2, d_state // 4))
        self.n_fast_states = d_state - self.n_slow_states

        self.A_fast_log = nn.Parameter(self.A_log[:, :self.n_fast_states].detach().clone())
        del self.A_log
        self.A_slow_logit = nn.Parameter(torch.zeros(self.d_inner, self.n_slow_states))
        self.slow_b_logit = nn.Parameter(torch.zeros(self.n_slow_states))

        # Initialize a spread of small positive steps to retain long slow-state memory.
        step = torch.linspace(math.log(0.001), math.log(0.1), self.d_inner).exp()
        with torch.no_grad():
            self.dt_proj.bias.copy_(step + torch.log(-torch.expm1(-step)))

    @property
    def use_official(self) -> bool:
        weight = self.in_proj.weight
        return (
            _selective_scan_fn is not None
            and not self.force_pytorch
            and weight.is_cuda
            and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and self.d_state <= 256
        )

    def state_poles(self) -> tuple[torch.Tensor, torch.Tensor]:
        fast_log = self.A_fast_log
        slow_logit = self.A_slow_logit
        if fast_log.dtype in (torch.float16, torch.bfloat16):
            fast_log = fast_log.float()
            slow_logit = slow_logit.float()
        return -fast_log.exp() - 0.5, -slow_logit.sigmoid() * 0.05

    def forward(self, u: torch.Tensor, rel_gate: torch.Tensor) -> torch.Tensor:
        x, z = self.in_proj(u).chunk(2, dim=-1)
        length = x.shape[1]
        x = F.silu(self.conv1d(x.transpose(1, 2))[:, :, :length].transpose(1, 2))
        raw_dt, b, c = self.x_proj(x).split((self.dt_rank, self.d_state, self.d_state), dim=-1)
        dt = F.softplus(self.dt_proj(raw_dt)) * rel_gate
        b_fast, b_slow = b.split((self.n_fast_states, self.n_slow_states), dim=-1)
        b = torch.cat((b_fast, b_slow * (0.25 * self.slow_b_logit.sigmoid())), dim=-1)
        a = torch.cat(self.state_poles(), dim=-1)

        # Both implementations use the same projected inputs. The CUDA ABI
        # requires variable B/C and delta to have the same dtype as x.
        dt = dt.to(x.dtype)
        b = b.to(x.dtype)
        c = c.to(x.dtype)
        if self.use_official:
            y = _selective_scan_fn(
                x.transpose(1, 2).contiguous(),
                dt.transpose(1, 2).contiguous(),
                a.float(),
                b.transpose(1, 2).contiguous(),
                c.transpose(1, 2).contiguous(),
                self.D.float(),
                z.transpose(1, 2).contiguous(),
                delta_softplus=False,
            ).transpose(1, 2)
        else:
            y = self._pytorch_scan(x, z, dt, a, b, c)
        return self.out_proj(y)

    def _pytorch_scan(
        self, x: torch.Tensor, z: torch.Tensor, dt: torch.Tensor,
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    ) -> torch.Tensor:
        # Scan states accumulate in at least float32, as in the CUDA kernel.
        dtype = torch.promote_types(x.dtype, torch.float32)
        step_size = dt.to(dtype)
        signal = x.to(dtype)
        decay = torch.exp(step_size.unsqueeze(-1) * a.to(dtype))
        state = (step_size * signal).unsqueeze(-1) * b.to(dtype).unsqueeze(-2)

        # Hillis-Steele inclusive scan of affine maps (decay, state input).
        step = 1
        while step < x.shape[1]:
            left_decay = decay[:, step:]
            state_tail = left_decay * state[:, :-step] + state[:, step:]
            decay_tail = left_decay * decay[:, :-step]
            state = torch.cat((state[:, :step], state_tail), dim=1)
            decay = torch.cat((decay[:, :step], decay_tail), dim=1)
            step *= 2

        y = torch.einsum("bldn,bln->bld", state, c.to(dtype))
        return ((y + signal * self.D.to(dtype)) * F.silu(z.to(dtype))).to(x.dtype)


class ObserverMambaBlock(nn.Module):
    """Pre-norm residual block with an observation-gated Mamba mixer."""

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
        self.mamba = _ObserverMamba(d_model, d_state, d_conv, expand, force_pytorch)
        self.dropout = nn.Dropout(dropout)

    @property
    def use_official(self) -> bool:
        return self.mamba.use_official

    def state_poles(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mamba.state_poles()

    def forward(self, x: torch.Tensor, rel_gate: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x), rel_gate))


class _GatedDepthwiseCausalConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size, dilation=dilation, groups=in_channels,
        )
        self.pointwise = nn.Conv1d(in_channels, 2 * out_channels, kernel_size=1)
        self.norm = FramewiseGroupNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(F.pad(x, (self.left_pad, 0)))
        value, gate = self.pointwise(x).chunk(2, dim=1)
        return self.dropout(self.norm(value) * gate.sigmoid())


class GatedDepthwiseFastTCN(nn.Module):
    """Three causal depthwise-separable scales with pointwise GLU gates."""

    def __init__(self, in_channels: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        branch_channels = d_model // 2
        self.branches = nn.ModuleList(
            _GatedDepthwiseCausalConv(in_channels, branch_channels, kernel, dilation, dropout)
            for kernel, dilation in ((3, 1), (5, 2), (5, 4))
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(3 * branch_channels, d_model, kernel_size=1),
            FramewiseGroupNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        by_channel = x.transpose(1, 2)
        fused = self.fuse(torch.cat([branch(by_channel) for branch in self.branches], dim=1))
        return fused.transpose(1, 2)


class FSMambaV3(FSMambaV2):
    """V2's gaze readout and calibration with independently switchable branches."""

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
        use_gated_fast: bool = True,
        use_observer_slow: bool = True,
    ):
        super().__init__(
            in_channels=in_channels, d_model=d_model, n_slow_layers=n_slow_layers,
            d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout,
            force_pytorch=force_pytorch, drift_subtraction=drift_subtraction, vel_slice=vel_slice,
        )
        self.use_gated_fast = use_gated_fast
        self.use_observer_slow = use_observer_slow
        self.reliability_gate = None

        # Keep the V2 initialization of common modules and the training RNG the same
        # across ablations. Each replacement draws from the same post-V2 CPU state.
        if use_gated_fast:
            with torch.random.fork_rng(devices=[]):
                self.fast_branch = GatedDepthwiseFastTCN(in_channels, d_model, dropout=dropout)
        if use_observer_slow:
            with torch.random.fork_rng(devices=[]):
                self.slow_blocks = nn.ModuleList(
                    ObserverMambaBlock(
                        d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                        dropout=dropout, force_pytorch=force_pytorch,
                    )
                    for _ in range(n_slow_layers)
                )
                gate_width = max(4, d_model // 4)
                self.reliability_gate = nn.Sequential(
                    nn.Linear(in_channels + 1, gate_width),
                    nn.SiLU(),
                    nn.Linear(gate_width, 1),
                )
                nn.init.zeros_(self.reliability_gate[-1].weight)
                nn.init.constant_(self.reliability_gate[-1].bias, 2.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the V2 outputs and a framewise reliability trace of shape (B, L, 1)."""
        if self.reliability_gate is None:
            pred, aux = super().forward(x)
            # Record the nearest in-range value to a neutral gate for the ablation.
            aux["rel_gate"] = torch.full_like(x[..., :1], 1.0 - torch.finfo(x.dtype).eps / 2)
            return pred, aux

        if self.vel_slice is None:
            vel_mag = torch.zeros_like(x[..., :1])
        else:
            v0, v1 = self.vel_slice
            vel_mag = torch.norm(x[..., v0:v1], dim=-1, keepdim=True)
        rel_gate = self.reliability_gate(torch.cat((x, vel_mag), dim=-1)).sigmoid()
        # Keep the reported sigmoid in the open interval even for saturated logits.
        precision = torch.finfo(rel_gate.dtype)
        rel_gate = rel_gate.clamp(min=precision.tiny, max=1.0 - precision.eps / 2)

        h_fast = self.fast_branch(x)
        h_slow = self.slow_in(x)
        for block in self.slow_blocks:
            h_slow = block(h_slow, rel_gate)
        h_slow = self.slow_norm(h_slow)
        drift_hat = self.drift_head(h_slow)

        gate = self.gate_proj(torch.cat((h_fast, h_slow, vel_mag), dim=-1)).sigmoid()
        feat = self.out_norm(gate * h_fast + (1.0 - gate) * h_slow)
        raw_gaze = self.gaze_head(feat)
        decoupled_gaze = raw_gaze
        if self.drift_subtraction:
            decoupled_gaze = raw_gaze - self.drift_to_angle(drift_hat)
        pred = decoupled_gaze * self.tta_scale + self.tta_bias
        # A single observation gate is shared by all slow blocks, so it is also their mean.
        return pred, {
            "drift_hat": drift_hat, "gate": gate, "raw_gaze": raw_gaze, "feat": feat, "rel_gate": rel_gate,
        }
