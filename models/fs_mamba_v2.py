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
  4. Optional Complementary Neural State-Space Observer (CN-SSO) Head:
       - Lightweight BIBO-stable 2D linear time-varying complementary filter
         `g_t = (1 - alpha_t) * (g_{t-1} + delta_g_t) + alpha_t * g_abs_t`
         evaluated via O(log L) parallel associative scan.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.fs_mamba_v1 import CausalConv1dBlock, MultiScaleFastTCN
from models.mamba_v0 import CausalMambaBlock

HP_FUSION_MODES = ("early", "dual_stream")


class CausalHeadPoseStream(nn.Module):
    """Lightweight causal kinematic encoder + zero-init Gated FiLM fusion for Head_Pose.

    Keeps the EOG Fast-Slow Mamba backbone strictly isolated from head-pose channels
    and modulates the fused EOG representation via bounded affine (FiLM) conditioning:
        h_fused = h_eog * (1 + g * tanh(delta_gamma)) + g * delta_beta
    Zero-initializing `hp_film` guarantees an exact pure-EOG identity at epoch 0.
    """

    def __init__(self, hp_channels: int, d_model: int, dropout: float = 0.25):
        super().__init__()
        d_hp = max(8, d_model // 2)
        self.conv1 = CausalConv1dBlock(hp_channels, d_hp, kernel_size=3, dilation=1, dropout=dropout)
        self.conv2 = CausalConv1dBlock(d_hp, d_hp, kernel_size=5, dilation=2, dropout=dropout)
        self.hp_film = nn.Linear(d_hp, 2 * d_model)
        self.hp_gate = nn.Linear(d_model + d_hp, d_model)
        nn.init.zeros_(self.hp_film.weight)
        nn.init.zeros_(self.hp_film.bias)

    def forward(
        self, h_eog: torch.Tensor, x_hp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """h_eog: (B, L, D), x_hp: (B, L, C_hp) -> (h_fused, hp_gate)."""
        h1 = self.conv1(x_hp.transpose(1, 2))
        h_hp = (h1 + self.conv2(h1)).transpose(1, 2)
        delta_gamma, delta_beta = self.hp_film(h_hp).chunk(2, dim=-1)
        hp_gate = torch.sigmoid(self.hp_gate(torch.cat([h_eog, h_hp], dim=-1)))
        h_fused = h_eog * (1.0 + hp_gate * torch.tanh(delta_gamma)) + hp_gate * delta_beta
        return h_fused, hp_gate


class ComplementaryStateSpaceHead(nn.Module):
    """Lightweight BIBO-stable 2D Complementary Neural State-Space Observer (CN-SSO) head.

    Strictly causal linear time-varying (LTV) complementary recurrence evaluated in
    O(log L) parallel associative scan steps:
        g_0 = g_abs_0
        g_t = (1 - alpha_t) * (g_{t-1} + delta_g_t) + alpha_t * g_abs_t,  t >= 1

    Bounding alpha_t in (alpha_min, 1) guarantees BIBO stability and keeps the
    maximum memory horizon tau_max = 1 / (fs * alpha_min) within the training window
    so 8 s training generalizes safely to 800 s continuous full-stream inference.
    """

    def __init__(
        self,
        d_model: int,
        alpha_min: float = 0.01,
        alpha_init_logit: float = 2.0,
        delta_max: float = 10.0,
    ):
        super().__init__()
        if not (0.0 < alpha_min <= 1.0):
            raise ValueError("alpha_min must satisfy 0.0 < alpha_min <= 1.0")
        if delta_max <= 0.0:
            raise ValueError("delta_max must be positive")
        self.alpha_min = float(alpha_min)
        self.delta_max = float(delta_max)

        in_dim = d_model + 1
        self.alpha_proj = nn.Linear(in_dim, 2)
        self.delta_proj = nn.Linear(in_dim, 2)

        # Near-identity initialization: alpha_0 ≈ sigmoid(2.0) ≈ 0.88, delta_0 = 0
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, float(alpha_init_logit))
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

    def forward(
        self,
        g_abs: torch.Tensor,
        feat: torch.Tensor,
        vel_mag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """g_abs: (B, L, 2), feat: (B, L, D), vel_mag: (B, L, 1) -> (g_hat, alpha, delta_g)."""
        head_in = torch.cat([feat, vel_mag], dim=-1)
        alpha = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(self.alpha_proj(head_in))
        delta_g = self.delta_max * torch.tanh(self.delta_proj(head_in) / self.delta_max)

        length = g_abs.shape[1]
        if length == 1:
            return g_abs, alpha, delta_g

        # Accumulate in at least float32 for long-stream (e.g., 51,200 frames) stability
        scan_dtype = torch.promote_types(g_abs.dtype, torch.float32)
        alpha_s = alpha.to(scan_dtype)
        g_abs_s = g_abs.to(scan_dtype)
        delta_s = delta_g.to(scan_dtype)

        a_rest = 1.0 - alpha_s[:, 1:]
        b_rest = a_rest * delta_s[:, 1:] + alpha_s[:, 1:] * g_abs_s[:, 1:]

        a_cur = torch.cat([torch.zeros_like(a_rest[:, :1]), a_rest], dim=1)
        b_cur = torch.cat([g_abs_s[:, :1], b_rest], dim=1)

        step = 1
        while step < length:
            b_tail = a_cur[:, step:] * b_cur[:, :-step] + b_cur[:, step:]
            a_tail = a_cur[:, step:] * a_cur[:, :-step]
            b_cur = torch.cat([b_cur[:, :step], b_tail], dim=1)
            a_cur = torch.cat([a_cur[:, :step], a_tail], dim=1)
            step *= 2

        return b_cur.to(dtype=g_abs.dtype), alpha, delta_g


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
        use_cnsso_head: bool = False,
        cnsso_alpha_min: float = 0.01,
        head_pose_slice: Optional[Tuple[int, int]] = None,
        no_fast_branch: bool = False,
        no_vel_gate: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.drift_subtraction = drift_subtraction
        self.use_cnsso_head = bool(use_cnsso_head)
        self.no_fast_branch = bool(no_fast_branch)
        self.no_vel_gate = bool(no_vel_gate)

        if head_pose_slice is not None:
            if not (
                len(head_pose_slice) == 2
                and all(isinstance(index, int) for index in head_pose_slice)
                and 0 < head_pose_slice[0] < head_pose_slice[1] == in_channels
            ):
                raise ValueError("head_pose_slice must select a trailing head-pose channel range within in_channels")
        self.head_pose_slice = head_pose_slice
        eog_channels = head_pose_slice[0] if head_pose_slice is not None else in_channels

        if vel_slice is None:
            # Direct callers with legacy layouts can continue to omit the slice.
            if eog_channels >= 6:
                vel_slice = (4, 6)
            elif eog_channels >= 4:
                vel_slice = (2, 4)
        elif not (
            len(vel_slice) == 2
            and all(isinstance(index, int) for index in vel_slice)
            and 0 <= vel_slice[0] < vel_slice[1] <= eog_channels
            and vel_slice[1] - vel_slice[0] == 2
        ):
            raise ValueError("vel_slice must select exactly two velocity channels within in_channels")
        self.vel_slice = vel_slice

        # Fast branch: multi-scale causal TCN over EOG (or full early-fused) input channels
        self.fast_branch = MultiScaleFastTCN(eog_channels, d_model, dropout=dropout)

        # Slow branch: causal Mamba SSM over EOG (or full early-fused) input channels
        self.slow_in = nn.Sequential(
            nn.Linear(eog_channels, d_model),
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

        # Optional independent kinematic head-pose stream initialized under forked RNG
        self.hp_stream: Optional[CausalHeadPoseStream] = None
        if self.head_pose_slice is not None:
            hp_channels = self.head_pose_slice[1] - self.head_pose_slice[0]
            with torch.random.fork_rng(devices=[]):
                self.hp_stream = CausalHeadPoseStream(hp_channels, d_model, dropout=dropout)

        # Optional CN-SSO head initialized under forked RNG so backbone/training RNG is unchanged
        self.cnsso_head: Optional[ComplementaryStateSpaceHead] = None
        if self.use_cnsso_head:
            with torch.random.fork_rng(devices=[]):
                self.cnsso_head = ComplementaryStateSpaceHead(
                    d_model=d_model,
                    alpha_min=cnsso_alpha_min,
                )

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
        """x: (B, L, C) -> pred_gaze: (B, L, 2), aux: {'drift_hat', 'gate', 'raw_gaze', 'feat', ...}"""
        if self.hp_stream is not None and self.head_pose_slice is not None:
            hp0, hp1 = self.head_pose_slice
            x_eog = x[:, :, :hp0]
            x_hp = x[:, :, hp0:hp1]
        else:
            x_eog = x
            x_hp = None

        h_fast = self.fast_branch(x_eog)

        h_slow = self.slow_in(x_eog)
        for blk in self.slow_blocks:
            h_slow = blk(h_slow)
        h_slow = self.slow_norm(h_slow)

        # Normalized slow baseline drift estimate (supervised by syn_drift)
        drift_hat = self.drift_head(h_slow)

        # Velocity magnitude cue for saccade-aware fast/slow gating
        if self.vel_slice is not None:
            v0, v1 = self.vel_slice
            vel_mag = torch.norm(x_eog[:, :, v0:v1], dim=-1, keepdim=True)
        else:
            vel_mag = torch.zeros_like(x_eog[:, :, :1])

        if self.no_fast_branch:
            gate = torch.zeros_like(h_slow)
            h_fused = h_slow
        elif self.no_vel_gate:
            gate = torch.full_like(h_slow, 0.5)
            h_fused = 0.5 * h_fast + 0.5 * h_slow
        else:
            gate = torch.sigmoid(self.gate_proj(torch.cat([h_fast, h_slow, vel_mag], dim=-1)))
            h_fused = gate * h_fast + (1.0 - gate) * h_slow

        hp_gate: Optional[torch.Tensor] = None
        if self.hp_stream is not None and x_hp is not None:
            h_fused, hp_gate = self.hp_stream(h_fused, x_hp)

        # Explicit residual drift subtraction in angle space
        feat = self.out_norm(h_fused)
        raw_gaze = self.gaze_head(feat)
        decoupled_gaze = raw_gaze
        if self.drift_subtraction:
            decoupled_gaze = raw_gaze - self.drift_to_angle(drift_hat)

        aux: Dict[str, torch.Tensor] = {
            "drift_hat": drift_hat,
            "gate": gate,
            "raw_gaze": raw_gaze,
            "feat": feat,
        }
        if hp_gate is not None:
            aux["hp_gate"] = hp_gate
        if self.cnsso_head is not None:
            aux["abs_gaze"] = decoupled_gaze
            decoupled_gaze, cnsso_alpha, cnsso_delta = self.cnsso_head(decoupled_gaze, feat, vel_mag)
            aux["cnsso_alpha"] = cnsso_alpha
            aux["cnsso_delta"] = cnsso_delta

        pred_gaze = decoupled_gaze * self.tta_scale + self.tta_bias

        return pred_gaze, aux
