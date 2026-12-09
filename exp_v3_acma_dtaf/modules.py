"""Step 1 (ACMA Causal Delay Coherence) & Step 2 (DTAF Physical DSO-MoE Router).

All modules in this file are strictly causal (zero future leakage) and designed
to plug into the exact FS-Mamba v2 feature layout without modifying sealed code:
  dso_asym_8ch layout (EOG portion, 8 channels):
    [0, 1] = QDC scale 0 (slowest: H=0.004 Hz, V=0.008 Hz)
    [2, 3] = QDC scale 1 (mid:     H=0.012 Hz, V=0.025 Hz)
    [4, 5] = QDC scale 2 (fastest: H=0.035 Hz, V=0.060 Hz)
    [6, 7] = velocity (vel_H, vel_V)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fs_mamba_v1 import MultiScaleFastTCN
from models.fs_mamba_v2 import CausalHeadPoseStream
from models.mamba_v0 import CausalMambaBlock


class CausalDelayCoherence(nn.Module):
    """Strictly causal ACMA Stage-1 delay-embedded PCA explained-variance ratio.

    Constructs a one-sided delay embedding S(t) = [s(t), s(t-1), ..., s(t-N_d)]
    in R^{2*(N_d+1)} and computes the leading-eigenvalue variance ratio r_t over
    a strictly causal rolling window of W frames:
        r_t = lambda_1(Sigma_t) / sum_j lambda_j(Sigma_t) in [1/D, 1]
    Normalized to [0, 1]:
        r_norm_t = clamp((r_t - 1/D) / (1 - 1/D), 0, 1)
    High values (~1) indicate a coherent 1D saccadic transition; low values (~0)
    indicate isotropic noise or unstructured fixation fluctuations.
    """

    def __init__(
        self,
        embed_order: int = 3,
        win_frames: int = 20,  # ~312.5 ms at 64 Hz (matches ACMA's 300 ms)
        eps: float = 1e-5,
    ):
        super().__init__()
        if embed_order < 1:
            raise ValueError("embed_order must be >= 1.")
        if win_frames < 2:
            raise ValueError("win_frames must be >= 2.")
        self.embed_order = int(embed_order)
        self.win_frames = int(win_frames)
        self.dim = 2 * (self.embed_order + 1)
        self.eps = float(eps)

    @torch.no_grad()
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """s: (B, L, 2) -> r_norm: (B, L, 1), strictly causal."""
        bsz, length, ch = s.shape
        if ch != 2:
            raise ValueError(f"Expected 2D EOG signal (B, L, 2), got shape {tuple(s.shape)}.")

        # Promote to float32 for stable covariance / eigvalsh on long streams
        s_f = s.float()

        # 1. Strictly causal delay embedding: [s(t), s(t-1), ..., s(t-N_d)]
        # Replicate-pad on the left only (zero future access)
        s_pad = F.pad(s_f.transpose(1, 2), (self.embed_order, 0), mode="replicate").transpose(1, 2)
        delayed = [
            s_pad[:, self.embed_order - k : self.embed_order - k + length, :]
            for k in range(self.embed_order + 1)
        ]
        S = torch.cat(delayed, dim=-1)  # (B, L, D)

        # 2. Strictly causal rolling mean and second moment via left-padded avg_pool1d
        W = self.win_frames
        D = self.dim
        S_t = S.transpose(1, 2)  # (B, D, L)
        S_t_pad = F.pad(S_t, (W - 1, 0), mode="replicate")
        mean = F.avg_pool1d(S_t_pad, kernel_size=W, stride=1).transpose(1, 2)  # (B, L, D)

        outer = (S.unsqueeze(-1) * S.unsqueeze(-2)).reshape(bsz, length, D * D)  # (B, L, D*D)
        outer_pad = F.pad(outer.transpose(1, 2), (W - 1, 0), mode="replicate")
        second_moment = F.avg_pool1d(outer_pad, kernel_size=W, stride=1).transpose(1, 2)
        second_moment = second_moment.reshape(bsz, length, D, D)

        cov = second_moment - mean.unsqueeze(-1) * mean.unsqueeze(-2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        eye = torch.eye(D, device=cov.device, dtype=cov.dtype).view(1, 1, D, D)
        cov = cov + self.eps * eye

        # 3. Leading explained-variance ratio r_t in [1/D, 1]
        eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)  # ascending (B, L, D)
        lam_max = eigvals[..., -1]
        lam_sum = eigvals.sum(dim=-1).clamp_min(self.eps)
        r_t = lam_max / lam_sum

        floor = 1.0 / float(D)
        r_norm = ((r_t - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        return r_norm.unsqueeze(-1).to(dtype=s.dtype)


class DSOScaleMoERouter(nn.Module):
    """Step 2: DTAF-inspired physical multi-scale DSO expert router (< 400 params).

    Treats the 3 causal DSO time constants per axis as 3 physical de-drifting
    experts and dynamically reweights them per frame based on:
      - 3 DSO scales [slow, mid, fast]
      - 2 inter-scale drift divergence cues [fast - slow, mid - slow]
      - 1 velocity magnitude cue
      - optional 1 ACMA causal coherence cue r_t (Step 1 + Step 2 synergy)

    Uses a zero-initialized residual modulation scale `mod_scale` so at epoch 0
    the module is an exact identity on the 6 QDC channels (safe warm start).
    """

    def __init__(
        self,
        n_scales: int = 3,
        use_coherence: bool = False,
        temperature: float = 1.0,
    ):
        super().__init__()
        if n_scales != 3:
            raise ValueError("DSOScaleMoERouter is tailored for 3-scale DSO (dso_asym_8ch / dso_8ch).")
        self.n_scales = n_scales
        self.use_coherence = bool(use_coherence)
        self.temperature = float(temperature)

        # Per-axis router input: 3 scales + 2 scale-diffs + 1 vel_mag (+ 1 coherence)
        in_dim = 3 + 2 + 1 + (1 if self.use_coherence else 0)
        self.router_h = nn.Sequential(
            nn.Linear(in_dim, 8),
            nn.SiLU(),
            nn.Linear(8, n_scales),
        )
        self.router_v = nn.Sequential(
            nn.Linear(in_dim, 8),
            nn.SiLU(),
            nn.Linear(8, n_scales),
        )
        # Zero-init final router layers -> uniform 1/3 expert weights at epoch 0
        nn.init.zeros_(self.router_h[-1].weight)
        nn.init.zeros_(self.router_h[-1].bias)
        nn.init.zeros_(self.router_v[-1].weight)
        nn.init.zeros_(self.router_v[-1].bias)

        # Bounded zero-init residual modulation strength per axis
        self.mod_scale = nn.Parameter(torch.zeros(1, 1, 2))

    def forward(
        self,
        x_eog: torch.Tensor,
        vel_mag: torch.Tensor,
        coherence: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_eog: (B, L, >=8) -> (x_eog_mod, w_h, w_v)."""
        h_scales = torch.stack([x_eog[:, :, 0], x_eog[:, :, 2], x_eog[:, :, 4]], dim=-1)  # (B, L, 3)
        v_scales = torch.stack([x_eog[:, :, 1], x_eog[:, :, 3], x_eog[:, :, 5]], dim=-1)  # (B, L, 3)

        h_diff = torch.stack([h_scales[..., 2] - h_scales[..., 0], h_scales[..., 1] - h_scales[..., 0]], dim=-1)
        v_diff = torch.stack([v_scales[..., 2] - v_scales[..., 0], v_scales[..., 1] - v_scales[..., 0]], dim=-1)

        cue_h = [h_scales, h_diff, vel_mag]
        cue_v = [v_scales, v_diff, vel_mag]
        if self.use_coherence:
            if coherence is None:
                raise ValueError("coherence tensor is required when use_coherence=True.")
            cue_h.append(coherence)
            cue_v.append(coherence)

        w_h = F.softmax(self.router_h(torch.cat(cue_h, dim=-1)) / self.temperature, dim=-1)  # (B, L, 3)
        w_v = F.softmax(self.router_v(torch.cat(cue_v, dim=-1)) / self.temperature, dim=-1)  # (B, L, 3)

        # Residual gain modulation centered at 1.0: when w_k = 1/3, (3*w_k - 1) = 0
        alpha_h = torch.tanh(self.mod_scale[:, :, 0:1])  # bounded in (-1, 1), starts at 0
        alpha_v = torch.tanh(self.mod_scale[:, :, 1:2])

        h_mod = h_scales * (1.0 + alpha_h * (3.0 * w_h - 1.0))
        v_mod = v_scales * (1.0 + alpha_v * (3.0 * w_v - 1.0))

        # Reassemble 6 QDC channels + untouched trailing channels (velocity, etc.)
        qdc_mod = torch.stack(
            [
                h_mod[..., 0], v_mod[..., 0],
                h_mod[..., 1], v_mod[..., 1],
                h_mod[..., 2], v_mod[..., 2],
            ],
            dim=-1,
        )
        x_out = torch.cat([qdc_mod, x_eog[:, :, 6:]], dim=-1)
        return x_out, w_h, w_v


def router_balance_loss(w_h: torch.Tensor, w_v: torch.Tensor) -> torch.Tensor:
    """Gentle load-balancing penalty preventing collapse to a single static DSO scale."""
    mean_h = w_h.mean(dim=(0, 1))
    mean_v = w_v.mean(dim=(0, 1))
    target = torch.full_like(mean_h, 1.0 / mean_h.numel())
    return F.mse_loss(mean_h, target) + F.mse_loss(mean_v, target)


class FSMambaV2Step12(nn.Module):
    """FS-Mamba v2 augmented with toggleable Step 1 (ACMA) and Step 2 (DSO-MoE).

    Toggle matrix for clean single-variable ablation:
      - use_acma_coherence=False, use_dso_moe=False -> exact FS-Mamba v2 architecture
      - use_acma_coherence=True,  use_dso_moe=False -> Step 1 only (ACMA r_t into gate & branches)
      - use_acma_coherence=False, use_dso_moe=True  -> Step 2 only (DSO physical scale router)
      - use_acma_coherence=True,  use_dso_moe=True  -> Step 1 + Step 2 synergy (r_t drives MoE + gate)
    """

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_slow_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.25,
        force_pytorch: bool = False,
        *,
        drift_subtraction: bool = True,
        vel_slice: Optional[Tuple[int, int]] = (6, 8),
        head_pose_slice: Optional[Tuple[int, int]] = None,
        use_acma_coherence: bool = False,
        acma_embed_order: int = 3,
        acma_win_frames: int = 20,
        use_dso_moe: bool = False,
        moe_temperature: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.drift_subtraction = drift_subtraction
        self.vel_slice = vel_slice
        self.head_pose_slice = head_pose_slice
        self.use_acma_coherence = bool(use_acma_coherence)
        self.use_dso_moe = bool(use_dso_moe)

        eog_channels = head_pose_slice[0] if head_pose_slice is not None else in_channels
        if self.use_dso_moe and eog_channels < 8:
            raise ValueError("DSO-MoE requires 3-scale DSO + velocity (>= 8 EOG channels).")

        self.acma_coherence: Optional[CausalDelayCoherence] = (
            CausalDelayCoherence(embed_order=acma_embed_order, win_frames=acma_win_frames)
            if self.use_acma_coherence
            else None
        )
        self.dso_moe: Optional[DSOScaleMoERouter] = (
            DSOScaleMoERouter(n_scales=3, use_coherence=self.use_acma_coherence, temperature=moe_temperature)
            if self.use_dso_moe
            else None
        )

        # Backbone input channels: append 1ch ACMA r_t if enabled
        branch_in_ch = eog_channels + (1 if self.use_acma_coherence else 0)

        self.fast_branch = MultiScaleFastTCN(branch_in_ch, d_model, dropout=dropout)
        self.slow_in = nn.Sequential(
            nn.Linear(branch_in_ch, d_model),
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

        self.drift_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        self.drift_to_angle = nn.Linear(2, 2, bias=False)
        nn.init.zeros_(self.drift_to_angle.weight)

        # Saccade-aware fusion gate: [h_fast, h_slow, vel_mag (, acma_r_t)]
        gate_in_dim = d_model * 2 + 1 + (1 if self.use_acma_coherence else 0)
        self.gate_proj = nn.Linear(gate_in_dim, d_model)

        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)

        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

        self.hp_stream: Optional[CausalHeadPoseStream] = None
        if self.head_pose_slice is not None:
            hp_channels = self.head_pose_slice[1] - self.head_pose_slice[0]
            self.hp_stream = CausalHeadPoseStream(hp_channels, d_model, dropout=dropout)

    @property
    def backend_name(self) -> str:
        return "official_mamba_ssm" if self.slow_blocks[0].use_official else "pure_pytorch_mamba"

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.hp_stream is not None and self.head_pose_slice is not None:
            hp0, hp1 = self.head_pose_slice
            x_eog = x[:, :, :hp0]
            x_hp = x[:, :, hp0:hp1]
        else:
            x_eog = x
            x_hp = None

        if self.vel_slice is not None:
            v0, v1 = self.vel_slice
            vel_mag = torch.norm(x_eog[:, :, v0:v1], dim=-1, keepdim=True)
        else:
            vel_mag = torch.zeros_like(x_eog[:, :, :1])

        # Step 1: Strictly causal ACMA delay-embedded coherence on fastest QDC pair [4:6]
        coherence: Optional[torch.Tensor] = None
        if self.acma_coherence is not None:
            coherence = self.acma_coherence(x_eog[:, :, 4:6])

        # Step 2: DTAF-inspired physical DSO multi-scale expert routing
        w_h: Optional[torch.Tensor] = None
        w_v: Optional[torch.Tensor] = None
        if self.dso_moe is not None:
            x_eog, w_h, w_v = self.dso_moe(x_eog, vel_mag, coherence=coherence)

        x_branch = torch.cat([x_eog, coherence], dim=-1) if coherence is not None else x_eog

        h_fast = self.fast_branch(x_branch)
        h_slow = self.slow_in(x_branch)
        for blk in self.slow_blocks:
            h_slow = blk(h_slow)
        h_slow = self.slow_norm(h_slow)

        drift_hat = self.drift_head(h_slow)

        gate_inputs = [h_fast, h_slow, vel_mag]
        if coherence is not None:
            gate_inputs.append(coherence)
        gate = torch.sigmoid(self.gate_proj(torch.cat(gate_inputs, dim=-1)))
        h_fused = gate * h_fast + (1.0 - gate) * h_slow

        if self.hp_stream is not None and x_hp is not None:
            h_fused, _ = self.hp_stream(h_fused, x_hp)

        feat = self.out_norm(h_fused)
        raw_gaze = self.gaze_head(feat)
        decoupled_gaze = raw_gaze - self.drift_to_angle(drift_hat) if self.drift_subtraction else raw_gaze
        pred_gaze = decoupled_gaze * self.tta_scale + self.tta_bias

        aux: Dict[str, torch.Tensor] = {
            "drift_hat": drift_hat,
            "gate": gate,
            "raw_gaze": raw_gaze,
            "feat": feat,
        }
        if coherence is not None:
            aux["acma_coherence"] = coherence
        if w_h is not None and w_v is not None:
            aux["dso_router_h"] = w_h
            aux["dso_router_v"] = w_v
        return pred_gaze, aux
