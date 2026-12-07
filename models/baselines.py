"""Strictly causal (plus one explicit non-causal oracle) external baseline models.

All models match the EOG-FS-Mamba interface:
  - forward(x: (B, L, C)) -> (pred: (B, L, 2), aux: {'feat': (B, L, D)})
  - backend_name property
  - get_tta_parameters() method

Parameter counts are calibrated to the ~25k-45k range at default d_model=32,
n_layers=2 so comparisons against FS-Mamba v2 (26.6k params) are capacity-matched.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fs_mamba_v1 import CausalConv1dBlock, FramewiseGroupNorm

BASELINE_MODELS = (
    "causal_tcn",
    "uni_gru",
    "uni_lstm",
    "causal_resnet1d",
    "causal_transformer",
    "bi_gru_oracle",
)


class _ResidualCausalTCNBlock(nn.Module):
    """Residual dilated causal conv block with frame-wise GroupNorm."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        self.conv1 = CausalConv1dBlock(channels, channels, kernel_size=kernel_size, dilation=dilation, dropout=dropout)
        self.conv2 = CausalConv1dBlock(channels, channels, kernel_size=kernel_size, dilation=dilation, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class CausalTCN(nn.Module):
    """Strictly causal dilated Temporal Convolutional Network (~29k params at d=32)."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=1),
            FramewiseGroupNorm(d_model),
            nn.SiLU(),
        )
        # 4 dilated residual blocks (dilations 1, 2, 4, 8 -> RF = 61 frames ≈ 0.95s;
        # scales cleanly if n_layers > 2).
        n_blocks = max(4, n_layers * 2)
        self.blocks = nn.ModuleList(
            [
                _ResidualCausalTCNBlock(d_model, kernel_size=3, dilation=2 ** i, dropout=dropout)
                for i in range(n_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_causal_tcn"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        feat = self.out_norm(h.transpose(1, 2))
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


class UniGRU(nn.Module):
    """Strictly causal unidirectional GRU baseline (~34k params at d=32, L=2)."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        hidden = int(round(d_model * 1.5))  # 48 when d_model=32 -> ~34k params
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.rnn = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden)
        self.gaze_head = nn.Linear(hidden, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_uni_gru"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_proj(x)
        y, _ = self.rnn(h)
        feat = self.out_norm(h + self.drop(y))
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


class UniLSTM(nn.Module):
    """Strictly causal unidirectional LSTM baseline (~35k params at d=32, L=2)."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        hidden = int(round(d_model * 1.3125))  # 42 when d_model=32 -> ~35k params
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.rnn = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden)
        self.gaze_head = nn.Linear(hidden, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_uni_lstm"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_proj(x)
        y, _ = self.rnn(h)
        feat = self.out_norm(h + self.drop(y))
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


class CausalResNet1D(nn.Module):
    """Biomedical 1D-ResNet with strictly causal left-padded convolutions (~31k params)."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.stem = CausalConv1dBlock(in_channels, d_model, kernel_size=7, dilation=1, dropout=dropout)
        # Multi-kernel causal residual stages (k=7, 5, 3) with increasing dilation
        specs = [(7, 1), (5, 2), (5, 4), (3, 8)][: max(3, n_layers + 1)]
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    CausalConv1dBlock(d_model, d_model, kernel_size=k, dilation=d, dropout=dropout),
                    CausalConv1dBlock(d_model, d_model, kernel_size=3, dilation=d, dropout=dropout),
                )
                for k, d in specs
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_causal_resnet1d"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.stem(x.transpose(1, 2))
        for stage in self.stages:
            h = h + stage(h)
        feat = self.out_norm(h.transpose(1, 2))
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Position Embedding to (B, H, L, Dh) with integer positions (L,)."""
    dh = x.shape[-1]
    half = dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]  # (L, half)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < dh:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class _SlidingCausalSelfAttention(nn.Module):
    """Strictly causal local sliding-window multi-head self-attention with RoPE.

    Every query at step t attends strictly to keys in [max(0, t - window + 1), t].
    For L <= window (training windows of 8 s = 512 frames), executes a single
    standard causal SDPA call. For long streams (L ~ 52,000 frames), processes
    in O(L * window) memory without OOM while remaining bit-exact causal.
    """

    def __init__(self, d_model: int, n_heads: int = 4, window: int = 512, dropout: float = 0.25):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = int(window)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = float(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, length, d_model = x.shape
        qkv = self.qkv(x).view(bsz, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(length, device=x.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)

        drop_p = self.attn_drop if self.training else 0.0
        if length <= self.window:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        else:
            # Exact sliding-window causal attention in chunks of size `window`
            w = self.window
            outs = []
            for start in range(0, length, w):
                end = min(length, start + w)
                ctx_start = max(0, start - (w - 1))
                q_blk = q[:, :, start:end]
                k_blk = k[:, :, ctx_start:end]
                v_blk = v[:, :, ctx_start:end]

                q_pos = torch.arange(start, end, device=x.device)[:, None]
                k_pos = torch.arange(ctx_start, end, device=x.device)[None, :]
                diff = q_pos - k_pos
                allowed = (diff >= 0) & (diff < w)
                y_blk = F.scaled_dot_product_attention(
                    q_blk, k_blk, v_blk, attn_mask=allowed, dropout_p=drop_p
                )
                outs.append(y_blk)
            y = torch.cat(outs, dim=2)

        y = y.transpose(1, 2).contiguous().view(bsz, length, d_model)
        return self.resid_drop(self.out_proj(y))


class _CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, window: int = 512, dropout: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _SlidingCausalSelfAttention(d_model, n_heads=n_heads, window=window, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class CausalTransformer(nn.Module):
    """Strictly causal local-window RoPE Transformer baseline (~28k params at d=32, L=2)."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        window: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(d_model, n_heads=n_heads, window=window, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.gaze_head = nn.Linear(d_model, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_causal_transformer"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        feat = self.out_norm(h)
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


class BiGRUOracle(nn.Module):
    """NON-CAUSAL bidirectional GRU upper-bound reference (~44k params at d=32, L=2).

    Explicitly non-causal: used solely as an offline oracle reference to quantify
    the accuracy cost of strict zero-lookahead causality.
    """

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 32,
        n_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_channels = in_channels
        hidden = int(round(d_model * 1.125))  # 36 when d_model=32 -> 72 bi-dim (~44k params)
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.rnn = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden * 2)
        self.gaze_head = nn.Linear(hidden * 2, 2)
        self.tta_scale = nn.Parameter(torch.ones(1, 1, 2))
        self.tta_bias = nn.Parameter(torch.zeros(1, 1, 2))

    @property
    def backend_name(self) -> str:
        return "pytorch_noncausal_bi_gru_oracle"

    def get_tta_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.tta_bias]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                params.extend(list(m.parameters()))
        return params

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.in_proj(x)
        y, _ = self.rnn(h)
        feat = self.out_norm(self.drop(y))
        pred = self.gaze_head(feat) * self.tta_scale + self.tta_bias
        return pred, {"feat": feat}


def build_baseline_model(
    name: str,
    in_channels: int,
    d_model: int = 32,
    n_layers: int = 2,
    dropout: float = 0.25,
) -> nn.Module:
    if name == "causal_tcn":
        return CausalTCN(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    if name == "uni_gru":
        return UniGRU(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    if name == "uni_lstm":
        return UniLSTM(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    if name == "causal_resnet1d":
        return CausalResNet1D(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    if name == "causal_transformer":
        return CausalTransformer(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    if name == "bi_gru_oracle":
        return BiGRUOracle(in_channels=in_channels, d_model=d_model, n_layers=n_layers, dropout=dropout)
    raise ValueError(f"Unknown baseline model: {name!r}; expected {', '.join(BASELINE_MODELS)}.")
