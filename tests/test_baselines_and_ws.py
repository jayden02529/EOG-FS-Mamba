"""Unit tests for external baseline models and Within-Subject guard-band splits."""

from __future__ import annotations

import pytest
import torch

from models.baselines import BASELINE_MODELS, build_baseline_model
from train_within_subject import build_blocked_cv_splits, build_chronological_split

STRICTLY_CAUSAL_BASELINES = [m for m in BASELINE_MODELS if m != "bi_gru_oracle"]


@pytest.mark.parametrize("model_name", STRICTLY_CAUSAL_BASELINES)
def test_baseline_strict_prefix_causality(model_name: str):
    torch.manual_seed(0)
    model = build_baseline_model(model_name, in_channels=8, d_model=32, n_layers=2, dropout=0.0)
    model.eval()

    x1 = torch.randn(2, 64, 8)
    x2 = x1.clone()
    x2[:, 32:, :] = torch.randn(2, 32, 8) * 5.0

    with torch.no_grad():
        y1, aux1 = model(x1)
        y2, aux2 = model(x2)

    assert y1.shape == (2, 64, 2)
    assert "feat" in aux1
    assert torch.max(torch.abs(y1[:, :32] - y2[:, :32])).item() < 1e-5
    assert torch.max(torch.abs(aux1["feat"][:, :32] - aux2["feat"][:, :32])).item() < 1e-5


def test_causal_transformer_long_stream_matches_sliding_causality():
    torch.manual_seed(1)
    model = build_baseline_model("causal_transformer", in_channels=8, d_model=32, n_layers=2, dropout=0.0)
    model.eval()

    # Exercise length > 512 sliding-window branch
    x1 = torch.randn(1, 640, 8)
    x2 = x1.clone()
    x2[:, 540:, :] = torch.randn(1, 100, 8) * 10.0

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)

    assert y1.shape == (1, 640, 2)
    assert torch.max(torch.abs(y1[:, :540] - y2[:, :540])).item() < 1e-5


def test_bi_gru_oracle_forward_and_param_budget():
    for name in BASELINE_MODELS:
        model = build_baseline_model(name, in_channels=8, d_model=32, n_layers=2, dropout=0.25)
        n_params = sum(p.numel() for p in model.parameters())
        assert 15_000 <= n_params <= 60_000, f"{name} params={n_params} out of aligned budget"
        x = torch.randn(2, 32, 8)
        y, aux = model(x)
        assert y.shape == (2, 32, 2)
        assert "feat" in aux


def test_within_subject_splits_have_zero_overlap_and_guard_band():
    fs = 64.0
    n = int(800 * fs)
    guard = int(8 * fs)

    train_spans, val_span, test_span = build_chronological_split(n, fs, guard_sec=8.0, win_sec=8.0)
    assert len(train_spans) == 1
    assert val_span[0] - train_spans[0][1] == guard
    assert test_span[0] - val_span[1] == guard
    assert test_span[1] == n

    cv_splits = build_blocked_cv_splits(n, fs, n_blocks=5, guard_sec=8.0, win_sec=8.0)
    assert len(cv_splits) == 5
    for tr_spans, v_span, te_span in cv_splits:
        for a, b in tr_spans:
            assert b <= v_span[0] - guard or a >= v_span[1] + guard
            assert b <= te_span[0] - guard or a >= te_span[1] + guard
