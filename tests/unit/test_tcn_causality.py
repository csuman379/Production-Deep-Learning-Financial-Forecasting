"""PyTorch TCN tests: shape, monotonic quantiles, strict temporal causality, and gradients."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from fin_forecast.models.losses import build_torch_quantile_loss  # noqa: E402
from fin_forecast.models.tcn import TCNForecaster  # noqa: E402


def test_tcn_forward_monotonic_and_grad() -> None:
    model = TCNForecaster(
        num_features=12,
        quantiles=(0.1, 0.5, 0.9),
        hidden_channels=16,
        num_levels=3,
        use_revin=True,
        num_tickers=10,
        ticker_embedding_dim=4,
        enforce_monotonic_quantiles=True,
    )
    x = torch.randn(8, 30, 12)
    tids = torch.randint(0, 11, (8,))
    y = torch.randn(8)

    preds = model(x, tids)
    assert preds.shape == (8, 3)
    # Monotonic non-crossing guaranteed by construction
    assert torch.all(preds[:, 0] <= preds[:, 1] + 1e-6)
    assert torch.all(preds[:, 1] <= preds[:, 2] + 1e-6)

    loss = build_torch_quantile_loss((0.1, 0.5, 0.9))(preds, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_tcn_backbone_is_strictly_causal() -> None:
    model = TCNForecaster(
        num_features=8,
        hidden_channels=16,
        num_levels=3,
        kernel_size=3,
        dropout=0.0,
        use_revin=False,  # Test pure convolutional causality cleanly
    )
    model.eval()
    x1 = torch.randn(2, 24, 8)
    x2 = x1.clone()
    x2[:, 15:, :] = x2[:, 15:, :] + 100.0  # Extreme future shock after t=14

    with torch.no_grad():
        h1 = model.backbone(x1.transpose(1, 2))
        h2 = model.backbone(x2.transpose(1, 2))

    torch.testing.assert_close(h1[:, :, :15], h2[:, :, :15], rtol=1e-5, atol=1e-5)
