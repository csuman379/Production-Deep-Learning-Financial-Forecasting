"""Pinball/quantile losses (NumPy + PyTorch) with optional crossing regularization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (check) loss for a single quantile."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def multi_quantile_pinball_np(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: Sequence[float],
) -> float:
    """Mean pinball loss averaged across quantiles. `y_pred_quantiles`: (N, Q)."""
    losses = [
        pinball_loss_np(y_true, y_pred_quantiles[:, i], q)
        for i, q in enumerate(quantiles)
    ]
    return float(np.mean(losses))


def build_torch_quantile_loss(quantiles: Sequence[float], crossing_penalty: float = 0.0):
    """Instantiate PyTorch QuantilePinballLoss lazily so core installs stay torch-free."""
    import torch
    import torch.nn as nn

    class QuantilePinballLoss(nn.Module):
        q: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("q", torch.tensor(list(quantiles), dtype=torch.float32).view(1, -1))
            self.crossing_penalty = float(crossing_penalty)

        def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # preds: (B, Q), target: (B,) or (B, 1)
            t = target.view(-1, 1)
            diff = t - preds
            loss = torch.maximum(self.q * diff, (self.q - 1.0) * diff).mean()
            if self.crossing_penalty > 0.0 and preds.size(-1) > 1:
                violations = torch.relu(preds[:, :-1] - preds[:, 1:])
                loss = loss + self.crossing_penalty * violations.mean()
            return loss

    return QuantilePinballLoss()
