"""Reversible Instance Normalization (RevIN) to mitigate non-stationarity across windows."""

from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Per-instance channel normalization along the lookback axis (strictly inside window)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) — statistics come strictly from the causal lookback window L
        mean = x.mean(dim=1, keepdim=True).detach()
        var = x.var(dim=1, unbiased=False, keepdim=True).detach()
        norm = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            norm = norm * self.affine_weight + self.affine_bias
        return norm
