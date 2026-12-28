"""Prediction postprocessing: monotonicity enforcement, clipping, and uncertainty-adjusted signal."""

from __future__ import annotations

import numpy as np


def enforce_monotonic_quantiles(q_preds: np.ndarray) -> np.ndarray:
    """Sort quantile outputs ascending along the last axis to eliminate quantile crossing."""
    arr = np.asarray(q_preds, dtype=np.float32)
    return np.sort(arr, axis=-1)


def uncertainty_adjusted_signal(q_preds: np.ndarray, min_width: float = 0.1) -> np.ndarray:
    """Compute risk-adjusted signal = median / max(upper - lower, min_width)."""
    arr = enforce_monotonic_quantiles(q_preds)
    mid = arr[:, arr.shape[1] // 2]
    width = np.maximum(arr[:, -1] - arr[:, 0], min_width)
    return np.asarray(np.clip(mid / width, -5.0, 5.0), dtype=np.float32)
