"""Train-fold-only robust feature scaler with JSON serialization (no pickle skew)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np


@dataclass
class FoldScaler:
    """Fits winsorization bounds and robust center/scale strictly on training data."""

    feature_cols: list[str]
    winsor_quantile: float = 0.005
    clip_low: np.ndarray | None = None
    clip_high: np.ndarray | None = None
    median: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> FoldScaler:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_cols):
            raise ValueError(
                f"Expected shape (N, {len(self.feature_cols)}), got {arr.shape}."
            )
        if self.winsor_quantile > 0.0:
            self.clip_low = np.nanquantile(arr, self.winsor_quantile, axis=0)
            self.clip_high = np.nanquantile(arr, 1.0 - self.winsor_quantile, axis=0)
            clipped = np.clip(arr, self.clip_low, self.clip_high)
        else:
            self.clip_low = np.full(arr.shape[1], -np.inf, dtype=np.float64)
            self.clip_high = np.full(arr.shape[1], np.inf, dtype=np.float64)
            clipped = arr

        self.median = np.nanmedian(clipped, axis=0)
        mad = np.nanmedian(np.abs(clipped - self.median), axis=0) * 1.4826
        std = np.nanstd(clipped, axis=0)
        # Fallback to std if feature is binary/sparse (MAD == 0), then 1.0 if constant
        scale = np.where(mad > 1e-8, mad, np.where(std > 1e-8, std, 1.0))
        self.scale = np.where(np.isfinite(scale), scale, 1.0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median is None or self.scale is None or self.clip_low is None or self.clip_high is None:
            raise RuntimeError("FoldScaler must be fitted before transform().")
        arr = np.asarray(x, dtype=np.float64)
        clipped = np.clip(arr, self.clip_low, self.clip_high)
        scaled = (clipped - self.median) / self.scale
        scaled = np.clip(scaled, -10.0, 10.0)
        return np.asarray(scaled, dtype=np.float32)

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)

    def to_dict(self) -> dict[str, object]:
        if self.median is None or self.scale is None or self.clip_low is None or self.clip_high is None:
            raise RuntimeError("Cannot serialize an unfitted FoldScaler.")
        return {
            "feature_cols": list(self.feature_cols),
            "winsor_quantile": float(self.winsor_quantile),
            "clip_low": self.clip_low.tolist(),
            "clip_high": self.clip_high.tolist(),
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FoldScaler:
        raw_cols = data["feature_cols"]
        if not isinstance(raw_cols, Sequence) or isinstance(raw_cols, (str, bytes)):
            raise TypeError("feature_cols must be a sequence of column names.")
        scaler = cls(
            feature_cols=[str(c) for c in raw_cols],
            winsor_quantile=float(cast(float | int | str, data.get("winsor_quantile", 0.005))),
        )
        scaler.clip_low = np.asarray(data["clip_low"], dtype=np.float64)
        scaler.clip_high = np.asarray(data["clip_high"], dtype=np.float64)
        scaler.median = np.asarray(data["median"], dtype=np.float64)
        scaler.scale = np.asarray(data["scale"], dtype=np.float64)
        return scaler

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return p

    @classmethod
    def load(cls, path: str | Path) -> FoldScaler:
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def scale_panel_features(
    df_features: np.ndarray,
    train_mask: np.ndarray,
    feature_cols: Sequence[str],
    winsor_quantile: float = 0.005,
) -> tuple[np.ndarray, FoldScaler]:
    """Fit FoldScaler strictly on rows where `train_mask` is True and transform all rows."""
    scaler = FoldScaler(feature_cols=list(feature_cols), winsor_quantile=winsor_quantile)
    scaler.fit(df_features[train_mask])
    return scaler.transform(df_features), scaler
