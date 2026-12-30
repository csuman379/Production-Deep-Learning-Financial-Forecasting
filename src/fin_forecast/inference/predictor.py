"""Unified predictor loading a self-contained bundle (ONNX, PyTorch, or baseline)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fin_forecast.features.scaler import FoldScaler
from fin_forecast.inference.postprocess import (
    enforce_monotonic_quantiles,
    uncertainty_adjusted_signal,
)
from fin_forecast.models.baselines import (
    LightGBMQuantileBaseline,
    RidgeQuantileBaseline,
    TabularQuantileBaseline,
    ZeroReturnBaseline,
)


@dataclass
class PredictionOutput:
    quantiles: list[float]
    values: np.ndarray        # (B, Q)
    signal: np.ndarray        # (B,)
    inference_ms: float
    backend: str


class ForecastPredictor:
    """Loads {config.json, scaler.json, model artifact} and runs validated inference."""

    def __init__(self, bundle_dir: str | Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        cfg_path = self.bundle_dir / "config.json"
        scaler_path = self.bundle_dir / "scaler.json"
        if not cfg_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Incomplete model bundle at {self.bundle_dir}")

        self.meta: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.scaler = FoldScaler.load(scaler_path)
        self.feature_cols: list[str] = list(self.meta["feature_cols"])
        self.quantiles: list[float] = list(self.meta["quantiles"])
        self.lookback: int = int(self.meta.get("lookback", 1))
        self.ticker_to_id: dict[str, int] = dict(self.meta.get("ticker_to_id", {}))
        self.model_name: str = str(self.meta["model_name"]).lower()

        self._ort_session: Any = None
        self._torch_model: Any = None
        self._baseline: TabularQuantileBaseline | None = None
        self.backend = self._load_model()

    def _load_model(self) -> str:
        onnx_path = self.bundle_dir / "model.onnx"
        if onnx_path.exists():
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            return "onnx"

        pt_path = self.bundle_dir / "best.pt"
        if pt_path.exists():
            import torch

            from fin_forecast.models.registry import build_torch_model

            model = build_torch_model(
                self.model_name,
                num_features=len(self.feature_cols),
                quantiles=self.quantiles,
                model_cfg=self.meta.get("model_cfg", {}),
                num_tickers=len(self.ticker_to_id),
            )
            model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
            model.eval()
            self._torch_model = model
            return "pytorch"

        if self.model_name == "zero":
            self._baseline = ZeroReturnBaseline.load(self.bundle_dir)
            return "zero"
        if self.model_name == "ridge":
            self._baseline = RidgeQuantileBaseline.load(self.bundle_dir)
            return "ridge"
        if self.model_name == "lgbm":
            self._baseline = LightGBMQuantileBaseline.load(self.bundle_dir)
            return "lgbm"

        raise FileNotFoundError(f"No supported model artifact found in {self.bundle_dir}")

    def predict_raw_windows(
        self,
        raw_features: np.ndarray,
        tickers: list[str] | None = None,
    ) -> PredictionOutput:
        """Predict directly from *unscaled* raw feature windows `(B, L, F)` or `(B, F)`."""
        arr = np.asarray(raw_features, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Input features contain NaN or Inf values.")
        if arr.ndim == 2:
            if self.lookback != 1:
                raise ValueError(
                    f"Model expects 3D input (B, {self.lookback}, {len(self.feature_cols)}), got {arr.shape}."
                )
            scaled = self.scaler.transform(arr)
        elif arr.ndim == 3:
            b, seq_len, n_feat = arr.shape
            if n_feat != len(self.feature_cols):
                raise ValueError(f"Expected {len(self.feature_cols)} features, got {n_feat}.")
            if self.lookback > 1 and seq_len != self.lookback:
                raise ValueError(f"Expected lookback {self.lookback}, got {seq_len}.")
            scaled = self.scaler.transform(arr.reshape(-1, n_feat)).reshape(b, seq_len, n_feat)
        else:
            raise ValueError(f"Expected 2D or 3D feature array, got {arr.ndim}D.")

        if tickers is None:
            tids = np.zeros(len(scaled), dtype=np.int64)
        else:
            tids = np.array([self.ticker_to_id.get(t, 0) for t in tickers], dtype=np.int64)

        t0 = time.perf_counter()
        if self._ort_session is not None:
            raw_out = self._ort_session.run(
                ["quantiles"],
                {"features": scaled.astype(np.float32), "ticker_ids": tids},
            )[0]
        elif self._torch_model is not None:
            import torch

            with torch.inference_mode():
                raw_out = self._torch_model(
                    torch.from_numpy(scaled.astype(np.float32)),
                    torch.from_numpy(tids),
                ).numpy()
        else:
            if self._baseline is None:
                raise RuntimeError("No loaded model backend available for prediction.")
            x2d = scaled[:, -1, :] if scaled.ndim == 3 else scaled
            raw_out = self._baseline.predict(x2d)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        values = enforce_monotonic_quantiles(raw_out)
        signal = uncertainty_adjusted_signal(values)
        return PredictionOutput(
            quantiles=self.quantiles,
            values=values,
            signal=signal,
            inference_ms=elapsed_ms,
            backend=self.backend,
        )
