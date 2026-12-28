"""Model registry mapping YAML names to concrete baseline/PyTorch builders."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fin_forecast.models.baselines import (
    LightGBMQuantileBaseline,
    RidgeQuantileBaseline,
    TabularQuantileBaseline,
    ZeroReturnBaseline,
)

BASELINE_MODELS = {"zero", "ridge", "lgbm"}
TORCH_MODELS = {"tcn"}
SUPPORTED_MODELS = BASELINE_MODELS | TORCH_MODELS


def build_baseline(
    name: str,
    quantiles: Sequence[float],
    model_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> TabularQuantileBaseline:
    cfg = dict(model_cfg or {})
    key = name.lower()
    if key == "zero":
        return ZeroReturnBaseline(quantiles=quantiles)
    if key == "ridge":
        return RidgeQuantileBaseline(
            quantiles=quantiles,
            alpha=float(cfg.get("alpha", 50.0)),
            fit_intercept=bool(cfg.get("fit_intercept", True)),
        )
    if key == "lgbm":
        return LightGBMQuantileBaseline(quantiles=quantiles, params=cfg, seed=seed)
    raise ValueError(f"Unknown baseline model '{name}'. Supported: {sorted(BASELINE_MODELS)}")


def build_torch_model(
    name: str,
    num_features: int,
    quantiles: Sequence[float],
    model_cfg: dict[str, Any] | None = None,
    num_tickers: int = 0,
):
    cfg = dict(model_cfg or {})
    key = name.lower()
    if key == "tcn":
        from fin_forecast.models.tcn import TCNForecaster

        return TCNForecaster(
            num_features=num_features,
            quantiles=quantiles,
            hidden_channels=int(cfg.get("hidden_channels", 48)),
            num_levels=int(cfg.get("num_levels", 4)),
            kernel_size=int(cfg.get("kernel_size", 3)),
            dropout=float(cfg.get("dropout", 0.25)),
            use_revin=bool(cfg.get("use_revin", True)),
            num_tickers=num_tickers,
            ticker_embedding_dim=int(cfg.get("ticker_embedding_dim", 8)),
            enforce_monotonic_quantiles=bool(cfg.get("enforce_monotonic_quantiles", True)),
        )
    raise ValueError(f"Unknown PyTorch model '{name}'. Supported: {sorted(TORCH_MODELS)}")
