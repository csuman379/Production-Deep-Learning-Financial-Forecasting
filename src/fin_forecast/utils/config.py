"""Pydantic-validated YAML configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class PathsConfig(BaseModel):
    raw_data: Path = Path("data/raw/ohlcv.parquet")
    features_data: Path = Path("data/processed/features.parquet")
    features_manifest: Path = Path("data/processed/manifest.json")
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("artifacts/models")
    predictions_dir: Path = Path("artifacts/predictions")
    reports_dir: Path = Path("artifacts/reports")
    runs_dir: Path = Path("artifacts/runs")
    bundle_dir: Path = Path("artifacts/bundles/tcn_latest")


class DataValidationConfig(BaseModel):
    max_missing_fraction: float = Field(default=0.02, ge=0.0, le=1.0)
    max_stale_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    min_rows_per_ticker: int = Field(default=250, ge=1)
    max_abs_daily_log_return: float = Field(default=0.50, gt=0.0)


class DataConfig(BaseModel):
    source: str = "yfinance"
    start_date: str = "2010-01-01"
    end_date: str = "2026-12-01"
    benchmark_ticker: str = "SPY"
    auto_adjust: bool = True
    tickers: list[str]
    validation: DataValidationConfig = Field(default_factory=DataValidationConfig)


class FeaturesConfig(BaseModel):
    return_windows: list[int] = Field(default_factory=lambda: [1, 2, 5, 10, 20, 60])
    vol_windows: list[int] = Field(default_factory=lambda: [10, 20, 60])
    vol_scale_window: int = Field(default=20, ge=2)
    rsi_window: int = Field(default=14, ge=2)
    macd_fast: int = Field(default=12, ge=1)
    macd_slow: int = Field(default=26, ge=2)
    macd_signal: int = Field(default=9, ge=1)
    bollinger_window: int = Field(default=20, ge=2)
    volume_window: int = Field(default=20, ge=2)
    corr_window: int = Field(default=60, ge=5)
    cross_sectional_cols: list[str] = Field(default_factory=list)
    winsor_quantile: float = Field(default=0.005, ge=0.0, lt=0.25)
    min_vol_floor: float = Field(default=0.0025, gt=0.0)
    include_calendar: bool = True
    include_benchmark_features: bool = True


class WalkForwardConfig(BaseModel):
    mode: Literal["expanding", "rolling"] = "expanding"
    min_train_days: int = Field(default=1008, ge=20)
    val_days: int = Field(default=252, ge=10)
    test_days: int = Field(default=252, ge=10)
    step_days: int = Field(default=252, ge=1)
    purge_days: int = Field(default=5, ge=0)
    embargo_days: int = Field(default=5, ge=0)
    max_folds: int | None = None


class BacktestConfig(BaseModel):
    top_k: int = Field(default=5, ge=1)
    bottom_k: int = Field(default=5, ge=1)
    rebalance_every_days: int = Field(default=5, ge=1)
    cost_bps_tiers: list[float] = Field(default_factory=lambda: [0.0, 5.0, 10.0, 25.0])
    annualization_factor: int = Field(default=252, ge=1)
    gross_exposure_cap: float = Field(default=1.0, gt=0.0)
    use_uncertainty_weighting: bool = False
    risk_free_annual: float = 0.0
    n_trials_for_dsr: int = Field(default=1, ge=1)


class ServingConfig(BaseModel):
    bundle_dir: Path = Path("artifacts/bundles/tcn_latest")
    max_batch_size: int = Field(default=512, ge=1)
    latency_p99_budget_ms: float = Field(default=50.0, gt=0.0)
    psi_alert_threshold: float = Field(default=0.2, gt=0.0)
    ic_decay_window_days: int = Field(default=63, ge=5)
    ic_alert_floor: float = 0.0


class BaseConfig(BaseModel):
    project_name: str = "fin-ts-forecasting"
    seed: int = 42
    horizon: int = Field(default=5, ge=1)
    lookback: int = Field(default=60, ge=2)
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    benchmark_ticker: str = "SPY"
    data_config: Path = Path("configs/data/etfs_daily.yaml")
    features_config: Path = Path("configs/features/technical_v1.yaml")
    walk_forward_config: Path = Path("configs/train/walk_forward.yaml")
    backtest_config: Path = Path("configs/backtest/costs_etfs.yaml")
    serving_config: Path = Path("configs/deployment/serving.yaml")
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("quantiles must be non-empty")
        if any(not (0.0 < q < 1.0) for q in v):
            raise ValueError("each quantile must be strictly between 0 and 1")
        if v != sorted(v) or len(set(v)) != len(v):
            raise ValueError("quantiles must be strictly ascending and unique")
        return v


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_base_config(path: str | Path) -> BaseConfig:
    return BaseConfig.model_validate(load_yaml(path))


def load_data_config(path: str | Path) -> DataConfig:
    return DataConfig.model_validate(load_yaml(path))


def load_features_config(path: str | Path) -> FeaturesConfig:
    return FeaturesConfig.model_validate(load_yaml(path))


def load_walk_forward_config(path: str | Path) -> WalkForwardConfig:
    return WalkForwardConfig.model_validate(load_yaml(path))


def load_backtest_config(path: str | Path) -> BacktestConfig:
    return BacktestConfig.model_validate(load_yaml(path))


def load_serving_config(path: str | Path) -> ServingConfig:
    return ServingConfig.model_validate(load_yaml(path))


def resolve_project_path(path: Path, root: Path | None = None) -> Path:
    """Resolve a relative config path against the given root or current directory."""
    if path.is_absolute():
        return path
    return (root or Path.cwd()) / path
