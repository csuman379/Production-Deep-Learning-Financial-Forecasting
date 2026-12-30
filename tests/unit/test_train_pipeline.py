"""Tests for configs/config.yaml, chronological DataLoaders, and standalone train.py loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fin_forecast.data.dataset import build_chronological_dataloaders  # noqa: E402
from fin_forecast.features.pipeline import FeaturePipeline  # noqa: E402
from fin_forecast.inference.predictor import ForecastPredictor  # noqa: E402
from fin_forecast.models.tcn import TCNForecaster  # noqa: E402
from fin_forecast.training.train import run_training_from_config  # noqa: E402
from fin_forecast.utils.config import FeaturesConfig, load_standalone_config  # noqa: E402


def test_standalone_config_yaml_loads() -> None:
    cfg = load_standalone_config(Path("configs/config.yaml"))
    assert cfg.seed == 42
    assert cfg.sequence_length == 60
    assert cfg.training.batch_size > 0
    assert cfg.training.epochs > 0
    assert cfg.training.scheduler in ("cosine", "plateau")


def test_chronological_dataloaders_zero_leakage(synthetic_ohlcv) -> None:
    res = FeaturePipeline(FeaturesConfig(), horizon=5, benchmark_ticker="SPY").transform(
        synthetic_ohlcv, include_targets=True, exclude_benchmark_target=True
    )
    loaders = build_chronological_dataloaders(
        df=res.frame,
        feature_cols=res.feature_cols,
        sequence_length=20,
        batch_size=32,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        purge_days=5,
        embargo_days=5,
        horizon=5,
        seed=42,
    )
    assert loaders.train_windows.meta["date"].max() < loaders.val_windows.meta["date"].min()
    assert loaders.val_windows.meta["date"].max() < loaders.test_windows.meta["date"].min()
    assert "SPY" not in set(loaders.train_windows.meta["ticker"])
    assert "SPY" not in set(loaders.val_windows.meta["ticker"])
    assert "SPY" not in set(loaders.test_windows.meta["ticker"])

    xb, tb, yb = next(iter(loaders.train_loader))
    assert xb.shape[1:] == (20, len(res.feature_cols))
    assert tb.shape == (xb.shape[0],)
    assert yb.shape == (xb.shape[0],)


def test_tcn_weight_init_is_finite() -> None:
    model = TCNForecaster(num_features=10, hidden_channels=16, num_levels=2, num_tickers=5)
    for param in model.parameters():
        assert torch.isfinite(param).all()
    out = model(torch.randn(4, 20, 10), torch.zeros(4, dtype=torch.long))
    assert out.shape == (4, 3)


def test_standalone_train_cpu_reproducible_and_plateau(tmp_path: Path) -> None:
    base_cfg = load_standalone_config(Path("configs/config.yaml"))
    small_data = base_cfg.data.model_copy(
        update={
            "synthetic_days": 320,
            "synthetic_tickers": ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF"],
        }
    )
    small_model = base_cfg.model.model_copy(update={"hidden_channels": 16, "num_levels": 2})
    small_paths = base_cfg.paths.model_copy(update={"runs_dir": tmp_path / "runs"})

    cfg1 = base_cfg.model_copy(
        update={
            "sequence_length": 20,
            "data": small_data,
            "model": small_model,
            "training": base_cfg.training.model_copy(
                update={"epochs": 2, "batch_size": 32, "device": "cpu", "scheduler": "cosine"}
            ),
            "paths": small_paths,
        }
    )
    res1 = run_training_from_config(cfg1, synthetic=True, output_dir_override=tmp_path / "run1")
    res2 = run_training_from_config(cfg1, synthetic=True, output_dir_override=tmp_path / "run2")

    assert (tmp_path / "run1" / "best.pt").exists()
    assert (tmp_path / "run1" / "last.pt").exists()
    assert (tmp_path / "run1" / "scaler.json").exists()
    assert (tmp_path / "run1" / "config.json").exists()
    assert (tmp_path / "run1" / "history.json").exists()
    assert (tmp_path / "run1" / "test_metrics.json").exists()

    # Exact reproducibility across identical seeds on CPU
    np.testing.assert_allclose(
        [r["train_loss"] for r in res1["history"]],
        [r["train_loss"] for r in res2["history"]],
        rtol=1e-5,
        atol=1e-5,
    )

    # Bundle loads cleanly into unified ForecastPredictor
    predictor = ForecastPredictor(tmp_path / "run1")
    sample = np.random.randn(2, 20, len(predictor.feature_cols)).astype(np.float32)
    pred = predictor.predict_raw_windows(sample, tickers=["QQQ", "TLT"])
    assert pred.values.shape == (2, 3)

    # ReduceLROnPlateau path works cleanly too
    cfg_plateau = cfg1.model_copy(
        update={"training": cfg1.training.model_copy(update={"scheduler": "plateau"})}
    )
    res_p = run_training_from_config(cfg_plateau, synthetic=True, output_dir_override=tmp_path / "run_p")
    assert len(res_p["history"]) == 2
