"""End-to-end synthetic smoke test: features -> purged CV -> evaluation -> backtest -> drift."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fin_forecast.data.validation import validate_ohlcv
from fin_forecast.evaluation.backtest import run_long_short_backtest
from fin_forecast.evaluation.reports import write_comparison_report
from fin_forecast.evaluation.statistics import regime_slice_rank_ic
from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.inference.predictor import ForecastPredictor
from fin_forecast.monitoring.drift import check_feature_drift, rolling_ic_decay
from fin_forecast.training.walk_forward import run_walk_forward
from fin_forecast.utils.config import BacktestConfig, BaseConfig, FeaturesConfig, WalkForwardConfig


@pytest.mark.integration
def test_end_to_end_pipeline_baselines(synthetic_ohlcv: pd.DataFrame, tmp_path: Path) -> None:
    report = validate_ohlcv(synthetic_ohlcv, strict=True)
    assert report.passed

    base_cfg = BaseConfig(horizon=5, lookback=20, quantiles=[0.1, 0.5, 0.9])
    feat_res = FeaturePipeline(FeaturesConfig(), horizon=5, benchmark_ticker="SPY").transform(
        synthetic_ohlcv, include_targets=True
    )
    df = feat_res.frame
    fcols = feat_res.feature_cols

    # Benchmark ticker stays present for causal benchmark features, but never as a tradable target
    assert df.loc[df["ticker"] == "SPY", "target"].isna().all()
    assert df.loc[df["ticker"] != "SPY", "bench_ret_1d"].notna().any()
    assert df.loc[df["ticker"] != "SPY", "target"].notna().any()

    wf_cfg = WalkForwardConfig(
        mode="expanding",
        min_train_days=220,
        val_days=80,
        test_days=80,
        step_days=80,
        purge_days=5,
        embargo_days=5,
        max_folds=2,
    )
    bt_cfg = BacktestConfig(top_k=3, bottom_k=3, rebalance_every_days=5)

    results = {}
    for model_name in ("zero", "ridge"):
        oof, metrics = run_walk_forward(
            df=df,
            feature_cols=fcols,
            model_name=model_name,
            base_cfg=base_cfg,
            wf_cfg=wf_cfg,
            model_cfg={"alpha": 50.0} if model_name == "ridge" else {},
            output_models_dir=tmp_path / "models",
            output_preds_path=tmp_path / "preds" / f"{model_name}.csv",
            runs_dir=tmp_path / "runs",
        )
        assert not oof.empty
        assert "SPY" not in set(oof["ticker"])
        assert metrics["crossing_rate"] == 0.0
        bt = run_long_short_backtest(oof, bt_cfg)
        assert "5bps" in bt.metrics_by_cost_bps
        results[model_name] = {
            "forecast_metrics": metrics,
            "regime_metrics": regime_slice_rank_ic(oof),
            "backtest": bt.metrics_by_cost_bps,
        }

        # Verify self-contained bundle loads cleanly via ForecastPredictor
        predictor = ForecastPredictor(tmp_path / "models" / model_name / "fold_00")
        sample = df[fcols].dropna().iloc[:4].to_numpy()
        out = predictor.predict_raw_windows(sample, tickers=["SPY", "QQQ", "IWM", "TLT"])
        assert out.values.shape == (4, 3)

    json_p, md_p = write_comparison_report(results, tmp_path / "reports")
    assert json_p.exists() and md_p.exists()

    # Drift & IC decay checks
    drift = check_feature_drift(df.iloc[:2000], df.iloc[2000:], fcols[:5])
    assert len(drift) == 5
    decay = rolling_ic_decay(oof, window_days=20)
    assert "recent_rank_ic" in decay
