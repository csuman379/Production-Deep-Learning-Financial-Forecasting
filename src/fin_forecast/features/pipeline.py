"""Shared offline/online feature pipeline eliminating train/serve skew."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fin_forecast.features.cross_sectional import add_cross_sectional_features
from fin_forecast.features.targets import add_forward_targets
from fin_forecast.features.transforms import compute_causal_features
from fin_forecast.utils.config import FeaturesConfig


@dataclass
class FeatureResult:
    frame: pd.DataFrame
    feature_cols: list[str]


class FeaturePipeline:
    """Builds causal time-series features, cross-sectional ranks, and optional targets."""

    def __init__(
        self,
        config: FeaturesConfig,
        horizon: int = 5,
        benchmark_ticker: str = "SPY",
    ) -> None:
        self.config = config
        self.horizon = horizon
        self.benchmark_ticker = benchmark_ticker

    def transform(
        self,
        ohlcv: pd.DataFrame,
        include_targets: bool = True,
        exclude_benchmark_target: bool = True,
    ) -> FeatureResult:
        df, ts_cols = compute_causal_features(
            ohlcv=ohlcv,
            config=self.config,
            benchmark_ticker=self.benchmark_ticker,
        )
        df, cs_cols = add_cross_sectional_features(
            df=df,
            cols=self.config.cross_sectional_cols,
            date_col="date",
        )
        feature_cols = ts_cols + cs_cols

        if include_targets:
            df = add_forward_targets(
                df=df,
                horizon=self.horizon,
                benchmark_ticker=self.benchmark_ticker,
                min_vol_floor=self.config.min_vol_floor,
                exclude_benchmark_target=exclude_benchmark_target,
            )

        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        return FeatureResult(frame=df, feature_cols=feature_cols)
