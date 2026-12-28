"""Future-perturbation leakage test: mutating t+1..end must never alter features <= t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.utils.config import FeaturesConfig


def test_feature_pipeline_is_strictly_causal(synthetic_ohlcv: pd.DataFrame) -> None:
    cfg = FeaturesConfig()
    pipe = FeaturePipeline(cfg, horizon=5, benchmark_ticker="SPY")

    base = pipe.transform(synthetic_ohlcv, include_targets=False)
    dates = sorted(synthetic_ohlcv["date"].unique())
    cutoff = dates[300]

    # Aggressively corrupt every price and volume strictly after `cutoff`
    perturbed = synthetic_ohlcv.copy()
    future_mask = perturbed["date"] > cutoff
    rng = np.random.default_rng(999)
    shock = rng.uniform(0.1, 15.0, size=int(future_mask.sum()))
    for col in ("open", "high", "low", "close", "volume"):
        perturbed.loc[future_mask, col] = perturbed.loc[future_mask, col].to_numpy() * shock
    # Guarantee high >= open/close >= low after shock isn't even needed; extreme distortion catches any leak
    after = pipe.transform(perturbed, include_targets=False)

    base_past = base.frame[base.frame["date"] <= cutoff].reset_index(drop=True)
    after_past = after.frame[after.frame["date"] <= cutoff].reset_index(drop=True)

    assert base.feature_cols == after.feature_cols
    pd.testing.assert_frame_equal(
        base_past[["date", "ticker", *base.feature_cols]],
        after_past[["date", "ticker", *after.feature_cols]],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
