"""Verify purged and embargoed walk-forward CV blocks every form of horizon overlap."""

from __future__ import annotations

import pandas as pd

from fin_forecast.data.splits import PurgedWalkForwardSplitter, assert_no_fold_leakage
from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.utils.config import FeaturesConfig, WalkForwardConfig


def test_purged_walk_forward_has_zero_label_leakage(synthetic_ohlcv: pd.DataFrame) -> None:
    horizon = 10
    pipe = FeaturePipeline(FeaturesConfig(), horizon=horizon, benchmark_ticker="SPY")
    df = pipe.transform(synthetic_ohlcv, include_targets=True).frame

    wf_cfg = WalkForwardConfig(
        mode="expanding",
        min_train_days=200,
        val_days=80,
        test_days=80,
        step_days=60,
        purge_days=5,   # Deliberately smaller than horizon=10 to verify max(purge, horizon) safety!
        embargo_days=5,
    )
    splitter = PurgedWalkForwardSplitter(wf_cfg, horizon=horizon)
    assert splitter.effective_purge == horizon

    folds = splitter.generate_folds(df["date"])
    assert len(folds) >= 1

    for fold in folds:
        tr, va, te = splitter.split_masks(df, fold)
        assert_no_fold_leakage(df, tr, va, te)
        # Double-check explicit date spacing
        assert df.loc[tr, "label_end_date"].max() < df.loc[va, "date"].min()
        assert df.loc[va, "label_end_date"].max() < df.loc[te, "date"].min()
