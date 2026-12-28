#!/usr/bin/env python3
"""Validate raw OHLCV and build the causal feature + target table with manifest metadata."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from fin_forecast.data.storage import load_dataframe, save_dataframe
from fin_forecast.data.validation import validate_ohlcv
from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.utils.config import load_base_config, load_data_config, load_features_config
from fin_forecast.utils.logging import setup_logging
from fin_forecast.utils.seed import get_git_sha

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    setup_logging()
    base_cfg = load_base_config(args.config)
    data_cfg = load_data_config(base_cfg.data_config)
    feat_cfg = load_features_config(base_cfg.features_config)

    raw_path = args.input or base_cfg.paths.raw_data
    ohlcv = load_dataframe(raw_path)
    validate_ohlcv(ohlcv, data_cfg.validation, strict=True)

    pipeline = FeaturePipeline(feat_cfg, horizon=base_cfg.horizon, benchmark_ticker=base_cfg.benchmark_ticker)
    result = pipeline.transform(ohlcv, include_targets=True)

    out_path = args.output or base_cfg.paths.features_data
    save_dataframe(result.frame, out_path)

    manifest = {
        "git_sha": get_git_sha(),
        "raw_data": str(raw_path),
        "features_data": str(out_path),
        "n_rows": int(len(result.frame)),
        "n_tickers": int(result.frame["ticker"].nunique()),
        "date_min": str(result.frame["date"].min().date()),
        "date_max": str(result.frame["date"].max().date()),
        "horizon": base_cfg.horizon,
        "feature_cols": result.feature_cols,
    }
    manifest_path = base_cfg.paths.features_manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Built %d features across %d rows -> %s", len(result.feature_cols), len(result.frame), out_path)


if __name__ == "__main__":
    main()
