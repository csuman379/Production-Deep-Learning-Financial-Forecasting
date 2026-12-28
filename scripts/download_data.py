#!/usr/bin/env python3
"""Download real daily ETF OHLCV data or generate deterministic synthetic data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fin_forecast.data.ingest import download_yfinance_ohlcv, generate_synthetic_ohlcv
from fin_forecast.data.storage import save_dataframe
from fin_forecast.data.validation import validate_ohlcv
from fin_forecast.utils.config import load_base_config, load_data_config
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--synthetic", action="store_true", help="Generate offline synthetic OHLCV.")
    parser.add_argument("--n-days", type=int, default=2200, help="Trading days for --synthetic mode.")
    parser.add_argument("--output", type=Path, default=None, help="Override output path.")
    args = parser.parse_args()

    setup_logging()
    base_cfg = load_base_config(args.config)
    data_cfg = load_data_config(base_cfg.data_config)

    if args.synthetic:
        logger.info("Generating synthetic OHLCV (%d tickers x %d days)...", len(data_cfg.tickers), args.n_days)
        df = generate_synthetic_ohlcv(
            tickers=data_cfg.tickers,
            n_days=args.n_days,
            seed=base_cfg.seed,
            benchmark_ticker=data_cfg.benchmark_ticker,
        )
    else:
        df = download_yfinance_ohlcv(
            tickers=data_cfg.tickers,
            start_date=data_cfg.start_date,
            end_date=data_cfg.end_date,
            auto_adjust=data_cfg.auto_adjust,
        )

    report = validate_ohlcv(df, data_cfg.validation, strict=True)
    for w in report.warnings:
        logger.warning("Validation warning: %s", w)
    out_path = args.output or base_cfg.paths.raw_data
    save_dataframe(df, out_path)
    logger.info("Saved raw OHLCV to %s | stats=%s", out_path, report.stats)


if __name__ == "__main__":
    main()
