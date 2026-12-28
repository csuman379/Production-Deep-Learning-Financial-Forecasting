"""Shared deterministic test fixtures."""

from __future__ import annotations

import pytest

from fin_forecast.data.ingest import generate_synthetic_ohlcv


@pytest.fixture(scope="session")
def synthetic_ohlcv():
    tickers = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "TLT", "IEF", "GLD", "HYG", "VNQ"]
    return generate_synthetic_ohlcv(tickers=tickers, n_days=480, seed=123, benchmark_ticker="SPY")
