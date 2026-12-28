"""Market data ingestion via yfinance plus deterministic synthetic generator for offline tests."""

from __future__ import annotations

import logging
import time
from typing import Sequence

import numpy as np
import pandas as pd

from fin_forecast.data.storage import normalize_dates_utc

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def download_yfinance_ohlcv(
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
    auto_adjust: bool = True,
    max_retries: int = 3,
    retry_sleep_s: float = 2.0,
) -> pd.DataFrame:
    """Download daily adjusted OHLCV for a list of tickers into canonical long format."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed. Install with `pip install -e .[data]` or pass --synthetic."
        ) from exc

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                raw = yf.download(
                    ticker,
                    start=start_date,
                    end=end_date,
                    auto_adjust=auto_adjust,
                    progress=False,
                    threads=False,
                )
                if raw is None or raw.empty:
                    raise RuntimeError(f"Empty response for {ticker}")
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = [c[0] for c in raw.columns]
                df = raw.reset_index().rename(
                    columns={
                        "Date": "date",
                        "Datetime": "date",
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Volume": "volume",
                    }
                )
                df["ticker"] = ticker
                df = df[REQUIRED_OHLCV_COLS].copy()
                df = normalize_dates_utc(df, "date")
                frames.append(df)
                logger.info("Downloaded %d rows for %s", len(df), ticker)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                logger.warning("Attempt %d/%d failed for %s: %s", attempt, max_retries, ticker, exc)
                if attempt < max_retries:
                    time.sleep(retry_sleep_s * attempt)
        if last_err is not None:
            logger.error("Skipping %s after %d failed attempts: %s", ticker, max_retries, last_err)

    if not frames:
        raise RuntimeError("No tickers could be downloaded.")

    out = pd.concat(frames, ignore_index=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    out = out.drop_duplicates(subset=["ticker", "date"], keep="last")
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def generate_synthetic_ohlcv(
    tickers: Sequence[str],
    n_days: int = 2200,
    start_date: str = "2016-01-04",
    seed: int = 42,
    benchmark_ticker: str = "SPY",
    signal_strength: float = 0.08,
) -> pd.DataFrame:
    """Generate realistic synthetic multi-asset daily OHLCV with weak momentum + vol regimes.

    Intended strictly for offline CI, unit/integration testing, and dry-run pipeline checks.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    n_assets = len(tickers)

    # Latent market volatility regime (GARCH-like AR(1) log-vol)
    log_vol_mkt = np.zeros(n_days)
    log_vol_mkt[0] = np.log(0.01)
    for t in range(1, n_days):
        log_vol_mkt[t] = (
            0.96 * log_vol_mkt[t - 1]
            + 0.04 * np.log(0.01)
            + rng.normal(0.0, 0.08)
        )
    mkt_vol = np.clip(np.exp(log_vol_mkt), 0.004, 0.04)
    mkt_ret = rng.normal(0.0002, mkt_vol)

    rows: list[pd.DataFrame] = []
    for idx, ticker in enumerate(tickers):
        is_bench = ticker == benchmark_ticker
        beta = 1.0 if is_bench else float(rng.uniform(0.3, 1.35))
        idio_scale = 0.0 if is_bench else float(rng.uniform(0.004, 0.014))
        base_price = float(rng.uniform(40.0, 320.0))
        base_vol = float(rng.uniform(1e6, 2e7))

        rets = np.zeros(n_days)
        for t in range(n_days):
            past_mom = rets[max(0, t - 10) : t].mean() if t > 0 else 0.0
            drift = signal_strength * past_mom if not is_bench else 0.0
            idio = rng.normal(0.0, idio_scale * (mkt_vol[t] / 0.01)) if not is_bench else 0.0
            rets[t] = np.clip(beta * mkt_ret[t] + drift + idio, -0.20, 0.20)

        close = base_price * np.exp(np.cumsum(rets))
        prev_close = np.concatenate([[base_price], close[:-1]])
        overnight_gap = rng.normal(0.0, 0.0025, size=n_days)
        open_p = prev_close * np.exp(overnight_gap)
        spread = np.abs(rng.normal(0.006, 0.004, size=n_days)) * (mkt_vol / 0.01)
        high = np.maximum(open_p, close) * (1.0 + spread * rng.uniform(0.2, 1.0, size=n_days))
        low = np.minimum(open_p, close) * (1.0 - spread * rng.uniform(0.2, 1.0, size=n_days))
        low = np.maximum(low, 1e-4)
        volume = base_vol * np.exp(0.5 * (mkt_vol / 0.01 - 1.0) + rng.normal(0.0, 0.3, size=n_days))

        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": np.round(volume).astype(np.float64),
                }
            )
        )

    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)
