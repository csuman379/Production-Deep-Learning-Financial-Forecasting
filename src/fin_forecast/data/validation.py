"""Data quality and schema validation gates for OHLCV market panels."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fin_forecast.data.ingest import REQUIRED_OHLCV_COLS
from fin_forecast.utils.config import DataValidationConfig


@dataclass
class ValidationReport:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, float | int] = field(default_factory=dict)


def validate_ohlcv(
    df: pd.DataFrame,
    config: DataValidationConfig | None = None,
    strict: bool = True,
) -> ValidationReport:
    """Run strict schema, OHLC consistency, duplicate, missingness, and outlier gates."""
    cfg = config or DataValidationConfig()
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing_cols:
        report = ValidationReport(
            passed=False,
            errors=[f"Missing required columns: {missing_cols}"],
            stats={"n_rows": len(df)},
        )
        if strict:
            raise ValueError("; ".join(report.errors))
        return report

    if df.empty:
        report = ValidationReport(passed=False, errors=["OHLCV DataFrame is empty."], stats={"n_rows": 0})
        if strict:
            raise ValueError(report.errors[0])
        return report

    # Duplicates
    n_dups = int(df.duplicated(subset=["ticker", "date"]).sum())
    if n_dups > 0:
        errors.append(f"Found {n_dups} duplicate (ticker, date) rows.")

    # Missing values
    missing_frac = float(df[REQUIRED_OHLCV_COLS].isna().mean().max())
    if missing_frac > cfg.max_missing_fraction:
        errors.append(
            f"Max column missing fraction {missing_frac:.4f} exceeds limit {cfg.max_missing_fraction:.4f}."
        )
    elif missing_frac > 0.0:
        warnings.append(f"Non-zero missing fraction detected: {missing_frac:.4f}.")

    # Price positivity
    price_cols = ["open", "high", "low", "close"]
    non_pos = int((df[price_cols] <= 0).any(axis=1).sum())
    if non_pos > 0:
        errors.append(f"Found {non_pos} rows with non-positive OHLC prices.")

    # Negative volume
    neg_vol = int((df["volume"] < 0).sum())
    if neg_vol > 0:
        errors.append(f"Found {neg_vol} rows with negative volume.")

    # OHLC ordering (allow tiny float rounding tolerance)
    eps = 1e-6
    bad_high = int((df["high"] + eps < df[["open", "close"]].max(axis=1)).sum())
    bad_low = int((df["low"] - eps > df[["open", "close"]].min(axis=1)).sum())
    if bad_high > 0 or bad_low > 0:
        warnings.append(f"OHLC range inconsistencies: bad_high={bad_high}, bad_low={bad_low}.")

    # Per-ticker coverage & extreme jumps & staleness
    sorted_df = df.sort_values(["ticker", "date"])
    counts = sorted_df.groupby("ticker")["date"].count()
    short_tickers = counts[counts < cfg.min_rows_per_ticker].index.tolist()
    if short_tickers:
        warnings.append(f"Tickers below min_rows_per_ticker ({cfg.min_rows_per_ticker}): {short_tickers}")

    log_ret = sorted_df.groupby("ticker")["close"].transform(lambda s: np.log(s / s.shift(1)))
    extreme_moves = int((log_ret.abs() > cfg.max_abs_daily_log_return).sum())
    if extreme_moves > 0:
        warnings.append(
            f"Found {extreme_moves} daily log returns exceeding |{cfg.max_abs_daily_log_return}| (check splits/data)."
        )

    stale_mask = (sorted_df["volume"] <= 0) | (sorted_df.groupby("ticker")["close"].diff().abs() < 1e-12)
    stale_frac = float(stale_mask.mean())
    if stale_frac > cfg.max_stale_fraction:
        warnings.append(f"High stale-row fraction detected: {stale_frac:.4f}.")

    stats: dict[str, float | int] = {
        "n_rows": int(len(df)),
        "n_tickers": int(df["ticker"].nunique()),
        "n_dates": int(df["date"].nunique()),
        "n_duplicates": n_dups,
        "max_missing_fraction": round(missing_frac, 6),
        "stale_fraction": round(stale_frac, 6),
        "extreme_moves": extreme_moves,
    }
    passed = len(errors) == 0
    report = ValidationReport(passed=passed, errors=errors, warnings=warnings, stats=stats)
    if strict and not passed:
        raise ValueError("OHLCV validation failed: " + "; ".join(errors))
    return report
