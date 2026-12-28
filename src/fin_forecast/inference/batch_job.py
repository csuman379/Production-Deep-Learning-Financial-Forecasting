"""Nightly market-close batch scoring helper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fin_forecast.inference.predictor import ForecastPredictor


def run_batch_scoring(
    feature_df: pd.DataFrame,
    bundle_dir: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Score the latest available date for every ticker in `feature_df`."""
    predictor = ForecastPredictor(bundle_dir)
    fcols = predictor.feature_cols
    lb = predictor.lookback

    sorted_df = feature_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    windows: list[np.ndarray] = []
    tickers: list[str] = []
    dates: list[pd.Timestamp] = []

    for ticker, grp in sorted_df.groupby("ticker", sort=False):
        if len(grp) < lb:
            continue
        win = grp[fcols].iloc[-lb:].to_numpy(dtype=np.float32)
        if not np.isfinite(win).all():
            continue
        windows.append(win)
        tickers.append(str(ticker))
        dates.append(pd.Timestamp(grp["date"].iloc[-1]))

    if not windows:
        raise ValueError("No tickers had a complete finite lookback window for batch scoring.")

    batch = np.stack(windows, axis=0) if lb > 1 else np.stack([w[-1] for w in windows], axis=0)
    out = predictor.predict_raw_windows(batch, tickers=tickers)

    q_cols = [f"q{int(round(q * 100)):02d}" for q in out.quantiles]
    res = pd.DataFrame({"date": dates, "ticker": tickers, "signal": out.signal})
    for i, col in enumerate(q_cols):
        res[col] = out.values[:, i]

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".csv":
        res.to_csv(target, index=False)
    else:
        res.to_parquet(target, index=False, engine="pyarrow")
    return res
