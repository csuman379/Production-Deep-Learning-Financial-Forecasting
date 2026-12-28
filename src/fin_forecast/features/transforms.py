"""Strictly causal per-ticker time-series transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_forecast.utils.config import FeaturesConfig


def _wilder_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).where(avg_gain.notna(), np.nan) / 100.0


def compute_causal_features(
    ohlcv: pd.DataFrame,
    config: FeaturesConfig,
    benchmark_ticker: str = "SPY",
) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal features using only information available at or before date t.

    No backward fills, centered windows, or full-dataset statistics are permitted here.
    """
    df = ohlcv.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = df.groupby("ticker", sort=False)
    feature_cols: list[str] = []

    # 1. Log returns & overnight / intraday decomposition
    for w in config.return_windows:
        col = f"ret_{w}d"
        df[col] = g["close"].transform(lambda s, win=w: np.log(s / s.shift(win)))
        feature_cols.append(col)

    prev_close = g["close"].shift(1)
    df["overnight_ret"] = np.log(df["open"] / prev_close)
    df["intraday_ret"] = np.log(df["close"] / df["open"])
    df["hl_range"] = np.log(df["high"] / df["low"].clip(lower=1e-8))
    feature_cols.extend(["overnight_ret", "intraday_ret", "hl_range"])

    # 2. Volatility estimators (realized std, EWMA, Parkinson)
    park_const = 1.0 / (4.0 * np.log(2.0))
    df["_park_sq"] = park_const * (df["hl_range"] ** 2)
    for w in config.vol_windows:
        vol_col = f"vol_{w}d"
        df[vol_col] = g["ret_1d"].transform(
            lambda s, win=w: s.rolling(win, min_periods=win).std(ddof=1)
        )
        park_col = f"park_vol_{w}d"
        df[park_col] = g["_park_sq"].transform(
            lambda s, win=w: np.sqrt(s.rolling(win, min_periods=win).mean().clip(lower=0.0))
        )
        feature_cols.extend([vol_col, park_col])

    df["vol_scale"] = g["ret_1d"].transform(
        lambda s: s.ewm(span=config.vol_scale_window, min_periods=config.vol_scale_window).std(bias=False)
    ).clip(lower=config.min_vol_floor)
    # Volatility regime ratio (short / long)
    if len(config.vol_windows) >= 2:
        w_short, w_long = min(config.vol_windows), max(config.vol_windows)
        df["vol_term_ratio"] = df[f"vol_{w_short}d"] / df[f"vol_{w_long}d"].clip(lower=1e-6)
        feature_cols.append("vol_term_ratio")

    # 3. Momentum / mean-reversion indicators
    rsi_col = f"rsi_{config.rsi_window}"
    df[rsi_col] = g["close"].transform(lambda s: _wilder_rsi(s, config.rsi_window))
    feature_cols.append(rsi_col)

    ema_fast = g["close"].transform(lambda s: s.ewm(span=config.macd_fast, adjust=False, min_periods=config.macd_fast).mean())
    ema_slow = g["close"].transform(lambda s: s.ewm(span=config.macd_slow, adjust=False, min_periods=config.macd_slow).mean())
    macd_line = (ema_fast - ema_slow) / df["close"].clip(lower=1e-8)
    df["macd_norm"] = macd_line
    df["macd_sig_diff"] = macd_line - df.groupby("ticker", sort=False)["macd_norm"].transform(
        lambda s: s.ewm(span=config.macd_signal, adjust=False, min_periods=config.macd_signal).mean()
    )
    feature_cols.extend(["macd_norm", "macd_sig_diff"])

    bb_w = config.bollinger_window
    roll_mean = g["close"].transform(lambda s: s.rolling(bb_w, min_periods=bb_w).mean())
    roll_std = g["close"].transform(lambda s: s.rolling(bb_w, min_periods=bb_w).std(ddof=1))
    df[f"bb_z_{bb_w}d"] = (df["close"] - roll_mean) / roll_std.clip(lower=1e-8)
    feature_cols.append(f"bb_z_{bb_w}d")

    # 4. Volume & staleness
    vw = config.volume_window
    vol_ma = g["volume"].transform(lambda s: s.rolling(vw, min_periods=vw).mean())
    df[f"vol_ratio_{vw}d"] = np.log1p(df["volume"].clip(lower=0.0)) - np.log1p(vol_ma.clip(lower=0.0))
    df["dollar_vol_log"] = np.log1p((df["close"] * df["volume"]).clip(lower=0.0))
    df["is_stale"] = ((df["volume"] <= 0) | (g["close"].diff().abs() < 1e-12)).astype(np.float32)
    feature_cols.extend([f"vol_ratio_{vw}d", "dollar_vol_log", "is_stale"])

    # 5. Cyclical calendar features (strictly deterministic from timestamp t)
    if config.include_calendar:
        dt = pd.to_datetime(df["date"])
        dow = dt.dt.dayofweek.astype(np.float64)
        moy = (dt.dt.month - 1).astype(np.float64)
        df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
        df["moy_sin"] = np.sin(2.0 * np.pi * moy / 12.0)
        df["moy_cos"] = np.cos(2.0 * np.pi * moy / 12.0)
        feature_cols.extend(["dow_sin", "dow_cos", "moy_sin", "moy_cos"])

    # 6. Cross-asset benchmark regime & rolling beta/correlation (aligned strictly on date t)
    if config.include_benchmark_features and (df["ticker"] == benchmark_ticker).any():
        bench_src_cols = [c for c in ("ret_1d", "ret_5d", "ret_20d", "vol_20d") if c in df.columns]
        rename_map = {c: f"bench_{c}" for c in bench_src_cols}
        bench = (
            df.loc[df["ticker"] == benchmark_ticker, ["date", *bench_src_cols]]
            .rename(columns=rename_map)
            .drop_duplicates("date")
        )
        df = df.merge(bench, on="date", how="left")
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        added_bench = list(rename_map.values())
        if "ret_1d" in df.columns and "bench_ret_1d" in df.columns:
            cw = config.corr_window
            df["excess_ret_1d"] = df["ret_1d"] - df["bench_ret_1d"]
            corr_vals = np.full(len(df), np.nan, dtype=np.float64)
            beta_vals = np.full(len(df), np.nan, dtype=np.float64)
            for _, grp in df.groupby("ticker", sort=False):
                idx = grp.index
                r = grp["ret_1d"]
                b = grp["bench_ret_1d"]
                cov = r.rolling(cw, min_periods=cw).cov(b)
                bvar = b.rolling(cw, min_periods=cw).var()
                corr = r.rolling(cw, min_periods=cw).corr(b)
                corr_vals[idx] = corr.to_numpy()
                beta_vals[idx] = (cov / bvar.clip(lower=1e-10)).to_numpy()
            df[f"bench_corr_{cw}d"] = corr_vals
            df[f"bench_beta_{cw}d"] = beta_vals
            added_bench.extend(["excess_ret_1d", f"bench_corr_{cw}d", f"bench_beta_{cw}d"])
        feature_cols.extend(added_bench)

    df = df.drop(columns=["_park_sq"])
    return df, feature_cols
