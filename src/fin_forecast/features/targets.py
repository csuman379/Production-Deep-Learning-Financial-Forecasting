"""Forward target labeling (isolated here to keep look-ahead shifts completely contained)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_forward_targets(
    df: pd.DataFrame,
    horizon: int,
    benchmark_ticker: str = "SPY",
    min_vol_floor: float = 0.0025,
    exclude_benchmark_target: bool = True,
) -> pd.DataFrame:
    """Attach forward volatility-scaled excess log-return target and execution-lag returns.

    Columns added:
      - `fwd_raw_ret`: close[t+h]/close[t] - 1 (diagnostic only)
      - `fwd_exec_ret`: open[t+h+1]/open[t+1] - 1 (honest t+1 open execution return)
      - `next_open_ret`: open[t+2]/open[t+1] - 1 (daily staggered-sleeve execution return)
      - `fwd_excess_log_ret`: ln(close[t+h]/close[t]) - ln(bench[t+h]/bench[t])
      - `target`: fwd_excess_log_ret / (vol_scale[t] * sqrt(horizon)) (NaN for benchmark ticker
        when `exclude_benchmark_target=True` so benchmark stays available for features without
        polluting tradable excess-return training/evaluation rows)
      - `label_end_date`: date at t+h+1 (conservative end date covering execution exit for purging)
    """
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = out.groupby("ticker", sort=False)

    fwd_close = g["close"].shift(-horizon)
    exec_entry_open = g["open"].shift(-1)
    exec_exit_open = g["open"].shift(-(horizon + 1))
    next_day_open = g["open"].shift(-2)

    out["fwd_raw_ret"] = (fwd_close / out["close"]) - 1.0
    out["fwd_log_ret"] = np.log(fwd_close / out["close"])
    out["fwd_exec_ret"] = (exec_exit_open / exec_entry_open) - 1.0
    out["next_open_ret"] = (next_day_open / exec_entry_open) - 1.0
    # Use t+h+1 conservatively so purged CV covers both label horizon and honest t+1 exit
    out["label_end_date"] = g["date"].shift(-(horizon + 1))

    if (out["ticker"] == benchmark_ticker).any():
        bench = (
            out.loc[out["ticker"] == benchmark_ticker, ["date", "fwd_log_ret", "next_open_ret"]]
            .rename(
                columns={
                    "fwd_log_ret": "_bench_fwd_log_ret",
                    "next_open_ret": "bench_next_open_ret",
                }
            )
            .drop_duplicates("date")
        )
        out = out.merge(bench, on="date", how="left")
        out["fwd_excess_log_ret"] = out["fwd_log_ret"] - out["_bench_fwd_log_ret"]
        out = out.drop(columns=["_bench_fwd_log_ret"])
    else:
        out["fwd_excess_log_ret"] = out["fwd_log_ret"]
        out["bench_next_open_ret"] = np.nan

    if "vol_scale" not in out.columns:
        raise ValueError("`vol_scale` column must exist before calling add_forward_targets().")

    denom = out["vol_scale"].clip(lower=min_vol_floor) * np.sqrt(float(horizon))
    out["target"] = out["fwd_excess_log_ret"] / denom
    if exclude_benchmark_target and (out["ticker"] == benchmark_ticker).any():
        out.loc[out["ticker"] == benchmark_ticker, "target"] = np.nan
    return out


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int,
    upper_mult: float = 1.5,
    lower_mult: float = 1.5,
    min_vol_floor: float = 0.0025,
) -> pd.Series:
    """Optional volatility-scaled triple-barrier labels: +1 (upper), -1 (lower), 0 (timeout)."""
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    labels = pd.Series(np.nan, index=out.index, dtype=np.float32)

    for _, grp in out.groupby("ticker", sort=False):
        idx = grp.index.to_numpy()
        closes = grp["close"].to_numpy(dtype=np.float64)
        highs = grp["high"].to_numpy(dtype=np.float64)
        lows = grp["low"].to_numpy(dtype=np.float64)
        vols = grp["vol_scale"].clip(lower=min_vol_floor).to_numpy(dtype=np.float64)
        n = len(grp)
        for i in range(n - horizon):
            entry = closes[i]
            scaled_vol = vols[i] * np.sqrt(float(horizon))
            if not np.isfinite(scaled_vol):
                continue
            up = entry * np.exp(upper_mult * scaled_vol)
            dn = entry * np.exp(-lower_mult * scaled_vol)
            lbl = 0.0
            for j in range(1, horizon + 1):
                hit_up = highs[i + j] >= up
                hit_dn = lows[i + j] <= dn
                if hit_up and not hit_dn:
                    lbl = 1.0
                    break
                if hit_dn and not hit_up:
                    lbl = -1.0
                    break
                if hit_up and hit_dn:
                    lbl = 1.0 if closes[i + j] >= entry else -1.0
                    break
            labels.iloc[idx[i]] = lbl

    return labels
