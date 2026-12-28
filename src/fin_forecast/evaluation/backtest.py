"""Vectorized net-of-cost cross-sectional backtester with strict t+1 open execution lag."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fin_forecast.evaluation.statistics import deflated_sharpe_ratio
from fin_forecast.utils.config import BacktestConfig


@dataclass
class BacktestSummary:
    metrics_by_cost_bps: dict[str, dict[str, float]]
    daily_returns: pd.DataFrame


def _perf_stats(
    daily_ret: np.ndarray,
    turnover: np.ndarray,
    bench_ret: np.ndarray | None,
    annualization: int,
    rf_annual: float,
    n_trials: int,
) -> dict[str, float]:
    r = np.asarray(daily_ret, dtype=np.float64)
    if len(r) < 5:
        return {
            "sharpe": 0.0,
            "sortino": 0.0,
            "dsr": 0.0,
            "cagr": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "annual_turnover": 0.0,
            "market_beta": 0.0,
            "hit_rate": 0.0,
        }
    rf_daily = rf_annual / float(annualization)
    excess = r - rf_daily
    mu = float(np.mean(excess))
    sd = float(np.std(excess, ddof=1))
    sharpe = (mu / sd) * np.sqrt(annualization) if sd > 1e-12 else 0.0

    downside = excess[excess < 0.0]
    dd_sd = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = (mu / dd_sd) * np.sqrt(annualization) if dd_sd > 1e-12 else 0.0

    equity = np.cumprod(1.0 + np.clip(r, -0.95, 5.0))
    peak = np.maximum.accumulate(equity)
    drawdowns = equity / np.maximum(peak, 1e-12) - 1.0
    max_dd = float(np.min(drawdowns))

    years = len(r) / float(annualization)
    cagr = float(equity[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if equity[-1] > 0 else -1.0
    calmar = (cagr / abs(max_dd)) if max_dd < -1e-6 else 0.0

    beta = 0.0
    if bench_ret is not None and len(bench_ret) == len(r):
        valid = np.isfinite(bench_ret)
        if np.sum(valid) > 10 and np.var(bench_ret[valid]) > 1e-12:
            beta = float(np.cov(r[valid], bench_ret[valid])[0, 1] / np.var(bench_ret[valid]))

    return {
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "dsr": float(deflated_sharpe_ratio(excess, n_trials=n_trials)),
        "cagr": float(cagr),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "annual_turnover": float(np.mean(turnover) * annualization),
        "market_beta": float(beta),
        "hit_rate": float(np.mean(r > 0.0)),
    }


def run_long_short_backtest(
    oof_df: pd.DataFrame,
    config: BacktestConfig,
    signal_col: str = "q50",
    lower_col: str = "q10",
    upper_col: str = "q90",
    ret_col: str = "next_open_ret",
) -> BacktestSummary:
    """Simulate a dollar-neutral top-k / bottom-k portfolio with staggered rebalance sleeves.

    Execution safety:
      Uses `next_open_ret = open[t+2]/open[t+1] - 1` so signals formed at close `t`
      are NEVER traded at close `t`.
    """
    if ret_col not in oof_df.columns:
        raise ValueError(f"Column '{ret_col}' missing from OOF predictions DataFrame.")

    work = oof_df.dropna(subset=[signal_col, ret_col]).copy()
    dates = sorted(work["date"].unique())
    if not dates:
        return BacktestSummary(metrics_by_cost_bps={}, daily_returns=pd.DataFrame())

    # Score adjustment (optional inverse uncertainty width)
    if config.use_uncertainty_weighting and lower_col in work.columns and upper_col in work.columns:
        width = (work[upper_col] - work[lower_col]).clip(lower=0.1)
        work["_score"] = work[signal_col] / width
    else:
        work["_score"] = work[signal_col]

    rebal = max(1, config.rebalance_every_days)
    target_weights_by_date: dict[pd.Timestamp, dict[str, float]] = {}
    ret_by_date: dict[pd.Timestamp, dict[str, float]] = {}
    bench_by_date: dict[pd.Timestamp, float] = {}

    for d, grp in work.groupby("date", sort=True):
        ret_by_date[d] = dict(zip(grp["ticker"], grp[ret_col].astype(float), strict=False))
        if "bench_next_open_ret" in grp.columns:
            bval = grp["bench_next_open_ret"].dropna()
            bench_by_date[d] = float(bval.iloc[0]) if not bval.empty else np.nan
        else:
            bench_by_date[d] = np.nan

        ranked = grp.sort_values("_score", ascending=False)
        n = len(ranked)
        k_long = min(config.top_k, max(1, n // 2))
        k_short = min(config.bottom_k, max(1, n // 2))
        half_cap = 0.5 * config.gross_exposure_cap
        w: dict[str, float] = {}
        for t in ranked["ticker"].iloc[:k_long]:
            w[t] = half_cap / k_long
        for t in ranked["ticker"].iloc[-k_short:]:
            w[t] = w.get(t, 0.0) - half_cap / k_short
        target_weights_by_date[d] = w

    # Maintain `rebal` staggered sleeves so daily turnover stays smooth & realistic
    sleeves: list[dict[str, float]] = [{} for _ in range(rebal)]
    prev_total_w: dict[str, float] = {}
    gross_rets: list[float] = []
    turnovers: list[float] = []
    bench_rets: list[float] = []

    for i, d in enumerate(dates):
        sleeve_idx = i % rebal
        sleeves[sleeve_idx] = target_weights_by_date[d]

        # Average across active sleeves
        active = min(i + 1, rebal)
        total_w: dict[str, float] = {}
        for s in sleeves[:active]:
            for t, wt in s.items():
                total_w[t] = total_w.get(t, 0.0) + wt / active

        all_tickers = set(total_w) | set(prev_total_w)
        to = 0.5 * sum(abs(total_w.get(t, 0.0) - prev_total_w.get(t, 0.0)) for t in all_tickers)
        day_r_map = ret_by_date[d]
        day_ret = sum(wt * day_r_map.get(t, 0.0) for t, wt in total_w.items())

        gross_rets.append(float(day_ret))
        turnovers.append(float(to))
        bench_rets.append(float(bench_by_date.get(d, np.nan)))
        prev_total_w = total_w

    gross_arr = np.asarray(gross_rets, dtype=np.float64)
    to_arr = np.asarray(turnovers, dtype=np.float64)
    bench_arr = np.asarray(bench_rets, dtype=np.float64)

    daily_df = pd.DataFrame(
        {
            "date": dates,
            "gross_ret": gross_arr,
            "turnover": to_arr,
            "bench_ret": bench_arr,
        }
    )

    metrics_by_bps: dict[str, dict[str, float]] = {}
    for bps in config.cost_bps_tiers:
        # Round-trip turnover cost applied directly (one-way turnover * 2 * bps or single-side bps * 2*to)
        cost = (2.0 * to_arr) * (bps / 10_000.0)
        net_arr = gross_arr - cost
        key = f"{int(bps) if float(bps).is_integer() else bps}bps"
        daily_df[f"net_ret_{key}"] = net_arr
        metrics_by_bps[key] = _perf_stats(
            daily_ret=net_arr,
            turnover=to_arr,
            bench_ret=bench_arr,
            annualization=config.annualization_factor,
            rf_annual=config.risk_free_annual,
            n_trials=config.n_trials_for_dsr,
        )

    return BacktestSummary(metrics_by_cost_bps=metrics_by_bps, daily_returns=daily_df)
