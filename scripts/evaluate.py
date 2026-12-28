#!/usr/bin/env python3
"""Evaluate OOS predictions across models, run net-of-cost backtest, and emit tearsheet."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from fin_forecast.data.storage import load_dataframe
from fin_forecast.evaluation.backtest import run_long_short_backtest
from fin_forecast.evaluation.metrics import compute_all_forecast_metrics
from fin_forecast.evaluation.reports import write_comparison_report
from fin_forecast.evaluation.statistics import regime_slice_rank_ic
from fin_forecast.utils.config import load_backtest_config, load_base_config
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def _load_oof(pred_dir: Path, model_name: str) -> pd.DataFrame:
    for ext in ("parquet", "csv"):
        p = pred_dir / f"{model_name}_oof.{ext}"
        if p.exists():
            return load_dataframe(p)
    raise FileNotFoundError(f"No OOS predictions found for '{model_name}' in {pred_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--n-trials", type=int, default=None, help="Override DSR trial count.")
    args = parser.parse_args()

    setup_logging()
    base_cfg = load_base_config(args.config)
    bt_cfg = load_backtest_config(base_cfg.backtest_config)
    if args.n_trials is not None:
        bt_cfg = bt_cfg.model_copy(update={"n_trials_for_dsr": args.n_trials})

    q_cols = [f"q{int(round(q * 100)):02d}" for q in base_cfg.quantiles]
    results: dict[str, dict[str, Any]] = {}
    frames: dict[str, pd.DataFrame] = {}

    for name in args.models:
        oof = _load_oof(base_cfg.paths.predictions_dir, name)
        frames[name] = oof
        f_metrics = compute_all_forecast_metrics(oof, quantiles=base_cfg.quantiles, horizon=base_cfg.horizon)
        reg_metrics = regime_slice_rank_ic(oof, pred_col=q_cols[len(q_cols) // 2])
        bt = run_long_short_backtest(
            oof,
            bt_cfg,
            signal_col=q_cols[len(q_cols) // 2],
            lower_col=q_cols[0],
            upper_col=q_cols[-1],
        )
        results[name] = {
            "forecast_metrics": f_metrics,
            "regime_metrics": reg_metrics,
            "backtest": bt.metrics_by_cost_bps,
        }

    # Optional 50/50 blend between lgbm and tcn if both are present
    if "lgbm" in frames and "tcn" in frames:
        m = frames["lgbm"].merge(
            frames["tcn"][["date", "ticker", *q_cols]],
            on=["date", "ticker"],
            suffixes=("_lgbm", "_tcn"),
        )
        if not m.empty:
            for c in q_cols:
                m[c] = 0.5 * (m[f"{c}_lgbm"] + m[f"{c}_tcn"])
            ens = m[["date", "ticker", "y_true", "vol_scale", "next_open_ret", *q_cols]].copy()
            if "bench_next_open_ret" in m.columns:
                ens["bench_next_open_ret"] = m["bench_next_open_ret"]
            bt_ens = run_long_short_backtest(ens, bt_cfg, signal_col=q_cols[len(q_cols) // 2], lower_col=q_cols[0], upper_col=q_cols[-1])
            results["blend_lgbm_tcn"] = {
                "forecast_metrics": compute_all_forecast_metrics(ens, quantiles=base_cfg.quantiles, horizon=base_cfg.horizon),
                "regime_metrics": regime_slice_rank_ic(ens, pred_col=q_cols[len(q_cols) // 2]),
                "backtest": bt_ens.metrics_by_cost_bps,
            }

    json_path, md_path = write_comparison_report(results, base_cfg.paths.reports_dir)
    logger.info("Wrote evaluation tearsheet to %s and %s", md_path, json_path)


if __name__ == "__main__":
    main()
