"""Purged walk-forward training orchestrator for baselines and PyTorch models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fin_forecast.data.dataset import build_sequence_windows, build_ticker_to_id
from fin_forecast.data.splits import PurgedWalkForwardSplitter, assert_no_fold_leakage
from fin_forecast.evaluation.metrics import compute_all_forecast_metrics
from fin_forecast.features.scaler import FoldScaler
from fin_forecast.models.registry import (
    BASELINE_MODELS,
    TORCH_MODELS,
    build_baseline,
    build_torch_model,
)
from fin_forecast.training.tracking import ExperimentTracker
from fin_forecast.utils.config import BaseConfig, WalkForwardConfig
from fin_forecast.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def _compute_time_decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None or half_life_days <= 0:
        return None
    d = pd.to_datetime(dates)
    age_days = (d.max() - d).dt.days.to_numpy(dtype=np.float64)
    w = np.exp(-np.log(2.0) * age_days / float(half_life_days))
    return np.asarray(w, dtype=np.float32)


def _quantile_col_names(quantiles: list[float]) -> list[str]:
    return [f"q{int(round(q * 100)):02d}" for q in quantiles]


def run_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    base_cfg: BaseConfig,
    wf_cfg: WalkForwardConfig,
    model_cfg: dict[str, Any],
    output_models_dir: Path,
    output_preds_path: Path,
    runs_dir: Path,
    resume_from: Path | None = None,
    fast_dev_run: bool = False,
    winsor_quantile: float = 0.005,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute leak-free purged walk-forward CV and write OOS predictions + model bundles."""
    seed_everything(base_cfg.seed)
    quantiles = list(base_cfg.quantiles)
    q_cols = _quantile_col_names(quantiles)
    key = model_name.lower()

    if fast_dev_run:
        wf_cfg = wf_cfg.model_copy(update={"max_folds": 1})
        if key == "tcn":
            model_cfg = {**model_cfg, "epochs": min(2, int(model_cfg.get("epochs", 2)))}

    splitter = PurgedWalkForwardSplitter(wf_cfg, horizon=base_cfg.horizon)
    folds = splitter.generate_folds(df["date"])
    ticker_to_id = build_ticker_to_id(df["ticker"].astype(str).unique().tolist())

    meta_cols = [
        c
        for c in (
            "date",
            "ticker",
            "target",
            "vol_scale",
            "fwd_raw_ret",
            "fwd_exec_ret",
            "next_open_ret",
            "bench_next_open_ret",
        )
        if c in df.columns
    ]

    tracker = ExperimentTracker(
        run_name=key,
        runs_dir=runs_dir,
        config={
            "base": base_cfg.model_dump(mode="json"),
            "walk_forward": wf_cfg.model_dump(mode="json"),
            "model": model_cfg,
            "model_name": key,
            "n_features": len(feature_cols),
        },
    )

    oof_frames: list[pd.DataFrame] = []
    model_root = output_models_dir / key
    model_root.mkdir(parents=True, exist_ok=True)
    raw_feat = df[feature_cols].to_numpy(dtype=np.float64)

    for fold in folds:
        fold_dir = model_root / f"fold_{fold.fold_id:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_mask, val_mask, test_mask = splitter.split_masks(df, fold)
        assert_no_fold_leakage(df, train_mask, val_mask, test_mask)

        # Require finite target rows when fitting scaler on training anchors
        finite_feat_row = np.isfinite(raw_feat).all(axis=1)
        finite_target_row = np.isfinite(df["target"].to_numpy(dtype=np.float64))
        scaler_fit_mask = train_mask & finite_feat_row & finite_target_row

        scaler = FoldScaler(feature_cols=feature_cols, winsor_quantile=winsor_quantile)
        scaler.fit(raw_feat[scaler_fit_mask])
        scaled_feat = scaler.transform(raw_feat)

        scaled_df = df[meta_cols + ["label_end_date"]].copy() if "label_end_date" in df.columns else df[meta_cols].copy()
        scaled_df[feature_cols] = scaled_feat
        scaler.save(fold_dir / "scaler.json")

        bundle_meta: dict[str, Any] = {
            "model_name": key,
            "fold_id": fold.fold_id,
            "lookback": base_cfg.lookback if key in TORCH_MODELS else 1,
            "horizon": base_cfg.horizon,
            "quantiles": quantiles,
            "feature_cols": feature_cols,
            "ticker_to_id": ticker_to_id,
            "model_cfg": model_cfg,
            "train_range": [str(fold.train_start.date()), str(fold.train_end.date())],
            "val_range": [str(fold.val_start.date()), str(fold.val_end.date())],
            "test_range": [str(fold.test_start.date()), str(fold.test_end.date())],
        }

        if key in BASELINE_MODELS:
            tr_idx = scaler_fit_mask
            va_idx = val_mask & finite_feat_row & finite_target_row
            te_idx = test_mask & finite_feat_row & finite_target_row

            x_tr, y_tr = scaled_feat[tr_idx], df.loc[tr_idx, "target"].to_numpy(dtype=np.float32)
            x_va, y_va = scaled_feat[va_idx], df.loc[va_idx, "target"].to_numpy(dtype=np.float32)
            x_te = scaled_feat[te_idx]
            sw = _compute_time_decay_weights(
                df.loc[tr_idx, "date"], model_cfg.get("time_decay_half_life_days")
            )

            model = build_baseline(key, quantiles=quantiles, model_cfg=model_cfg, seed=base_cfg.seed + fold.fold_id)
            model.fit(x_tr, y_tr, x_val=x_va, y_val=y_va, sample_weight=sw)
            model.save(fold_dir)

            preds_test = model.predict(x_te)
            meta_test = df.loc[te_idx, meta_cols].reset_index(drop=True)
        elif key in TORCH_MODELS:
            from fin_forecast.training.trainer import TorchTrainer

            tr_win = build_sequence_windows(
                scaled_df, feature_cols, base_cfg.lookback, ticker_to_id,
                target_col="target", allowed_mask=train_mask, meta_cols=meta_cols,
            )
            va_win = build_sequence_windows(
                scaled_df, feature_cols, base_cfg.lookback, ticker_to_id,
                target_col="target", allowed_mask=val_mask, meta_cols=meta_cols,
            )
            te_win = build_sequence_windows(
                scaled_df, feature_cols, base_cfg.lookback, ticker_to_id,
                target_col="target", allowed_mask=test_mask, meta_cols=meta_cols,
            )
            if len(tr_win.x) == 0 or len(va_win.x) == 0 or len(te_win.x) == 0:
                raise ValueError(f"Fold {fold.fold_id} produced empty sequence windows for lookback={base_cfg.lookback}.")

            torch_model = build_torch_model(
                key,
                num_features=len(feature_cols),
                quantiles=quantiles,
                model_cfg=model_cfg,
                num_tickers=len(ticker_to_id),
            )
            trainer = TorchTrainer(
                model=torch_model,
                quantiles=quantiles,
                cfg=model_cfg,
                output_dir=fold_dir,
                seed=base_cfg.seed + fold.fold_id,
            )
            # Only apply explicit resume_from to the first fold if provided; otherwise detect fold last.pt
            fold_resume = resume_from if (resume_from is not None and fold.fold_id == folds[0].fold_id) else None
            train_res = trainer.fit(
                tr_win.x, tr_win.y, tr_win.ticker_ids,
                va_win.x, va_win.y, va_win.ticker_ids,
                resume_from=fold_resume,
            )
            bundle_meta["best_val_loss"] = train_res.best_val_loss
            bundle_meta["best_epoch"] = train_res.best_epoch
            preds_test = trainer.predict_arrays(te_win.x, te_win.ticker_ids, batch_size=int(model_cfg.get("batch_size", 256)) * 2)
            meta_test = te_win.meta.copy()
        else:
            raise ValueError(f"Unsupported model '{model_name}'.")

        (fold_dir / "config.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")

        fold_oof = meta_test.rename(columns={"target": "y_true"}).copy()
        fold_oof["fold"] = fold.fold_id
        for i, col in enumerate(q_cols):
            fold_oof[col] = preds_test[:, i]

        fold_metrics = compute_all_forecast_metrics(fold_oof, quantiles=quantiles, horizon=base_cfg.horizon)
        tracker.log_metrics(
            {
                "pinball_loss": fold_metrics["pinball_loss"],
                "rmse": fold_metrics["rmse"],
                "rank_ic_mean": fold_metrics["rank_ic_mean"],
            },
            step=fold.fold_id,
        )
        logger.info(
            "[%s] Fold %02d | test=%s..%s | n=%d | pinball=%.4f | rmse=%.4f | rank_ic=%.4f",
            key,
            fold.fold_id,
            fold.test_start.date(),
            fold.test_end.date(),
            len(fold_oof),
            fold_metrics["pinball_loss"],
            fold_metrics["rmse"],
            fold_metrics["rank_ic_mean"],
        )
        oof_frames.append(fold_oof)

    all_oof = pd.concat(oof_frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    output_preds_path.parent.mkdir(parents=True, exist_ok=True)
    if output_preds_path.suffix.lower() == ".csv":
        all_oof.to_csv(output_preds_path, index=False)
    else:
        all_oof.to_parquet(output_preds_path, index=False, engine="pyarrow")

    agg_metrics = compute_all_forecast_metrics(all_oof, quantiles=quantiles, horizon=base_cfg.horizon)
    tracker.log_metrics(agg_metrics)
    summary_path = tracker.close()
    logger.info("[%s] Saved OOS predictions to %s and run summary to %s", key, output_preds_path, summary_path)
    return all_oof, agg_metrics
