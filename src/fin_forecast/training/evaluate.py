"""Held-out evaluation, quantile calibration, error analysis, and baseline comparison.

Usage:
    python -m fin_forecast.training.evaluate --config configs/config.yaml --compare-baselines
    python -m fin_forecast.training.evaluate --config configs/config.yaml --synthetic --compare-baselines
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fin_forecast.data.dataset import chronological_split_masks
from fin_forecast.data.ingest import generate_synthetic_ohlcv
from fin_forecast.data.storage import load_dataframe
from fin_forecast.evaluation.metrics import compute_all_forecast_metrics
from fin_forecast.evaluation.plots import plot_error_distribution, plot_quantile_calibration
from fin_forecast.evaluation.reports import write_baseline_vs_tcn_report
from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.features.scaler import FoldScaler
from fin_forecast.inference.predictor import ForecastPredictor
from fin_forecast.models.registry import build_baseline
from fin_forecast.training.tracking import ExperimentTracker
from fin_forecast.utils.config import (
    StandaloneConfig,
    load_features_config,
    load_standalone_config,
    load_yaml,
)
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def compute_quantile_calibration(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantiles: Sequence[float],
) -> list[dict[str, float]]:
    """Compare nominal quantile levels against empirical P(y_true <= q_hat)."""
    yt = np.asarray(y_true, dtype=np.float64)
    qm = np.asarray(q_preds, dtype=np.float64)
    rows: list[dict[str, float]] = []
    for i, q in enumerate(quantiles):
        emp = float(np.mean(yt <= qm[:, i]))
        rows.append(
            {
                "nominal": float(q),
                "empirical": round(emp, 5),
                "abs_error": round(abs(emp - float(q)), 5),
            }
        )
    return rows


def compute_confidence_buckets(
    oof_df: pd.DataFrame,
    q_cols: Sequence[str],
) -> list[dict[str, float | str]]:
    """Evaluate realized error & coverage across predicted interval-width terciles."""
    if len(oof_df) < 9 or len(q_cols) < 2:
        return []
    work = oof_df.copy()
    lo_col, mid_col, hi_col = q_cols[0], q_cols[len(q_cols) // 2], q_cols[-1]
    work["_width"] = work[hi_col] - work[lo_col]
    work["_abs_err"] = (work["y_true"] - work[mid_col]).abs()
    work["_sq_err"] = (work["y_true"] - work[mid_col]) ** 2
    work["_inside"] = (work["y_true"] >= work[lo_col]) & (work["y_true"] <= work[hi_col])
    work["_dir_ok"] = np.sign(work["y_true"]) == np.sign(work[mid_col])

    t1, t2 = work["_width"].quantile([1.0 / 3.0, 2.0 / 3.0])
    buckets = [
        ("narrow_high_conf", work["_width"] <= t1),
        ("medium_conf", (work["_width"] > t1) & (work["_width"] <= t2)),
        ("wide_low_conf", work["_width"] > t2),
    ]
    rows: list[dict[str, float | str]] = []
    for name, mask in buckets:
        sub = work.loc[mask]
        if sub.empty:
            continue
        rows.append(
            {
                "bucket": name,
                "n_obs": int(len(sub)),
                "mean_pi_width": round(float(sub["_width"].mean()), 5),
                "rmse": round(float(np.sqrt(sub["_sq_err"].mean())), 5),
                "mae": round(float(sub["_abs_err"].mean()), 5),
                "coverage_outer": round(float(sub["_inside"].mean()), 5),
                "hit_rate_sign": round(float(sub["_dir_ok"].mean()), 5),
            }
        )
    return rows


def extract_top_error_rows(
    oof_df: pd.DataFrame,
    quantiles: Sequence[float],
    top_k: int = 10,
) -> pd.DataFrame:
    """Extract the top-K highest absolute-error test predictions for error analysis."""
    q_cols = [f"q{int(round(q * 100)):02d}" for q in quantiles]
    lo_col, mid_col, hi_col = q_cols[0], q_cols[len(q_cols) // 2], q_cols[-1]
    work = oof_df.copy()
    work["error"] = work["y_true"] - work[mid_col]
    work["abs_error"] = work["error"].abs()
    work["interval_width"] = work[hi_col] - work[lo_col]
    work["inside_outer_pi"] = (work["y_true"] >= work[lo_col]) & (work["y_true"] <= work[hi_col])
    work["direction_correct"] = np.sign(work["y_true"]) == np.sign(work[mid_col])
    # Per-row average pinball loss
    pinball_terms = []
    for col, q in zip(q_cols, quantiles, strict=True):
        diff = work["y_true"] - work[col]
        pinball_terms.append(np.maximum(q * diff, (q - 1.0) * diff))
    work["pinball_err"] = np.mean(np.stack(pinball_terms, axis=1), axis=1)

    keep_cols = [
        c
        for c in (
            "date",
            "ticker",
            "y_true",
            *q_cols,
            "error",
            "abs_error",
            "pinball_err",
            "interval_width",
            "inside_outer_pi",
            "direction_correct",
            "vol_scale",
            "fwd_raw_ret",
        )
        if c in work.columns
    ]
    top = work.sort_values("abs_error", ascending=False).head(top_k)[keep_cols].copy()
    if "date" in top.columns:
        top["date"] = pd.to_datetime(top["date"]).dt.strftime("%Y-%m-%d")
    return top.reset_index(drop=True)


def _load_features_frame(cfg: StandaloneConfig, synthetic: bool) -> tuple[pd.DataFrame, list[str]]:
    if synthetic:
        ohlcv = generate_synthetic_ohlcv(
            tickers=cfg.data.synthetic_tickers,
            n_days=cfg.data.synthetic_days,
            seed=cfg.seed,
            benchmark_ticker=cfg.benchmark_ticker,
        )
        feat_cfg = load_features_config(cfg.paths.features_config)
        res = FeaturePipeline(
            feat_cfg, horizon=cfg.horizon, benchmark_ticker=cfg.benchmark_ticker
        ).transform(ohlcv, include_targets=True, exclude_benchmark_target=True)
        return res.frame, res.feature_cols

    manifest = json.loads(cfg.paths.features_manifest.read_text(encoding="utf-8"))
    return load_dataframe(cfg.paths.features_data), [str(c) for c in manifest["feature_cols"]]


def _evaluate_baselines_on_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    scaler: FoldScaler,
    cfg: StandaloneConfig,
) -> dict[str, dict[str, Any]]:
    """Train zero, ridge, and (if installed) lgbm on the exact same chronological split."""
    raw_feat = df[feature_cols].to_numpy(dtype=np.float64)
    scaled_feat = scaler.transform(raw_feat)
    finite_feat = np.isfinite(raw_feat).all(axis=1)
    finite_target = np.isfinite(df["target"].to_numpy(dtype=np.float64))

    tr_idx = train_mask & finite_feat & finite_target
    va_idx = val_mask & finite_feat & finite_target
    te_idx = test_mask & finite_feat & finite_target

    x_tr, y_tr = scaled_feat[tr_idx], df.loc[tr_idx, "target"].to_numpy(dtype=np.float32)
    x_va, y_va = scaled_feat[va_idx], df.loc[va_idx, "target"].to_numpy(dtype=np.float32)
    x_te = scaled_feat[te_idx]
    meta_te = df.loc[te_idx, ["date", "ticker", "target"]].rename(columns={"target": "y_true"}).reset_index(drop=True)
    q_cols = [f"q{int(round(q * 100)):02d}" for q in cfg.quantiles]

    out: dict[str, dict[str, Any]] = {}
    for name in ("zero", "ridge", "lgbm"):
        model_cfg_path = Path(f"configs/models/{name}.yaml")
        model_cfg = load_yaml(model_cfg_path) if model_cfg_path.exists() else {}
        try:
            model = build_baseline(name, quantiles=cfg.quantiles, model_cfg=model_cfg, seed=cfg.seed)
            model.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
            preds = model.predict(x_te)
        except ImportError as exc:
            logger.warning("Skipping baseline '%s' (%s).", name, exc)
            continue

        oof = meta_te.copy()
        for i, col in enumerate(q_cols):
            oof[col] = preds[:, i]
        metrics = compute_all_forecast_metrics(oof, quantiles=cfg.quantiles, horizon=cfg.horizon)
        calib = compute_quantile_calibration(oof["y_true"].to_numpy(), preds, cfg.quantiles)
        out[name] = {"metrics": metrics, "calibration": calib}
    return out


def evaluate_saved_checkpoint(
    cfg: StandaloneConfig,
    bundle_dir: Path | None = None,
    output_dir: Path = Path("artifacts/reports"),
    synthetic: bool = False,
    top_k: int = 10,
    compare_baselines: bool = True,
) -> dict[str, Any]:
    """Load saved best checkpoint + scaler, evaluate held-out test set, and emit error analysis."""
    b_dir = bundle_dir or cfg.paths.output_dir
    predictor = ForecastPredictor(b_dir)
    if predictor.backend not in ("pytorch", "onnx"):
        raise ValueError(f"Expected PyTorch/ONNX bundle at {b_dir}, got backend={predictor.backend}")

    df, _ = _load_features_frame(cfg, synthetic=synthetic)
    feature_cols = predictor.feature_cols
    quantiles = predictor.quantiles
    q_cols = [f"q{int(round(q * 100)):02d}" for q in quantiles]

    train_mask, val_mask, test_mask, split = chronological_split_masks(
        df=df,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        purge_days=cfg.data.purge_days,
        embargo_days=cfg.data.embargo_days,
        horizon=cfg.horizon,
    )

    # Build unscaled lookback windows on test anchors (predictor applies the saved train-only scaler)
    from fin_forecast.data.dataset import build_sequence_windows

    meta_cols = [c for c in ("date", "ticker", "target", "vol_scale", "fwd_raw_ret") if c in df.columns]
    test_win = build_sequence_windows(
        df=df,
        feature_cols=feature_cols,
        lookback=predictor.lookback,
        ticker_to_id=predictor.ticker_to_id,
        target_col="target",
        allowed_mask=test_mask,
        meta_cols=meta_cols,
    )
    if len(test_win.x) == 0:
        raise ValueError("Held-out test split produced zero valid lookback windows.")

    pred_out = predictor.predict_raw_windows(
        test_win.x, tickers=test_win.meta["ticker"].astype(str).tolist()
    )
    oof = test_win.meta.rename(columns={"target": "y_true"}).copy()
    for i, col in enumerate(q_cols):
        oof[col] = pred_out.values[:, i]

    metrics = compute_all_forecast_metrics(oof, quantiles=quantiles, horizon=cfg.horizon)
    calibration = compute_quantile_calibration(oof["y_true"].to_numpy(), pred_out.values, quantiles)
    confidence_buckets = compute_confidence_buckets(oof, q_cols)
    top_errors = extract_top_error_rows(oof, quantiles=quantiles, top_k=top_k)

    output_dir.mkdir(parents=True, exist_ok=True)
    err_csv = output_dir / "error_analysis_top10.csv"
    err_json = output_dir / "error_analysis_top10.json"
    top_errors.to_csv(err_csv, index=False)
    err_json.write_text(top_errors.to_json(orient="records", indent=2), encoding="utf-8")

    mid_col = q_cols[len(q_cols) // 2]
    cal_plot = plot_quantile_calibration(calibration, output_dir / "quantile_calibration.png")
    err_plot = plot_error_distribution(
        oof["y_true"].to_numpy(), oof[mid_col].to_numpy(), output_dir / "error_distribution.png"
    )

    comparison: dict[str, dict[str, Any]] = {}
    if compare_baselines:
        comparison.update(
            _evaluate_baselines_on_split(
                df, feature_cols, train_mask, val_mask, test_mask, predictor.scaler, cfg
            )
        )
    comparison[predictor.model_name] = {"metrics": metrics, "calibration": calibration}
    comp_json, comp_md = write_baseline_vs_tcn_report(comparison, output_dir, report_name="baseline_vs_tcn")

    summary: dict[str, Any] = {
        "bundle_dir": str(b_dir),
        "backend": predictor.backend,
        "inference_ms": round(pred_out.inference_ms, 3),
        "split": {
            "train": [str(split.train_start.date()), str(split.train_end.date())],
            "val": [str(split.val_start.date()), str(split.val_end.date())],
            "test": [str(split.test_start.date()), str(split.test_end.date())],
        },
        "metrics": metrics,
        "calibration": calibration,
        "confidence_buckets": confidence_buckets,
        "top_errors_csv": str(err_csv),
        "top_errors_json": str(err_json),
        "comparison_md": str(comp_md),
        "comparison_json": str(comp_json),
    }
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with ExperimentTracker(
        run_name=f"{predictor.model_name}_eval",
        runs_dir=cfg.paths.runs_dir,
        config={"bundle_dir": str(b_dir), "top_k": top_k, "compare_baselines": compare_baselines},
        tracking_uri=cfg.tracking.tracking_uri or None,
        experiment_name=cfg.tracking.experiment_name,
        enable_mlflow=cfg.tracking.enabled,
    ) as tracker:
        tracker.log_metrics({f"eval_{k}": v for k, v in metrics.items()})
        for row in calibration:
            q_tag = f"q{int(round(row['nominal'] * 100)):02d}"
            tracker.log_metrics(
                {f"calib_{q_tag}_empirical": row["empirical"], f"calib_{q_tag}_abs_err": row["abs_error"]}
            )
        for art in (summary_path, err_csv, err_json, comp_md, comp_json):
            tracker.log_artifact(art, artifact_path="evaluation")
        if cal_plot is not None:
            tracker.log_artifact(cal_plot, artifact_path="plots")
        if err_plot is not None:
            tracker.log_artifact(err_plot, artifact_path="plots")

    logger.info(
        "Evaluation complete | pinball=%.5f | rmse=%.5f | rank_ic=%.4f | cov80=%.3f | hit_rate=%.3f",
        metrics["pinball_loss"],
        metrics["rmse"],
        metrics["rank_ic_mean"],
        metrics["coverage_outer"],
        metrics["hit_rate_sign"],
    )
    logger.info("Saved top-%d errors -> %s | comparison -> %s", top_k, err_csv, comp_md)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--compare-baselines", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_standalone_config(args.config)
    evaluate_saved_checkpoint(
        cfg=cfg,
        bundle_dir=args.bundle_dir,
        output_dir=args.output_dir,
        synthetic=args.synthetic,
        top_k=args.top_k,
        compare_baselines=args.compare_baselines,
    )


if __name__ == "__main__":
    main()
