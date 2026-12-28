"""Evaluation metrics: forecast, probabilistic, classification, Rank IC, and Newey-West t-stat."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from fin_forecast.models.losses import multi_quantile_pinball_np, pinball_loss_np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(diff ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))))


def oos_r2(y_true: np.ndarray, y_pred: np.ndarray, y_baseline: np.ndarray | None = None) -> float:
    """Out-of-sample R^2 relative to zero-return baseline (or provided baseline)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yb = np.zeros_like(yt) if y_baseline is None else np.asarray(y_baseline, dtype=np.float64)
    denom = float(np.sum((yt - yb) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((yt - yp) ** 2) / denom)


def approx_crps_from_quantiles(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: Sequence[float],
) -> float:
    """Approximate Continuous Ranked Probability Score as 2 * mean pinball loss across quantiles."""
    return 2.0 * multi_quantile_pinball_np(y_true, y_pred_quantiles, quantiles)


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    return float(np.mean((yt >= lower) & (yt <= upper)))


def newey_west_tstat(series: np.ndarray, max_lag: int = 4) -> float:
    """HAC Newey-West t-statistic of the sample mean (adjusts for overlapping horizons)."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return 0.0
    mean = float(np.mean(x))
    centered = x - mean
    gamma0 = float(np.dot(centered, centered) / n)
    var = gamma0
    lags = min(max_lag, n - 1)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / float(lags + 1)
        gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var += 2.0 * weight * gamma_l
    se = np.sqrt(max(var, 1e-16) / n)
    return float(mean / se)


def cross_sectional_ic(
    df: pd.DataFrame,
    pred_col: str = "q50",
    target_col: str = "y_true",
    date_col: str = "date",
    horizon: int = 5,
    min_assets: int = 5,
) -> dict[str, float]:
    """Compute per-date Pearson IC, Spearman Rank IC, ICIR, and Newey-West t-statistic."""
    pearson_ics: list[float] = []
    rank_ics: list[float] = []
    for _, grp in df.groupby(date_col, sort=True):
        sub = grp[[pred_col, target_col]].dropna()
        if len(sub) < min_assets:
            continue
        p = sub[pred_col].to_numpy(dtype=np.float64)
        y = sub[target_col].to_numpy(dtype=np.float64)
        if np.std(p) < 1e-12 or np.std(y) < 1e-12:
            continue
        ic = float(np.corrcoef(p, y)[0, 1])
        ric = float(stats.spearmanr(p, y).statistic)
        if np.isfinite(ic):
            pearson_ics.append(ic)
        if np.isfinite(ric):
            rank_ics.append(ric)

    if not rank_ics:
        return {
            "ic_mean": 0.0,
            "rank_ic_mean": 0.0,
            "rank_ic_std": 0.0,
            "rank_icir": 0.0,
            "rank_ic_nw_tstat": 0.0,
            "n_ic_dates": 0.0,
        }

    r_arr = np.asarray(rank_ics, dtype=np.float64)
    p_arr = np.asarray(pearson_ics, dtype=np.float64) if pearson_ics else np.zeros(1)
    r_mean = float(np.mean(r_arr))
    r_std = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
    icir = (r_mean / r_std) if r_std > 1e-12 else 0.0
    return {
        "ic_mean": float(np.mean(p_arr)),
        "rank_ic_mean": r_mean,
        "rank_ic_std": r_std,
        "rank_icir": float(icir),
        "rank_ic_nw_tstat": newey_west_tstat(r_arr, max_lag=max(1, horizon - 1)),
        "n_ic_dates": float(len(r_arr)),
    }


def expected_calibration_error(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Standard binned ECE for binary probability calibration."""
    y = np.asarray(y_bin, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def binary_classification_metrics(y_bin: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute Macro-F1, AUROC, PR-AUC, Brier Score, and ECE."""
    y = np.asarray(y_bin, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    preds = (p >= threshold).astype(int)
    out = {
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def compute_all_forecast_metrics(
    oof_df: pd.DataFrame,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    horizon: int = 5,
) -> dict[str, float]:
    """Compute complete regression, probabilistic, directional, and cross-sectional IC summary."""
    q_cols = [f"q{int(round(q * 100)):02d}" for q in quantiles]
    y = oof_df["y_true"].to_numpy(dtype=np.float64)
    q_mat = oof_df[q_cols].to_numpy(dtype=np.float64)

    mid_idx = int(np.argmin([abs(q - 0.5) for q in quantiles]))
    y_mid = q_mat[:, mid_idx]

    metrics: dict[str, float] = {
        "n_obs": float(len(oof_df)),
        "rmse": rmse(y, y_mid),
        "mae": mae(y, y_mid),
        "oos_r2": oos_r2(y, y_mid),
        "pinball_loss": multi_quantile_pinball_np(y, q_mat, quantiles),
        "approx_crps": approx_crps_from_quantiles(y, q_mat, quantiles),
        "coverage_outer": interval_coverage(y, q_mat[:, 0], q_mat[:, -1]),
        "mean_pi_width": float(np.mean(q_mat[:, -1] - q_mat[:, 0])),
        "crossing_rate": float(np.mean(np.any(q_mat[:, :-1] > q_mat[:, 1:] + 1e-6, axis=1)))
        if q_mat.shape[1] > 1
        else 0.0,
        "hit_rate_sign": float(np.mean(np.sign(y_mid) == np.sign(y))),
    }
    for i, q in enumerate(quantiles):
        metrics[f"pinball_q{int(round(q * 100)):02d}"] = pinball_loss_np(y, q_mat[:, i], q)

    # Derived directional probability metrics (strictly monotonic mapping from median prediction)
    y_pos = (y > 0.0).astype(int)
    p_pos = 1.0 / (1.0 + np.exp(-np.clip(y_mid, -8.0, 8.0)))
    dir_m = binary_classification_metrics(y_pos, p_pos, threshold=0.5)
    for k, v in dir_m.items():
        metrics[f"dir_{k}"] = v

    metrics.update(cross_sectional_ic(oof_df, pred_col=q_cols[mid_idx], target_col="y_true", horizon=horizon))
    return metrics
