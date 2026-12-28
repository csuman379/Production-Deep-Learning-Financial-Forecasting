"""Feature distribution drift (PSI / KS) and rolling Rank IC decay checks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def population_stability_index(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute PSI between reference (`expected`) and recent (`actual`) 1D distributions."""
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) < 20 or len(a) < 20:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(e, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts, _ = np.histogram(e, bins=edges)
    a_counts, _ = np.histogram(a, bins=edges)
    e_pct = np.clip(e_counts / max(1, e_counts.sum()), 1e-6, 1.0)
    a_pct = np.clip(a_counts / max(1, a_counts.sum()), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def check_feature_drift(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    feature_cols: Sequence[str],
    psi_threshold: float = 0.2,
) -> dict[str, dict[str, float | bool]]:
    """Compute per-feature PSI and two-sample KS p-value."""
    report: dict[str, dict[str, float | bool]] = {}
    for col in feature_cols:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        r = ref_df[col].dropna().to_numpy(dtype=np.float64)
        c = curr_df[col].dropna().to_numpy(dtype=np.float64)
        if len(r) < 20 or len(c) < 20:
            continue
        psi = population_stability_index(r, c)
        ks = stats.ks_2samp(r, c)
        report[col] = {
            "psi": round(psi, 5),
            "ks_stat": round(float(ks.statistic), 5),
            "ks_pvalue": round(float(ks.pvalue), 6),
            "alert": bool(psi >= psi_threshold),
        }
    return report


def rolling_ic_decay(
    oof_df: pd.DataFrame,
    window_days: int = 63,
    pred_col: str = "q50",
    target_col: str = "y_true",
    alert_floor: float = 0.0,
) -> dict[str, float | bool]:
    """Check whether recent rolling Rank IC has fallen below an acceptable floor."""
    ics = []
    for _, grp in oof_df.groupby("date", sort=True):
        if len(grp) < 5 or grp[pred_col].std() < 1e-12 or grp[target_col].std() < 1e-12:
            continue
        val = float(stats.spearmanr(grp[pred_col], grp[target_col]).statistic)
        if np.isfinite(val):
            ics.append(val)
    if not ics:
        return {"recent_rank_ic": 0.0, "overall_rank_ic": 0.0, "alert": False}
    tail = ics[-window_days:]
    recent = float(np.mean(tail))
    return {
        "recent_rank_ic": round(recent, 5),
        "overall_rank_ic": round(float(np.mean(ics)), 5),
        "alert": bool(recent < alert_floor),
    }
