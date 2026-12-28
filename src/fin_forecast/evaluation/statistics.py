"""Statistical significance (PSR/DSR) and volatility-regime slicing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    benchmark_sr: float = 0.0,
) -> float:
    """PSR per Bailey & Lopez de Prado (2012), non-annualized per-period SR units."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr = float(np.mean(r) / std)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (normal=3)
    denom_sq = max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    z = (sr - benchmark_sr) * np.sqrt(n - 1) / np.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 1,
    trial_sr_std: float | None = None,
) -> float:
    """DSR adjusting the observed Sharpe ratio for multiple-testing selection bias."""
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return 0.0
    sr_var = (1.0 / n) if trial_sr_std is None else (trial_sr_std ** 2)
    emc = 0.5772156649015329  # Euler-Mascheroni constant
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    sr_star = float(np.sqrt(sr_var) * ((1.0 - emc) * z1 + emc * z2))
    return probabilistic_sharpe_ratio(r, benchmark_sr=sr_star)


def regime_slice_rank_ic(
    oof_df: pd.DataFrame,
    vol_col: str = "vol_scale",
    pred_col: str = "q50",
    target_col: str = "y_true",
) -> dict[str, float]:
    """Slice mean Rank IC across low/mid/high cross-sectional realized-volatility terciles."""
    if vol_col not in oof_df.columns:
        return {}
    date_vol = oof_df.groupby("date")[vol_col].mean().dropna()
    if len(date_vol) < 30:
        return {}
    q1, q2 = date_vol.quantile([1.0 / 3.0, 2.0 / 3.0])
    regime_map = pd.Series("mid_vol", index=date_vol.index)
    regime_map.loc[date_vol <= q1] = "low_vol"
    regime_map.loc[date_vol >= q2] = "high_vol"

    out: dict[str, float] = {}
    for regime in ("low_vol", "mid_vol", "high_vol"):
        dates_in = regime_map.index[regime_map == regime]
        sub = oof_df[oof_df["date"].isin(dates_in)]
        ics = []
        for _, grp in sub.groupby("date"):
            if len(grp) < 5 or grp[pred_col].std() < 1e-12 or grp[target_col].std() < 1e-12:
                continue
            val = float(stats.spearmanr(grp[pred_col], grp[target_col]).statistic)
            if np.isfinite(val):
                ics.append(val)
        out[f"rank_ic_{regime}"] = float(np.mean(ics)) if ics else 0.0
    return out
