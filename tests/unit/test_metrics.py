"""Analytical unit tests for pinball loss, OOS R², Rank IC, Newey-West, classification, and DSR."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_forecast.evaluation.metrics import (
    binary_classification_metrics,
    cross_sectional_ic,
    newey_west_tstat,
    oos_r2,
)
from fin_forecast.evaluation.statistics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from fin_forecast.models.losses import pinball_loss_np


def test_pinball_loss_analytical() -> None:
    y = np.array([1.0, 2.0, 3.0])
    # Exact match -> 0 loss
    assert np.isclose(pinball_loss_np(y, y, 0.5), 0.0)
    # Median pinball = 0.5 * MAE
    pred = np.array([0.0, 2.0, 5.0])
    assert np.isclose(pinball_loss_np(y, pred, 0.5), 0.5 * np.mean(np.abs(y - pred)))


def test_oos_r2_and_ic_and_newey_west() -> None:
    y = np.array([1.0, -1.0, 2.0, -2.0])
    assert np.isclose(oos_r2(y, np.zeros_like(y)), 0.0)
    assert np.isclose(oos_r2(y, y), 1.0)
    assert oos_r2(y, -y) < 0.0

    # Perfect cross-sectional ranking across 10 dates
    rows = []
    for d in pd.date_range("2022-01-01", periods=10, freq="B"):
        for k in range(8):
            rows.append({"date": d, "q50": float(k), "y_true": float(k) * 0.1})
    ic = cross_sectional_ic(pd.DataFrame(rows), horizon=5)
    assert np.isclose(ic["rank_ic_mean"], 1.0)
    assert ic["rank_ic_nw_tstat"] > 5.0

    t_pos = newey_west_tstat(np.ones(50) + np.random.default_rng(0).normal(0, 0.1, 50), max_lag=4)
    assert t_pos > 10.0


def test_binary_metrics_and_dsr() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_classification_metrics(y, p)
    assert np.isclose(m["auroc"], 1.0)
    assert np.isclose(m["pr_auc"], 1.0)
    assert np.isclose(m["macro_f1"], 1.0)
    assert m["brier"] < 0.05

    rng = np.random.default_rng(42)
    good = rng.normal(0.005, 0.01, size=252)
    psr = probabilistic_sharpe_ratio(good)
    dsr_many = deflated_sharpe_ratio(good, n_trials=200)
    assert psr > 0.99
    assert dsr_many < psr
