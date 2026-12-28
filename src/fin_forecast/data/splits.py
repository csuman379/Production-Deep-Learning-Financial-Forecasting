"""Purged and embargoed walk-forward cross-validation for overlapping financial horizons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fin_forecast.utils.config import WalkForwardConfig


@dataclass(frozen=True)
class FoldSpec:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purge_days: int
    embargo_days: int


class PurgedWalkForwardSplitter:
    """Chronological walk-forward CV with label-horizon purging and embargo gaps.

    Guarantees:
      1. Train dates strictly precede validation dates by at least `purge_days` trading days.
      2. When `label_end_date` is provided, every train row whose label interval
         `[date, label_end_date]` reaches or passes `val_start` is purged.
      3. Validation rows whose label interval reaches `test_start` are purged, plus
         optional `embargo_days` gap between val and test.
    """

    def __init__(self, config: WalkForwardConfig, horizon: int = 5) -> None:
        self.config = config
        self.horizon = horizon
        self.effective_purge = max(config.purge_days, horizon)

    def generate_folds(self, dates: pd.Series | np.ndarray | list[pd.Timestamp]) -> list[FoldSpec]:
        unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
        n = len(unique_dates)
        cfg = self.config
        purge = self.effective_purge
        embargo = cfg.embargo_days

        folds: list[FoldSpec] = []
        fold_id = 0
        cursor_train_end_idx = cfg.min_train_days - 1

        while True:
            val_start_idx = cursor_train_end_idx + purge + 1
            val_end_idx = val_start_idx + cfg.val_days - 1
            test_start_idx = val_end_idx + max(purge, embargo) + 1
            test_end_idx = test_start_idx + cfg.test_days - 1

            if test_end_idx >= n:
                break

            train_start_idx = (
                0 if cfg.mode == "expanding" else max(0, cursor_train_end_idx - cfg.min_train_days + 1)
            )
            folds.append(
                FoldSpec(
                    fold_id=fold_id,
                    train_start=unique_dates[train_start_idx],
                    train_end=unique_dates[cursor_train_end_idx],
                    val_start=unique_dates[val_start_idx],
                    val_end=unique_dates[val_end_idx],
                    test_start=unique_dates[test_start_idx],
                    test_end=unique_dates[test_end_idx],
                    purge_days=purge,
                    embargo_days=embargo,
                )
            )
            fold_id += 1
            if cfg.max_folds is not None and fold_id >= cfg.max_folds:
                break
            cursor_train_end_idx += cfg.step_days

        if not folds:
            raise ValueError(
                f"Not enough unique trading dates ({n}) for walk-forward config: "
                f"min_train={cfg.min_train_days}, val={cfg.val_days}, test={cfg.test_days}, "
                f"purge={purge}, embargo={embargo}."
            )
        return folds

    def split_masks(
        self,
        df: pd.DataFrame,
        fold: FoldSpec,
        date_col: str = "date",
        label_end_col: str | None = "label_end_date",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return boolean masks (train_mask, val_mask, test_mask) with explicit purging."""
        d = pd.to_datetime(df[date_col])
        train_mask = (d >= fold.train_start) & (d <= fold.train_end)
        val_mask = (d >= fold.val_start) & (d <= fold.val_end)
        test_mask = (d >= fold.test_start) & (d <= fold.test_end)

        if label_end_col is not None and label_end_col in df.columns:
            end_d = pd.to_datetime(df[label_end_col])
            train_mask &= end_d.notna() & (end_d < fold.val_start)
            val_mask &= end_d.notna() & (end_d < fold.test_start)

        return (
            train_mask.to_numpy(dtype=bool),
            val_mask.to_numpy(dtype=bool),
            test_mask.to_numpy(dtype=bool),
        )


def assert_no_fold_leakage(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    date_col: str = "date",
    label_end_col: str | None = "label_end_date",
) -> None:
    """Assert disjoint masks, strict chronological order, and zero label-interval overlap."""
    if np.any(train_mask & val_mask) or np.any(train_mask & test_mask) or np.any(val_mask & test_mask):
        raise AssertionError("Fold masks are not mutually disjoint.")
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise AssertionError("One or more fold partitions are empty.")

    d = pd.to_datetime(df[date_col])
    if d[train_mask].max() >= d[val_mask].min():
        raise AssertionError("Train dates overlap or follow validation start.")
    if d[val_mask].max() >= d[test_mask].min():
        raise AssertionError("Validation dates overlap or follow test start.")

    if label_end_col is not None and label_end_col in df.columns:
        end_d = pd.to_datetime(df[label_end_col])
        if end_d[train_mask].max() >= d[val_mask].min():
            raise AssertionError("Train label horizon leaks into validation period.")
        if end_d[val_mask].max() >= d[test_mask].min():
            raise AssertionError("Validation label horizon leaks into test period.")
