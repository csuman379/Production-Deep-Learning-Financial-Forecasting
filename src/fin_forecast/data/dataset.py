"""Contiguous float32 sliding-window array builder and PyTorch Dataset."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fin_forecast.data.splits import assert_no_fold_leakage
from fin_forecast.features.scaler import FoldScaler


@dataclass
class WindowedBatch:
    x: np.ndarray          # (N, L, F) float32
    y: np.ndarray          # (N,) float32 (NaN if inference mode)
    ticker_ids: np.ndarray # (N,) int64
    meta: pd.DataFrame     # N rows aligned with x/y (date, ticker, optional targets/vol)


def build_ticker_to_id(tickers: Sequence[str]) -> dict[str, int]:
    """Reserve index 0 for unknown tickers; map sorted known tickers to 1..K."""
    return {t: i + 1 for i, t in enumerate(sorted(set(tickers)))}


def build_sequence_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    lookback: int,
    ticker_to_id: dict[str, int],
    target_col: str | None = "target",
    allowed_mask: np.ndarray | None = None,
    meta_cols: Sequence[str] = ("date", "ticker"),
) -> WindowedBatch:
    """Build strictly causal lookback windows [t-L+1 .. t] per ticker as contiguous float32 arrays.

    Important: `allowed_mask` filters only the *prediction anchor* row `t`, while lookback
    features at `[t-L+1 .. t]` come purely from past/current rows of the same ticker.
    This lets early validation/test rows look back at past realized features without leaking
    any future labels or future feature statistics.
    """
    if df.empty:
        return WindowedBatch(
            x=np.empty((0, lookback, len(feature_cols)), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            ticker_ids=np.empty((0,), dtype=np.int64),
            meta=pd.DataFrame(columns=list(meta_cols)),
        )

    work = df.copy()
    work["_allowed"] = True if allowed_mask is None else np.asarray(allowed_mask, dtype=bool)
    work = work.sort_values(["ticker", "date"]).reset_index(drop=True)

    n_feat = len(feature_cols)
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    id_chunks: list[np.ndarray] = []
    meta_indices: list[np.ndarray] = []

    for ticker, grp in work.groupby("ticker", sort=False):
        if len(grp) < lookback:
            continue
        vals = grp[list(feature_cols)].to_numpy(dtype=np.float32)
        allowed = grp["_allowed"].to_numpy(dtype=bool)
        # Anchor positions are indices [lookback-1 .. len(grp)-1]
        anchor_local = np.arange(lookback - 1, len(grp))
        keep = allowed[anchor_local]
        if not np.any(keep):
            continue

        anchor_local = anchor_local[keep]
        # Build sliding windows without Python loops over every row via stride_tricks view
        windows = np.lib.stride_tricks.sliding_window_view(vals, window_shape=lookback, axis=0)
        # sliding_window_view over axis=0 produces (T - L + 1, F, L) -> transpose to (T - L + 1, L, F)
        win_keep = np.ascontiguousarray(windows[anchor_local - (lookback - 1)].transpose(0, 2, 1))
        # Filter out windows containing NaN/Inf
        finite = np.isfinite(win_keep).all(axis=(1, 2))
        if target_col is not None and target_col in grp.columns:
            y_all = grp[target_col].to_numpy(dtype=np.float32)[anchor_local]
            finite &= np.isfinite(y_all)
        else:
            y_all = np.full(len(anchor_local), np.nan, dtype=np.float32)

        if not np.any(finite):
            continue

        win_keep = win_keep[finite]
        y_keep = y_all[finite]
        global_idx = grp.index.to_numpy()[anchor_local[finite]]
        tid = ticker_to_id.get(str(ticker), 0)

        x_chunks.append(win_keep)
        y_chunks.append(y_keep)
        id_chunks.append(np.full(len(win_keep), tid, dtype=np.int64))
        meta_indices.append(global_idx)

    if not x_chunks:
        return WindowedBatch(
            x=np.empty((0, lookback, n_feat), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            ticker_ids=np.empty((0,), dtype=np.int64),
            meta=pd.DataFrame(columns=list(meta_cols)),
        )

    keep_cols = [c for c in meta_cols if c in work.columns]
    meta_idx = np.concatenate(meta_indices)
    return WindowedBatch(
        x=np.concatenate(x_chunks, axis=0),
        y=np.concatenate(y_chunks, axis=0),
        ticker_ids=np.concatenate(id_chunks, axis=0),
        meta=work.loc[meta_idx, keep_cols].reset_index(drop=True),
    )


def make_torch_dataset(x: np.ndarray, y: np.ndarray, ticker_ids: np.ndarray | None = None):
    """Wrap contiguous NumPy arrays in a PyTorch Dataset (lazy torch import)."""
    import torch
    from torch.utils.data import Dataset

    class _ArraySequenceDataset(Dataset):
        def __init__(self) -> None:
            self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
            self.tids = (
                torch.from_numpy(np.ascontiguousarray(ticker_ids, dtype=np.int64))
                if ticker_ids is not None
                else torch.zeros(len(self.x), dtype=torch.long)
            )

        def __len__(self) -> int:
            return len(self.x)

        def __getitem__(self, idx: int):
            return self.x[idx], self.tids[idx], self.y[idx]

    return _ArraySequenceDataset()


@dataclass
class ChronologicalSplitSpec:
    """Date boundaries for a single leak-free chronological train/val/test split."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purge_days: int
    embargo_days: int


@dataclass
class TimeSeriesDataLoaders:
    """Container holding PyTorch DataLoaders plus fitted train-only scaler and split metadata."""

    train_loader: Any
    val_loader: Any
    test_loader: Any
    train_windows: WindowedBatch
    val_windows: WindowedBatch
    test_windows: WindowedBatch
    scaler: FoldScaler
    ticker_to_id: dict[str, int]
    feature_cols: list[str]
    split: ChronologicalSplitSpec


def chronological_split_masks(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_days: int = 5,
    embargo_days: int = 5,
    horizon: int = 5,
    date_col: str = "date",
    label_end_col: str | None = "label_end_date",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ChronologicalSplitSpec]:
    """Compute disjoint, purged, and embargoed chronological train/val/test masks."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(df[date_col]).unique()))
    n_dates = len(unique_dates)
    eff_purge = max(purge_days, horizon)
    val_gap = max(eff_purge, embargo_days)

    raw_train_end = int(n_dates * train_ratio) - 1
    raw_val_end = int(n_dates * (train_ratio + val_ratio)) - 1

    train_end_idx = raw_train_end
    val_start_idx = train_end_idx + eff_purge + 1
    val_end_idx = raw_val_end
    test_start_idx = val_end_idx + val_gap + 1
    test_end_idx = n_dates - 1

    if val_start_idx > val_end_idx or test_start_idx > test_end_idx:
        raise ValueError(
            f"Not enough unique trading dates ({n_dates}) for chronological split with "
            f"ratios=({train_ratio}, {val_ratio}, {test_ratio}), purge={eff_purge}, embargo={embargo_days}."
        )

    split = ChronologicalSplitSpec(
        train_start=unique_dates[0],
        train_end=unique_dates[train_end_idx],
        val_start=unique_dates[val_start_idx],
        val_end=unique_dates[val_end_idx],
        test_start=unique_dates[test_start_idx],
        test_end=unique_dates[test_end_idx],
        purge_days=eff_purge,
        embargo_days=embargo_days,
    )

    d = pd.to_datetime(df[date_col])
    train_mask = (d >= split.train_start) & (d <= split.train_end)
    val_mask = (d >= split.val_start) & (d <= split.val_end)
    test_mask = (d >= split.test_start) & (d <= split.test_end)

    if label_end_col is not None and label_end_col in df.columns:
        end_d = pd.to_datetime(df[label_end_col])
        train_mask &= end_d.notna() & (end_d < split.val_start)
        val_mask &= end_d.notna() & (end_d < split.test_start)

    tr = train_mask.to_numpy(dtype=bool)
    va = val_mask.to_numpy(dtype=bool)
    te = test_mask.to_numpy(dtype=bool)
    assert_no_fold_leakage(df, tr, va, te, date_col=date_col, label_end_col=label_end_col)
    return tr, va, te, split


def _seed_worker(worker_id: int) -> None:
    import random

    import torch

    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_chronological_dataloaders(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    sequence_length: int,
    batch_size: int = 256,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_days: int = 5,
    embargo_days: int = 5,
    horizon: int = 5,
    winsor_quantile: float = 0.005,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    target_col: str = "target",
    meta_cols: Sequence[str] = (
        "date",
        "ticker",
        "target",
        "vol_scale",
        "fwd_raw_ret",
        "fwd_exec_ret",
        "next_open_ret",
        "bench_next_open_ret",
    ),
) -> TimeSeriesDataLoaders:
    """Split strictly chronologically, fit FoldScaler on train only, and build DataLoaders."""
    import torch
    from torch.utils.data import DataLoader

    fcols = list(feature_cols)
    train_mask, val_mask, test_mask, split = chronological_split_masks(
        df=df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        purge_days=purge_days,
        embargo_days=embargo_days,
        horizon=horizon,
    )

    raw_feat = df[fcols].to_numpy(dtype=np.float64)
    finite_feat = np.isfinite(raw_feat).all(axis=1)
    finite_target = np.isfinite(df[target_col].to_numpy(dtype=np.float64))
    scaler_fit_mask = train_mask & finite_feat & finite_target
    if not np.any(scaler_fit_mask):
        raise ValueError("No finite training rows available to fit FoldScaler.")

    scaler = FoldScaler(feature_cols=fcols, winsor_quantile=winsor_quantile)
    scaler.fit(raw_feat[scaler_fit_mask])
    scaled_feat = scaler.transform(raw_feat)

    keep_meta = [c for c in meta_cols if c in df.columns]
    extra_cols = ["label_end_date"] if "label_end_date" in df.columns and "label_end_date" not in keep_meta else []
    scaled_df = df[keep_meta + extra_cols].copy()
    scaled_df[fcols] = scaled_feat

    ticker_to_id = build_ticker_to_id(df["ticker"].astype(str).unique().tolist())

    tr_win = build_sequence_windows(
        scaled_df, fcols, sequence_length, ticker_to_id,
        target_col=target_col, allowed_mask=train_mask, meta_cols=keep_meta,
    )
    va_win = build_sequence_windows(
        scaled_df, fcols, sequence_length, ticker_to_id,
        target_col=target_col, allowed_mask=val_mask, meta_cols=keep_meta,
    )
    te_win = build_sequence_windows(
        scaled_df, fcols, sequence_length, ticker_to_id,
        target_col=target_col, allowed_mask=test_mask, meta_cols=keep_meta,
    )
    if len(tr_win.x) == 0 or len(va_win.x) == 0 or len(te_win.x) == 0:
        raise ValueError(
            f"Empty window split produced for sequence_length={sequence_length}: "
            f"train={len(tr_win.x)}, val={len(va_win.x)}, test={len(te_win.x)}."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)
    worker_init = _seed_worker if num_workers > 0 else None

    train_loader = DataLoader(
        make_torch_dataset(tr_win.x, tr_win.y, tr_win.ticker_ids),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_init,
    )
    val_loader = DataLoader(
        make_torch_dataset(va_win.x, va_win.y, va_win.ticker_ids),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        make_torch_dataset(te_win.x, te_win.y, te_win.ticker_ids),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return TimeSeriesDataLoaders(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_windows=tr_win,
        val_windows=va_win,
        test_windows=te_win,
        scaler=scaler,
        ticker_to_id=ticker_to_id,
        feature_cols=fcols,
        split=split,
    )
