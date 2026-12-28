"""Contiguous float32 sliding-window array builder and PyTorch Dataset."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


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
