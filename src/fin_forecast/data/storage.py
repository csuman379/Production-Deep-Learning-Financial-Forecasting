"""Atomic Parquet/CSV storage helpers with UTC date normalization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def normalize_dates_utc(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Normalize a date column to tz-naive midnight UTC-equivalent timestamps."""
    out = df.copy()
    ts = pd.to_datetime(out[col], utc=True)
    out[col] = ts.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    return out


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write DataFrame to Parquet (or CSV if extension is .csv)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    if target.suffix.lower() == ".csv":
        df.to_csv(tmp, index=False)
    else:
        try:
            df.to_parquet(tmp, index=False, engine="pyarrow")
        except ImportError as exc:
            raise ImportError(
                "pyarrow is required for Parquet storage. Install with `pip install pyarrow`."
            ) from exc
    tmp.replace(target)
    return target


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Read DataFrame from Parquet or CSV and normalize `date` if present."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        try:
            df = pd.read_parquet(p, engine="pyarrow")
        except ImportError as exc:
            raise ImportError(
                "pyarrow is required for Parquet storage. Install with `pip install pyarrow`."
            ) from exc
    if "date" in df.columns:
        df = normalize_dates_utc(df, "date")
    return df
