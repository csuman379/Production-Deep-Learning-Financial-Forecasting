"""Same-timestamp cross-sectional z-score and rank features (zero time leakage)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def add_cross_sectional_features(
    df: pd.DataFrame,
    cols: Sequence[str],
    date_col: str = "date",
) -> tuple[pd.DataFrame, list[str]]:
    """Compute per-date cross-sectional z-scores and percentile ranks in [-0.5, 0.5]."""
    out = df.copy()
    added: list[str] = []
    present = [c for c in cols if c in out.columns]
    if not present:
        return out, added

    grouped = out.groupby(date_col, sort=False)
    for col in present:
        mean = grouped[col].transform("mean")
        std = grouped[col].transform("std").replace(0.0, np.nan)
        z_col = f"{col}_cs_z"
        r_col = f"{col}_cs_rank"
        out[z_col] = ((out[col] - mean) / std).clip(-5.0, 5.0)
        out[r_col] = grouped[col].rank(pct=True) - 0.5
        added.extend([z_col, r_col])

    return out, added
