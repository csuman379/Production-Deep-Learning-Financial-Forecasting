"""Verify FoldScaler fits strictly on train fold and round-trips cleanly via JSON."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fin_forecast.features.scaler import FoldScaler, scale_panel_features


def test_fold_scaler_ignores_validation_outliers(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(300, 4))
    train_mask = np.zeros(300, dtype=bool)
    train_mask[:200] = True

    scaled_clean, scaler_clean = scale_panel_features(x, train_mask, ["a", "b", "c", "d"])

    x_shocked = x.copy()
    x_shocked[200:] = 1e6  # Catastrophic val/test outlier
    _, scaler_shocked = scale_panel_features(x_shocked, train_mask, ["a", "b", "c", "d"])

    np.testing.assert_allclose(scaler_clean.median, scaler_shocked.median)
    np.testing.assert_allclose(scaler_clean.scale, scaler_shocked.scale)
    np.testing.assert_allclose(scaler_clean.clip_low, scaler_shocked.clip_low)
    np.testing.assert_allclose(scaler_clean.clip_high, scaler_shocked.clip_high)

    # JSON round-trip
    out_file = tmp_path / "scaler.json"
    scaler_clean.save(out_file)
    reloaded = FoldScaler.load(out_file)
    np.testing.assert_allclose(scaled_clean, reloaded.transform(x))
