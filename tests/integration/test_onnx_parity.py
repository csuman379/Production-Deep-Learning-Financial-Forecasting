"""Integration test verifying PyTorch TCN -> ONNX export numerical parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from fin_forecast.features.scaler import FoldScaler  # noqa: E402
from fin_forecast.inference.export import export_tcn_bundle_to_onnx  # noqa: E402
from fin_forecast.models.tcn import TCNForecaster  # noqa: E402


@pytest.mark.integration
def test_onnx_export_parity(tmp_path: Path) -> None:
    import numpy as np

    fcols = [f"f{i}" for i in range(6)]
    lookback = 16
    cfg = {
        "model_name": "tcn",
        "lookback": lookback,
        "quantiles": [0.1, 0.5, 0.9],
        "feature_cols": fcols,
        "ticker_to_id": {"SPY": 1, "QQQ": 2},
        "model_cfg": {
            "hidden_channels": 16,
            "num_levels": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_revin": True,
            "ticker_embedding_dim": 4,
            "enforce_monotonic_quantiles": True,
        },
    }
    src = tmp_path / "src_bundle"
    dst = tmp_path / "dst_bundle"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    FoldScaler(fcols).fit(np.random.randn(100, 6)).save(src / "scaler.json")

    model = TCNForecaster(
        num_features=6,
        quantiles=[0.1, 0.5, 0.9],
        hidden_channels=16,
        num_levels=2,
        kernel_size=3,
        dropout=0.0,
        use_revin=True,
        num_tickers=2,
        ticker_embedding_dim=4,
        enforce_monotonic_quantiles=True,
    )
    torch.save(model.state_dict(), src / "best.pt")

    report = export_tcn_bundle_to_onnx(src, dst, benchmark_batch_size=8, benchmark_iters=5)
    assert report.onnx_path.exists()
    assert report.max_abs_diff < 1e-4
