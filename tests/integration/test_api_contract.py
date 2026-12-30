"""FastAPI serving contract tests covering /health, /ready, /predict, /predict_batch, and 422s."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
torch = pytest.importorskip("torch")

from deployment.api.app import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from fin_forecast.features.scaler import FoldScaler  # noqa: E402
from fin_forecast.models.tcn import TCNForecaster  # noqa: E402


def _create_tiny_tcn_bundle(bundle_dir: Path, lookback: int = 12, n_features: int = 5) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    fcols = [f"f{i}" for i in range(n_features)]
    cfg = {
        "model_name": "tcn",
        "lookback": lookback,
        "quantiles": [0.1, 0.5, 0.9],
        "feature_cols": fcols,
        "ticker_to_id": {"QQQ": 1, "TLT": 2},
        "model_cfg": {
            "hidden_channels": 8,
            "num_levels": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_revin": True,
            "ticker_embedding_dim": 4,
            "enforce_monotonic_quantiles": True,
        },
    }
    (bundle_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    FoldScaler(fcols).fit(np.random.default_rng(0).normal(0.0, 1.0, size=(80, n_features))).save(
        bundle_dir / "scaler.json"
    )
    model = TCNForecaster(
        num_features=n_features,
        quantiles=[0.1, 0.5, 0.9],
        hidden_channels=8,
        num_levels=2,
        kernel_size=3,
        dropout=0.0,
        use_revin=True,
        num_tickers=2,
        ticker_embedding_dim=4,
        enforce_monotonic_quantiles=True,
    )
    torch.save(model.state_dict(), bundle_dir / "best.pt")


@pytest.mark.integration
def test_api_health_and_unloaded_ready(tmp_path: Path) -> None:
    app = create_app(bundle_dir=tmp_path / "missing_bundle")
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = client.get("/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["ready"] is False

        r_pred = client.post("/predict", json={"ticker": "QQQ", "features": [[1.0, 2.0]]})
        assert r_pred.status_code == 503


@pytest.mark.integration
def test_api_predict_uncertainty_fallback_and_validation(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "tcn_bundle"
    _create_tiny_tcn_bundle(bundle_dir, lookback=12, n_features=5)

    # Tight threshold forces low_confidence=True deterministically
    app_strict = create_app(
        bundle_dir=bundle_dir,
        max_batch_size=2,
        uncertainty_width_threshold=0.0,
    )
    valid_window = np.random.default_rng(1).normal(0.0, 1.0, size=(12, 5)).tolist()

    with TestClient(app_strict) as client:
        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True
        assert r_ready.json()["backend"] == "pytorch"

        r_pred = client.post("/predict", json={"ticker": " qqq ", "features": valid_window})
        assert r_pred.status_code == 200
        assert "X-Inference-Ms" in r_pred.headers
        body = r_pred.json()
        assert body["model_name"] == "tcn"
        pred = body["prediction"]
        assert pred["ticker"] == "QQQ"
        assert pred["quantiles"]["q10"] <= pred["quantiles"]["q50"] <= pred["quantiles"]["q90"]
        assert pred["low_confidence"] is True
        assert pred["fallback_reason"] == "wide_quantile_interval"

        # Batch endpoint works & enforces max_batch_size=2
        r_batch = client.post(
            "/predict_batch",
            json={
                "items": [
                    {"ticker": "QQQ", "features": valid_window},
                    {"ticker": "TLT", "features": valid_window},
                ]
            },
        )
        assert r_batch.status_code == 200
        assert len(r_batch.json()["predictions"]) == 2

        r_too_big = client.post(
            "/predict_batch",
            json={"items": [{"ticker": "QQQ", "features": valid_window}] * 3},
        )
        assert r_too_big.status_code == 413

        # Invalid inputs -> 422
        assert client.post("/predict", json={"ticker": "   ", "features": valid_window}).status_code == 422
        assert client.post("/predict", json={"ticker": "QQQ", "features": []}).status_code == 422
        assert client.post("/predict", json={"ticker": "QQQ", "features": [[1.0, 2.0], [1.0]]}).status_code == 422
        assert client.post("/predict", json={"ticker": "QQQ", "features": valid_window[:6]}).status_code == 422
        assert (
            client.post(
                "/predict",
                content='{"ticker":"QQQ","features":[[NaN,0,0,0,0]]}',
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )

    # Wide threshold clears low_confidence fallback
    app_wide = create_app(bundle_dir=bundle_dir, uncertainty_width_threshold=100.0)
    with TestClient(app_wide) as client:
        r_ok = client.post("/predict", json={"ticker": "QQQ", "features": valid_window})
        assert r_ok.status_code == 200
        assert r_ok.json()["prediction"]["low_confidence"] is False
        assert r_ok.json()["prediction"]["fallback_reason"] is None
