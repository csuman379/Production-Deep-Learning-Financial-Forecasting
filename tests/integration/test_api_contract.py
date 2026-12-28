"""FastAPI serving contract tests."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from deployment.api.app import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.mark.integration
def test_api_health_and_unloaded_ready(tmp_path) -> None:
    app = create_app(bundle_dir=tmp_path / "missing_bundle")
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = client.get("/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["ready"] is False
