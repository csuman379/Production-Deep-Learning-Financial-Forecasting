"""Lightweight local JSON/CSV experiment tracker with optional MLflow upgrade."""

from __future__ import annotations

import contextlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fin_forecast.utils.seed import config_hash, get_git_sha

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Logs params, metrics, and provenance locally; mirrors to MLflow when configured."""

    def __init__(self, run_name: str, runs_dir: Path, config: dict[str, Any]) -> None:
        self.run_name = run_name
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = runs_dir / f"{ts}_{run_name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.provenance: dict[str, Any] = {
            "run_name": run_name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "config_hash": config_hash(config),
            "config": config,
            "metrics": {},
        }
        self._mlflow = None
        uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        if uri:
            try:
                import mlflow

                mlflow.set_tracking_uri(uri)
                mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "fin-ts-forecasting"))
                mlflow.start_run(run_name=run_name)
                mlflow.log_param("git_sha", self.provenance["git_sha"])
                mlflow.log_param("config_hash", self.provenance["config_hash"])
                self._mlflow = mlflow
            except Exception as exc:
                logger.warning("MLflow unavailable (%s); falling back to local run log.", exc)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        if step is None:
            self.provenance["metrics"].update(clean)
        else:
            self.provenance.setdefault("history", []).append({"step": step, **clean})
        if self._mlflow is not None:
            with contextlib.suppress(Exception):
                self._mlflow.log_metrics(clean, step=step)

    def close(self) -> Path:
        self.provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
        out_path = self.run_dir / "run_summary.json"
        out_path.write_text(json.dumps(self.provenance, indent=2, default=str), encoding="utf-8")
        if self._mlflow is not None:
            with contextlib.suppress(Exception):
                self._mlflow.end_run()
        return out_path
