"""Lightweight local JSON/CSV experiment tracker with optional MLflow integration."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fin_forecast.utils.seed import config_hash, get_git_sha

logger = logging.getLogger(__name__)


def _flatten_params(payload: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested configuration dictionaries into MLflow-safe string parameters."""
    flat: dict[str, str] = {}
    for key, val in payload.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            flat.update(_flatten_params(val, prefix=full_key))
        elif isinstance(val, list):
            flat[full_key] = json.dumps(val, default=str)[:500]
        else:
            flat[full_key] = str(val)[:500]
    return flat


class ExperimentTracker:
    """Logs hyperparameters, metrics, and artifacts locally and mirrors to MLflow when available."""

    def __init__(
        self,
        run_name: str,
        runs_dir: Path,
        config: dict[str, Any],
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        enable_mlflow: bool = True,
    ) -> None:
        self.run_name = run_name
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(runs_dir) / f"{ts}_{run_name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.provenance: dict[str, Any] = {
            "run_name": run_name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "config_hash": config_hash(config),
            "config": config,
            "params": {},
            "metrics": {},
            "artifacts": [],
        }
        self._mlflow: Any = None
        self.mlflow_run_id: str | None = None

        env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        resolved_uri = (tracking_uri or "").strip() or env_uri
        resolved_exp = (
            (experiment_name or "").strip()
            or os.getenv("MLFLOW_EXPERIMENT_NAME", "fin-ts-forecasting").strip()
            or "fin-ts-forecasting"
        )

        if enable_mlflow:
            try:
                import mlflow

                if not resolved_uri:
                    db_path = (Path(runs_dir).resolve().parent / "mlflow.db").as_posix()
                    Path(runs_dir).resolve().parent.mkdir(parents=True, exist_ok=True)
                    resolved_uri = f"sqlite:///{db_path}"

                mlflow.set_tracking_uri(resolved_uri)
                mlflow.set_experiment(resolved_exp)
                active_run = mlflow.start_run(run_name=run_name)
                mlflow.log_params(
                    {
                        "git_sha": self.provenance["git_sha"],
                        "config_hash": self.provenance["config_hash"],
                    }
                )
                self._mlflow = mlflow
                self.mlflow_run_id = active_run.info.run_id
                self.provenance["mlflow_tracking_uri"] = resolved_uri
                self.provenance["mlflow_experiment"] = resolved_exp
                self.provenance["mlflow_run_id"] = self.mlflow_run_id
            except ImportError:
                logger.info("MLflow not installed; using local JSON run log at %s", self.run_dir)
            except Exception as exc:
                logger.warning("MLflow unavailable (%s); falling back to local run log.", exc)

    def log_params(self, params: dict[str, Any]) -> None:
        flat = _flatten_params(params)
        self.provenance["params"].update(flat)
        if self._mlflow is not None:
            items = list(flat.items())
            with contextlib.suppress(Exception):
                for i in range(0, len(items), 100):
                    self._mlflow.log_params(dict(items[i : i + 100]))

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean: dict[str, float] = {}
        for k, v in metrics.items():
            if v is None:
                continue
            fv = float(v)
            if math.isfinite(fv):
                clean[k] = fv
        if not clean:
            return
        if step is None:
            self.provenance["metrics"].update(clean)
        else:
            self.provenance.setdefault("history", []).append({"step": step, **clean})
        if self._mlflow is not None:
            with contextlib.suppress(Exception):
                self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        p = Path(path)
        if not p.exists():
            logger.warning("Skipping missing artifact: %s", p)
            return
        self.provenance["artifacts"].append(str(p))
        if self._mlflow is not None:
            with contextlib.suppress(Exception):
                self._mlflow.log_artifact(str(p), artifact_path=artifact_path)

    def close(self) -> Path:
        self.provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
        out_path = self.run_dir / "run_summary.json"
        out_path.write_text(json.dumps(self.provenance, indent=2, default=str), encoding="utf-8")
        if self._mlflow is not None:
            with contextlib.suppress(Exception):
                self._mlflow.log_artifact(str(out_path))
                self._mlflow.end_run()
        return out_path

    def __enter__(self) -> ExperimentTracker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()
