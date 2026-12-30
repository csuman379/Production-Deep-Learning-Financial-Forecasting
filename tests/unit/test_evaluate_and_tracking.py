"""Tests for MLflow-capable tracking, dvc.yaml, calibration, error analysis, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from fin_forecast.training.evaluate import (  # noqa: E402
    compute_confidence_buckets,
    compute_quantile_calibration,
    evaluate_saved_checkpoint,
    extract_top_error_rows,
)
from fin_forecast.training.tracking import ExperimentTracker  # noqa: E402
from fin_forecast.training.train import run_training_from_config  # noqa: E402
from fin_forecast.utils.config import load_standalone_config  # noqa: E402


def test_dvc_yaml_valid_stages() -> None:
    data = yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8"))
    stages = data["stages"]
    for required in ("download_data", "build_features", "train_tcn", "evaluate", "export_onnx"):
        assert required in stages


def test_tracker_logs_params_finite_metrics_and_artifacts(tmp_path: Path) -> None:
    artifact_file = tmp_path / "dummy.txt"
    artifact_file.write_text("ok", encoding="utf-8")

    with ExperimentTracker(
        run_name="unit_test",
        runs_dir=tmp_path / "runs",
        config={"a": {"b": 1}},
        enable_mlflow=False,
    ) as tracker:
        tracker.log_params({"model": {"lr": 1e-3}, "layers": [16, 32]})
        tracker.log_metrics({"loss": 0.25, "nan_metric": float("nan")}, step=0)
        tracker.log_artifact(artifact_file)

    summary = next((tmp_path / "runs").glob("*/run_summary.json"))
    assert summary.exists()
    content = summary.read_text(encoding="utf-8")
    assert "model.lr" in content
    assert "nan_metric" not in content
    assert "dummy.txt" in content


def test_calibration_confidence_and_top_errors() -> None:
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    q_preds = np.column_stack([y - 0.5, y, y + 0.5])
    cal = compute_quantile_calibration(y, q_preds, (0.1, 0.5, 0.9))
    assert cal[0]["empirical"] == 0.0
    assert cal[1]["empirical"] == 1.0

    oof = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=9, freq="B"),
            "ticker": ["QQQ"] * 9,
            "y_true": y,
            "q10": y - np.linspace(0.2, 2.0, 9),
            "q50": y - np.linspace(0.0, 1.0, 9),
            "q90": y + np.linspace(0.2, 2.0, 9),
        }
    )
    buckets = compute_confidence_buckets(oof, ("q10", "q50", "q90"))
    assert len(buckets) == 3

    top3 = extract_top_error_rows(oof, quantiles=(0.1, 0.5, 0.9), top_k=3)
    assert len(top3) == 3
    assert top3["abs_error"].is_monotonic_decreasing


def test_evaluate_checkpoint_and_baseline_comparison(tmp_path: Path) -> None:
    base_cfg = load_standalone_config(Path("configs/config.yaml"))
    cfg = base_cfg.model_copy(
        update={
            "sequence_length": 20,
            "data": base_cfg.data.model_copy(
                update={
                    "synthetic_days": 320,
                    "synthetic_tickers": ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF"],
                }
            ),
            "model": base_cfg.model.model_copy(update={"hidden_channels": 16, "num_levels": 2}),
            "training": base_cfg.training.model_copy(
                update={"epochs": 2, "batch_size": 32, "device": "cpu"}
            ),
            "tracking": base_cfg.tracking.model_copy(update={"enabled": False}),
            "paths": base_cfg.paths.model_copy(update={"runs_dir": tmp_path / "runs"}),
        }
    )
    bundle_dir = tmp_path / "tcn_bundle"
    reports_dir = tmp_path / "reports"
    run_training_from_config(cfg, synthetic=True, output_dir_override=bundle_dir)

    summary = evaluate_saved_checkpoint(
        cfg=cfg,
        bundle_dir=bundle_dir,
        output_dir=reports_dir,
        synthetic=True,
        top_k=10,
        compare_baselines=True,
    )
    assert (reports_dir / "error_analysis_top10.csv").exists()
    assert (reports_dir / "error_analysis_top10.json").exists()
    assert (reports_dir / "baseline_vs_tcn.md").exists()
    assert (reports_dir / "evaluation_summary.json").exists()
    assert len(summary["calibration"]) == 3
    md = (reports_dir / "baseline_vs_tcn.md").read_text(encoding="utf-8")
    assert "`zero`" in md and "`ridge`" in md and "`tcn`" in md
