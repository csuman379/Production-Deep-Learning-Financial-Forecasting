"""Standalone reproducible PyTorch training entrypoint driven by configs/config.yaml.

Usage:
    python -m fin_forecast.training.train --config configs/config.yaml
    python -m fin_forecast.training.train --config configs/config.yaml --synthetic --epochs 2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path
from typing import Any

from fin_forecast.data.dataset import build_chronological_dataloaders
from fin_forecast.data.ingest import generate_synthetic_ohlcv
from fin_forecast.data.storage import load_dataframe
from fin_forecast.evaluation.metrics import compute_all_forecast_metrics
from fin_forecast.evaluation.plots import plot_training_curves
from fin_forecast.features.pipeline import FeaturePipeline
from fin_forecast.models.registry import build_torch_model
from fin_forecast.training.tracking import ExperimentTracker
from fin_forecast.training.trainer import TorchTrainer
from fin_forecast.utils.config import (
    StandaloneConfig,
    load_features_config,
    load_standalone_config,
)
from fin_forecast.utils.logging import setup_logging
from fin_forecast.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def _resolve_num_workers(cfg: StandaloneConfig) -> int:
    if platform.system().lower().startswith("win"):
        return cfg.training.num_workers_windows
    return cfg.training.num_workers_linux


def _load_or_generate_features(cfg: StandaloneConfig, synthetic: bool) -> tuple[Any, list[str]]:
    if synthetic:
        logger.info(
            "Generating synthetic OHLCV (%d tickers x %d days, seed=%d)...",
            len(cfg.data.synthetic_tickers),
            cfg.data.synthetic_days,
            cfg.seed,
        )
        ohlcv = generate_synthetic_ohlcv(
            tickers=cfg.data.synthetic_tickers,
            n_days=cfg.data.synthetic_days,
            seed=cfg.seed,
            benchmark_ticker=cfg.benchmark_ticker,
        )
        feat_cfg = load_features_config(cfg.paths.features_config)
        res = FeaturePipeline(
            feat_cfg,
            horizon=cfg.horizon,
            benchmark_ticker=cfg.benchmark_ticker,
        ).transform(ohlcv, include_targets=True, exclude_benchmark_target=True)
        return res.frame, res.feature_cols

    manifest = json.loads(cfg.paths.features_manifest.read_text(encoding="utf-8"))
    feature_cols = [str(c) for c in manifest["feature_cols"]]
    df = load_dataframe(cfg.paths.features_data)
    return df, feature_cols


def run_training_from_config(
    cfg: StandaloneConfig,
    synthetic: bool = False,
    resume_from: Path | None = None,
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end deterministic training, checkpointing, and single-pass test evaluation."""
    seed_everything(cfg.seed, deterministic_torch=cfg.deterministic_torch)

    out_dir = output_dir_override or cfg.paths.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = _load_or_generate_features(cfg, synthetic=synthetic)

    import torch

    use_cuda = cfg.training.device == "cuda" or (
        cfg.training.device == "auto" and torch.cuda.is_available()
    )
    loaders = build_chronological_dataloaders(
        df=df,
        feature_cols=feature_cols,
        sequence_length=cfg.sequence_length,
        batch_size=cfg.training.batch_size,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        purge_days=cfg.data.purge_days,
        embargo_days=cfg.data.embargo_days,
        horizon=cfg.horizon,
        winsor_quantile=cfg.data.winsor_quantile,
        seed=cfg.seed,
        num_workers=_resolve_num_workers(cfg),
        pin_memory=use_cuda,
    )
    logger.info(
        "Split windows | train=%d (%s..%s) | val=%d (%s..%s) | test=%d (%s..%s) | features=%d",
        len(loaders.train_windows.x),
        loaders.split.train_start.date(),
        loaders.split.train_end.date(),
        len(loaders.val_windows.x),
        loaders.split.val_start.date(),
        loaders.split.val_end.date(),
        len(loaders.test_windows.x),
        loaders.split.test_start.date(),
        loaders.split.test_end.date(),
        len(loaders.feature_cols),
    )

    model_cfg = cfg.model.model_dump()
    train_cfg = {**model_cfg, **cfg.training.model_dump()}

    model = build_torch_model(
        cfg.model.name,
        num_features=len(loaders.feature_cols),
        quantiles=cfg.quantiles,
        model_cfg=model_cfg,
        num_tickers=len(loaders.ticker_to_id),
    )

    tracker = ExperimentTracker(
        run_name=f"{cfg.model.name}_standalone",
        runs_dir=cfg.paths.runs_dir,
        config=cfg.model_dump(mode="json"),
        tracking_uri=cfg.tracking.tracking_uri or None,
        experiment_name=cfg.tracking.experiment_name,
        enable_mlflow=cfg.tracking.enabled,
    )
    tracker.log_params(
        {
            "seed": cfg.seed,
            "deterministic_torch": cfg.deterministic_torch,
            "sequence_length": cfg.sequence_length,
            "horizon": cfg.horizon,
            "quantiles": cfg.quantiles,
            "n_features": len(loaders.feature_cols),
            "n_train_windows": len(loaders.train_windows.x),
            "n_val_windows": len(loaders.val_windows.x),
            "n_test_windows": len(loaders.test_windows.x),
            "data": cfg.data.model_dump(mode="json"),
            "model": model_cfg,
            "training": cfg.training.model_dump(mode="json"),
        }
    )

    trainer = TorchTrainer(
        model=model,
        quantiles=cfg.quantiles,
        cfg=train_cfg,
        output_dir=out_dir,
        seed=cfg.seed,
    )
    train_res = trainer.fit_dataloaders(
        train_loader=loaders.train_loader,
        val_loader=loaders.val_loader,
        y_val=loaders.val_windows.y,
        resume_from=resume_from,
    )
    for row in train_res.history:
        tracker.log_metrics(
            {
                "train_loss": row["train_loss"],
                "val_pinball": row["val_pinball"],
                "val_rmse": row["val_rmse"],
                "lr": row["lr"],
                "epoch_time_s": row["epoch_time_s"],
            },
            step=int(row["epoch"]),
        )
    tracker.log_metrics(
        {
            "best_val_pinball": train_res.best_val_loss,
            "best_epoch": float(train_res.best_epoch),
        }
    )

    # Single-pass held-out test evaluation using best validation checkpoint
    test_preds = trainer.predict_loader(loaders.test_loader)
    q_cols = [f"q{int(round(q * 100)):02d}" for q in cfg.quantiles]
    test_oof = loaders.test_windows.meta.rename(columns={"target": "y_true"}).copy()
    for i, col in enumerate(q_cols):
        test_oof[col] = test_preds[:, i]
    test_metrics = compute_all_forecast_metrics(
        test_oof, quantiles=cfg.quantiles, horizon=cfg.horizon
    )

    # Save self-contained serving bundle (compatible with ForecastPredictor & ONNX export)
    scaler_path = out_dir / "scaler.json"
    loaders.scaler.save(scaler_path)
    bundle_meta = {
        "model_name": cfg.model.name,
        "lookback": cfg.sequence_length,
        "horizon": cfg.horizon,
        "quantiles": list(cfg.quantiles),
        "feature_cols": loaders.feature_cols,
        "ticker_to_id": loaders.ticker_to_id,
        "model_cfg": model_cfg,
        "best_val_loss": train_res.best_val_loss,
        "best_epoch": train_res.best_epoch,
        "split": {
            "train": [str(loaders.split.train_start.date()), str(loaders.split.train_end.date())],
            "val": [str(loaders.split.val_start.date()), str(loaders.split.val_end.date())],
            "test": [str(loaders.split.test_start.date()), str(loaders.split.test_end.date())],
        },
        "full_config": cfg.model_dump(mode="json"),
    }
    config_path = out_dir / "config.json"
    history_path = out_dir / "history.json"
    metrics_path = out_dir / "test_metrics.json"
    config_path.write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")
    history_path.write_text(json.dumps(train_res.history, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    curve_path = plot_training_curves(train_res.history, out_dir / "training_curves.png")

    tracker.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    for artifact in (train_res.best_checkpoint, scaler_path, config_path, history_path, metrics_path):
        tracker.log_artifact(artifact)
    if curve_path is not None:
        tracker.log_artifact(curve_path, artifact_path="plots")
    summary_path = tracker.close()

    logger.info(
        "Training complete | best_epoch=%d | best_val_pinball=%.5f | test_pinball=%.5f | test_rmse=%.5f | test_rank_ic=%.4f",
        train_res.best_epoch + 1,
        train_res.best_val_loss,
        test_metrics["pinball_loss"],
        test_metrics["rmse"],
        test_metrics["rank_ic_mean"],
    )
    logger.info("Artifacts saved to %s | run summary: %s", out_dir, summary_path)

    return {
        "best_epoch": train_res.best_epoch,
        "best_val_loss": train_res.best_val_loss,
        "best_checkpoint": str(train_res.best_checkpoint),
        "last_checkpoint": str(train_res.last_checkpoint),
        "history": train_res.history,
        "test_metrics": test_metrics,
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic ETF data.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--scheduler", choices=["cosine", "plateau"], default=None)
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume from last.pt.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_standalone_config(args.config)

    train_updates: dict[str, Any] = {}
    if args.epochs is not None:
        train_updates["epochs"] = args.epochs
    if args.batch_size is not None:
        train_updates["batch_size"] = args.batch_size
    if args.lr is not None:
        train_updates["lr"] = args.lr
    if args.device is not None:
        train_updates["device"] = args.device
    if args.scheduler is not None:
        train_updates["scheduler"] = args.scheduler
    if train_updates:
        cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update=train_updates)})

    run_training_from_config(
        cfg=cfg,
        synthetic=args.synthetic,
        resume_from=args.resume_from,
        output_dir_override=args.output_dir,
    )


if __name__ == "__main__":
    main()
