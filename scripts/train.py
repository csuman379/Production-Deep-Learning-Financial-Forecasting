#!/usr/bin/env python3
"""Run purged walk-forward training for any baseline (zero, ridge, lgbm) or PyTorch model (tcn)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from fin_forecast.data.storage import load_dataframe
from fin_forecast.models.registry import SUPPORTED_MODELS
from fin_forecast.training.walk_forward import run_walk_forward
from fin_forecast.utils.config import (
    load_base_config,
    load_features_config,
    load_walk_forward_config,
    load_yaml,
)
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model", type=str, required=True, choices=sorted(SUPPORTED_MODELS))
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume first fold from last.pt")
    parser.add_argument("--fast-dev-run", action="store_true", help="1 fold, <=2 epochs smoke test.")
    parser.add_argument("--preds-ext", type=str, default="parquet", choices=["parquet", "csv"])
    args = parser.parse_args()

    setup_logging()
    base_cfg = load_base_config(args.config)
    feat_cfg = load_features_config(base_cfg.features_config)
    wf_cfg = load_walk_forward_config(base_cfg.walk_forward_config)

    default_model_cfg = Path(f"configs/models/{args.model}.yaml")
    model_cfg_path = args.model_config or (default_model_cfg if default_model_cfg.exists() else None)
    model_cfg = load_yaml(model_cfg_path) if model_cfg_path is not None else {}

    manifest = json.loads(base_cfg.paths.features_manifest.read_text(encoding="utf-8"))
    feature_cols: list[str] = list(manifest["feature_cols"])
    df = load_dataframe(base_cfg.paths.features_data)

    preds_path = base_cfg.paths.predictions_dir / f"{args.model}_oof.{args.preds_ext}"
    _, agg_metrics = run_walk_forward(
        df=df,
        feature_cols=feature_cols,
        model_name=args.model,
        base_cfg=base_cfg,
        wf_cfg=wf_cfg,
        model_cfg=model_cfg,
        output_models_dir=base_cfg.paths.models_dir,
        output_preds_path=preds_path,
        runs_dir=base_cfg.paths.runs_dir,
        resume_from=args.resume_from,
        fast_dev_run=args.fast_dev_run,
        winsor_quantile=feat_cfg.winsor_quantile,
    )
    logger.info("[%s] Aggregate OOS metrics: %s", args.model, json.dumps({k: round(v, 5) for k, v in agg_metrics.items()}))


if __name__ == "__main__":
    main()
