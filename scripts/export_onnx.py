#!/usr/bin/env python3
"""Export a trained TCN fold bundle to ONNX and verify parity + CPU latency."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fin_forecast.inference.export import export_tcn_bundle_to_onnx
from fin_forecast.utils.config import load_base_config
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Trained TCN fold directory.")
    parser.add_argument("--target-dir", type=Path, default=None, help="Destination serving bundle directory.")
    args = parser.parse_args()

    setup_logging()
    base_cfg = load_base_config(args.config)
    tcn_root = base_cfg.paths.models_dir / "tcn"
    if args.bundle_dir is not None:
        src = args.bundle_dir
    else:
        folds = sorted(tcn_root.glob("fold_*"))
        if not folds:
            raise FileNotFoundError(f"No trained TCN fold bundles found in {tcn_root}")
        src = folds[-1]

    dst = args.target_dir or base_cfg.paths.bundle_dir
    report = export_tcn_bundle_to_onnx(src, dst)
    logger.info("ONNX export complete: %s", report)


if __name__ == "__main__":
    main()
