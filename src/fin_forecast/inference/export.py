"""PyTorch -> ONNX export, numerical parity verification, and CPU latency benchmarking."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fin_forecast.models.registry import build_torch_model

logger = logging.getLogger(__name__)


@dataclass
class ExportReport:
    onnx_path: Path
    max_abs_diff: float
    model_size_mb: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float


def export_tcn_bundle_to_onnx(
    source_bundle_dir: Path,
    target_bundle_dir: Path,
    opset_version: int = 17,
    benchmark_batch_size: int = 25,
    benchmark_iters: int = 50,
    parity_atol: float = 1e-4,
) -> ExportReport:
    """Export a trained TCN fold bundle to ONNX, verify parity, and measure CPU latency."""
    import onnxruntime as ort
    import torch

    src = Path(source_bundle_dir)
    dst = Path(target_bundle_dir)
    dst.mkdir(parents=True, exist_ok=True)

    meta = json.loads((src / "config.json").read_text(encoding="utf-8"))
    num_features = len(meta["feature_cols"])
    lookback = int(meta["lookback"])
    quantiles = meta["quantiles"]
    num_tickers = len(meta.get("ticker_to_id", {}))

    model = build_torch_model(
        meta["model_name"],
        num_features=num_features,
        quantiles=quantiles,
        model_cfg=meta.get("model_cfg", {}),
        num_tickers=num_tickers,
    )
    model.load_state_dict(torch.load(src / "best.pt", map_location="cpu", weights_only=True))
    model.eval()

    dummy_x = torch.randn(4, lookback, num_features, dtype=torch.float32)
    dummy_t = torch.zeros(4, dtype=torch.long)

    onnx_path = dst / "model.onnx"
    torch.onnx.export(
        model,
        (dummy_x, dummy_t),
        str(onnx_path),
        input_names=["features", "ticker_ids"],
        output_names=["quantiles"],
        dynamic_axes={
            "features": {0: "batch"},
            "ticker_ids": {0: "batch"},
            "quantiles": {0: "batch"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )

    # Copy metadata & scaler so target bundle is completely self-contained
    shutil.copy2(src / "config.json", dst / "config.json")
    shutil.copy2(src / "scaler.json", dst / "scaler.json")

    with torch.no_grad():
        pt_out = model(dummy_x, dummy_t).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["quantiles"],
        {"features": dummy_x.numpy(), "ticker_ids": dummy_t.numpy()},
    )[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > parity_atol:
        raise AssertionError(
            f"ONNX parity check failed: max_abs_diff={max_diff:.6e} > atol={parity_atol:.6e}"
        )

    # Latency benchmark on representative universe batch
    bench_x = np.random.randn(benchmark_batch_size, lookback, num_features).astype(np.float32)
    bench_t = np.zeros(benchmark_batch_size, dtype=np.int64)
    for _ in range(10):
        sess.run(["quantiles"], {"features": bench_x, "ticker_ids": bench_t})

    timings_ms = []
    for _ in range(benchmark_iters):
        t0 = time.perf_counter()
        sess.run(["quantiles"], {"features": bench_x, "ticker_ids": bench_t})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    report = ExportReport(
        onnx_path=onnx_path,
        max_abs_diff=max_diff,
        model_size_mb=round(size_mb, 4),
        latency_p50_ms=round(float(np.percentile(timings_ms, 50)), 3),
        latency_p95_ms=round(float(np.percentile(timings_ms, 95)), 3),
        latency_p99_ms=round(float(np.percentile(timings_ms, 99)), 3),
    )
    (dst / "export_report.json").write_text(json.dumps({
        "onnx_path": str(report.onnx_path),
        "max_abs_diff": report.max_abs_diff,
        "model_size_mb": report.model_size_mb,
        "latency_p50_ms": report.latency_p50_ms,
        "latency_p95_ms": report.latency_p95_ms,
        "latency_p99_ms": report.latency_p99_ms,
    }, indent=2), encoding="utf-8")
    logger.info(
        "Exported ONNX to %s | size=%.3f MB | max_diff=%.2e | p99=%.2f ms",
        onnx_path, report.model_size_mb, report.max_abs_diff, report.latency_p99_ms,
    )
    return report
