"""Production FastAPI inference server backed by ONNX Runtime / PyTorch inference_mode."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from deployment.api.schemas import (
    HealthResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictionItem,
    PredictionResultItem,
    PredictResponse,
    ReadyResponse,
)
from fin_forecast.inference.predictor import ForecastPredictor
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def _build_result_item(
    ticker: str,
    q_keys: list[str],
    row_values: np.ndarray,
    signal_value: float,
    uncertainty_threshold: float,
) -> PredictionResultItem:
    width = max(0.0, float(row_values[-1] - row_values[0]))
    is_wide = width > uncertainty_threshold
    return PredictionResultItem(
        ticker=ticker,
        quantiles={q_keys[j]: float(row_values[j]) for j in range(len(q_keys))},
        signal=float(signal_value),
        interval_width=round(width, 6),
        low_confidence=is_wide,
        fallback_reason="wide_quantile_interval" if is_wide else None,
    )


def create_app(
    bundle_dir: str | Path | None = None,
    max_batch_size: int | None = None,
    uncertainty_width_threshold: float | None = None,
) -> FastAPI:
    predictor_holder: dict[str, ForecastPredictor | None] = {"predictor": None}
    resolved_dir = Path(bundle_dir or os.getenv("MODEL_BUNDLE_DIR", "artifacts/bundles/tcn_latest"))
    max_batch = max_batch_size if max_batch_size is not None else int(os.getenv("MAX_BATCH_SIZE", "512"))
    width_threshold = (
        uncertainty_width_threshold
        if uncertainty_width_threshold is not None
        else float(os.getenv("UNCERTAINTY_WIDTH_THRESHOLD", "3.0"))
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        setup_logging(os.getenv("LOG_LEVEL", "INFO"), json_format=True)
        if resolved_dir.exists() and (resolved_dir / "config.json").exists():
            try:
                predictor_holder["predictor"] = ForecastPredictor(resolved_dir)
                logger.info(
                    "Loaded model bundle from %s (backend=%s, model=%s)",
                    resolved_dir,
                    predictor_holder["predictor"].backend,
                    predictor_holder["predictor"].model_name,
                )
            except Exception as exc:
                logger.error("Failed to load model bundle at %s: %s", resolved_dir, exc)
        else:
            logger.warning("Model bundle not found at %s; /ready will return 503.", resolved_dir)
        yield

    app = FastAPI(title="Financial Time-Series Forecasting API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Strip raw `input`/`ctx` fields so non-finite floats (NaN/Inf) always serialize cleanly as 422.
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "type": str(err.get("type", "validation_error")),
                "msg": str(err.get("msg", "Invalid request payload.")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    def _run_items(items: list[PredictionItem], response: Response) -> tuple[str, str, float, list[PredictionResultItem]]:
        pred = predictor_holder["predictor"]
        if pred is None:
            raise HTTPException(status_code=503, detail="Model bundle is not loaded.")
        if len(items) > max_batch:
            raise HTTPException(status_code=413, detail=f"Batch exceeds max_batch_size={max_batch}.")

        try:
            arr = np.asarray([item.features for item in items], dtype=np.float32)
            tickers = [item.ticker for item in items]
            out = pred.predict_raw_windows(arr, tickers=tickers)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        response.headers["X-Inference-Ms"] = f"{out.inference_ms:.3f}"
        q_keys = [f"q{int(round(q * 100)):02d}" for q in out.quantiles]
        results = [
            _build_result_item(
                ticker=tickers[i],
                q_keys=q_keys,
                row_values=out.values[i],
                signal_value=float(out.signal[i]),
                uncertainty_threshold=width_threshold,
            )
            for i in range(len(tickers))
        ]
        return out.backend, pred.model_name, round(out.inference_ms, 3), results

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse)
    def ready(response: Response) -> ReadyResponse:
        pred = predictor_holder["predictor"]
        if pred is None:
            response.status_code = 503
            return ReadyResponse(ready=False)
        return ReadyResponse(
            ready=True,
            backend=pred.backend,
            model_name=pred.model_name,
            lookback=pred.lookback,
            num_features=len(pred.feature_cols),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(item: PredictionItem, response: Response) -> PredictResponse:
        backend, model_name, elapsed_ms, results = _run_items([item], response)
        return PredictResponse(
            backend=backend,
            model_name=model_name,
            inference_ms=elapsed_ms,
            prediction=results[0],
        )

    @app.post("/predict_batch", response_model=PredictBatchResponse)
    def predict_batch(req: PredictBatchRequest, response: Response) -> PredictBatchResponse:
        backend, model_name, elapsed_ms, results = _run_items(req.items, response)
        return PredictBatchResponse(
            backend=backend,
            model_name=model_name,
            inference_ms=elapsed_ms,
            predictions=results,
        )

    return app


app = create_app()
