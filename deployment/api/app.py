"""Production FastAPI inference server backed by ONNX Runtime / ForecastPredictor."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response

from deployment.api.schemas import (
    HealthResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictionResultItem,
    ReadyResponse,
)
from fin_forecast.inference.predictor import ForecastPredictor
from fin_forecast.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def create_app(bundle_dir: str | Path | None = None) -> FastAPI:
    predictor_holder: dict[str, ForecastPredictor | None] = {"predictor": None}
    resolved_dir = Path(bundle_dir or os.getenv("MODEL_BUNDLE_DIR", "artifacts/bundles/tcn_latest"))
    max_batch = int(os.getenv("MAX_BATCH_SIZE", "512"))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        setup_logging(os.getenv("LOG_LEVEL", "INFO"), json_format=True)
        if resolved_dir.exists() and (resolved_dir / "config.json").exists():
            try:
                predictor_holder["predictor"] = ForecastPredictor(resolved_dir)
                logger.info("Loaded model bundle from %s", resolved_dir)
            except Exception as exc:
                logger.error("Failed to load model bundle at %s: %s", resolved_dir, exc)
        else:
            logger.warning("Model bundle not found at %s; /ready will return 503.", resolved_dir)
        yield

    app = FastAPI(title="Financial Time-Series Forecasting API", version="0.1.0", lifespan=lifespan)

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

    @app.post("/predict_batch", response_model=PredictBatchResponse)
    def predict_batch(req: PredictBatchRequest, response: Response) -> PredictBatchResponse:
        pred = predictor_holder["predictor"]
        if pred is None:
            raise HTTPException(status_code=503, detail="Model bundle is not loaded.")
        if len(req.items) > max_batch:
            raise HTTPException(status_code=413, detail=f"Batch exceeds max_batch_size={max_batch}.")

        try:
            arr = np.asarray([item.features for item in req.items], dtype=np.float32)
            tickers = [item.ticker for item in req.items]
            out = pred.predict_raw_windows(arr, tickers=tickers)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        response.headers["X-Inference-Ms"] = f"{out.inference_ms:.3f}"
        q_keys = [f"q{int(round(q * 100)):02d}" for q in out.quantiles]
        results = [
            PredictionResultItem(
                ticker=tickers[i],
                quantiles={q_keys[j]: float(out.values[i, j]) for j in range(len(q_keys))},
                signal=float(out.signal[i]),
            )
            for i in range(len(tickers))
        ]
        return PredictBatchResponse(
            backend=out.backend,
            model_name=pred.model_name,
            inference_ms=round(out.inference_ms, 3),
            predictions=results,
        )

    return app


app = create_app()
