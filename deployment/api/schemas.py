"""Pydantic request/response contracts for the forecasting FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class ReadyResponse(BaseModel):
    ready: bool
    backend: str | None = None
    model_name: str | None = None
    lookback: int | None = None
    num_features: int | None = None


class PredictionItem(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=32)
    features: list[list[float]] = Field(..., description="Raw unscaled window of shape (lookback, num_features).")


class PredictBatchRequest(BaseModel):
    items: list[PredictionItem] = Field(..., min_length=1)


class PredictionResultItem(BaseModel):
    ticker: str
    quantiles: dict[str, float]
    signal: float


class PredictBatchResponse(BaseModel):
    backend: str
    model_name: str
    inference_ms: float
    predictions: list[PredictionResultItem]
