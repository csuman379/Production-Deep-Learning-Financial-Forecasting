"""Pydantic request/response contracts for the forecasting FastAPI service."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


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
    features: list[list[float]] = Field(
        ...,
        min_length=1,
        description="Raw unscaled window of shape (lookback, num_features).",
    )

    @field_validator("ticker")
    @classmethod
    def _clean_ticker(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("ticker must not be blank.")
        return cleaned

    @field_validator("features")
    @classmethod
    def _validate_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        if not v or not v[0]:
            raise ValueError("features matrix must be non-empty.")
        width = len(v[0])
        for row_idx, row in enumerate(v):
            if len(row) != width:
                raise ValueError(
                    f"Ragged features matrix: row 0 has length {width}, row {row_idx} has {len(row)}."
                )
            if any(not math.isfinite(val) for val in row):
                raise ValueError(f"Non-finite value (NaN/Inf) found in features row {row_idx}.")
        return v


class PredictBatchRequest(BaseModel):
    items: list[PredictionItem] = Field(..., min_length=1)


class PredictionResultItem(BaseModel):
    ticker: str
    quantiles: dict[str, float]
    signal: float
    interval_width: float = Field(..., ge=0.0, description="Outer quantile interval (q_high - q_low).")
    low_confidence: bool = Field(
        ...,
        description="True when interval_width exceeds the configured uncertainty threshold.",
    )
    fallback_reason: str | None = None


class PredictResponse(BaseModel):
    backend: str
    model_name: str
    inference_ms: float
    prediction: PredictionResultItem


class PredictBatchResponse(BaseModel):
    backend: str
    model_name: str
    inference_ms: float
    predictions: list[PredictionResultItem]
