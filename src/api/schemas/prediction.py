"""Pydantic models for the violation prediction endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ZoneHourPrediction(BaseModel):
    """Predicted violation count for a single zone × hour."""

    zone: str = Field(..., description="Police station zone name")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0–23)")
    predicted_violations: int = Field(..., ge=0, description="Predicted violation count")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence (0–1)")


class ModelMetrics(BaseModel):
    """Validation metrics for the prediction model."""

    rmse: float = Field(..., ge=0.0, description="Root mean squared error on validation set")
    r2: float = Field(..., description="R-squared score on validation set")
    validation_samples: int = Field(default=0, ge=0, description="Number of validation samples")
    best_iteration: int = Field(default=0, ge=0, description="Best boosting iteration")


class PredictionResponse(BaseModel):
    """Response for the prediction endpoint.

    Returned by ``GET /api/v1/prediction/tomorrow``.
    """

    date: str = Field(..., description="Prediction target date description")
    day_of_week: str = Field(..., description="Day of week name")
    predictions: list[ZoneHourPrediction] = Field(default_factory=list, description="Per zone×hour predictions")
    model_metrics: ModelMetrics = Field(..., description="Model validation metrics")
