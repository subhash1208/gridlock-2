"""Pydantic models for weekly violation forecast endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    """A single point on the weekly violation forecast with confidence bands."""

    week: str = Field(..., description="ISO week string, e.g. '2025-W24'")
    predicted: float = Field(..., description="Predicted violation count", ge=0.0)
    lower: float = Field(..., description="95% confidence interval lower bound", ge=0.0)
    upper: float = Field(..., description="95% confidence interval upper bound", ge=0.0)


class ForecastResponse(BaseModel):
    """Weekly forecast response for a single zone."""

    zone: str = Field(..., description="Zone name the forecast applies to")
    forecast: list[ForecastPoint] = Field(default_factory=list)
    trend: str = Field(
        ...,
        description="Overall trend direction: INCREASING | DECREASING | STABLE",
        pattern="^(INCREASING|DECREASING|STABLE)$",
    )


class EmergingHotspot(BaseModel):
    """A newly emerging hotspot that has not yet peaked."""

    h3_cell: str = Field(..., description="H3 cell index at resolution 9")
    lat: float = Field(..., description="Cell centroid latitude", ge=12.8, le=13.2)
    lon: float = Field(..., description="Cell centroid longitude", ge=77.4, le=77.8)
    trend_pct: float = Field(
        ...,
        description="Week-over-week violation increase percentage",
    )
    current_count: int = Field(..., description="Violation count in the latest period", ge=0)
