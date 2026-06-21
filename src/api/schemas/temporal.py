"""Pydantic models for temporal pattern analysis endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HeatmapCell(BaseModel):
    """A single cell in the hour-of-day × day-of-week violation heatmap."""

    hour: int = Field(..., description="Hour of day [0–23]", ge=0, le=23)
    day_of_week: int = Field(..., description="ISO day of week [1=Mon … 7=Sun]", ge=1, le=7)
    count: int = Field(..., description="Violation count for this cell", ge=0)


class HeatmapResponse(BaseModel):
    """Heatmap data matrix optionally filtered by zone."""

    data: list[HeatmapCell] = Field(default_factory=list)
    zone: str | None = Field(default=None, description="Zone filter applied, or null for city-wide")


class TrendPoint(BaseModel):
    """A single point on the daily violation trend line."""

    date: str = Field(..., description="Date in YYYY-MM-DD format")
    count: int = Field(..., description="Total violation count for that date", ge=0)


class TemporalResponse(BaseModel):
    """Comprehensive temporal analytics response."""

    heatmap: list[HeatmapCell] = Field(
        default_factory=list,
        description="Hour × day-of-week violation counts",
    )
    trend: list[TrendPoint] = Field(
        default_factory=list,
        description="Daily violation trend over the requested period",
    )
    peak_hours: list[int] = Field(
        default_factory=list,
        description="Top-5 hours by total violation volume",
    )
