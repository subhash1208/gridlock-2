"""API schemas for anomaly endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AnomalousZone(BaseModel):
    """A single anomalous zone record."""

    police_station: str
    violation_count: int
    anomaly_score: float
    is_anomaly: bool

    # Frontend-compatible fields
    zone: str
    expected_count: float
    actual_count: int
    z_score: float
    anomaly_type: str


class AnomalousZonesResponse(BaseModel):
    """Response for GET /api/v1/anomaly/zones."""

    zones: list[AnomalousZone]
    total_zones: int
    anomaly_count: int


class ZoneComparison(BaseModel):
    """Per-zone comparison for ASTRAM correlation."""

    zone: str
    violations: int
    incidents: int


class CorrelationRow(BaseModel):
    """Per-zone correlation info expected by AstramCorrelation frontend component."""

    zone: str
    correlation: float
    p_value: float
    event_count: int


class AstramCorrelationResponse(BaseModel):
    """Response for GET /api/v1/anomaly/astram."""

    pearson_r: float = Field(..., ge=-1.0, le=1.0)
    p_value: float = Field(..., ge=0.0, le=1.0)
    n_zones: int
    interpretation: str
    zone_comparison: list[ZoneComparison]
    correlations: list[CorrelationRow] = []
