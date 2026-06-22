"""API schemas for diffusion endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DiffusionZone(BaseModel):
    """Predicted diffusion dynamics for a single zone."""

    zone: str
    current_violations: int
    predicted_next_week: int
    spread_probability: float


class DiffusionForecastResponse(BaseModel):
    """Response for GET /api/v1/diffusion/forecast."""

    alpha: float
    beta: float
    sigma_m: float
    skill_pct: float
    skill_pct_test: float
    direction_accuracy_pct: float
    zones: list[DiffusionZone] = []


class CoveragePoint(BaseModel):
    """One point on the diminishing-returns coverage curve."""

    k: int = Field(..., description="Number of patrol units")
    cumulative_impact: float
    marginal_impact: float
    coverage_pct: float | None = None


class CoverageGap(BaseModel):
    """Patrol coverage gap zone information."""

    zone: str
    spillover_risk: float
    nearest_patrol_km: float
    recommended_action: str


class CoverageCurveResponse(BaseModel):
    """Response for GET /api/v1/diffusion/coverage."""

    curve: list[CoveragePoint]
    recommended_k: int
    total_impact: float
    coverage_at_recommended: float
    chosen_zones: list[int]
    gaps: list[CoverageGap] = []
