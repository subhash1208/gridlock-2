"""Pydantic models for the repeat offender endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OffenderProfile(BaseModel):
    """Profile of a single repeat offender."""

    vehicle_id: str = Field(..., description="Vehicle registration number")
    violation_count: int = Field(..., ge=1, description="Total violations by this vehicle")
    zones: list[str] = Field(default_factory=list, description="Distinct zones visited")
    pattern: str = Field(..., description="Spatial pattern: fixed_location, commuter, or city_wide")
    primary_zone: str = Field(..., description="Most frequent zone")


class OffenderSummary(BaseModel):
    """Aggregate statistics about repeat offenders."""

    total_repeat_offenders: int = Field(..., ge=0, description="Count of repeat offenders")
    violations_by_repeaters: int = Field(default=0, ge=0, description="Sum of their violations")
    violations_by_repeaters_pct: float = Field(..., ge=0.0, description="Percentage of total violations")
    avg_violations_per_offender: float = Field(default=0.0, ge=0.0, description="Mean violations per offender")
    insight: str = Field(..., description="Human-readable summary insight")


class OffenderResponse(BaseModel):
    """Response for the offender endpoint.

    Returned by ``GET /api/v1/offenders/top``.
    """

    summary: OffenderSummary
    top_offenders: list[OffenderProfile] = Field(default_factory=list, description="Top repeat offenders")
