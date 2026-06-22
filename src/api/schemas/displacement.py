"""Pydantic models for the enforcement displacement simulation endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SpilloverZone(BaseModel):
    """A neighbouring zone receiving displaced violations."""

    zone: str = Field(..., description="Neighbouring zone name")
    increase_pct: float = Field(..., description="Percentage increase in that zone's violations")
    additional_violations: int = Field(..., ge=0, description="Extra violations displaced to this zone")
    distance_km: float = Field(..., ge=0.0, description="Distance from target zone in km")


class DisplacementRequest(BaseModel):
    """Request body for displacement simulation."""

    zone: str = Field(..., description="Zone to simulate enforcement in")
    reduction_pct: float | None = Field(None, ge=10, le=90, description="Expected violation reduction percentage (10–90)")
    enforcement_increase_pct: float | None = Field(None, description="Frontend-compatible percentage")


class DisplacementResponse(BaseModel):
    """Response from the displacement simulation.

    Returned by ``POST /api/v1/congestion/simulate-displacement``.
    """

    target_zone: str = Field(..., description="Zone where enforcement was simulated")
    reduction_pct: float = Field(..., description="Input reduction percentage")
    target_violations_reduced: int = Field(..., ge=0, description="Violations reduced in target zone")
    displaced_to: list[SpilloverZone] = Field(default_factory=list, description="Spillover distribution")
    net_city_reduction_pct: float = Field(..., description="Net city-wide reduction after displacement")
    deterred_count: int = Field(..., ge=0, description="Violations permanently deterred (not displaced)")
    recommendation: str = Field(..., description="Actionable recommendation text")

    # Frontend-compatible fields
    source_zone: str = ""
    displacement_targets: list[SpilloverZone] = []
    total_displacement_pct: float = 0.0
