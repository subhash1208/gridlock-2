"""Pydantic models for the patrol routing endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PatrolSlot(BaseModel):
    """A single time slot within an officer's patrol schedule."""

    zone: str = Field(..., description="Police station zone assigned for this slot")
    start_hour: int = Field(..., description="Slot start hour (0–23)", ge=0, le=23)
    end_hour: int = Field(..., description="Slot end hour (1–24)", ge=1, le=24)
    expected_savings_inr: int = Field(
        ...,
        description="Estimated fine-revenue savings from enforcement (INR)",
        ge=0,
    )


class OfficerSchedule(BaseModel):
    """Patrol schedule for a single officer across all time slots."""

    officer_id: int = Field(..., description="Officer identifier (1-based)", ge=1)
    schedule: list[PatrolSlot] = Field(
        default_factory=list,
        description="Ordered list of patrol slot assignments",
    )


class ScheduleResponse(BaseModel):
    """Full patrol schedule response for a shift.

    Returned by ``GET /api/v1/routing/schedule``.
    """

    officers: list[OfficerSchedule] = Field(
        default_factory=list,
        description="Per-officer patrol schedules",
    )
    coverage_pct: float = Field(
        ...,
        description="Percentage of total zones covered by at least one officer",
        ge=0.0,
        le=100.0,
    )
    total_savings_inr: int = Field(
        ...,
        description="Aggregate expected fine savings across all officers (INR)",
        ge=0,
    )


class OsrmRouteResponse(BaseModel):
    """Response for GET /api/v1/routing/osrm."""

    geojson: dict = Field(..., description="GeoJSON LineString of the route")
    total_distance_km: float = Field(..., ge=0.0)
    total_duration_min: float = Field(..., ge=0.0)
    zones_resolved: list[str] = Field(..., description="Zones successfully resolved to centroids")
