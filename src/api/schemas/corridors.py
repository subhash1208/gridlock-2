"""Pydantic models for the congestion corridor endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Corridor(BaseModel):
    """A single congestion corridor linking multiple high-violation zones."""

    corridor_id: int = Field(..., description="1-based corridor identifier", ge=1)
    name: str = Field(
        ..., description="Human-readable corridor label (e.g. 'Zone A → Zone B Corridor')"
    )
    zones: list[str] = Field(
        ...,
        description="Ordered list of police station zone names forming the corridor",
        min_length=2,
    )
    total_violations: int = Field(
        ..., description="Aggregate violation count across all zones in the corridor", ge=0
    )
    length_km: float = Field(
        ..., description="Sum of inter-zone Haversine edge distances (km)", ge=0.0
    )
    vehicles_affected_daily: int = Field(
        ..., description="Estimated number of vehicles affected daily", ge=0
    )
    congestion_cost_daily_inr: int = Field(
        ..., description="Estimated daily congestion cost in INR", ge=0
    )


class CorridorResponse(BaseModel):
    """Response envelope for the corridor detection endpoint.

    Returned by ``GET /api/v1/corridors``.
    """

    corridors: list[Corridor] = Field(
        default_factory=list,
        description="Top congestion corridors ranked by total violations",
    )
    total: int = Field(
        ..., description="Number of corridors returned", ge=0
    )
