"""Pydantic models for congestion analysis endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ZoneCongestion(BaseModel):
    """Congestion metrics for a single police-station zone."""

    zone: str = Field(..., description="Police station jurisdiction name")
    violation_count: int = Field(..., ge=0)
    road_type: str = Field(..., description="Classified road type: arterial/secondary/residential/service")
    lanes: int = Field(default=2, ge=1)
    congestion_ratio: float = Field(..., ge=0, le=1, description="violations / (capacity × hours)")
    lane_blockage_pct: float = Field(..., ge=0, description="Estimated % of road blocked")
    vehicles_delayed_per_hour: int = Field(..., ge=0)
    avg_delay_minutes: float = Field(..., ge=0)
    economic_cost_daily_inr: float = Field(..., ge=0, description="Daily congestion cost in ₹")
    congestion_rank: int = Field(..., ge=1)


class CongestionSummary(BaseModel):
    """City-wide congestion summary."""

    total_vehicle_hours_lost: float = Field(..., ge=0)
    total_economic_cost_daily_inr: float = Field(..., ge=0)
    zones_analyzed: int = Field(..., ge=0)
    worst_zones: list[ZoneCongestion] = Field(default_factory=list)
    vehicle_hours_saved_potential: float = Field(default=0.0, ge=0)
    co2_idle_daily_kg: float = Field(default=0.0, ge=0)
    co2_saved_potential_kg: float = Field(default=0.0, ge=0)
    unnamed_blind_spot_pct: float = Field(default=0.0, ge=0)
    critical_zones: int = Field(default=0, ge=0)
    high_zones: int = Field(default=0, ge=0)


class SimulationRequest(BaseModel):
    """Request body for what-if enforcement simulation."""

    zone: str = Field(..., description="Police station zone name")
    reduction_pct: float = Field(..., ge=0, le=100, description="Enforcement reduction percentage")


class RecoveryMetrics(BaseModel):
    """Quantified recovery from enforcement intervention."""

    capacity_recovered_vph: float = Field(
        ..., ge=0,
        description="Road capacity recovered in vehicles/hour after enforcement",
    )
    congestion_ratio_reduction: float = Field(
        ..., ge=0,
        description="Absolute reduction in congestion ratio (before - after)",
    )
    blockage_reduction_pct: float = Field(
        ..., ge=0,
        description="Reduction in lane blockage percentage points",
    )
    delay_reduction_minutes: float = Field(
        ..., ge=0,
        description="Per-vehicle delay reduction in minutes",
    )


class SimulationResponse(BaseModel):
    """Response from enforcement simulation with explicit before/after/recovery."""

    zone: str
    reduction_pct: float
    before: ZoneCongestion
    after: ZoneCongestion
    recovery: RecoveryMetrics
    vehicles_saved_daily: int = Field(..., ge=0)
    hours_saved_daily: float = Field(..., ge=0)
    cost_saved_daily_inr: float = Field(..., ge=0)
