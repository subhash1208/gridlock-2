"""Pydantic models for the hotspot analysis endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HotspotResponse(BaseModel):
    """Single parking violation hotspot cluster."""

    cluster_id: int = Field(..., description="HDBSCAN cluster identifier")
    lat: float = Field(..., description="Cluster centroid latitude (WGS84)", ge=12.8, le=13.2)
    lon: float = Field(..., description="Cluster centroid longitude (WGS84)", ge=77.4, le=77.8)
    violation_count: int = Field(..., description="Total violations in cluster", ge=0)
    severity: float = Field(..., description="Weighted severity score [0.0–1.0]", ge=0.0, le=1.0)
    zone: str = Field(..., description="Police station jurisdiction name")
    h3_cell: str = Field(..., description="H3 cell index at resolution 9")


class HotspotListResponse(BaseModel):
    """Paginated list of hotspot clusters."""

    hotspots: list[HotspotResponse] = Field(default_factory=list)
    total: int = Field(..., description="Total number of hotspot clusters", ge=0)


class HotspotDetailResponse(HotspotResponse):
    """Enriched hotspot with drill-down analytics."""

    vehicle_types: dict[str, int] = Field(default_factory=dict, description="Vehicle type breakdown")
    peak_hours: list[int] = Field(default_factory=list, description="Top peak hours")
    top_violations: list[str] = Field(default_factory=list, description="Most common violation types")


class HotspotQueryParams(BaseModel):
    """Query parameters for hotspot list filtering."""

    zone: str | None = Field(default=None, description="Filter by police station zone name")
    min_count: int = Field(default=5, ge=1, description="Minimum violation count threshold")
