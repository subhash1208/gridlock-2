"""Shared Pydantic models used across multiple API endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for the /health endpoint."""

    status: str = Field(..., description="Service health status", examples=["ok"])
    version: str = Field(..., description="Application version", examples=["1.0.0"])
    timestamp: datetime = Field(..., description="Server UTC timestamp")


class ErrorResponse(BaseModel):
    """Standard error response body."""

    detail: str = Field(..., description="Human-readable error description")
    status_code: int = Field(..., description="HTTP status code", ge=100, le=599)


class PaginationParams(BaseModel):
    """Common pagination query parameters."""

    skip: int = Field(default=0, ge=0, description="Number of records to skip")
    limit: int = Field(default=100, ge=1, le=1000, description="Maximum records to return")


class ZoneItem(BaseModel):
    """Single police-station zone summary returned by GET /api/v1/zones."""

    zone: str = Field(..., description="Police station jurisdiction name")
    violation_count: int = Field(..., description="Total violation count for this jurisdiction")
    lat: float = Field(..., description="Geographic centroid latitude of violations in this zone")
    lon: float = Field(..., description="Geographic centroid longitude of violations in this zone")
