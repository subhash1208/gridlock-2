"""API schemas for audit endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EnforcementGapResponse(BaseModel):
    """A single enforcement gap zone."""

    zone: str
    violation_count: int
    validation_rate: float = Field(..., ge=0.0, le=1.0)
    density: float
    gap_severity: float = Field(..., ge=0.0, le=1.0)


class BlindSpotsResponse(BaseModel):
    """Response for GET /api/v1/audit/blind-spots."""

    gaps: list[EnforcementGapResponse]
    total_gaps: int
