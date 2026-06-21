"""Pydantic models for near-real-time alert endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class AlertItem(BaseModel):
    """A single congestion alert triggered by a threshold breach."""

    zone: str = Field(..., description="Police station / zone where alert originated")
    count: int = Field(..., description="Violation count in the alert window", ge=0)
    severity: float = Field(..., description="Weighted severity score [0.0–1.0]", ge=0.0, le=1.0)
    timestamp: datetime = Field(..., description="UTC timestamp when alert was raised")
    priority: str = Field(
        ...,
        description="Alert priority tier: HIGH | MEDIUM | LOW",
        pattern="^(HIGH|MEDIUM|LOW)$",
    )


class AlertResponse(BaseModel):
    """Response envelope containing all active alerts for a time window."""

    alerts: list[AlertItem] = Field(default_factory=list)
    window_start: datetime = Field(..., description="Start of the monitoring window (UTC)")
    window_end: datetime = Field(..., description="End of the monitoring window (UTC)")
