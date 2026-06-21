"""Pydantic models for the causal enforcement effectiveness endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EnforcementEvent(BaseModel):
    """A detected enforcement event with causal effect estimate."""

    zone: str = Field(..., description="Zone where enforcement occurred")
    intervention_week: int = Field(..., description="Week number of the intervention")
    effect_pct: float = Field(..., description="Estimated causal effect as percentage (negative = reduction)")
    p_value: float | None = Field(None, description="Statistical p-value (None if DiD not available)")
    confidence: str = Field(..., description="HIGH, MEDIUM, or LOW")
    control_zone: str | None = Field(None, description="Control zone used for DiD comparison")
    interpretation: str = Field(..., description="Human-readable explanation of the causal finding")


class CausalResponse(BaseModel):
    """Response for the causal effectiveness endpoint.

    Returned by ``GET /api/v1/causal/effectiveness``.
    """

    enforcement_events: list[EnforcementEvent] = Field(
        default_factory=list, description="Detected enforcement events with causal estimates"
    )
