"""Pydantic models for officer deployment recommendation endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DeploymentRecommendation(BaseModel):
    """A single officer deployment recommendation for a zone."""

    zone: str = Field(..., description="Target police station zone")
    deploy_time: str = Field(
        ...,
        description="Recommended deployment start time, e.g. '08:00–10:00'",
    )
    expected_violations: int = Field(
        ...,
        description="Predicted violation count during the deployment window",
        ge=0,
    )
    priority_score: float = Field(
        ...,
        description="Composite priority score combining severity and volume [0.0–1.0]",
        ge=0.0,
        le=1.0,
    )
    officer_count: int = Field(
        ...,
        description="Recommended number of officers to deploy",
        ge=1,
    )
    rationale: str = Field(..., description="Human-readable reasoning for this recommendation")


class DeploymentResponse(BaseModel):
    """Response envelope for deployment recommendations."""

    recommendations: list[DeploymentRecommendation] = Field(default_factory=list)
    generated_at: datetime = Field(..., description="UTC timestamp when recommendations were generated")
