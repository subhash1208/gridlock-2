"""API schemas for scoring endpoints."""

from __future__ import annotations

from pydantic import BaseModel


class RankComparisonRow(BaseModel):
    """A single zone rank comparison row."""

    police_station: str
    violation_count: int
    naive_rank: int
    priority_rank: int
    rank_shift: int
    cis: float


class RankComparisonResponse(BaseModel):
    """Response for GET /api/v1/scoring/rank-comparison."""

    zones: list[RankComparisonRow]
    total_zones: int
