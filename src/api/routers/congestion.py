"""Congestion analysis endpoints — road capacity model + what-if simulation."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, status

from src.api.schemas.congestion import (
    CongestionSummary,
    SimulationRequest,
    SimulationResponse,
    ZoneCongestion,
)
from src.api.schemas.displacement import DisplacementRequest, DisplacementResponse
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["congestion"])

def _get_service():
    return get_context().congestion_service


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/congestion/zones",
    response_model=list[ZoneCongestion],
    summary="List all zones with congestion metrics",
    description=(
        "Returns each police station zone with road capacity analysis, "
        "lane blockage estimation, and economic cost of congestion."
    ),
)
async def list_zone_congestion() -> list[ZoneCongestion]:
    """Return all zones ranked by congestion severity.

    Returns:
        List of ZoneCongestion ordered by congestion_ratio descending.
    """
    svc = _get_service()
    if svc is None:
        return []
    try:
        results = await asyncio.to_thread(svc.compute_all_zones)
        return results  # type: ignore[return-value]
    except Exception:
        logger.exception("Failed to compute zone congestion")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Congestion analysis unavailable.",
        )


@router.get(
    "/congestion/summary",
    response_model=CongestionSummary,
    summary="City-wide congestion summary",
)
async def get_congestion_summary() -> CongestionSummary:
    """Return aggregate congestion metrics across all zones.

    Returns:
        CongestionSummary with totals and worst 5 zones.
    """
    svc = _get_service()
    if svc is None:
        return CongestionSummary(
            total_vehicle_hours_lost=0,
            total_economic_cost_daily_inr=0,
            zones_analyzed=0,
            worst_zones=[],
        )
    try:
        summary = await asyncio.to_thread(svc.get_city_summary)
        return summary  # type: ignore[return-value]
    except Exception:
        logger.exception("Failed to compute congestion summary")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Congestion summary unavailable.",
        )


@router.post(
    "/congestion/simulate",
    response_model=SimulationResponse,
    summary="What-if enforcement simulation",
    description=(
        "Simulate the effect of reducing violations in a zone by a given "
        "percentage. Returns before/after congestion metrics and savings."
    ),
)
async def simulate_enforcement(request: SimulationRequest) -> SimulationResponse:
    """Run a what-if simulation for enforcement deployment.

    Args:
        request: Zone name and reduction percentage.

    Returns:
        Before/after congestion comparison with estimated savings.
    """
    svc = _get_service()
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Congestion service not ready.",
        )
    try:
        result = await asyncio.to_thread(
            svc.simulate_enforcement,
            request.zone,
            request.reduction_pct,
        )
        if isinstance(result, dict) and "error" in result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result["error"],
            )
        return result  # type: ignore[return-value]
    except HTTPException:
        raise
    except Exception:
        logger.exception("Simulation failed for zone=%s", request.zone)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Simulation failed.",
        )


@router.post(
    "/congestion/simulate-displacement",
    response_model=DisplacementResponse,
    summary="Enforcement simulation with spatial displacement modelling",
    description=(
        "Simulate enforcement in a target zone and model where displaced "
        "violations flow to adjacent zones. Applies a deterrence factor "
        "(30%) so only 70% of reduced violations are redistributed. "
        "Returns spillover predictions ranked by absorption volume."
    ),
)
async def simulate_displacement(request: DisplacementRequest) -> DisplacementResponse:
    """Simulate enforcement with spatial displacement modelling.

    Builds a zone-adjacency graph from all police-station centroids and
    predicts spillover into neighbouring zones using inverse-square-distance
    weighting scaled by each neighbour's capacity.

    Args:
        request: Target zone and expected reduction percentage.

    Returns:
        DisplacementResponse with spillover breakdown, net city reduction,
        deterred count, and an actionable recommendation.
    """
    svc = _get_service()
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Congestion service not ready.",
        )
    try:
        val = request.reduction_pct or request.enforcement_increase_pct or 50.0
        val = max(10.0, min(90.0, val))

        result = await asyncio.to_thread(
            svc.simulate_with_displacement,
            request.zone,
            val,
        )
        
        response = DisplacementResponse(**result)
        response.source_zone = response.target_zone
        response.displacement_targets = response.displaced_to
        if response.target_violations_reduced > 0:
            pct_displaced = (1.0 - response.deterred_count / response.target_violations_reduced) * 100.0
        else:
            pct_displaced = 70.0
        response.total_displacement_pct = round(pct_displaced, 2)
        
        return response
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception:
        logger.exception(
            "Displacement simulation failed for zone=%s", request.zone
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Displacement simulation failed.",
        )
