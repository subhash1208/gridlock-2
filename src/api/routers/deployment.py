"""Officer deployment recommendation endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.deployment import DeploymentResponse
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["deployment"])

def _get_service():
    return get_context().deployment_service


@router.get(
    "/deployment/recommendations",
    response_model=DeploymentResponse,
    summary="Officer deployment recommendations",
    description=(
        "Returns ranked deployment recommendations for the current time slot, "
        "combining predicted violation volume, severity scores, and rush-hour patterns."
    ),
)
async def get_deployment_recommendations(
    top_n: int = Query(default=5, ge=1, le=20, description="Number of zones to recommend"),
    service: DeploymentService | None = Depends(_get_service),
) -> DeploymentResponse:
    """Return prioritised officer deployment recommendations.

    Args:
        top_n: Number of zone recommendations to include.
        service: Injected deployment service.

    Returns:
        DeploymentResponse with ranked recommendations.
    """
    if service is None:
        return DeploymentResponse(
            recommendations=[],
            generated_at=datetime.now(tz=timezone.utc),
        )

    try:
        recs = service.compute_recommendations(top_n=top_n)
        from src.api.schemas.deployment import DeploymentRecommendation
        items = [
                    DeploymentRecommendation(
                        zone=r.zone_name,
                        deploy_time=r.deploy_time,
                        expected_violations=r.expected_violations,
                        priority_score=r.priority_score,
                        officer_count=r.officer_count,
                        rationale=f"CIS {r.cis:.2f} — deploy {r.deploy_time} for {r.expected_reduction} fewer violations",
                    )
                    for r in recs
                ]
        return DeploymentResponse(
            recommendations=items,
            generated_at=datetime.now(tz=timezone.utc),
        )
    except Exception:
        logger.exception("Deployment recommendation generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Deployment recommendations unavailable.",
        )


@router.get(
    "/deployment/beat-sheet",
    summary="Beat sheet export for patrol roll-call",
)
async def get_beat_sheet(
    top_n: int = Query(default=5, ge=1, le=20),
    service: DeploymentService | None = Depends(_get_service),
) -> list[dict]:
    """Return patrol beat sheet as list of dicts.

    Args:
        top_n: Number of zones to include.
        service: Injected deployment service.

    Returns:
        List of row dicts with Patrol, Time, Location, Risk, Violations, Officers, Watch_Plate.
    """
    if service is None:
        return []
    try:
        df = service.generate_beat_sheet(top_n=top_n)
        return df.to_dict(orient="records")
    except Exception:
        logger.exception("Beat sheet generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Beat sheet unavailable.",
        )


@router.get(
    "/deployment/cpsat",
    summary="CP-SAT equity-capped officer dispatch",
)
async def get_cpsat_dispatch(
    n_officers: int = Query(default=10, ge=1, le=200),
    equity_cap: float = Query(default=0.30, ge=0.05, le=1.0),
    service: DeploymentService | None = Depends(_get_service),
) -> list[dict]:
    """Allocate officers across zones with equity cap.

    Args:
        n_officers: Total officers to allocate.
        equity_cap: Max fraction any zone may receive.
        service: Injected deployment service.

    Returns:
        List of CPSATDispatch-shaped dicts: zone, officers, allocation_fraction.
    """
    if service is None:
        return []
    try:
        return service.compute_cpsat_dispatch(n_officers=n_officers, equity_cap=equity_cap)
    except Exception:
        logger.exception("CP-SAT dispatch failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CP-SAT dispatch unavailable.",
        )
