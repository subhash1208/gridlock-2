"""Officer deployment recommendation endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.deployment import DeploymentResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["deployment"])

try:
    from src.services.deployment_service import DeploymentService  # type: ignore[import]
    from src.data.loader import get_violations_df  # type: ignore[import]

    _deployment_service: DeploymentService | None = DeploymentService(get_violations_df())
except Exception as _exc:
    logger.warning("DeploymentService not available — deployment endpoints will return stubs: %s", _exc)
    _deployment_service = None  # type: ignore[assignment]


def _get_service() -> DeploymentService | None:
    """Return the deployment service instance.

    Returns:
        DeploymentService if available, else None.
    """
    return _deployment_service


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
                zone=r["zone_name"],
                deploy_time=r["deploy_time"],
                expected_violations=r["expected_violations"],
                priority_score=r["priority_score"],
                officer_count=r["officer_count"],
                rationale=f"CIS {r['cis']:.2f} — deploy {r['deploy_time']} for {r['expected_reduction']} fewer violations",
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
