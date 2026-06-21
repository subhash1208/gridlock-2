"""Repeat offender analysis endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.offenders import OffenderProfile, OffenderResponse, OffenderSummary

logger = logging.getLogger(__name__)

router = APIRouter(tags=["offenders"])

try:
    from src.data.loader import get_violations_df
    from src.services.offender_service import OffenderService

    _offender_service: OffenderService | None = OffenderService(get_violations_df())
except Exception as _exc:
    logger.warning("OffenderService not available: %s", _exc)
    _offender_service = None


def _get_service() -> OffenderService | None:
    """Return the offender service instance."""
    return _offender_service


@router.get(
    "/offenders/top",
    response_model=OffenderResponse,
    summary="Get top repeat parking offenders",
    description="Returns vehicles with the most parking violations and their spatial patterns.",
)
async def get_top_offenders(
    min_violations: int = Query(default=5, ge=2, description="Minimum violations to qualify"),
    top_n: int = Query(default=20, ge=1, le=100, description="Number of top offenders to return"),
    service: OffenderService | None = Depends(_get_service),
) -> OffenderResponse:
    """Return top repeat offenders with pattern classification.

    Args:
        min_violations: Minimum violation count threshold.
        top_n: Number of top offenders to return.
        service: Injected offender service.

    Returns:
        OffenderResponse with summary and top offender profiles.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Offender service initializing — please retry.",
        )

    try:
        result = service.get_top_offenders(min_violations=min_violations, top_n=top_n)
    except Exception:
        logger.exception("Offender analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Offender analysis unavailable.",
        )

    summary = OffenderSummary(**result["summary"])
    offenders = [OffenderProfile(**o) for o in result["top_offenders"]]
    return OffenderResponse(summary=summary, top_offenders=offenders)
