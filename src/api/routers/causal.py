"""Causal enforcement effectiveness endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.schemas.causal import CausalResponse, EnforcementEvent
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["causal"])

def _get_service():
    return get_context().causal_service


@router.get(
    "/causal/effectiveness",
    response_model=CausalResponse,
    summary="Detect enforcement events and estimate causal effects",
    description=(
        "Uses Difference-in-Differences analysis to estimate the causal "
        "effect of enforcement actions on violation counts."
    ),
)
async def get_effectiveness(
    service: CausalService | None = Depends(_get_service),
) -> CausalResponse:
    """Return detected enforcement events with causal effect estimates.

    Args:
        service: Injected causal service.

    Returns:
        CausalResponse with enforcement events.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Causal service initializing — please retry.",
        )

    try:
        result = service.get_effectiveness()
    except Exception:
        logger.exception("Causal analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Causal analysis unavailable.",
        )

    events = [EnforcementEvent(**e.model_dump()) for e in result.enforcement_events]
    return CausalResponse(enforcement_events=events)
