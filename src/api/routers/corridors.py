"""Congestion corridor detection endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.corridors import Corridor, CorridorResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["corridors"])

# ---------------------------------------------------------------------------
# Graceful service import — allows the API to start before ML services ready
# ---------------------------------------------------------------------------
try:
    from src.data.loader import get_violations_df
    from src.services.corridor_service import CorridorService

    _corridor_service: CorridorService | None = CorridorService(get_violations_df())
except Exception as _exc:
    logger.warning(
        "CorridorService not available — corridor endpoints will return stubs: %s", _exc
    )
    _corridor_service = None  # type: ignore[assignment]


def _get_service() -> CorridorService | None:
    """Return the corridor service instance (may be None during startup).

    Returns:
        CorridorService if available, else None.
    """
    return _corridor_service


@router.get(
    "/corridors",
    response_model=CorridorResponse,
    summary="Detect top congestion corridors",
    description=(
        "Returns the top congestion corridors detected by proximity graph "
        "analysis on violation hotspots.  Corridors represent chains of "
        "adjacent high-violation zones that collectively create arterial "
        "congestion."
    ),
)
async def get_corridors(
    top_n: int = Query(
        default=5, ge=1, le=50, description="Maximum number of corridors to return"
    ),
    max_distance_km: float = Query(
        default=2.0,
        ge=0.1,
        le=10.0,
        description="Maximum Haversine distance (km) to link two adjacent zones",
    ),
    service: CorridorService | None = Depends(_get_service),
) -> CorridorResponse:
    """Detect and return congestion corridors.

    Args:
        top_n: Maximum number of corridors to return.
        max_distance_km: Maximum inter-zone distance to form a graph edge.
        service: Injected corridor service (may be stub).

    Returns:
        CorridorResponse with ranked corridors and total count.

    Raises:
        HTTPException: 503 if service is not yet initialised; 500 on
            internal computation error.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Corridor service is initialising — please retry in a few seconds.",
        )

    try:
        raw_corridors = service.get_corridors(top_n=top_n, max_distance_km=max_distance_km)
    except Exception:
        logger.exception("Corridor detection failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Corridor detection unavailable — please try again later.",
        )

    corridors = [
        Corridor(
            corridor_id=c["corridor_id"],
            name=c["name"],
            zones=c["zones"],
            total_violations=c["total_violations"],
            length_km=c["length_km"],
            vehicles_affected_daily=c["vehicles_affected_daily"],
            congestion_cost_daily_inr=c["congestion_cost_daily_inr"],
        )
        for c in raw_corridors
    ]

    return CorridorResponse(corridors=corridors, total=len(corridors))
