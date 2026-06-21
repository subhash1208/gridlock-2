"""Patrol routing endpoints — optimal multi-zone officer schedule."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.routing import OfficerSchedule, PatrolSlot, ScheduleResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["routing"])

# ---------------------------------------------------------------------------
# Graceful service import — allows the API to start before ML services ready
# ---------------------------------------------------------------------------
try:
    from src.data.loader import get_violations_df
    from src.services.routing_service import RoutingService

    _routing_service: RoutingService | None = RoutingService(get_violations_df())
except Exception as _exc:
    logger.warning(
        "RoutingService not available — routing endpoints will return stubs: %s", _exc
    )
    _routing_service = None  # type: ignore[assignment]


def _get_service() -> RoutingService | None:
    """Return the routing service instance (may be None during startup).

    Returns:
        RoutingService if available, else None.
    """
    return _routing_service


@router.get(
    "/routing/schedule",
    response_model=ScheduleResponse,
    summary="Generate optimal patrol schedule for a shift",
    description=(
        "Returns a greedy-optimised patrol schedule assigning officers to "
        "high-violation zones across time slots.  Officers avoid revisiting "
        "zones already covered to maximise spatial coverage."
    ),
)
async def get_patrol_schedule(
    n_officers: int = Query(
        default=5, ge=1, le=50, description="Number of patrol officers"
    ),
    shift_start: int = Query(
        default=8, ge=0, le=23, description="Shift start hour (0–23)"
    ),
    shift_hours: int = Query(
        default=8, ge=1, le=24, description="Total shift duration in hours"
    ),
    service: RoutingService | None = Depends(_get_service),
) -> ScheduleResponse:
    """Compute and return the optimal patrol schedule for the given parameters.

    Args:
        n_officers: Number of officers to schedule.
        shift_start: Hour the shift begins.
        shift_hours: Total hours in the shift.
        service: Injected routing service (may be stub).

    Returns:
        ScheduleResponse containing per-officer schedules, coverage percentage,
        and aggregate expected savings.

    Raises:
        HTTPException: 503 if service is not yet initialised; 500 on internal
            computation error.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Routing service is initialising — please retry in a few seconds.",
        )

    try:
        result = service.get_schedule(
            n_officers=n_officers,
            shift_start=shift_start,
            shift_hours=shift_hours,
        )
    except Exception:
        logger.exception("Patrol schedule computation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Patrol schedule computation unavailable — please try again later.",
        )

    officers = [
        OfficerSchedule(
            officer_id=o["officer_id"],
            schedule=[PatrolSlot(**s) for s in o["schedule"]],
        )
        for o in result["officers"]
    ]

    return ScheduleResponse(
        officers=officers,
        coverage_pct=float(result["coverage_pct"]),
        total_savings_inr=int(result["total_savings_inr"]),
    )
