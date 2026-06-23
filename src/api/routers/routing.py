"""Patrol routing endpoints — optimal multi-zone officer schedule and OSRM routes."""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.routing import OfficerSchedule, OsrmRouteResponse, PatrolSlot, ScheduleResponse
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["routing"])

def _get_service():
    return get_context().routing_service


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
            officer_id=o.officer_id,
            schedule=[PatrolSlot(**s.model_dump()) for s in o.schedule],
        )
        for o in result.officers
    ]

    return ScheduleResponse(
        officers=officers,
        coverage_pct=float(result.coverage_pct),
        total_savings_inr=int(result.total_savings_inr),
    )


# ---------------------------------------------------------------------------
# OSRM zone-to-zone route endpoint
# ---------------------------------------------------------------------------

_OSRM_BASE = "http://router.project-osrm.org/route/v1/driving"

def _get_zone_centroids() -> dict[str, tuple[float, float]]:
    """Build zone centroids from context df."""
    try:
        vdf = get_context().df
        return (
            vdf.groupby("police_station")[["latitude", "longitude"]]
            .mean()
            .apply(lambda r: (float(r["latitude"]), float(r["longitude"])), axis=1)
            .to_dict()
        )
    except Exception as _ce:
        logger.warning("Zone centroids unavailable for OSRM: %s", _ce)
        return {}


@router.get(
    "/routing/osrm",
    response_model=OsrmRouteResponse,
    summary="Fetch driving route between zone centroids via OSRM",
)
async def get_osrm_route(
    zones: str = Query(..., description="Comma-separated zone names, e.g. Zone1,Zone2,Zone3"),
) -> OsrmRouteResponse:
    """Call OSRM public demo API to get a driving route between zone centroids.

    Args:
        zones: Comma-separated police station names.

    Returns:
        OsrmRouteResponse with GeoJSON polyline, distance (km), and duration (min).

    Raises:
        HTTPException: 400 if fewer than 2 zones resolved; 502 on OSRM error.
    """
    requested = [z.strip() for z in zones.split(",") if z.strip()]
    zone_centroids = _get_zone_centroids()
    resolved: list[tuple[str, float, float]] = []
    for name in requested:
        if name in zone_centroids:
            lat, lon = zone_centroids[name]
            resolved.append((name, lat, lon))
        else:
            logger.warning("Zone not found in centroids: %s", name)

    if len(resolved) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"At least 2 known zones required. Resolved: {[r[0] for r in resolved]}",
        )

    # OSRM uses lon,lat order
    coords_str = ";".join(f"{lon},{lat}" for _, lat, lon in resolved)
    url = f"{_OSRM_BASE}/{coords_str}?overview=full&geometries=geojson"

    use_fallback = False
    data = {}
    try:
        # Using a timeout of 5.0 seconds (with 3.0 seconds connect timeout) to prevent long hangs
        # when the public OSRM demo server is slow/unresponsive.
        limits = httpx.Timeout(5.0, connect=3.0)
        async with httpx.AsyncClient(timeout=limits) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
            
        if data.get("code") != "Ok" or not data.get("routes"):
            logger.warning("OSRM returned invalid code: %s", data.get("code"))
            use_fallback = True
    except httpx.HTTPError as exc:
        logger.warning("OSRM request failed: %s. Using Haversine fallback routing.", exc)
        use_fallback = True

    if use_fallback:
        import math
        coords = []
        total_distance_km = 0.0
        for i in range(len(resolved)):
            name, lat, lon = resolved[i]
            coords.append([lon, lat])
            if i > 0:
                prev_name, prev_lat, prev_lon = resolved[i-1]
                # Haversine formula
                dlat = math.radians(lat - prev_lat)
                dlon = math.radians(lon - prev_lon)
                a = (math.sin(dlat / 2) ** 2 +
                     math.cos(math.radians(prev_lat)) * math.cos(math.radians(lat)) *
                     math.sin(dlon / 2) ** 2)
                c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
                total_distance_km += 6371.0 * c

        # Apply standard urban winding factor (circuity factor) of 1.3
        total_distance_km = round(total_distance_km * 1.3, 3)
        # Estimate duration using a typical Bengaluru city speed of 18 km/h (0.3 km/min)
        total_duration_min = round((total_distance_km / 18.0) * 60.0, 2)
        geometry = {
            "type": "LineString",
            "coordinates": coords
        }
    else:
        route = data["routes"][0]
        geometry = route["geometry"]
        total_distance_km = round(route["distance"] / 1000, 3)
        total_duration_min = round(route["duration"] / 60, 2)

    return OsrmRouteResponse(
        geojson=geometry,
        total_distance_km=total_distance_km,
        total_duration_min=total_duration_min,
        zones_resolved=[r[0] for r in resolved],
    )
