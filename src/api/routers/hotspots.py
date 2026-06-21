"""Hotspot cluster endpoints — returns HDBSCAN cluster data."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.hotspot import HotspotListResponse, HotspotResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["hotspots"])

# ---------------------------------------------------------------------------
# Graceful service import — allows API to start before ML services are ready
# ---------------------------------------------------------------------------
try:
    from src.services.hotspot_service import HotspotService  # type: ignore[import]
    from src.data.loader import get_violations_df  # type: ignore[import]

    _hotspot_service: HotspotService | None = HotspotService(get_violations_df())
except Exception as _exc:
    logger.warning("HotspotService not available — hotspot endpoints will return stubs: %s", _exc)
    _hotspot_service = None  # type: ignore[assignment]


def _get_service() -> HotspotService | None:
    """Return the hotspot service instance (may be None during startup).

    Returns:
        HotspotService if available, else None.
    """
    return _hotspot_service


def _summary_to_response(summary: dict[str, Any]) -> HotspotResponse:
    """Convert a ``get_hotspot_summary()`` dict into a ``HotspotResponse``.

    ``get_hotspot_summary()`` returns cluster-level aggregates; it does not
    expose a per-cluster H3 cell index.  The ``h3_cell`` field is populated
    with an empty string so the schema contract is satisfied without
    introducing a schema change.

    Args:
        summary: Dict with keys cluster_id, centroid_lat, centroid_lon,
            violation_count, severity, dominant_violation, zone.

    Returns:
        Populated HotspotResponse instance.
    """
    return HotspotResponse(
        cluster_id=int(summary["cluster_id"]),
        lat=float(summary["centroid_lat"]),
        lon=float(summary["centroid_lon"]),
        violation_count=int(summary["violation_count"]),
        severity=float(summary["severity"]),
        zone=str(summary["zone"]),
        h3_cell="",  # cluster summary does not expose a single representative cell
    )


@router.get(
    "/hotspots",
    response_model=HotspotListResponse,
    summary="List parking violation hotspot clusters",
    description=(
        "Returns HDBSCAN-derived violation clusters ranked by severity. "
        "Filter by police station zone or minimum violation count."
    ),
)
async def list_hotspots(
    zone: str | None = Query(default=None, description="Filter by police station name"),
    min_count: int = Query(default=5, ge=1, description="Minimum cluster violation count"),
    service: HotspotService | None = Depends(_get_service),
) -> HotspotListResponse:
    """Return a list of hotspot clusters, optionally filtered.

    ``get_hotspot_summary()`` triggers ``compute_clusters()`` lazily on first
    call if it has not already been run.

    Args:
        zone: Optional police station zone name filter.
        min_count: Minimum violation count to include a cluster.
        service: Injected hotspot service (may be stub).

    Returns:
        HotspotListResponse with clusters and total count.
    """
    if service is None:
        logger.info("Hotspot service not ready — returning stub response")
        return HotspotListResponse(hotspots=[], total=0)

    try:
        summaries = service.get_hotspot_summary()
    except Exception:
        logger.exception("Failed to retrieve hotspots")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Hotspot analysis unavailable — please try again later.",
        )

    if not summaries:
        return HotspotListResponse(hotspots=[], total=0)

    # Apply filters
    if zone is not None:
        summaries = [s for s in summaries if s.get("zone") == zone]
    summaries = [s for s in summaries if s.get("violation_count", 0) >= min_count]

    hotspots = [_summary_to_response(s) for s in summaries]
    return HotspotListResponse(hotspots=hotspots, total=len(hotspots))


@router.get(
    "/hotspots/{cluster_id}",
    response_model=HotspotResponse,
    summary="Get a single hotspot cluster by ID",
)
async def get_hotspot(
    cluster_id: int,
    service: HotspotService | None = Depends(_get_service),
) -> HotspotResponse:
    """Retrieve details for a specific hotspot cluster.

    Args:
        cluster_id: The HDBSCAN cluster identifier.
        service: Injected hotspot service.

    Returns:
        HotspotResponse with cluster details.

    Raises:
        HTTPException: 503 if service not ready; 404 if cluster not found;
            500 on internal error.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service initializing — please retry in a few seconds.",
        )

    try:
        summaries = service.get_hotspot_summary()
    except Exception:
        logger.exception("Failed to retrieve hotspot %d", cluster_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve hotspot details.",
        )

    match = next(
        (s for s in summaries if s.get("cluster_id") == cluster_id),
        None,
    )
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hotspot cluster {cluster_id} not found.",
        )
    return _summary_to_response(match)
