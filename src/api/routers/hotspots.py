"""Hotspot cluster endpoints — returns HDBSCAN cluster data."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.hotspot import HotspotDetailResponse, HotspotListResponse, HotspotResponse
from src.core.context import get_context
from src.core.types import HotspotCluster as HotspotClusterModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["hotspots"])

def _get_service():
    return get_context().hotspot_service


def _summary_to_response(summary: HotspotClusterModel) -> HotspotResponse:
    """Convert a ``HotspotCluster`` model into a ``HotspotResponse``.

    Args:
        summary: HotspotCluster Pydantic model from get_hotspot_summary().

    Returns:
        Populated HotspotResponse instance.
    """
    return HotspotResponse(
        cluster_id=summary.cluster_id,
        lat=summary.centroid.lat,
        lon=summary.centroid.lon,
        violation_count=summary.violation_count,
        severity=summary.severity,
        zone=summary.police_station,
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
        summaries = [s for s in summaries if s.police_station == zone]
    summaries = [s for s in summaries if s.violation_count >= min_count]

    hotspots = [_summary_to_response(s) for s in summaries]
    return HotspotListResponse(hotspots=hotspots, total=len(hotspots))


@router.get(
    "/hotspots/{cluster_id}",
    response_model=HotspotDetailResponse,
    summary="Get enriched hotspot cluster details",
)
async def get_hotspot(
    cluster_id: int,
    service: HotspotService | None = Depends(_get_service),
) -> HotspotDetailResponse:
    """Retrieve enriched drill-down details for a specific hotspot cluster.

    Args:
        cluster_id: The HDBSCAN cluster identifier.
        service: Injected hotspot service.

    Returns:
        HotspotDetailResponse with cluster details plus vehicle_types,
        peak_hours, and top_violations.

    Raises:
        HTTPException: 503 if service not ready; 404 if cluster not found;
            500 on internal error.
    """
    if service is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service initializing.")
    try:
        detail = service.get_cluster_detail(cluster_id)
    except Exception:
        logger.exception("Failed to get cluster %d detail", cluster_id)
        raise HTTPException(status_code=500, detail="Unable to retrieve hotspot details.")
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found.")
    return HotspotDetailResponse(**detail)
