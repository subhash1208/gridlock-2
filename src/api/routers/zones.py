"""Zone (police station) endpoints — violation counts per jurisdiction."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, status

from src.api.schemas.common import ZoneItem

logger = logging.getLogger(__name__)

router = APIRouter(tags=["zones"])

try:
    from src.data.loader import get_violations_df  # type: ignore[import]

    _loader_available: bool = True
except ImportError:
    logger.warning("Data loader not available — zone endpoints will return stubs")
    _loader_available = False


def _compute_zones() -> list[dict]:
    """Aggregate violation counts per police station zone (sync, CPU-bound).

    Runs pandas groupby on the loaded DataFrame.  Called via
    ``asyncio.to_thread`` from the async endpoint to avoid blocking the
    event loop.

    Returns:
        List of zone summary dicts with keys: zone, violation_count, lat, lon.
    """
    from src.data.loader import get_violations_df  # noqa: PLC0415

    df = get_violations_df()
    if df is None or df.empty:
        return []

    zone_stats = (
        df.groupby("police_station")
        .agg(
            violation_count=("id", "count"),
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
        )
        .reset_index()
        .rename(columns={"police_station": "zone"})
        .sort_values("violation_count", ascending=False)
    )

    return zone_stats.to_dict(orient="records")


@router.get(
    "/zones",
    response_model=list[ZoneItem],
    summary="List all police station zones with violation counts",
    description=(
        "Returns each police station jurisdiction with total violation count "
        "and geographic centroid of its recorded violations."
    ),
)
async def list_zones() -> list[ZoneItem]:
    """Return all police station zones aggregated with violation statistics.

    The pandas aggregation runs in a thread pool via ``asyncio.to_thread``
    so it does not block the async event loop.

    Returns:
        List of :class:`ZoneItem` zone summaries ordered by violation count descending.
    """
    if not _loader_available:
        logger.info("Data loader not ready — returning empty zone list")
        return []

    try:
        records = await asyncio.to_thread(_compute_zones)
        return records  # type: ignore[return-value]
    except Exception:
        logger.exception("Failed to retrieve zone data")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Zone data unavailable.",
        )
