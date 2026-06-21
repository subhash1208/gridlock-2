"""H3 hex cell aggregation endpoint — returns per-cell violation counts."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["h3"])

# ---------------------------------------------------------------------------
# Graceful data load — API starts even when processed parquet is absent
# ---------------------------------------------------------------------------
try:
    from src.data.loader import get_violations_df

    _df = get_violations_df()
except Exception as _exc:
    logger.warning("H3 data not available: %s", _exc)
    _df = None  # type: ignore[assignment]


# ── Response schemas ──────────────────────────────────────────────────────────

class H3CellResponse(BaseModel):
    """Single H3 cell aggregation."""

    h3_index: str
    lat: float
    lon: float
    count: int
    severity: float


class H3AggResponse(BaseModel):
    """H3 aggregated data for map rendering."""

    cells: list[H3CellResponse]
    total_cells: int
    resolution: int


class ZoneBoundary(BaseModel):
    """Simplified zone boundary (bounding polygon from point cloud)."""

    zone: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    center_lat: float
    center_lon: float
    violation_count: int


class ZoneBoundariesResponse(BaseModel):
    """All zone boundaries for map overlay."""

    zones: list[ZoneBoundary]


# ── Column mapping helper ─────────────────────────────────────────────────────

_COL_MAP: dict[int, str] = {7: "h3_r7", 8: "h3_r8", 9: "h3_cell"}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get(
    "/h3/cells",
    response_model=H3AggResponse,
    summary="Get H3 cell-level violation aggregates",
)
async def get_h3_cells(
    resolution: int = Query(default=8, ge=7, le=9, description="H3 resolution (7, 8, or 9)"),
    min_count: int = Query(default=3, ge=1, description="Minimum violations per cell"),
) -> H3AggResponse:
    """Return violations aggregated per H3 cell for hex map rendering.

    Args:
        resolution: H3 resolution (7=city overview, 8=neighbourhood, 9=street).
        min_count: Filter out cells with fewer violations than this threshold.

    Returns:
        H3AggResponse with cell data, total cell count, and resolution used.

    Raises:
        HTTPException: 503 if the processed DataFrame is not yet available.
    """
    if _df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not loaded — run the data pipeline first.",
        )

    col = _COL_MAP.get(resolution, "h3_r8")

    agg = (
        _df.groupby(col)
        .agg(
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
            count=("id", "count"),
        )
        .reset_index()
    )
    agg = agg[agg["count"] >= min_count]

    max_count = int(agg["count"].max()) if len(agg) > 0 else 1
    agg = agg.copy()
    agg["severity"] = agg["count"] / max_count

    cells = [
        H3CellResponse(
            h3_index=str(row[col]),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            count=int(row["count"]),
            severity=float(row["severity"]),
        )
        for _, row in agg.iterrows()
    ]

    logger.info(
        "H3 cells aggregated: %d cells at resolution %d (min_count=%d)",
        len(cells),
        resolution,
        min_count,
    )
    return H3AggResponse(cells=cells, total_cells=len(cells), resolution=resolution)


@router.get(
    "/h3/zones",
    response_model=ZoneBoundariesResponse,
    summary="Get zone boundaries for map overlay",
)
async def get_zone_boundaries() -> ZoneBoundariesResponse:
    """Return bounding box per police station zone for map overlay.

    Derives per-zone extents from the latitude/longitude ranges of all
    violations belonging to that station, providing rectangular overlays
    suitable for GeoJsonLayer rendering on the frontend.

    Returns:
        ZoneBoundariesResponse with all zone extents.

    Raises:
        HTTPException: 503 if the processed DataFrame is not yet available.
    """
    if _df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not loaded — run the data pipeline first.",
        )

    zones_agg = (
        _df.groupby("police_station")
        .agg(
            lat_min=("latitude", "min"),
            lat_max=("latitude", "max"),
            lon_min=("longitude", "min"),
            lon_max=("longitude", "max"),
            center_lat=("latitude", "mean"),
            center_lon=("longitude", "mean"),
            violation_count=("id", "count"),
        )
        .reset_index()
    )

    zones = [
        ZoneBoundary(
            zone=str(row["police_station"]),
            lat_min=float(row["lat_min"]),
            lat_max=float(row["lat_max"]),
            lon_min=float(row["lon_min"]),
            lon_max=float(row["lon_max"]),
            center_lat=float(row["center_lat"]),
            center_lon=float(row["center_lon"]),
            violation_count=int(row["violation_count"]),
        )
        for _, row in zones_agg.iterrows()
    ]

    logger.info("Zone boundaries returned: %d zones", len(zones))
    return ZoneBoundariesResponse(zones=zones)
