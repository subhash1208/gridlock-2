"""Temporal pattern analysis endpoints — heatmaps and daily trends."""

from __future__ import annotations

import logging

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.temporal import (
    HeatmapCell,
    HeatmapResponse,
    TemporalResponse,
    TrendPoint,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["temporal"])

# ISO day-of-week mapping — Monday = 1 … Sunday = 7
_DAY_TO_ISO: dict[str, int] = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7,
}

try:
    from src.services.temporal_service import TemporalService  # type: ignore[import]
    from src.data.loader import get_violations_df  # type: ignore[import]

    _temporal_service: TemporalService | None = TemporalService(get_violations_df())
except Exception as _exc:
    logger.warning("TemporalService not available — temporal endpoints will return stubs: %s", _exc)
    _temporal_service = None  # type: ignore[assignment]


def _get_service() -> TemporalService | None:
    """Return the temporal service instance.

    Returns:
        TemporalService if available, else None.
    """
    return _temporal_service


def _df_to_heatmap_cells(heatmap_df: pd.DataFrame) -> list[HeatmapCell]:
    """Convert a ``compute_heatmap()`` DataFrame (24 × 7) into a flat list.

    Args:
        heatmap_df: DataFrame returned by ``TemporalService.compute_heatmap()``.
            Index = hour [0–23], columns = day names (Monday … Sunday).

    Returns:
        List of ``HeatmapCell`` objects, one per (hour, day) combination.
        Days not present in ``_DAY_TO_ISO`` are silently skipped.
    """
    cells: list[HeatmapCell] = []
    for hour, row in heatmap_df.iterrows():
        for day_name, count in row.items():
            if day_name in _DAY_TO_ISO:
                cells.append(
                    HeatmapCell(
                        hour=int(hour),
                        day_of_week=_DAY_TO_ISO[day_name],
                        count=int(count),
                    )
                )
    return cells


@router.get(
    "/temporal",
    response_model=TemporalResponse,
    summary="Comprehensive temporal violation analytics",
    description=(
        "Returns hour×day-of-week heatmap, daily trend, and peak hours. "
        "Optionally scoped to a single police station zone."
    ),
)
async def get_temporal(
    zone: str | None = Query(default=None, description="Filter by police station name"),
    period: int = Query(default=90, ge=7, le=365, description="Lookback period in days"),
    service: TemporalService | None = Depends(_get_service),
) -> TemporalResponse:
    """Return full temporal analytics including heatmap, trend, and peak hours.

    Args:
        zone: Optional zone filter.
        period: Lookback window in days (informational — service uses full history).
        service: Injected temporal service.

    Returns:
        TemporalResponse with heatmap, trend, and peak_hours.
    """
    if service is None:
        return TemporalResponse(heatmap=[], trend=[], peak_hours=[])

    try:
        heatmap_df = service.compute_heatmap(zone=zone)
        daily_series = service.compute_daily_trend(zone=zone)
        peak_df = service.get_peak_hours(zone=zone)
    except Exception:
        logger.exception("Temporal analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Temporal analysis unavailable.",
        )

    heatmap_cells = _df_to_heatmap_cells(heatmap_df)

    trend_points: list[TrendPoint] = []
    for date_idx, count in daily_series.items():
        trend_points.append(
            TrendPoint(date=str(date_idx.date()), count=int(count))
        )

    peak_hours: list[int] = (
        peak_df["hour"].tolist() if not peak_df.empty else []
    )

    return TemporalResponse(
        heatmap=heatmap_cells,
        trend=trend_points,
        peak_hours=peak_hours,
    )


@router.get(
    "/temporal/heatmap",
    response_model=HeatmapResponse,
    summary="Hour × day-of-week violation heatmap",
)
async def get_heatmap(
    zone: str | None = Query(default=None, description="Filter by police station name"),
    service: TemporalService | None = Depends(_get_service),
) -> HeatmapResponse:
    """Return the raw hour × day-of-week heatmap data.

    Args:
        zone: Optional police station zone filter.
        service: Injected temporal service.

    Returns:
        HeatmapResponse with up to 168 cells (24 h × 7 days).
    """
    if service is None:
        return HeatmapResponse(data=[], zone=zone)

    try:
        heatmap_df = service.compute_heatmap(zone=zone)
    except Exception:
        logger.exception("Heatmap generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Heatmap data unavailable.",
        )

    cells = _df_to_heatmap_cells(heatmap_df)
    return HeatmapResponse(data=cells, zone=zone)
