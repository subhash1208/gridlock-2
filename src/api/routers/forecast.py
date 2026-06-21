"""Weekly violation forecast and emerging hotspot endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.forecast import EmergingHotspot, ForecastResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["forecast"])

try:
    from src.services.forecast_service import ForecastService  # type: ignore[import]
    from src.data.loader import get_violations_df  # type: ignore[import]

    _forecast_service: ForecastService | None = ForecastService(get_violations_df())
except Exception as _exc:
    logger.warning("ForecastService not available — forecast endpoints will return stubs: %s", _exc)
    _forecast_service = None  # type: ignore[assignment]


def _get_service() -> ForecastService | None:
    """Return the forecast service instance.

    Returns:
        ForecastService if available, else None.
    """
    return _forecast_service


@router.get(
    "/forecast/emerging",
    response_model=list[EmergingHotspot],
    summary="Emerging hotspots — week-over-week growth",
    description=(
        "Returns H3 cells with the largest week-over-week violation growth, "
        "indicating areas that are becoming new hotspots."
    ),
)
async def get_emerging_hotspots(
    top_n: int = Query(default=10, ge=1, le=50, description="Number of emerging hotspots to return"),
    service: ForecastService | None = Depends(_get_service),
) -> list[EmergingHotspot]:
    """Return the top-N emerging hotspot H3 cells by growth rate.

    Args:
        top_n: Number of results to return.
        service: Injected forecast service.

    Returns:
        List of EmergingHotspot with trend percentages.
    """
    if service is None:
        return []

    try:
        from src.utils.geo import h3_to_lat_lon
        raw_df = service.detect_emerging_hotspots()
        if raw_df.empty:
            return []

        results: list[EmergingHotspot] = []
        for _, row in raw_df.head(top_n).iterrows():
            lat, lon = h3_to_lat_lon(row["h3_cell"])
            results.append(EmergingHotspot(
                h3_cell=row["h3_cell"],
                lat=round(lat, 6),
                lon=round(lon, 6),
                trend_pct=float(row["trend_pct"]),
                current_count=int(row["total_count"]),
            ))
        return results
    except Exception:
        logger.exception("Emerging hotspot detection failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Emerging hotspot data unavailable.",
        )


@router.get(
    "/forecast/{zone}",
    response_model=ForecastResponse,
    summary="Weekly violation forecast for a zone",
    description=(
        "Returns a multi-week violation count forecast with 95% confidence bands "
        "for the requested police station zone."
    ),
)
async def get_zone_forecast(
    zone: str,
    periods: int = Query(default=4, ge=1, le=12, description="Number of future weeks to forecast"),
    service: ForecastService | None = Depends(_get_service),
) -> ForecastResponse:
    """Return weekly forecast with confidence intervals for a zone.

    Args:
        zone: Police station zone identifier.
        periods: Number of weeks ahead to forecast.
        service: Injected forecast service.

    Returns:
        ForecastResponse with weekly predictions and trend direction.
    """
    if service is None:
        return ForecastResponse(zone=zone, forecast=[], trend="STABLE")

    try:
        from src.api.schemas.forecast import ForecastPoint
        raw_df = service.forecast_zone(zone=zone, periods=periods)
        if raw_df.empty:
            return ForecastResponse(zone=zone, forecast=[], trend="STABLE")

        points = [
            ForecastPoint(
                week=row["week_start"].strftime("%Y-W%W"),
                predicted=float(row["forecast"]),
                lower=float(row["lower_95"]),
                upper=float(row["upper_95"]),
            )
            for _, row in raw_df.iterrows()
        ]
        # Compute trend from first vs last forecast point
        if len(points) >= 2:
            delta = points[-1].predicted - points[0].predicted
            trend = "INCREASING" if delta > 5 else ("DECREASING" if delta < -5 else "STABLE")
        else:
            trend = "STABLE"

        return ForecastResponse(zone=zone, forecast=points, trend=trend)
    except Exception:
        logger.exception("Forecast failed for zone: %s", zone)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecast unavailable for zone: {zone}",
        )
