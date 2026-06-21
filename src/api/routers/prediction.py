"""Violation prediction endpoint — LightGBM next-day forecasts."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.prediction import ModelMetrics, PredictionResponse, ZoneHourPrediction

logger = logging.getLogger(__name__)

router = APIRouter(tags=["prediction"])

try:
    from src.data.loader import get_violations_df
    from src.services.prediction_service import PredictionService

    _prediction_service: PredictionService | None = PredictionService(get_violations_df())
except Exception as _exc:
    logger.warning("PredictionService not available: %s", _exc)
    _prediction_service = None


def _get_service() -> PredictionService | None:
    """Return the prediction service instance."""
    return _prediction_service


@router.get(
    "/prediction/tomorrow",
    response_model=PredictionResponse,
    summary="Predict tomorrow's violations per zone per hour",
    description=(
        "Uses a trained LightGBM model to predict violation counts for each "
        "zone × hour combination for the next day."
    ),
)
async def predict_tomorrow(
    day_of_week: int = Query(default=2, ge=1, le=7, description="Target day (1=Mon … 7=Sun)"),
    service: PredictionService | None = Depends(_get_service),
) -> PredictionResponse:
    """Generate next-day violation predictions.

    Args:
        day_of_week: Day of week to predict for.
        service: Injected prediction service.

    Returns:
        PredictionResponse with zone×hour forecasts and model metrics.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service initializing — please retry.",
        )

    try:
        result = service.predict_tomorrow(target_dow=day_of_week)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction service unavailable.",
        )

    predictions = [ZoneHourPrediction(**p) for p in result["predictions"]]
    metrics = ModelMetrics(**result["model_metrics"])

    return PredictionResponse(
        date=result["date"],
        day_of_week=result["day_of_week"],
        predictions=predictions,
        model_metrics=metrics,
    )
