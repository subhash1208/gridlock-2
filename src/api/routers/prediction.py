"""Violation prediction endpoint — LightGBM next-day forecasts."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.prediction import ModelMetrics, PredictionResponse, ZoneHourPrediction
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["prediction"])

def _get_service():
    return get_context().prediction_service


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

    predictions = [ZoneHourPrediction(**p.model_dump()) for p in result.predictions]
    metrics = ModelMetrics(**result.model_metrics)

    return PredictionResponse(
        date=result.date,
        day_of_week=result.day_of_week,
        predictions=predictions,
        model_metrics=metrics,
    )


@router.get(
    "/prediction/walk-forward",
    summary="Walk-forward cross-validation metrics",
)
async def get_walk_forward_validation(
    n_splits: int = Query(default=4, ge=2, le=8),
    service: PredictionService | None = Depends(_get_service),
) -> list[dict]:
    """Run walk-forward validation and return per-fold metrics.

    Args:
        n_splits: Number of expanding-window folds.
        service: Injected prediction service.

    Returns:
        List of FoldResult dicts with fold, train/val dates, rmse, mae, r2.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service initializing — please retry.",
        )
    try:
        ctx = get_context()
        if ctx.walk_forward_cache is not None:
            return ctx.walk_forward_cache

        from src.ml.prediction import build_prediction_features, walk_forward_validate

        df = get_context().df
        features_df, _ = build_prediction_features(df)
        feature_cols = [c for c in features_df.columns if c != "violation_count"]
        folds = walk_forward_validate(
            features_df, feature_cols=feature_cols, n_splits=n_splits
        )
        return [f.model_dump() for f in folds]
    except Exception:
        logger.exception("Walk-forward validation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Walk-forward validation unavailable.",
        )


@router.get(
    "/prediction/forecast",
    summary="Predict violations for a specific future datetime",
)
async def get_prediction_forecast(
    target_datetime: str = Query(..., description="ISO datetime, e.g. 2026-06-23T09:00:00"),
    service: PredictionService | None = Depends(_get_service),
) -> dict:
    """Predict violations for a specific target datetime.

    Extracts day-of-week from the target datetime and returns
    zone-level predictions for that day, filtered to the target hour.

    Args:
        target_datetime: ISO 8601 datetime string.
        service: Injected prediction service.

    Returns:
        Dict with target_datetime, predicted_violations, top_zones.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service initializing — please retry.",
        )
    try:
        from datetime import datetime as dt

        parsed = dt.fromisoformat(target_datetime)
        dow = parsed.isoweekday()  # 1=Mon ... 7=Sun
        target_hour = parsed.hour

        result = service.predict_tomorrow(target_dow=dow)
        predictions = result.get("predictions", []) if isinstance(result, dict) else result.predictions

        # Filter to target hour and get top zones
        if isinstance(predictions, list) and predictions:
            if hasattr(predictions[0], "model_dump"):
                preds = [p.model_dump() for p in predictions]
            else:
                preds = predictions
            hour_preds = [p for p in preds if p.get("hour") == target_hour]
            hour_preds.sort(key=lambda x: x.get("predicted_violations", 0), reverse=True)
            total = sum(p.get("predicted_violations", 0) for p in hour_preds)
            top_zones = [
                {
                    "zone": p["zone"],
                    "predicted_count": p["predicted_violations"],
                    "risk_tier": "HIGH" if p["predicted_violations"] > 20 else "MEDIUM" if p["predicted_violations"] > 10 else "LOW",
                }
                for p in hour_preds[:5]
            ]
        else:
            total = 0
            top_zones = []

        return {
            "target_datetime": target_datetime,
            "predicted_violations": total,
            "top_zones": top_zones,
        }
    except Exception:
        logger.exception("Prediction forecast failed for %s", target_datetime)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction forecast unavailable.",
        )
