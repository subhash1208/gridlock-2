"""Violation prediction service — pickle persistence with train-once pattern.

On init:
  1. Try to load pretrained model from models/prediction_model.pkl
  2. If not found → train from scratch + save pickle for next time

Delegates to pure functions in :mod:`src.ml.prediction`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.types import PredictionResult, ZoneHourPrediction
from src.ml.prediction import (
    MODEL_PATH,
    build_prediction_features,
    load_model,
    predict_next_day,
    save_model,
    train_predictor,
)

logger = logging.getLogger(__name__)


class PredictionService:
    """LightGBM-based violation count predictor with pickle persistence.

    Loads pretrained model from disk if available. Otherwise trains from
    the violations DataFrame and persists for future startups.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._models: list = []
        self._metrics: dict[str, Any] = {}
        self._zone_stats: pd.DataFrame = pd.DataFrame()

        # ── Try loading pretrained model first ────────────────────────────
        pretrained = load_model(MODEL_PATH)
        if pretrained is not None:
            self._models = pretrained["models"]
            self._metrics = pretrained["metrics"]
            self._zone_stats = pretrained["zone_stats"]
            logger.info(
                "PredictionService initialized from pretrained pickle — R²=%.4f",
                self._metrics.get("r2", 0),
            )
            return

        # ── No pretrained model — train from scratch ─────────────────────
        try:
            features, target = build_prediction_features(df)
            self._models, self._metrics = train_predictor(features, target)
            self._zone_stats = self._build_zone_stats(df)

            # Persist for next startup
            save_model(self._models, self._metrics, self._zone_stats, MODEL_PATH)
            logger.info(
                "PredictionService trained from scratch and saved — R²=%.4f",
                self._metrics.get("r2", 0),
            )
        except Exception:
            logger.exception("PredictionService init failed — predictions unavailable")

    def _build_zone_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build zone stats DataFrame needed for prediction grid.

        Args:
            df: Original violations DataFrame.

        Returns:
            DataFrame with zone, zone_encoded, zone_total_violations,
            zone_hourly_mean, zone_hourly_std, hour columns.
        """
        zones = sorted(df["police_station"].unique())
        zone_map = {z: i for i, z in enumerate(zones)}
        zone_totals = df.groupby("police_station")["id"].count().to_dict()

        # Hourly stats per zone
        df_work = df.copy()
        if "created_datetime" in df_work.columns:
            df_work["date"] = pd.to_datetime(df_work["created_datetime"]).dt.date
        else:
            df_work["date"] = pd.Timestamp("2024-01-01").date()

        hourly_agg = (
            df_work.groupby(["police_station", "date", "hour"])["id"]
            .count()
            .reset_index(name="count")
        )
        hourly_stats = (
            hourly_agg.groupby(["police_station", "hour"])["count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        hourly_stats.columns = ["police_station", "hour", "zone_hourly_mean", "zone_hourly_std"]
        hourly_stats["zone_hourly_std"] = hourly_stats["zone_hourly_std"].fillna(0)
        hourly_stats["zone"] = hourly_stats["police_station"]
        hourly_stats["zone_encoded"] = hourly_stats["police_station"].map(zone_map)
        hourly_stats["zone_total_violations"] = hourly_stats["police_station"].map(zone_totals)

        return hourly_stats

    def predict_tomorrow(self, target_dow: int = 2) -> PredictionResult:
        """Generate predictions for tomorrow.

        Args:
            target_dow: Day of week (1=Mon … 7=Sun). Default Tuesday.

        Returns:
            Dict with date, day_of_week, predictions list, and model_metrics.
        """
        if not self._models:
            return PredictionResult(
                date="N/A",
                day_of_week=str(target_dow),
                predictions=[],
                model_metrics={"rmse": 0, "r2": 0, "validation_samples": 0, "best_iterations": [], "n_seeds": 0, "n_features": 0},
            )

        dow_names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
                     5: "Friday", 6: "Saturday", 7: "Sunday"}

        preds_df = predict_next_day(self._models, self._zone_stats, target_dow)

        predictions = [
            ZoneHourPrediction(
                zone=row["zone"],
                hour=int(row["hour"]),
                predicted_violations=int(row["predicted_violations"]),
                confidence=float(row["confidence"]),
            )
            for _, row in preds_df.iterrows()
        ]

        return PredictionResult(
            date="Tomorrow",
            day_of_week=dow_names.get(target_dow, f"Day {target_dow}"),
            predictions=predictions,
            model_metrics=self._metrics,
        )
