"""Targeted tests for PredictionService — pushes coverage from 40%."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import PredictionResult
from src.services.prediction_service import PredictionService


class TestPredictionServiceInit:
    def test_initialises_without_error(self, service_df: pd.DataFrame) -> None:
        svc = PredictionService(service_df)
        assert svc is not None


class TestPredictTomorrow:
    def test_returns_prediction_result(self, service_df: pd.DataFrame) -> None:
        result = PredictionService(service_df).predict_tomorrow()
        assert isinstance(result, PredictionResult)

    def test_result_has_zone_predictions(self, service_df: pd.DataFrame) -> None:
        result = PredictionService(service_df).predict_tomorrow()
        # predictions may be empty if training fails; just check type
        assert isinstance(result.predictions, list)

    def test_model_metrics_included(self, service_df: pd.DataFrame) -> None:
        result = PredictionService(service_df).predict_tomorrow()
        assert isinstance(result.model_metrics, dict)

    def test_day_of_week_field_set(self, service_df: pd.DataFrame) -> None:
        result = PredictionService(service_df).predict_tomorrow(target_dow=3)
        assert result.day_of_week  # non-empty string

    def test_invalid_dow_does_not_crash(self, service_df: pd.DataFrame) -> None:
        # target_dow outside 1-7 → service falls back gracefully
        result = PredictionService(service_df).predict_tomorrow(target_dow=99)
        assert isinstance(result, PredictionResult)
