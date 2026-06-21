"""Tests for src.ml.forecasting — Exponential Smoothing forecast."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.forecasting import exponential_smoothing_forecast


class TestExponentialSmoothingForecast:
    """Validate forecast output shape and values."""

    @pytest.fixture()
    def weekly_series(self) -> pd.Series:
        """Create a realistic weekly violation count series (30 weeks)."""
        dates = pd.date_range("2023-11-06", periods=30, freq="W-MON")
        counts = [45, 52, 48, 55, 60, 58, 62, 50, 47, 53,
                  56, 61, 59, 64, 67, 63, 58, 55, 60, 65,
                  62, 68, 70, 66, 63, 59, 57, 61, 64, 68]
        return pd.Series(counts, index=dates, dtype=float)

    def test_returns_requested_periods(self, weekly_series: pd.Series) -> None:
        """Forecast length must equal requested periods."""
        forecast = exponential_smoothing_forecast(weekly_series, periods=4)
        assert len(forecast) == 4

    def test_returns_dataframe_with_expected_columns(self, weekly_series: pd.Series) -> None:
        """Forecast must contain week_start, forecast, lower, upper columns."""
        forecast = exponential_smoothing_forecast(weekly_series, periods=4)
        assert isinstance(forecast, pd.DataFrame)
        for col in ("week_start", "forecast", "lower", "upper"):
            assert col in forecast.columns, f"Missing column: {col}"

    def test_forecast_values_positive(self, weekly_series: pd.Series) -> None:
        """Violation count forecasts should be non-negative."""
        forecast = exponential_smoothing_forecast(weekly_series, periods=4)
        assert (forecast["forecast"] >= 0).all()

    def test_confidence_bands_surround_point_estimate(self, weekly_series: pd.Series) -> None:
        """Lower bound <= forecast <= upper bound for all periods."""
        forecast = exponential_smoothing_forecast(weekly_series, periods=4)
        assert (forecast["lower"] <= forecast["forecast"]).all()
        assert (forecast["forecast"] <= forecast["upper"]).all()

    def test_short_series_still_works(self) -> None:
        """Even a minimal series (3 points) should produce a forecast."""
        dates = pd.date_range("2024-01-01", periods=3, freq="W-MON")
        short = pd.Series([10.0, 12.0, 15.0], index=dates)
        forecast = exponential_smoothing_forecast(short, periods=2)
        assert len(forecast) == 2
