"""Targeted tests for ForecastService — pushes coverage from 39%."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.services.forecast_service import ForecastService


@pytest.fixture()
def rich_forecast_df() -> pd.DataFrame:
    """130 rows across 13+ weeks for two zones — satisfies min_observations=8."""
    rng = np.random.default_rng(7)
    n = 130
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    # One row per day for 91 days (13 weeks) to guarantee ≥8 distinct weekly bins
    datetimes = [base + timedelta(days=i % 91, hours=int(rng.integers(0, 24))) for i in range(n)]
    zones = ["Madiwala"] * 65 + ["Bellandur"] * 65
    h3_cells = ["8a3d1d91b517fff"] * 65 + ["8a3d1d91b53ffff"] * 65
    return pd.DataFrame({
        "id": [f"V{i}" for i in range(n)],
        "police_station": zones,
        "created_datetime": pd.to_datetime(datetimes),
        "h3_cell": h3_cells,
        "month": [dt.month for dt in datetimes],
        "latitude": rng.uniform(12.90, 12.96, n),
        "longitude": rng.uniform(77.60, 77.66, n),
    })


class TestForecastZoneFull:
    def test_returns_dataframe_with_forecast_column(self, rich_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(rich_forecast_df).forecast_zone("Madiwala")
        assert isinstance(result, pd.DataFrame)
        assert "forecast" in result.columns

    def test_result_has_week_start_field(self, rich_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(rich_forecast_df).forecast_zone("Madiwala")
        assert "week_start" in result.columns or result.index.name == "week_start"

    def test_zone_column_set_correctly(self, rich_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(rich_forecast_df).forecast_zone("Bellandur")
        assert "zone" in result.columns
        assert (result["zone"] == "Bellandur").all()

    def test_forecast_values_non_negative(self, rich_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(rich_forecast_df).forecast_zone("Madiwala")
        assert (result["forecast"] >= 0).all()

    def test_invalid_zone_raises_value_error(self, rich_forecast_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError):
            ForecastService(rich_forecast_df).forecast_zone("NonExistentZone")


class TestDetectEmergingHotspotsFull:
    def test_returns_dataframe(self, rich_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(rich_forecast_df).detect_emerging_hotspots()
        assert isinstance(result, pd.DataFrame)

    def test_sparse_zone_returns_empty(self, rich_forecast_df: pd.DataFrame) -> None:
        # A zone with only 2 data points cannot pass Mann-Kendall (needs ≥4)
        tiny_df = rich_forecast_df.iloc[:2].copy()
        result = ForecastService(tiny_df).detect_emerging_hotspots()
        assert isinstance(result, pd.DataFrame)
        assert result.empty
