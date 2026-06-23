"""Unit tests for ForecastService."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.services.forecast_service import ForecastService


@pytest.fixture()
def forecast_df() -> pd.DataFrame:
    """DataFrame with enough weekly history (≥8 weeks) to satisfy min_observations.

    Creates 120 rows for Madiwala spread evenly across 12 weeks so each zone
    has ≥8 weekly bins.
    """
    rng = np.random.default_rng(0)
    n = 120
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    # Exactly 1 row per day across 12 weeks (84 days) to guarantee weekly coverage
    datetimes = [base + timedelta(days=i % 84, hours=int(rng.integers(0, 24))) for i in range(n)]
    zones = ["Madiwala"] * 60 + ["Bellandur"] * 60
    h3_cells = ["8a3d1d91b517fff"] * 60 + ["8a3d1d91b53ffff"] * 60

    return pd.DataFrame({
        "id": [f"V{i}" for i in range(n)],
        "police_station": zones,
        "created_datetime": pd.to_datetime(datetimes),
        "h3_cell": h3_cells,
        "month": [dt.month for dt in datetimes],
        "latitude": rng.uniform(12.90, 12.96, n),
        "longitude": rng.uniform(77.60, 77.66, n),
    })


class TestForecastZone:
    def test_returns_zone_data(self, forecast_df: pd.DataFrame) -> None:
        result = ForecastService(forecast_df).forecast_zone("Madiwala")
        assert isinstance(result, pd.DataFrame)
        assert "forecast" in result.columns
        assert "zone" in result.columns

    def test_invalid_zone_raises(self, forecast_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="only"):
            ForecastService(forecast_df).forecast_zone("NonExistentZone")


class TestDetectEmergingHotspots:
    def test_returns_dataframe(self, forecast_df: pd.DataFrame) -> None:
        result = ForecastService(forecast_df).detect_emerging_hotspots()
        assert isinstance(result, pd.DataFrame)
