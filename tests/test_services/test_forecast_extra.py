"""Extra coverage for forecast_service.py uncovered lines:
  - conformal_forecast_zone (lines 355-406)
  - detect_cusum_shifts (lines 240-308)
  - _weekly_counts helper (lines 173-181)
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.services.forecast_service import ForecastService


@pytest.fixture()
def long_forecast_df() -> pd.DataFrame:
    """200 rows over 20 weeks across two zones — enough for conformal split (needs ≥12 weeks)."""
    rng = np.random.default_rng(99)
    n = 200
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    # Spread 200 rows across 140 days (20 weeks)
    datetimes = [base + timedelta(days=int(rng.integers(0, 140)), hours=int(rng.integers(0, 24))) for _ in range(n)]
    zones = ["Madiwala"] * 100 + ["Bellandur"] * 100
    # Use valid H3 cell indices (res 9 Bengaluru area)
    h3_cells = ["89618925c0bffff"] * 100 + ["8961892edd3ffff"] * 100
    return pd.DataFrame({
        "id": [f"V{i}" for i in range(n)],
        "police_station": zones,
        "created_datetime": pd.to_datetime(datetimes),
        "h3_cell": h3_cells,
        "month": [dt.month for dt in datetimes],
        "latitude": rng.uniform(12.90, 12.96, n),
        "longitude": rng.uniform(77.60, 77.66, n),
    })


# ---------------------------------------------------------------------------
# conformal_forecast_zone (lines 355-406)
# ---------------------------------------------------------------------------

class TestConformalForecastZone:
    def test_returns_dataframe(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal("Madiwala")
        assert isinstance(result, pd.DataFrame)

    def test_has_conformal_columns(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal("Madiwala")
        assert "conformal_lower" in result.columns
        assert "conformal_upper" in result.columns

    def test_conformal_lower_lte_forecast(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal("Madiwala")
        assert (result["conformal_lower"] <= result["forecast"]).all()

    def test_conformal_upper_gte_forecast(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal("Madiwala")
        assert (result["conformal_upper"] >= result["forecast"]).all()

    def test_zone_column_correct(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal("Bellandur")
        assert (result["zone"] == "Bellandur").all()

    def test_coverage_level_stored(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).forecast_zone_conformal(
            "Madiwala", coverage=0.85
        )
        assert (result["coverage_level"] == 0.85).all()

    def test_sparse_zone_falls_back_gracefully(self, long_forecast_df: pd.DataFrame) -> None:
        """Zone with <12 weekly obs falls back to standard forecast — still returns df."""
        tiny = long_forecast_df[long_forecast_df["police_station"] == "Madiwala"].iloc[:10].copy()
        result = ForecastService(tiny).forecast_zone_conformal("Madiwala")
        assert isinstance(result, pd.DataFrame)
        assert "forecast" in result.columns


# ---------------------------------------------------------------------------
# detect_cusum_shifts (lines 240-308)
# ---------------------------------------------------------------------------

class TestDetectCusumShifts:
    def test_returns_dataframe(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).detect_cusum_shifts()
        assert isinstance(result, pd.DataFrame)

    def test_columns_present_when_nonempty(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).detect_cusum_shifts()
        if not result.empty:
            for col in ("h3_cell", "lat", "lon", "baseline_mean", "pct_increase"):
                assert col in result.columns

    def test_pct_increase_sorted_descending(self, long_forecast_df: pd.DataFrame) -> None:
        result = ForecastService(long_forecast_df).detect_cusum_shifts()
        if len(result) > 1:
            vals = result["pct_increase"].tolist()
            assert vals == sorted(vals, reverse=True)

    def test_threshold_higher_produces_fewer_results(self, long_forecast_df: pd.DataFrame) -> None:
        low = ForecastService(long_forecast_df).detect_cusum_shifts(significance_threshold=1.0)
        high = ForecastService(long_forecast_df).detect_cusum_shifts(significance_threshold=20.0)
        assert len(low) >= len(high)

    def test_sparse_data_returns_empty(self) -> None:
        """H3 cells with <8 weekly obs are skipped — empty df expected."""
        tiny = pd.DataFrame({
            "id": ["V1", "V2"],
            "h3_cell": ["89618925c0bffff"] * 2,
            "created_datetime": pd.to_datetime([
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 8, tzinfo=timezone.utc),
            ]),
        })
        result = ForecastService(tiny).detect_cusum_shifts()
        assert result.empty
