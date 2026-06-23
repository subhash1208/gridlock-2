"""Extra coverage for temporal_service.py uncovered lines:
  - compute_heatmap with weight_col (lines 90-106)
  - compute_daily_trend (lines 143-153)
  - detect_change_points edge cases (lines 179-200)
  - get_peak_hours / get_peak_patrol_window (lines 217-227)
  - detect_enforcement_blind_spots (lines 353-407)
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.services.temporal_service import TemporalService


# ---------------------------------------------------------------------------
# compute_heatmap — weight_col branch
# ---------------------------------------------------------------------------

class TestHeatmapWeightCol:
    def test_weight_col_returns_24x7(self, service_df: pd.DataFrame) -> None:
        # Add a PCU weight column
        df = service_df.copy()
        df["pcu_weight"] = 1.5
        result = TemporalService(df).compute_heatmap(weight_col="pcu_weight")
        assert result.shape == (24, 7)

    def test_weight_col_nonexistent_falls_back_to_count(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap(weight_col="nonexistent_col")
        assert result.shape == (24, 7)

    def test_weight_col_zone_filter(self, service_df: pd.DataFrame) -> None:
        df = service_df.copy()
        df["pcu_weight"] = 2.0
        result = TemporalService(df).compute_heatmap(zone="Madiwala", weight_col="pcu_weight")
        assert result.shape == (24, 7)


# ---------------------------------------------------------------------------
# compute_daily_trend
# ---------------------------------------------------------------------------

class TestComputeDailyTrend:
    def test_returns_series(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_daily_trend()
        assert isinstance(result, pd.Series)

    def test_series_name_is_violation_count(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_daily_trend()
        assert result.name == "violation_count"

    def test_zone_filter_reduces_count(self, service_df: pd.DataFrame) -> None:
        full = TemporalService(service_df).compute_daily_trend()
        zone = TemporalService(service_df).compute_daily_trend(zone="Madiwala")
        assert zone.sum() <= full.sum()

    def test_values_are_positive(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_daily_trend()
        assert (result.values >= 0).all()


# ---------------------------------------------------------------------------
# detect_change_points
# ---------------------------------------------------------------------------

class TestDetectChangePoints:
    def test_short_series_returns_single_breakpoint(self, service_df: pd.DataFrame) -> None:
        svc = TemporalService(service_df)
        short = pd.Series([1, 2, 3])
        result = svc.detect_change_points(short)
        assert result == [3]

    def test_sufficient_series_returns_list(self, service_df: pd.DataFrame) -> None:
        svc = TemporalService(service_df)
        daily = svc.compute_daily_trend()
        result = svc.detect_change_points(daily)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_custom_penalty_accepted(self, service_df: pd.DataFrame) -> None:
        svc = TemporalService(service_df)
        daily = svc.compute_daily_trend()
        result = svc.detect_change_points(daily, penalty=10.0)
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# get_peak_hours
# ---------------------------------------------------------------------------

class TestGetPeakHours:
    def test_returns_dataframe_with_hour_and_count(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_hours()
        assert "hour" in result.columns
        assert "violation_count" in result.columns

    def test_limited_to_top_n(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_hours()
        assert len(result) <= 5

    def test_zone_filter_works(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_hours(zone="Madiwala")
        assert len(result) >= 1


# ---------------------------------------------------------------------------
# get_peak_patrol_window
# ---------------------------------------------------------------------------

class TestGetPeakPatrolWindow:
    def test_returns_peak_window(self, service_df: pd.DataFrame) -> None:
        from src.core.types import PeakWindow
        result = TemporalService(service_df).get_peak_patrol_window("Madiwala")
        assert isinstance(result, PeakWindow)

    def test_window_start_format(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("Madiwala")
        assert ":" in result.peak_window_start

    def test_empty_zone_returns_defaults(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("NonExistentZone")
        assert result.peak_count == 0


# ---------------------------------------------------------------------------
# detect_enforcement_blind_spots
# ---------------------------------------------------------------------------

class TestDetectEnforcementBlindSpots:
    def test_returns_dataframe(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).detect_enforcement_blind_spots()
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).detect_enforcement_blind_spots()
        if not result.empty:
            assert "police_station" in result.columns
            assert "gap_hours" in result.columns
            assert "blind_spot_risk" in result.columns

    def test_blind_spot_risk_in_unit_interval(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).detect_enforcement_blind_spots()
        if not result.empty:
            assert (result["blind_spot_risk"] >= 0).all()
            assert (result["blind_spot_risk"] <= 1).all()

    def test_sorted_by_gap_hours_descending(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).detect_enforcement_blind_spots()
        if len(result) > 1:
            gaps = result["gap_hours"].tolist()
            assert gaps == sorted(gaps, reverse=True)
