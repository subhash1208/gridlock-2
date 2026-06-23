"""Targeted tests for TemporalService — pushes coverage from 44%."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import PeakWindow
from src.services.temporal_service import TemporalService

KNOWN_ZONE = "Madiwala"


class TestComputeHeatmapFull:
    def test_returns_24x7_dataframe(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        assert result.shape == (24, 7)

    def test_columns_are_days_of_week(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        assert list(result.columns)[:2] == ["Monday", "Tuesday"]

    def test_values_non_negative(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        assert (result.values >= 0).all()

    def test_zone_filter_reduces_total_count(self, service_df: pd.DataFrame) -> None:
        full = TemporalService(service_df).compute_heatmap()
        zone = TemporalService(service_df).compute_heatmap(zone=KNOWN_ZONE)
        assert zone.values.sum() <= full.values.sum()


class TestGetPeakPatrolWindowFull:
    def test_returns_peak_window_type(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window(KNOWN_ZONE)
        assert isinstance(result, PeakWindow)

    def test_peak_window_start_valid_hour(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window(KNOWN_ZONE)
        hour = int(result.peak_window_start.split(":")[0])
        assert 0 <= hour <= 23

    def test_unknown_zone_returns_zero_count(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("NoSuchZone")
        assert result.peak_count == 0

    def test_pct_of_total_in_range(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window(KNOWN_ZONE)
        assert 0.0 <= result.pct_of_total <= 100.0


class TestGetAllPeakWindows:
    def test_returns_dataframe(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_all_peak_windows()
        assert isinstance(result, pd.DataFrame)

    def test_one_row_per_zone(self, service_df: pd.DataFrame) -> None:
        n_zones = service_df["police_station"].nunique()
        result = TemporalService(service_df).get_all_peak_windows()
        assert len(result) == n_zones

    def test_has_required_columns(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_all_peak_windows()
        for col in ("zone", "peak_window_start", "peak_window_end", "peak_count"):
            assert col in result.columns


class TestDayOfWeekAnalysis:
    def test_heatmap_has_7_day_columns(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        assert result.shape[1] == 7


class TestTemporalConcentration:
    def test_peak_count_le_total(self, service_df: pd.DataFrame) -> None:
        svc = TemporalService(service_df)
        window = svc.get_peak_patrol_window(KNOWN_ZONE)
        zone_total = len(service_df[service_df["police_station"] == KNOWN_ZONE])
        assert window.peak_count <= zone_total
