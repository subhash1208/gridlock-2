"""Unit tests for TemporalService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import PeakWindow
from src.services.temporal_service import TemporalService


class TestComputeHeatmap:
    def test_returns_dataframe_shape(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        # 24 hours × 7 days
        assert result.shape == (24, 7)

    def test_zone_filter_works(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap(zone="Madiwala")
        assert result.shape == (24, 7)

    def test_values_are_non_negative(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).compute_heatmap()
        assert (result.values >= 0).all()


class TestGetPeakPatrolWindow:
    def test_returns_peak_window(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("Madiwala")
        assert isinstance(result, PeakWindow)

    def test_peak_hours_in_valid_range(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("Madiwala")
        start_hour = int(result.peak_window_start.split(":")[0])
        end_hour = int(result.peak_window_end.split(":")[0])
        assert 0 <= start_hour <= 23
        assert 0 <= end_hour <= 23

    def test_invalid_zone_returns_default(self, service_df: pd.DataFrame) -> None:
        result = TemporalService(service_df).get_peak_patrol_window("NonExistentZone")
        assert isinstance(result, PeakWindow)
        assert result.peak_count == 0
