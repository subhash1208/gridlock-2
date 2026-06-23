"""Unit tests for CongestionService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import CitySummary, EnforcementSimulation, ZoneCongestionRanked
from src.services.congestion_service import CongestionService


class TestComputeAllZones:
    def test_returns_list(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).compute_all_zones()
        assert isinstance(result, list)

    def test_items_are_zone_congestion_ranked(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).compute_all_zones()
        assert len(result) > 0
        for item in result:
            assert isinstance(item, ZoneCongestionRanked)

    def test_sorted_by_congestion_ratio_descending(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).compute_all_zones()
        ratios = [z.congestion_ratio for z in result]
        assert ratios == sorted(ratios, reverse=True)

    def test_results_cached(self, service_df: pd.DataFrame) -> None:
        """Second call must return the exact same list object (cached)."""
        svc = CongestionService(service_df)
        first = svc.compute_all_zones()
        second = svc.compute_all_zones()
        assert first is second


class TestSimulateEnforcement:
    def test_shows_reduction(self, service_df: pd.DataFrame) -> None:
        svc = CongestionService(service_df)
        zones = svc.compute_all_zones()
        zone_name = zones[0].zone
        result = svc.simulate_enforcement(zone_name, reduction_pct=30.0)
        assert isinstance(result, EnforcementSimulation)
        # After should be <= before for congestion metrics
        assert result.after.congestion_ratio <= result.before.congestion_ratio + 0.01

    def test_invalid_zone_returns_error(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).simulate_enforcement("NonExistentZone", 30.0)
        assert isinstance(result, dict)
        assert "error" in result


class TestGetCitySummary:
    def test_returns_city_summary(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).get_city_summary()
        assert isinstance(result, CitySummary)

    def test_zones_analyzed_count(self, service_df: pd.DataFrame) -> None:
        result = CongestionService(service_df).get_city_summary()
        n_zones = service_df["police_station"].nunique()
        assert result.zones_analyzed == n_zones
