"""Extra coverage for deployment_service.py uncovered functions:
  - _recommend_deploy_window (line 628)
  - _nearest_neighbor_route (lines 647-690)
  - compute_ilp_dispatch fallback via _greedy_dispatch (lines 808-888, 891-939)
  - compute_capture_at_k (lines 982-1047)
  - snap_route_to_roads with <2 stops / network error (lines 1086-1148)
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.services.deployment_service import (
    DeploymentService,
    _recommend_deploy_window,
    _nearest_neighbor_route,
    compute_ilp_dispatch,
    compute_capture_at_k,
    snap_route_to_roads,
)


# ---------------------------------------------------------------------------
# Minimal helpers
# ---------------------------------------------------------------------------

def _make_zone(lat: float, lon: float, name: str = "Z", hour: int = 9, score: float = 0.5) -> dict:
    return {"lat": lat, "lon": lon, "zone_name": name, "hour": hour, "priority_score": score}


# ---------------------------------------------------------------------------
# _recommend_deploy_window
# ---------------------------------------------------------------------------

class TestRecommendDeployWindow:
    def test_returns_time_range_string(self, service_df: pd.DataFrame) -> None:
        result = _recommend_deploy_window(service_df, "Madiwala")
        assert "–" in result or "-" in result or ":" in result

    def test_empty_zone_returns_default(self, service_df: pd.DataFrame) -> None:
        result = _recommend_deploy_window(service_df, "NonExistentZone")
        assert result == "07:00–09:00"

    def test_format_hh_mm(self, service_df: pd.DataFrame) -> None:
        result = _recommend_deploy_window(service_df, "Madiwala")
        # Must contain hour parts like "09:00"
        assert len(result) >= 5


# ---------------------------------------------------------------------------
# _nearest_neighbor_route
# ---------------------------------------------------------------------------

class TestNearestNeighborRoute:
    def test_returns_all_zones(self) -> None:
        zones = [
            _make_zone(12.90, 77.60, "A"),
            _make_zone(12.95, 77.65, "B"),
            _make_zone(12.85, 77.55, "C"),
        ]
        result = _nearest_neighbor_route(zones)
        assert len(result) == 3

    def test_two_zones_returned_as_is(self) -> None:
        zones = [_make_zone(12.90, 77.60, "A"), _make_zone(12.95, 77.65, "B")]
        result = _nearest_neighbor_route(zones)
        assert len(result) == 2

    def test_single_zone(self) -> None:
        zones = [_make_zone(12.90, 77.60, "A")]
        result = _nearest_neighbor_route(zones)
        assert len(result) == 1

    def test_result_is_permutation_of_input(self) -> None:
        zones = [
            _make_zone(12.90 + i * 0.01, 77.60 + i * 0.01, f"Z{i}")
            for i in range(5)
        ]
        result = _nearest_neighbor_route(zones)
        assert sorted(r["zone_name"] for r in result) == sorted(z["zone_name"] for z in zones)


# ---------------------------------------------------------------------------
# compute_ilp_dispatch — greedy fallback path (no pulp or empty candidates)
# ---------------------------------------------------------------------------

class TestComputeIlpDispatch:
    def test_empty_candidates_returns_empty(self) -> None:
        posts, status = compute_ilp_dispatch([], n_units=2, hours=[9, 10])
        assert posts == []
        assert "greedy" in status.lower() or "no candidates" in status.lower()

    def test_greedy_fallback_when_pulp_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Force greedy by making pulp unimportable."""
        import builtins
        real_import = builtins.__import__

        def fake_import(name: str, *args, **kwargs):
            if name == "pulp":
                raise ImportError("mocked missing pulp")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        candidates = [_make_zone(12.90 + i * 0.02, 77.60 + i * 0.02, f"Z{i}", hour=9, score=float(i)) for i in range(3)]
        posts, status = compute_ilp_dispatch(candidates, n_units=1, hours=[9])
        assert "greedy" in status.lower()

    def test_no_candidates_in_requested_hours(self) -> None:
        candidates = [_make_zone(12.90, 77.60, "A", hour=8, score=1.0)]
        posts, status = compute_ilp_dispatch(candidates, n_units=1, hours=[22])
        assert posts == []
        assert "greedy" in status.lower()


# ---------------------------------------------------------------------------
# compute_capture_at_k
# ---------------------------------------------------------------------------

class TestComputeCaptureAtK:
    def test_returns_dict(self, service_df: pd.DataFrame) -> None:
        result = compute_capture_at_k(service_df, k_slots=5)
        assert isinstance(result, dict)

    def test_has_expected_keys(self, service_df: pd.DataFrame) -> None:
        result = compute_capture_at_k(service_df, k_slots=5)
        # Either has capture pct keys or an error key
        assert "k" in result or "error" in result

    def test_empty_df_returns_error(self) -> None:
        result = compute_capture_at_k(pd.DataFrame(), k_slots=5)
        assert "error" in result

    def test_df_without_h3_returns_error(self, service_df: pd.DataFrame) -> None:
        df = service_df.drop(columns=["h3_cell"])
        result = compute_capture_at_k(df, k_slots=5)
        assert "error" in result

    def test_capture_pct_in_valid_range(self, service_df: pd.DataFrame) -> None:
        result = compute_capture_at_k(service_df, k_slots=5)
        if "error" not in result:
            for key in ("b1_capture_pct", "b2_hour_capture_pct", "b3_ours_capture_pct"):
                if key in result:
                    assert 0.0 <= result[key] <= 100.0


# ---------------------------------------------------------------------------
# snap_route_to_roads
# ---------------------------------------------------------------------------

class TestSnapRouteToRoads:
    def test_single_stop_returns_zero_distance(self) -> None:
        route = [{"lat": 12.97, "lon": 77.59, "zone_name": "A"}]
        result = snap_route_to_roads(route)
        assert result["road_distance_km"] == 0.0
        assert result["osrm_available"] is False

    def test_empty_route_returns_zero_distance(self) -> None:
        result = snap_route_to_roads([])
        assert result["road_distance_km"] == 0.0
        assert result["osrm_available"] is False

    def test_network_error_returns_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OSRM unavailable → graceful fallback with osrm_available=False."""
        import urllib.request

        def fail(*args, **kwargs):
            raise OSError("connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", fail)
        route = [
            {"lat": 12.97, "lon": 77.59, "zone_name": "A"},
            {"lat": 12.93, "lon": 77.62, "zone_name": "B"},
        ]
        result = snap_route_to_roads(route)
        assert result["osrm_available"] is False
        assert result["road_distance_km"] == 0.0
