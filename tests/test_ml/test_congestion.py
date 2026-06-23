"""Tests for src.ml.congestion — road classification and traffic flow models."""
from __future__ import annotations

import pytest

from src.ml.congestion import (
    classify_road_type,
    compute_congestion_ratio,
    compute_zone_congestion,
    estimate_lane_blockage,
    estimate_propagation,
    get_road_capacity,
    greenshields_flow,
    lwr_shockwave_velocity,
)
from src.core.types import PropagationMetrics, ZoneCongestion


@pytest.mark.parametrize("location,expected", [
    ("MG Main Road Bengaluru", "arterial"),
    ("Outer Ring Road junction", "arterial"),
    ("Koramangala 5th Block Layout", "residential"),
    ("Commercial Street Market Complex", "service"),
    ("BTM Stage 2 Cross", "residential"),
    ("Unknown Junction", "secondary"),
])
def test_classify_road_type(location: str, expected: str) -> None:
    assert classify_road_type(location) == expected


def test_classify_road_type_empty() -> None:
    assert classify_road_type("") == "secondary"


@pytest.mark.parametrize("road_type,lanes,expected", [
    ("arterial", 2, 3600),
    ("residential", 1, 600),
    ("service", 2, 400),
    ("secondary", 2, 2400),
])
def test_get_road_capacity(road_type: str, lanes: int, expected: int) -> None:
    assert get_road_capacity(road_type, lanes) == expected


def test_compute_congestion_ratio_zero_violations() -> None:
    assert compute_congestion_ratio(0, 1800) == 0.0


def test_compute_congestion_ratio_capped_at_one() -> None:
    result = compute_congestion_ratio(999999, 100)
    assert result == 1.0


def test_compute_congestion_ratio_zero_capacity() -> None:
    assert compute_congestion_ratio(10, 0) == 0.0


@pytest.mark.parametrize("violations,lanes", [(0, 2), (10, 2), (1000, 2)])
def test_estimate_lane_blockage_bounded(violations: int, lanes: int) -> None:
    result = estimate_lane_blockage(violations, lanes)
    assert 0.0 <= result <= 1.0


def test_estimate_lane_blockage_zero_lanes() -> None:
    assert estimate_lane_blockage(100, 0) == 0.0


def test_estimate_propagation_zero_blockage() -> None:
    result = estimate_propagation(0.0, 1800)
    assert isinstance(result, PropagationMetrics)
    assert result.queue_length_vehicles == 0
    assert result.economic_cost_inr == 0.0


def test_estimate_propagation_positive_blockage() -> None:
    result = estimate_propagation(0.5, 1800)
    assert isinstance(result, PropagationMetrics)
    assert result.queue_length_vehicles > 0
    assert result.economic_cost_inr > 0.0
    assert result.avg_delay_per_vehicle_min >= 0.0


def test_compute_zone_congestion_returns_type() -> None:
    result = compute_zone_congestion(100, "MG Main Road")
    assert isinstance(result, ZoneCongestion)
    assert result.road_type == "arterial"
    assert 0.0 <= result.congestion_ratio <= 1.0
    assert 0.0 <= result.lane_blockage_pct <= 100.0


def test_greenshields_flow_free_flow() -> None:
    # At density=0, speed = v_free, flow = 0
    speed, flow = greenshields_flow(0.0, v_free=45.0, k_jam=150.0)
    assert speed == pytest.approx(45.0)
    assert flow == pytest.approx(0.0)


def test_greenshields_flow_jam_density() -> None:
    # At density=k_jam, speed=0, flow=0
    speed, flow = greenshields_flow(150.0, v_free=45.0, k_jam=150.0)
    assert speed == pytest.approx(0.0, abs=1e-6)
    assert flow == pytest.approx(0.0, abs=1e-6)


def test_lwr_shockwave_velocity_zero_density_diff() -> None:
    # Equal upstream/downstream density → no shockwave
    result = lwr_shockwave_velocity(100.0, 50.0, 100.0, 50.0)
    assert result == 0.0
