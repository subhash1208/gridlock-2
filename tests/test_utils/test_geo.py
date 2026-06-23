"""Tests for src/utils/geo.py geospatial utilities."""

from __future__ import annotations

import pytest

from src.utils.geo import distance_to_city_center, haversine_distance, h3_to_lat_lon, is_within_bbox
from src.utils.constants import BENGALURU_CENTER


def test_haversine_known_distance() -> None:
    # MG Road (12.9756, 77.6057) → Koramangala (12.9352, 77.6245): ~5 km
    dist = haversine_distance(12.9756, 77.6057, 12.9352, 77.6245)
    assert 4_000 < dist < 7_000, f"Expected ~5km, got {dist:.0f}m"


def test_haversine_zero_for_same_point() -> None:
    dist = haversine_distance(12.9716, 77.5946, 12.9716, 77.5946)
    assert dist == pytest.approx(0.0, abs=1e-6)


def test_haversine_symmetric() -> None:
    d1 = haversine_distance(12.9, 77.5, 13.0, 77.6)
    d2 = haversine_distance(13.0, 77.6, 12.9, 77.5)
    assert d1 == pytest.approx(d2, rel=1e-9)


def test_is_within_bbox_inside() -> None:
    assert is_within_bbox(12.9716, 77.5946) is True


def test_is_within_bbox_outside() -> None:
    assert is_within_bbox(13.5, 77.5) is False  # north of Bengaluru


def test_h3_to_lat_lon_returns_close_centroid() -> None:
    from src.utils.geo import geo_to_h3
    cell = geo_to_h3(12.9716, 77.5946, 9)
    lat, lon = h3_to_lat_lon(cell)
    # Centroid should be within ~200m of the original point
    dist = haversine_distance(12.9716, 77.5946, lat, lon)
    assert dist < 300, f"H3 centroid too far: {dist:.0f}m"


def test_distance_to_city_center_at_center() -> None:
    dist = distance_to_city_center(BENGALURU_CENTER[0], BENGALURU_CENTER[1])
    assert dist == pytest.approx(0.0, abs=1.0)
