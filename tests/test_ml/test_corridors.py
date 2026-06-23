"""Tests for src.ml.corridors — congestion corridor detection."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.corridors import build_violation_graph, detect_corridors


@pytest.fixture()
def linear_cluster() -> pd.DataFrame:
    """5 zones in a roughly linear chain ~1 km apart."""
    return pd.DataFrame({
        "zone": ["Z1", "Z2", "Z3", "Z4", "Z5"],
        "lat":  [12.97, 12.97, 12.97, 12.97, 12.97],
        "lon":  [77.59, 77.60, 77.61, 77.62, 77.63],
        "violation_count": [100, 150, 200, 120, 80],
    })


def test_detect_corridors_linear_cluster(linear_cluster: pd.DataFrame) -> None:
    graph = build_violation_graph(linear_cluster, max_distance_km=2.0)
    corridors = detect_corridors(graph)
    assert len(corridors) >= 1
    # At least the connected component should form a corridor
    assert corridors[0].total_violations > 0


def test_detect_corridors_empty_df() -> None:
    graph = build_violation_graph(pd.DataFrame(columns=["zone", "lat", "lon", "violation_count"]))
    corridors = detect_corridors(graph)
    assert corridors == []


def test_detect_corridors_single_zone() -> None:
    """Single zone cannot form a corridor (need 2+ connected zones)."""
    df = pd.DataFrame({"zone": ["X"], "lat": [12.97], "lon": [77.59], "violation_count": [500]})
    graph = build_violation_graph(df, max_distance_km=2.0)
    corridors = detect_corridors(graph)
    assert corridors == []
