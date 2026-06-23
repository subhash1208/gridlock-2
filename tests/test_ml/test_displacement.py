"""Tests for src.ml.displacement — zone adjacency and spillover prediction."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.displacement import (
    DETERRENCE_FACTOR,
    build_zone_adjacency,
    predict_displacement,
)
from src.core.types import DisplacementResult


@pytest.fixture()
def four_zone_centroids() -> pd.DataFrame:
    """Four zones — two pairs within 3 km of each other."""
    return pd.DataFrame({
        "zone": ["A", "B", "C", "D"],
        "lat":  [12.97, 12.98, 13.05, 13.06],
        "lon":  [77.59, 77.60, 77.70, 77.71],
        "violation_count": [100, 200, 50, 80],
    })


def test_build_zone_adjacency_adds_edges(four_zone_centroids: pd.DataFrame) -> None:
    graph = build_zone_adjacency(four_zone_centroids, threshold_km=3.0)
    assert graph.number_of_nodes() == 4
    # A and B are ~1.5 km apart — must have edge
    assert graph.has_edge("A", "B")


def test_build_zone_adjacency_no_self_loop(four_zone_centroids: pd.DataFrame) -> None:
    graph = build_zone_adjacency(four_zone_centroids, threshold_km=3.0)
    for node in graph.nodes:
        assert not graph.has_edge(node, node)


def test_predict_displacement_returns_type(four_zone_centroids: pd.DataFrame) -> None:
    graph = build_zone_adjacency(four_zone_centroids, threshold_km=3.0)
    result = predict_displacement(graph, "A", 50.0, four_zone_centroids)
    assert isinstance(result, DisplacementResult)


def test_predict_displacement_deterrence_applied(four_zone_centroids: pd.DataFrame) -> None:
    graph = build_zone_adjacency(four_zone_centroids, threshold_km=3.0)
    result = predict_displacement(graph, "A", 100.0, four_zone_centroids)
    # deterred_count should equal reduction * DETERRENCE_FACTOR
    expected_deterred = int(100 * DETERRENCE_FACTOR)
    assert result.deterred_count == expected_deterred


def test_predict_displacement_unknown_zone_raises(four_zone_centroids: pd.DataFrame) -> None:
    graph = build_zone_adjacency(four_zone_centroids, threshold_km=3.0)
    with pytest.raises(ValueError, match="not found"):
        predict_displacement(graph, "UNKNOWN", 50.0, four_zone_centroids)


def test_predict_displacement_empty_stats() -> None:
    """Single isolated zone — no neighbors, result still valid."""
    df = pd.DataFrame({"zone": ["X"], "lat": [12.97], "lon": [77.59], "violation_count": [100]})
    graph = build_zone_adjacency(df, threshold_km=3.0)
    result = predict_displacement(graph, "X", 50.0, df)
    assert isinstance(result, DisplacementResult)
    assert result.displaced_to == []
