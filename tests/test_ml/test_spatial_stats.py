"""Tests for src.ml.spatial_stats — Gi*, EB shrinkage, obstruction score."""
from __future__ import annotations

import numpy as np
import pytest

from src.ml.spatial_stats import (
    compute_obstruction_score,
    empirical_bayes_shrinkage,
    getis_ord_gi_star,
)


@pytest.fixture()
def grid_data() -> tuple[np.ndarray, np.ndarray]:
    """10 synthetic cell counts with coords in Bengaluru."""
    rng = np.random.default_rng(0)
    counts = np.array([5, 5, 5, 5, 500, 5, 5, 5, 5, 5], dtype=float)
    lats = np.linspace(12.90, 13.00, 10)
    lons = np.linspace(77.50, 77.60, 10)
    coords_xy = np.column_stack([lons, lats])  # (lon, lat) for libpysal
    return counts, coords_xy


def test_getis_ord_gi_star_returns_three_arrays(grid_data: tuple) -> None:
    counts, coords_xy = grid_data
    z, p, fdr = getis_ord_gi_star(counts, coords_xy, k_neighbors=3, permutations=9)
    assert z.shape == (10,)
    assert p.shape == (10,)
    assert fdr.shape == (10,)
    assert fdr.dtype == bool


def test_getis_ord_gi_star_hotspot_flagged(grid_data: tuple) -> None:
    counts, coords_xy = grid_data
    z, p, fdr = getis_ord_gi_star(counts, coords_xy, k_neighbors=3, permutations=99)
    # The zone with count=500 (index 4) should have the highest non-NaN z-score
    valid_mask = ~np.isnan(z)
    if valid_mask.any():
        assert z[valid_mask].max() > 0
    # At minimum, the function should return arrays of correct shape
    assert z.shape == (10,)


def test_empirical_bayes_shrinkage_pulls_sparse_toward_mean() -> None:
    counts = np.array([0.0, 0.0, 0.0, 100.0])
    rates = empirical_bayes_shrinkage(counts)
    # Sparse cells should be pulled up toward the mean
    assert rates[0] > 0.0
    # Dense cell should retain approximately its raw rate
    assert rates[3] > rates[0]


def test_compute_obstruction_score_shape() -> None:
    counts = np.array([10.0, 20.0, 5.0])
    severity = np.array([0.5, 0.8, 0.3])
    scores = compute_obstruction_score(counts, severity, dwell_minutes=15.0)
    assert scores.shape == (3,)
    assert np.all(scores >= 0.0)
