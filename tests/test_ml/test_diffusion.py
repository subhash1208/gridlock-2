"""Tests for src.ml.diffusion — graph diffusion model."""
from __future__ import annotations

import numpy as np
import pytest

from src.ml.diffusion import (
    build_adjacency_matrix,
    compute_coverage_curve,
    diffuse_step,
    fit_diffusion_parameters,
)


@pytest.fixture()
def small_grid() -> tuple[np.ndarray, np.ndarray]:
    """5-zone grid in Bengaluru area."""
    lats = np.array([12.97, 12.98, 12.97, 12.96, 12.98])
    lons = np.array([77.59, 77.59, 77.60, 77.59, 77.60])
    return lats, lons


def test_build_adjacency_matrix_row_normalized(small_grid: tuple) -> None:
    lats, lons = small_grid
    W = build_adjacency_matrix(lats, lons, k=3, sigma_m=400.0)
    row_sums = W.sum(axis=1)
    np.testing.assert_allclose(row_sums, np.ones(len(lats)), atol=1e-6)


def test_diffuse_step_approximately_conserves_total(small_grid: tuple) -> None:
    """Total intensity should not grow under diffusion (alpha + beta ≤ 1)."""
    lats, lons = small_grid
    W = build_adjacency_matrix(lats, lons, k=3, sigma_m=400.0)
    x = np.array([10.0, 5.0, 8.0, 3.0, 6.0])
    x_next = diffuse_step(x, W, alpha=0.8, beta=0.1)
    # With alpha=0.8, beta=0.1: total may decrease slightly (0.9*sum) — not grow
    assert x_next.sum() <= x.sum() * 1.01  # allow 1% numerical tolerance


def test_fit_diffusion_parameters_range(small_grid: tuple) -> None:
    lats, lons = small_grid
    W = build_adjacency_matrix(lats, lons, k=3, sigma_m=400.0)
    rng = np.random.default_rng(42)
    X = rng.uniform(1.0, 10.0, size=(5, 24))
    alpha, beta = fit_diffusion_parameters(X, W, train_hours=list(range(18)))
    # alpha should be in a physically meaningful range
    assert -5.0 < alpha < 5.0
    assert -5.0 < beta < 5.0


def test_compute_coverage_curve_structure(small_grid: tuple) -> None:
    lats, lons = small_grid
    impacts = np.array([10.0, 5.0, 8.0, 3.0, 6.0])
    result = compute_coverage_curve(impacts, lats, lons, max_units=3, cover_radius_m=2000.0)
    assert "curve" in result
    assert "recommended_k" in result
    assert len(result["curve"]) <= 3
