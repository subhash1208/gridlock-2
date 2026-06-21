"""Tests for src.ml.clustering — pure HDBSCAN spatial clustering."""
from __future__ import annotations

import numpy as np
import pytest

from src.ml.clustering import run_hdbscan


class TestRunHdbscan:
    """Validate HDBSCAN clustering on synthetic geospatial data."""

    def test_returns_labels_matching_input_length(self) -> None:
        """Cluster labels array must match the number of input points."""
        coords = np.radians(
            np.random.uniform(low=[12.9, 77.5], high=[13.0, 77.7], size=(100, 2))
        )
        labels = run_hdbscan(coords, min_cluster_size=5)
        assert len(labels) == 100

    def test_labels_are_integer_type(self) -> None:
        """Labels must be an integer numpy array."""
        coords = np.radians(
            np.random.uniform(low=[12.9, 77.5], high=[13.0, 77.7], size=(50, 2))
        )
        labels = run_hdbscan(coords, min_cluster_size=5)
        assert labels.dtype in (np.int32, np.int64)

    def test_noise_label_present_in_sparse_data(self) -> None:
        """Widely scattered points should produce noise labels (-1)."""
        coords = np.radians(
            np.random.uniform(low=[12.8, 77.4], high=[13.2, 77.8], size=(200, 2))
        )
        labels = run_hdbscan(coords, min_cluster_size=20)
        assert -1 in labels

    def test_finds_clusters_in_dense_data(self) -> None:
        """Tightly clustered input should produce at least 2 non-noise clusters."""
        c1 = np.random.normal(loc=[12.95, 77.60], scale=0.003, size=(60, 2))
        c2 = np.random.normal(loc=[12.97, 77.63], scale=0.003, size=(60, 2))
        c3 = np.random.normal(loc=[13.00, 77.55], scale=0.003, size=(60, 2))
        coords = np.radians(np.vstack([c1, c2, c3]))
        labels = run_hdbscan(coords, min_cluster_size=10)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        assert n_clusters >= 2

    def test_min_cluster_size_respected(self) -> None:
        """No cluster should have fewer points than min_cluster_size."""
        coords = np.radians(
            np.random.normal(loc=[12.97, 77.59], scale=0.01, size=(300, 2))
        )
        min_size = 25
        labels = run_hdbscan(coords, min_cluster_size=min_size)
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            assert np.sum(labels == cluster_id) >= min_size
