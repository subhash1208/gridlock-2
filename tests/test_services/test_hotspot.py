"""Unit tests for HotspotService.

Uses a synthetic DataFrame with three well-separated, tightly packed spatial
clusters so that HDBSCAN reliably identifies at least one non-noise cluster.

Fixture design rationale
------------------------
``HotspotService.compute_clusters()`` pre-aggregates violation records to H3
cell centroids before running HDBSCAN.  Using synthetic H3 cell IDs that are
shared across cluster areas (e.g. ``"cell" + str(i % 9)``) causes all cell
centroids to average out to intermediate positions, destroying cluster
structure.

The corrected fixture assigns each point a *unique* H3 cell ID keyed to its
cluster (e.g. ``"HA_000"`` for cluster A, ``"HB_000"`` for cluster B).  After
H3 aggregation, each cluster contributes ~50 cells with coordinates tightly
concentrated around its true centre.  HDBSCAN then cleanly separates the
three groups.
"""

import numpy as np
import pandas as pd
import pytest

from src.services.hotspot_service import HotspotService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def clustered_df() -> pd.DataFrame:
    """Synthetic DataFrame with three tight, well-separated spatial clusters.

    Cluster layout (within Bengaluru bbox 12.8–13.2 lat, 77.4–77.8 lon):
    - Cluster A: 50 points centred on Koramangala  (12.930, 77.620), std 0.001°
    - Cluster B: 50 points centred on Indiranagar  (12.975, 77.640), std 0.001°
    - Cluster C: 50 points centred on Jayanagar    (12.890, 77.580), std 0.001°
    - Noise:     20 scattered points across the bounding box

    Each point receives a unique H3 cell ID scoped to its cluster so that the
    H3-aggregation step inside ``compute_clusters()`` preserves spatial
    separation rather than averaging it away.

    Minimum inter-cluster separation:
    - A → B ≈ 5.6 km
    - A → C ≈ 5.2 km
    - B → C ≈ 9.7 km
    """
    rng = np.random.default_rng(42)

    # (centre_lat, centre_lon, police_station, cluster_tag)
    cluster_specs = [
        (12.930, 77.620, "Koramangala", "A"),
        (12.975, 77.640, "Indiranagar", "B"),
        (12.890, 77.580, "Jayanagar",   "C"),
    ]

    rows: list[dict] = []

    for clat, clon, station, tag in cluster_specs:
        n = 50
        lats = rng.normal(clat, 0.001, n)
        lons = rng.normal(clon, 0.001, n)
        for i in range(n):
            rows.append({
                "id": f"{tag}{i:04d}",
                "latitude": float(lats[i]),
                "longitude": float(lons[i]),
                "police_station": station,
                "hour": int(rng.integers(0, 24)),
                # Unique H3 cell per point, namespace-scoped to cluster tag so
                # H3 aggregation centroids stay near the true cluster centre.
                "h3_cell": f"H{tag}_{i:03d}",
                "violation_type_list": ["WRONG PARKING"],
                "vehicle_number": f"KA01{tag}B{i:04d}",
            })

    # Sparse noise — unique cells, scattered across Bengaluru bbox
    n_noise = 20
    noise_lats = rng.uniform(12.82, 13.18, n_noise)
    noise_lons = rng.uniform(77.42, 77.78, n_noise)
    for i in range(n_noise):
        rows.append({
            "id": f"N{i:04d}",
            "latitude": float(noise_lats[i]),
            "longitude": float(noise_lons[i]),
            "police_station": "Other",
            "hour": int(rng.integers(0, 24)),
            "h3_cell": f"HN_{i:03d}",
            "violation_type_list": ["WRONG PARKING"],
            "vehicle_number": f"KA01NB{i:04d}",
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHotspotService:
    """Tests for HotspotService.compute_clusters and get_hotspot_summary."""

    def test_compute_clusters_adds_column(self, clustered_df: pd.DataFrame) -> None:
        """compute_clusters must add a 'cluster' column to the DataFrame."""
        svc = HotspotService(clustered_df)
        result = svc.compute_clusters(min_cluster_size=10)
        assert "cluster" in result.columns

    def test_cluster_labels_are_integers(self, clustered_df: pd.DataFrame) -> None:
        """All cluster labels must be integers."""
        svc = HotspotService(clustered_df)
        result = svc.compute_clusters(min_cluster_size=10)
        assert result["cluster"].dtype.kind == "i"

    def test_produces_at_least_one_non_noise_cluster(
        self, clustered_df: pd.DataFrame
    ) -> None:
        """With three dense clusters, HDBSCAN should find at least one cluster."""
        svc = HotspotService(clustered_df)
        result = svc.compute_clusters(min_cluster_size=10)
        assert (result["cluster"] >= 0).any(), (
            "HDBSCAN returned all noise — verify cluster separation and min_cluster_size"
        )

    def test_hotspot_summary_schema(self, clustered_df: pd.DataFrame) -> None:
        """get_hotspot_summary must return HotspotCluster objects with required fields."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        summaries = svc.get_hotspot_summary()
        assert len(summaries) > 0, "Expected at least one non-noise cluster"
        for item in summaries:
            assert hasattr(item, "cluster_id")
            assert hasattr(item, "centroid")
            assert hasattr(item.centroid, "lat")
            assert hasattr(item.centroid, "lon")
            assert hasattr(item, "violation_count")
            assert hasattr(item, "severity")
            assert hasattr(item, "dominant_violation")
            assert hasattr(item, "police_station")

    def test_hotspot_summary_sorted_by_count(self, clustered_df: pd.DataFrame) -> None:
        """Summaries must be sorted by violation_count descending."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        summaries = svc.get_hotspot_summary()
        counts = [s.violation_count for s in summaries]
        assert counts == sorted(counts, reverse=True)

    def test_severity_is_in_range(self, clustered_df: pd.DataFrame) -> None:
        """Each cluster's severity score must be within [0.0, 1.0]."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        for item in svc.get_hotspot_summary():
            assert 0.0 <= item.severity <= 1.0, (
                f"severity {item.severity} out of range for cluster {item.cluster_id}"
            )

    def test_centroids_within_bengaluru_bbox(self, clustered_df: pd.DataFrame) -> None:
        """Cluster centroids must fall within the Bengaluru bounding box."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        for item in svc.get_hotspot_summary():
            assert 12.8 <= item.centroid.lat <= 13.2, (
                f"centroid_lat {item.centroid.lat} outside bbox"
            )
            assert 77.4 <= item.centroid.lon <= 77.8, (
                f"centroid_lon {item.centroid.lon} outside bbox"
            )

    def test_summary_without_prior_compute_triggers_clustering(
        self, clustered_df: pd.DataFrame
    ) -> None:
        """get_hotspot_summary must call compute_clusters lazily if needed."""
        svc = HotspotService(clustered_df)
        # Do NOT call compute_clusters explicitly — summary should still work
        summaries = svc.get_hotspot_summary()
        # Not asserting cluster count — just verifying no exception is raised
        assert isinstance(summaries, list)

    def test_violation_count_positive(self, clustered_df: pd.DataFrame) -> None:
        """Every cluster must report a positive violation count."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        for item in svc.get_hotspot_summary():
            assert item.violation_count > 0

    def test_dominant_violation_is_string(self, clustered_df: pd.DataFrame) -> None:
        """dominant_violation must be a non-empty string."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        for item in svc.get_hotspot_summary():
            assert isinstance(item.dominant_violation, str)
            assert len(item.dominant_violation) > 0

    def test_zone_is_string(self, clustered_df: pd.DataFrame) -> None:
        """police_station must be a non-empty string."""
        svc = HotspotService(clustered_df)
        svc.compute_clusters(min_cluster_size=10)
        for item in svc.get_hotspot_summary():
            assert isinstance(item.police_station, str)
            assert len(item.police_station) > 0
