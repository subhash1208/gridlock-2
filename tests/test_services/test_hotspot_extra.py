"""Extra coverage for hotspot_service.py compute_gi_star (lines 185-238).

Mocks getis_ord_gi_star to avoid numba environment issues in the CI test suite,
while still exercising the service-level branching (Empirical Bayes shrinkage,
column assignment, fallback for too-few-cells, custom h3_counts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.services.hotspot_service import HotspotService


@pytest.fixture()
def small_gi_df() -> pd.DataFrame:
    """10-row DataFrame with real Bengaluru H3 res-9 cells."""
    import h3

    lats = np.linspace(12.90, 13.00, 10)
    lons = np.linspace(77.50, 77.60, 10)
    cell_fn = h3.latlng_to_cell if hasattr(h3, "latlng_to_cell") else h3.geo_to_h3
    rows = []
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        cell = cell_fn(lat, lon, 9)
        for j in range(max(1, (i + 1) * 5)):
            rows.append({
                "id": f"V{i}_{j}",
                "h3_cell": cell,
                "latitude": lat,
                "longitude": lon,
                "police_station": "Zone A",
                "hour": j % 24,
                "violation_type_list": ["WRONG PARKING"],
            })
    return pd.DataFrame(rows)


def _mock_gi_star(counts, coords_xy, k_neighbors=6, permutations=99):
    n = len(counts)
    z = np.random.default_rng(0).standard_normal(n)
    p = np.where(z > 2, 0.01, 0.5)
    fdr = p < 0.05
    return z, p, fdr


class TestComputeGiStar:
    def test_returns_dataframe(self, small_gi_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.services.hotspot_service.getis_ord_gi_star", _mock_gi_star)
        result = HotspotService(small_gi_df).compute_gi_star(k_neighbors=3)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, small_gi_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.services.hotspot_service.getis_ord_gi_star", _mock_gi_star)
        result = HotspotService(small_gi_df).compute_gi_star(k_neighbors=3)
        for col in ("h3_cell", "count", "z_score", "p_sim", "is_hotspot"):
            assert col in result.columns

    def test_is_hotspot_boolean(self, small_gi_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.services.hotspot_service.getis_ord_gi_star", _mock_gi_star)
        result = HotspotService(small_gi_df).compute_gi_star(k_neighbors=3)
        assert result["is_hotspot"].dtype == bool

    def test_shrunk_rate_column_present(self, small_gi_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.services.hotspot_service.getis_ord_gi_star", _mock_gi_star)
        result = HotspotService(small_gi_df).compute_gi_star(k_neighbors=3)
        assert "shrunk_rate" in result.columns

    def test_too_few_cells_returns_fallback(self) -> None:
        """When fewer cells than k_neighbors+1, returns fallback with z_score=0."""
        import h3
        cell_fn = h3.latlng_to_cell if hasattr(h3, "latlng_to_cell") else h3.geo_to_h3
        cell = cell_fn(12.97, 77.59, 9)
        tiny = pd.DataFrame({
            "id": ["V1", "V2"],
            "h3_cell": [cell, cell],
            "latitude": [12.97, 12.97],
            "longitude": [77.59, 77.59],
            "police_station": ["Z", "Z"],
            "hour": [9, 10],
            "violation_type_list": [["WRONG PARKING"], ["WRONG PARKING"]],
        })
        result = HotspotService(tiny).compute_gi_star(k_neighbors=5)
        assert (result["z_score"] == 0.0).all()
        assert (result["p_sim"] == 1.0).all()

    def test_custom_h3_counts_accepted(self, small_gi_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.services.hotspot_service.getis_ord_gi_star", _mock_gi_star)
        counts = (
            small_gi_df.groupby("h3_cell")["id"]
            .count()
            .reset_index(name="count")
        )
        result = HotspotService(small_gi_df).compute_gi_star(h3_counts=counts, k_neighbors=3)
        assert len(result) == len(counts)
