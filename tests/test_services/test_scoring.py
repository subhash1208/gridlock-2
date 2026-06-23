"""Unit tests for ScoringService.

Verifies CIS score bounds, weight application, and top-zone ranking using
a small synthetic DataFrame.
"""

import numpy as np
import pandas as pd
import pytest

from src.services.scoring_service import ScoringService, _format_inr


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def scoring_df() -> pd.DataFrame:
    """Synthetic DataFrame with 3 zones of different violation intensities."""
    rng = np.random.default_rng(0)
    n = 300

    zones = ["Madiwala"] * 150 + ["Bellandur"] * 100 + ["Jayanagar"] * 50

    # Madiwala: near city centre, lots of rush-hour violations
    lat_mad  = rng.normal(12.9260, 0.005, 150)
    lon_mad  = rng.normal(77.6199, 0.005, 150)
    lat_bel  = rng.normal(12.9052, 0.005, 100)
    lon_bel  = rng.normal(77.7007, 0.005, 100)
    lat_jay  = rng.normal(12.9250, 0.005, 50)
    lon_jay  = rng.normal(77.5938, 0.005, 50)

    hours = (
        list(rng.integers(7, 10, 80)) + list(rng.integers(0, 24, 70))   # Madiwala peak-heavy
        + list(rng.integers(0, 24, 100))                                  # Bellandur random
        + list(rng.integers(17, 20, 40)) + list(rng.integers(0, 24, 10)) # Jayanagar evening
    )

    return pd.DataFrame({
        "id": [f"ID{i:04d}" for i in range(n)],
        "latitude":  np.concatenate([lat_mad, lat_bel, lat_jay]),
        "longitude": np.concatenate([lon_mad, lon_bel, lon_jay]),
        "police_station": zones,
        "hour": hours,
        "is_weekend": rng.choice([True, False], n),
        "violation_type_list": [["WRONG PARKING"]] * n,
        "h3_cell": ["dummy"] * n,
        "vehicle_type": rng.choice(["Car", "Two Wheeler", "Auto"], n),
        "created_datetime": pd.date_range(
            "2024-01-01", periods=n, freq="3h", tz="Asia/Kolkata"
        ),
    })


# ---------------------------------------------------------------------------
# Tests: CIS bounds and schema
# ---------------------------------------------------------------------------

class TestScoringService:
    """Tests for ScoringService.compute_cis and get_top_zones."""

    def test_cis_scores_in_unit_interval(self, scoring_df: pd.DataFrame) -> None:
        """CIS values must all be in [0, 1]."""
        svc = ScoringService(scoring_df)
        result = svc.compute_cis()
        assert result["cis"].between(0.0, 1.0).all(), (
            f"CIS out of range: min={result['cis'].min()}, max={result['cis'].max()}"
        )

    def test_cis_schema(self, scoring_df: pd.DataFrame) -> None:
        """compute_cis must return all required columns."""
        svc = ScoringService(scoring_df)
        result = svc.compute_cis()
        required = {
            "police_station", "violation_count",
            "centroid_lat", "centroid_lon",
            "freq_score", "severity_score", "peak_hour_frac",
            "centrality_score", "cis",
        }
        assert required.issubset(set(result.columns))

    def test_cis_sorted_descending(self, scoring_df: pd.DataFrame) -> None:
        """compute_cis output must be sorted by CIS descending."""
        svc = ScoringService(scoring_df)
        result = svc.compute_cis()
        scores = result["cis"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_highest_count_zone_has_highest_freq_score(
        self, scoring_df: pd.DataFrame
    ) -> None:
        """Zone with most violations should have freq_score ≈ 1.0."""
        svc = ScoringService(scoring_df)
        result = svc.compute_cis()
        max_count_zone = scoring_df["police_station"].value_counts().idxmax()
        row = result[result["police_station"] == max_count_zone].iloc[0]
        assert abs(row["freq_score"] - 1.0) < 1e-6

    def test_get_top_zones_economic_columns(self, scoring_df: pd.DataFrame) -> None:
        """get_top_zones must include economic_impact_inr and rank columns."""
        svc = ScoringService(scoring_df)
        top = svc.get_top_zones(n=3)
        assert "economic_impact_inr" in top.columns
        assert "economic_impact_label" in top.columns
        assert "rank" in top.columns
        assert list(top["rank"]) == [1, 2, 3]

    def test_economic_impact_positive(self, scoring_df: pd.DataFrame) -> None:
        """Economic impact must be strictly positive for all zones."""
        svc = ScoringService(scoring_df)
        top = svc.get_top_zones()
        assert (top["economic_impact_inr"] > 0).all()


# ---------------------------------------------------------------------------
# Tests: _format_inr helper
# ---------------------------------------------------------------------------

class TestFormatInr:
    """Tests for the INR formatting helper."""

    @pytest.mark.parametrize("amount,expected_suffix", [
        (50_000,       "₹"),
        (1_00_000,     "L"),
        (1_00_00_000,  "Cr"),
        (5_00_00_000,  "Cr"),
    ])
    def test_format_uses_correct_unit(self, amount: float, expected_suffix: str) -> None:
        label = _format_inr(amount)
        assert expected_suffix in label

    def test_format_raw_below_lakh(self) -> None:
        label = _format_inr(9_999)
        assert "₹" in label
        assert "L" not in label
        assert "Cr" not in label
