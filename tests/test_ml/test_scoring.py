"""Tests for src.ml.scoring — Congestion Impact Score computation."""
from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from src.ml.scoring import compute_cis_scores, DEFAULT_CIS_WEIGHTS


class TestComputeCisScores:
    """Validate CIS formula produces correct bounded output."""

    @pytest.fixture()
    def sample_zone_stats(self) -> pd.DataFrame:
        """Create a minimal zone stats DataFrame for testing."""
        return pd.DataFrame({
            "h3_cell": ["cell_a", "cell_b", "cell_c"],
            "violation_count": [10, 100, 500],
            "avg_severity": [0.5, 0.7, 1.0],
            "peak_hour_fraction": [0.3, 0.6, 0.9],
            "distance_to_center": [5.0, 2.0, 0.5],
        })

    def test_cis_range_zero_to_one(self, sample_zone_stats: pd.DataFrame) -> None:
        """CIS scores must always be in [0, 1] range."""
        result = compute_cis_scores(sample_zone_stats)
        assert result["cis"].min() >= 0.0
        assert result["cis"].max() <= 1.0

    def test_output_has_cis_column(self, sample_zone_stats: pd.DataFrame) -> None:
        """Result DataFrame must contain a 'cis' column."""
        result = compute_cis_scores(sample_zone_stats)
        assert "cis" in result.columns

    def test_row_count_preserved(self, sample_zone_stats: pd.DataFrame) -> None:
        """Output must have same number of rows as input."""
        result = compute_cis_scores(sample_zone_stats)
        assert len(result) == len(sample_zone_stats)

    def test_higher_violations_higher_score(self) -> None:
        """More violations should produce a higher CIS score."""
        df = pd.DataFrame({
            "h3_cell": ["low", "high"],
            "violation_count": [5, 500],
            "avg_severity": [0.7, 0.7],
            "peak_hour_fraction": [0.5, 0.5],
            "distance_to_center": [3.0, 3.0],
        })
        result = compute_cis_scores(df)
        scores = result.set_index("h3_cell")["cis"]
        assert scores["high"] > scores["low"]

    def test_custom_weights_accepted(self, sample_zone_stats: pd.DataFrame) -> None:
        """Custom weight dict should override default weights."""
        custom = {"frequency": 1.0, "severity": 0.0, "peak_hour_fraction": 0.0, "centrality": 0.0}
        result = compute_cis_scores(sample_zone_stats, weights=custom)
        assert "cis" in result.columns
        assert result["cis"].max() <= 1.0

    @given(count=st.integers(min_value=1, max_value=10000))
    @settings(max_examples=20)
    def test_score_monotonic_with_count(self, count: int) -> None:
        """Property: CIS is monotonically non-decreasing with violation count."""
        df = pd.DataFrame({
            "h3_cell": ["a", "b"],
            "violation_count": [count, count + 1],
            "avg_severity": [0.7, 0.7],
            "peak_hour_fraction": [0.5, 0.5],
            "distance_to_center": [2.0, 2.0],
        })
        result = compute_cis_scores(df)
        scores = result.sort_values("violation_count")["cis"].tolist()
        assert scores[1] >= scores[0]
