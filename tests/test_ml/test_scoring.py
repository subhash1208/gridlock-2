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


# ---------------------------------------------------------------------------
# Additional tests: PAI, PEI, score_violation_risk
# ---------------------------------------------------------------------------
import numpy as np

from src.ml.scoring import compute_pai, compute_pei, score_violation_risk


class TestPaiPei:
    def test_compute_pai_perfect_predictions(self) -> None:
        """Perfect predictor captures all violations in top area → PAI > 1."""
        actual = np.array([0, 0, 0, 0, 100], dtype=float)
        predicted = np.array([0.1, 0.2, 0.3, 0.4, 1.0])  # last zone ranked highest
        pai = compute_pai(predicted, actual, area_pct=0.20)
        assert pai > 1.0

    def test_compute_pai_random_approx_one(self) -> None:
        """Uniform predicted scores → PAI ≈ 1 (no better than random)."""
        rng = np.random.default_rng(0)
        actual = rng.integers(10, 100, size=100).astype(float)
        predicted = np.ones(100)
        pai = compute_pai(predicted, actual, area_pct=0.20)
        assert pai == pytest.approx(1.0, rel=0.5)  # within 50% of 1.0

    def test_compute_pei_bounded(self) -> None:
        rng = np.random.default_rng(1)
        actual = rng.integers(1, 500, size=50).astype(float)
        predicted = rng.uniform(0, 1, size=50)
        pei = compute_pei(predicted, actual, area_pct=0.10)
        assert 0.0 <= pei <= 1.0

    def test_score_violation_risk_has_risk_score_key(self) -> None:
        result = score_violation_risk(
            violation_count_at_location=50,
            is_repeat_vehicle=True,
            severity_weight=0.8,
            is_peak_hour=True,
            is_at_junction=True,
            is_heavy_vehicle=False,
        )
        assert "risk_score" in result
        assert 0.0 <= result["risk_score"] <= 100.0



# ---------------------------------------------------------------------------
# Additional coverage for lines 290-330, 384-404, 515-535
# ---------------------------------------------------------------------------

from src.ml.scoring import (
    compute_evidence_confidence,
    compute_peak_concentration,
    compute_cis_scores,
    score_violation_risk,
    compute_pai,
    compute_pei,
)


def _zone_df(**overrides) -> pd.DataFrame:
    """Minimal zone_stats DataFrame for compute_cis_scores."""
    base = {
        "zone": ["Z1", "Z2"],
        "violation_count": [100, 500],
        "avg_severity": [0.5, 0.8],
        "peak_hour_fraction": [0.4, 0.7],
        "distance_to_center": [3000.0, 500.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestCisScoresEdgeCases:
    def test_single_zone(self) -> None:
        """Single-zone DataFrame — CIS should be in [0, 1]."""
        df = pd.DataFrame({
            "zone": ["only"],
            "violation_count": [42],
            "avg_severity": [0.6],
            "peak_hour_fraction": [0.5],
            "distance_to_center": [1000.0],
        })
        result = compute_cis_scores(df)
        assert len(result) == 1
        assert 0.0 <= result["cis"].iloc[0] <= 1.0
        # Single zone with non-zero distance: 1 - (1000/1000) = 0.0
        assert result["centrality_score"].iloc[0] == pytest.approx(0.0)

    def test_all_zero_violations(self) -> None:
        """All-zero violation counts → freq_score = 0 for all zones."""
        df = _zone_df(violation_count=[0, 0])
        result = compute_cis_scores(df)
        assert (result["freq_score"] == 0.0).all()

    def test_persistence_column_used_when_present(self) -> None:
        df = _zone_df()
        df["persistence"] = [0.9, 0.1]
        result = compute_cis_scores(df)
        assert "persistence_score" in result.columns
        assert result["persistence_score"].iloc[0] == pytest.approx(0.9)

    def test_contrastive_explanation_present(self) -> None:
        result = compute_cis_scores(_zone_df())
        assert "contrastive_explanation" in result.columns
        assert result["contrastive_explanation"].str.len().min() > 0

    def test_invalid_weights_raises(self) -> None:
        with pytest.raises(ValueError, match="sum to 1.0"):
            compute_cis_scores(
                _zone_df(),
                weights={"frequency": 0.5, "severity": 0.5, "peak_hour_fraction": 0.5, "centrality": 0.5},
            )


class TestEvidenceConfidence:
    def test_zero_count_returns_zero(self) -> None:
        result = compute_evidence_confidence(np.array([0]))
        assert result[0] == pytest.approx(0.0)

    def test_target_count_returns_one(self) -> None:
        result = compute_evidence_confidence(np.array([500]), target_n=500)
        assert result[0] == pytest.approx(1.0)

    def test_above_target_capped_at_one(self) -> None:
        result = compute_evidence_confidence(np.array([10_000]), target_n=500)
        assert result[0] == pytest.approx(1.0)

    def test_monotonically_increasing(self) -> None:
        counts = np.array([0, 10, 50, 100, 500])
        result = compute_evidence_confidence(counts)
        assert all(result[i] <= result[i + 1] for i in range(len(result) - 1))


class TestPeakConcentration:
    def test_all_zero_returns_zero(self) -> None:
        assert compute_peak_concentration(np.zeros(24)) == pytest.approx(0.0)

    def test_single_peak_hour(self) -> None:
        counts = np.zeros(24)
        counts[9] = 100
        result = compute_peak_concentration(counts, top_k=3)
        assert result == pytest.approx(1.0)

    def test_uniform_distribution(self) -> None:
        counts = np.ones(24) * 10
        result = compute_peak_concentration(counts, top_k=3)
        assert result == pytest.approx(3 / 24, rel=1e-4)


class TestScoreViolationRiskVariants:
    def test_critical_heavy_peak(self) -> None:
        result = score_violation_risk(
            violation_count_at_location=1000,
            is_repeat_vehicle=True,
            severity_weight=1.0,
            is_peak_hour=True,
            is_at_junction=True,
            is_heavy_vehicle=True,
        )
        assert result["risk_category"] == "CRITICAL"
        assert result["recommended_action"] == "TOW_AWAY"

    def test_low_risk_profile(self) -> None:
        result = score_violation_risk(
            violation_count_at_location=1,
            is_repeat_vehicle=False,
            severity_weight=0.1,
            is_peak_hour=False,
            is_at_junction=False,
            is_heavy_vehicle=False,
        )
        assert result["risk_category"] in ("LOW", "MEDIUM")

    def test_breakdown_keys_present(self) -> None:
        result = score_violation_risk(10, False, 0.5, False, False, False)
        assert set(result["breakdown"].keys()) == {
            "density", "repeat_pattern", "severity", "peak_hour", "junction", "vehicle_size"
        }

    def test_repeat_offender_action(self) -> None:
        result = score_violation_risk(
            violation_count_at_location=400,
            is_repeat_vehicle=True,
            severity_weight=0.5,
            is_peak_hour=False,
            is_at_junction=True,
            is_heavy_vehicle=False,
        )
        assert result["recommended_action"] == "REPEAT_OFFENDER_ACTION"


class TestPaiPeiAdditional:
    def test_pai_at_100pct_area_is_one(self) -> None:
        actual = np.array([10, 20, 30, 40], dtype=float)
        predicted = np.array([0.1, 0.2, 0.3, 0.4])
        pai = compute_pai(predicted, actual, area_pct=1.0)
        # 100% area captures 100% violations → PAI = 100% / 100% = 1.0
        assert pai == pytest.approx(1.0, rel=0.01)

    def test_pei_perfect_predictor_is_one(self) -> None:
        actual = np.array([0, 0, 0, 100], dtype=float)
        predicted = np.array([0.1, 0.2, 0.3, 1.0])
        pei = compute_pei(predicted, actual, area_pct=0.25)
        assert pei == pytest.approx(1.0, rel=1e-4)
