"""Tests for src.ml.bias_correction — patrol exposure bias and feedback loop."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.bias_correction import (
    _gini,
    apply_bias_correction,
    compute_patrol_exposure,
    compute_time_weights,
    simulate_feedback_loop,
)


@pytest.fixture()
def violations_df() -> pd.DataFrame:
    """Minimal violations DataFrame for bias tests."""
    import pandas as pd
    dates = pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC")
    return pd.DataFrame({
        "police_station": ["A"] * 10 + ["B"] * 10,
        "hour": list(range(10)) + list(range(10)),
        "device_id": [f"d{i}" for i in range(20)],
        "created_datetime": dates,
        "id": range(20),
    })


def test_compute_time_weights_bounded(violations_df: pd.DataFrame) -> None:
    weights = compute_time_weights(violations_df)
    assert weights.min() >= 0.3
    assert weights.max() <= 3.0


def test_compute_patrol_exposure_columns(violations_df: pd.DataFrame) -> None:
    exposure = compute_patrol_exposure(violations_df)
    for col in ["zone", "hour", "device_days", "exposure_density"]:
        assert col in exposure.columns


def test_apply_bias_correction_adds_column() -> None:
    zone_stats = pd.DataFrame({
        "zone": ["A", "B"],
        "violation_count": [100, 200],
    })
    weights = pd.Series({"A": 1.5, "B": 0.5})
    result = apply_bias_correction(zone_stats, weights)
    assert "corrected_count" in result.columns
    assert len(result) == 2


def test_apply_bias_correction_values() -> None:
    zone_stats = pd.DataFrame({"zone": ["A"], "violation_count": [100]})
    weights = pd.Series({"A": 2.0})
    result = apply_bias_correction(zone_stats, weights)
    assert result["corrected_count"].iloc[0] == pytest.approx(200.0)


def test_simulate_feedback_loop_length() -> None:
    scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    result = simulate_feedback_loop(scores, n_rounds=5)
    assert len(result["gini_per_round"]) == 6  # n_rounds + 1


def test_simulate_feedback_loop_uniform_scores_low_gini() -> None:
    scores = np.ones(20)
    result = simulate_feedback_loop(scores, n_rounds=5)
    # Uniform scores → Gini should stay near 0
    assert result["gini_per_round"][0] < 0.1


def test_gini_equal_values_zero() -> None:
    values = np.array([5.0, 5.0, 5.0, 5.0])
    assert _gini(values) == pytest.approx(0.0, abs=1e-6)
