"""Tests for src.ml.patterns — violation co-occurrence and vehicle profiles."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.patterns import (
    compute_cooccurrence_matrix,
    compute_vehicle_violation_profile,
    get_top_cooccurrence_pairs,
)
from src.core.types import CooccurrencePair


@pytest.fixture()
def violation_lists() -> pd.Series:
    """Synthetic violation_type_list column."""
    return pd.Series([
        ["WRONG PARKING", "NO PARKING"],
        ["WRONG PARKING"],
        ["WRONG PARKING", "NO PARKING"],
        ["NO PARKING"],
        ["WRONG PARKING", "NO PARKING", "OBSTRUCTION"],
    ])


def test_compute_cooccurrence_matrix_symmetric(violation_lists: pd.Series) -> None:
    matrix = compute_cooccurrence_matrix(violation_lists)
    assert not matrix.empty
    # Symmetric
    import numpy as np
    np.testing.assert_array_equal(matrix.values, matrix.values.T)


def test_get_top_cooccurrence_pairs_returns_type(violation_lists: pd.Series) -> None:
    matrix = compute_cooccurrence_matrix(violation_lists)
    pairs = get_top_cooccurrence_pairs(matrix, top_n=3)
    assert isinstance(pairs, list)
    assert all(isinstance(p, CooccurrencePair) for p in pairs)


def test_compute_cooccurrence_empty_series() -> None:
    result = compute_cooccurrence_matrix(pd.Series([], dtype=object))
    assert result.empty


def test_compute_vehicle_violation_profile() -> None:
    df = pd.DataFrame({
        "vehicle_type": ["CAR", "CAR", "BIKE", "BIKE"],
        "violation_type_list": [
            ["WRONG PARKING"], ["WRONG PARKING"],
            ["NO PARKING"], ["NO PARKING"],
        ],
    })
    result = compute_vehicle_violation_profile(df)
    assert "vehicle_type" in result.columns
    assert "dominant_violation" in result.columns
    assert len(result) == 2
