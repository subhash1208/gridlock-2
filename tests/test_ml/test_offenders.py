"""Tests for src.ml.offenders — repeat offender identification."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.offenders import compute_offender_stats, identify_repeat_offenders
from src.core.types import OffenderStats


@pytest.fixture()
def violations_df() -> pd.DataFrame:
    """DataFrame with one clear repeat offender (KA01, 6 violations)."""
    rows = [
        {"id": i, "vehicle_number": "KA01", "police_station": "Central", "latitude": 12.97, "longitude": 77.59}
        for i in range(6)
    ] + [
        {"id": 10 + i, "vehicle_number": f"KA0{i+2}", "police_station": "East", "latitude": 12.98, "longitude": 77.60}
        for i in range(4)
    ]
    return pd.DataFrame(rows)


def test_identify_repeat_offenders_finds_repeat(violations_df: pd.DataFrame) -> None:
    result = identify_repeat_offenders(violations_df, min_violations=5)
    assert "KA01" in result["vehicle_id"].values


def test_identify_repeat_offenders_threshold(violations_df: pd.DataFrame) -> None:
    """With threshold=7, KA01 (6 violations) should NOT appear."""
    result = identify_repeat_offenders(violations_df, min_violations=7)
    assert len(result) == 0


def test_compute_offender_stats_returns_type(violations_df: pd.DataFrame) -> None:
    offenders = identify_repeat_offenders(violations_df, min_violations=5)
    stats = compute_offender_stats(offenders, total_violations=10)
    assert isinstance(stats, OffenderStats)
    assert stats.total_repeat_offenders >= 1
    assert 0.0 <= stats.violations_by_repeaters_pct <= 100.0
