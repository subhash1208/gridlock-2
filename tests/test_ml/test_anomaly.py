"""Tests for src.ml.anomaly — zone and temporal anomaly detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.anomaly import compute_astram_correlation, detect_anomalous_zones


@pytest.fixture()
def zone_stats_df() -> pd.DataFrame:
    """10-zone synthetic zone stats for anomaly tests."""
    rng = np.random.default_rng(42)
    counts = rng.integers(50, 500, size=10)
    return pd.DataFrame({
        "zone": [f"Z{i}" for i in range(10)],
        "violation_count": counts,
        "avg_severity": rng.uniform(0.4, 0.9, size=10),
    })


def test_detect_anomalous_zones_adds_columns(zone_stats_df: pd.DataFrame) -> None:
    result = detect_anomalous_zones(zone_stats_df, contamination=0.1)
    assert "anomaly_score" in result.columns
    assert "is_anomaly" in result.columns


def test_detect_anomalous_zones_row_count_preserved(zone_stats_df: pd.DataFrame) -> None:
    result = detect_anomalous_zones(zone_stats_df)
    assert len(result) == len(zone_stats_df)


def test_detect_anomalous_zones_single_zone() -> None:
    """Single row should not crash — fallback handles it."""
    df = pd.DataFrame({"zone": ["X"], "violation_count": [100]})
    result = detect_anomalous_zones(df)
    assert "is_anomaly" in result.columns


def test_detect_anomalous_zones_high_count_flagged() -> None:
    """Zone with extreme count should be flagged as anomaly at high contamination."""
    df = pd.DataFrame({
        "zone": [f"Z{i}" for i in range(20)],
        "violation_count": [50] * 19 + [50000],
    })
    result = detect_anomalous_zones(df, contamination=0.1)
    # The extreme zone (index 19) should be flagged
    assert result.iloc[19]["is_anomaly"] == True  # noqa: E712 — numpy bool


def test_compute_astram_correlation_empty_events() -> None:
    violations = pd.DataFrame({"police_station": ["A"], "id": [1]})
    events = pd.DataFrame()
    result = compute_astram_correlation(violations, events)
    assert result.pearson_r == 0.0
    assert result.n_zones == 0
