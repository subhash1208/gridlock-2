"""Tests for src.ml.routing — patrol schedule generation."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.routing import compute_patrol_schedule
from src.core.types import OfficerSchedule


@pytest.fixture()
def zone_stats() -> pd.DataFrame:
    return pd.DataFrame({
        "zone": ["Central", "East", "West", "North"],
        "lat":  [12.97, 12.98, 12.96, 12.99],
        "lon":  [77.59, 77.60, 77.58, 77.59],
        "violation_count": [200, 150, 100, 120],
        "priority_score": [0.9, 0.7, 0.5, 0.6],
    })


@pytest.fixture()
def hourly_demand(zone_stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone in zone_stats["zone"]:
        for hour in range(8, 16):
            rows.append({"zone": zone, "hour": hour, "demand_count": 10})
    return pd.DataFrame(rows)


def test_compute_patrol_schedule_returns_list(
    zone_stats: pd.DataFrame, hourly_demand: pd.DataFrame
) -> None:
    result = compute_patrol_schedule(zone_stats, hourly_demand, n_officers=2)
    assert isinstance(result, list)
    assert all(isinstance(s, OfficerSchedule) for s in result)


def test_compute_patrol_schedule_officer_count(
    zone_stats: pd.DataFrame, hourly_demand: pd.DataFrame
) -> None:
    result = compute_patrol_schedule(zone_stats, hourly_demand, n_officers=3)
    assert len(result) == 3


def test_compute_patrol_schedule_single_officer(
    zone_stats: pd.DataFrame, hourly_demand: pd.DataFrame
) -> None:
    result = compute_patrol_schedule(zone_stats, hourly_demand, n_officers=1)
    assert len(result) == 1
    assert isinstance(result[0], OfficerSchedule)
    assert len(result[0].schedule) > 0
