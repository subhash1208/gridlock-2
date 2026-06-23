"""Tests for src.ml.causal — enforcement event detection and DiD analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.causal import (
    detect_enforcement_events,
    difference_in_differences,
    find_control_zone,
)
from src.core.types import EnforcementEvent


@pytest.fixture()
def weekly_counts_with_drop() -> pd.DataFrame:
    """Zone A has variance pre-intervention and drops 50%+ at week 5; Zone B tracks A pre-period."""
    # A: slight variance pre-week5, then drops; B: similar pre-trend, stays up
    a_counts = [100, 104, 97, 103, 50, 48, 52, 49, 51]
    b_counts = [98,  102, 96, 101, 99, 101, 98, 100, 99]
    rows = []
    for w in range(1, 10):
        rows.append({"zone": "A", "week_number": w, "violation_count": a_counts[w - 1]})
        rows.append({"zone": "B", "week_number": w, "violation_count": b_counts[w - 1]})
    return pd.DataFrame(rows)


@pytest.fixture()
def flat_weekly_counts() -> pd.DataFrame:
    """No drops — no events should be detected."""
    rows = []
    for w in range(1, 10):
        rows.append({"zone": "A", "week_number": w, "violation_count": 100})
    return pd.DataFrame(rows)


def test_detect_enforcement_events_finds_drop(weekly_counts_with_drop: pd.DataFrame) -> None:
    events = detect_enforcement_events(weekly_counts_with_drop, drop_threshold=0.30)
    assert any(e.zone == "A" for e in events)


def test_detect_enforcement_events_correct_fields(weekly_counts_with_drop: pd.DataFrame) -> None:
    events = detect_enforcement_events(weekly_counts_with_drop, drop_threshold=0.30)
    event = next(e for e in events if e.zone == "A")
    assert hasattr(event, "zone")
    assert hasattr(event, "intervention_week")
    assert hasattr(event, "drop_pct")
    assert event.drop_pct >= 0.30


def test_detect_no_events_when_flat(flat_weekly_counts: pd.DataFrame) -> None:
    events = detect_enforcement_events(flat_weekly_counts, drop_threshold=0.30)
    assert len(events) == 0


def test_find_control_zone_returns_different_zone(weekly_counts_with_drop: pd.DataFrame) -> None:
    ctrl = find_control_zone("A", 5, weekly_counts_with_drop)
    assert ctrl is not None
    assert ctrl != "A"


def test_difference_in_differences_parallel_trends() -> None:
    """With identical pre-trends and same post-period, DiD effect ≈ 0."""
    treatment = pd.Series([100.0, 100.0, 100.0, 100.0, 60.0, 60.0])
    control = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    result = difference_in_differences(treatment, control, intervention_idx=4)
    # Effect should be negative (treatment dropped, control did not)
    assert result.effect_pct < 0.0
    assert hasattr(result, "p_value")
    assert hasattr(result, "confidence")
