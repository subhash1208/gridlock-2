"""Pydantic model validation tests for src/core/types.py."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.types import (
    AnomalyAlert,
    CPSATDispatch,
    DisplacementResult,
    EnforcementBlindSpot,
    FairnessResult,
    GeoPoint,
    HotspotCluster,
    PAIResult,
    RiskTier,
    ScoredEntity,
    ZoneBase,
)


def test_geopoint_valid() -> None:
    p = GeoPoint(lat=12.9, lon=77.5)
    assert p.lat == 12.9


def test_geopoint_invalid_lat() -> None:
    with pytest.raises(ValidationError):
        GeoPoint(lat=91.0, lon=77.5)


def test_geopoint_invalid_lon() -> None:
    with pytest.raises(ValidationError):
        GeoPoint(lat=12.9, lon=181.0)


def test_zone_base_empty_zone_rejected() -> None:
    with pytest.raises(ValidationError):
        ZoneBase(zone="", lat=12.9, lon=77.5)


def test_scored_entity_score_above_1_rejected() -> None:
    with pytest.raises(ValidationError):
        ScoredEntity(score=1.5, tier=RiskTier.HIGH)


def test_scored_entity_score_below_0_rejected() -> None:
    with pytest.raises(ValidationError):
        ScoredEntity(score=-0.1, tier=RiskTier.LOW)


def test_risk_tier_coercion() -> None:
    s = ScoredEntity(score=0.8, tier="critical")  # type: ignore[arg-type]
    assert s.tier == RiskTier.CRITICAL


def test_hotspot_cluster_creation() -> None:
    h = HotspotCluster(
        cluster_id=1,
        centroid=GeoPoint(lat=12.9, lon=77.6),
        violation_count=100,
        severity=0.8,
        cis=0.7,
        tier=RiskTier.HIGH,
    )
    assert h.violation_count == 100


def test_displacement_result_frozen() -> None:
    d = DisplacementResult(target_zone="X", reduction_pct=30.0)
    with pytest.raises((ValidationError, TypeError)):
        d.target_zone = "Y"  # type: ignore[misc]


def test_fairness_result() -> None:
    f = FairnessResult(
        gini_per_round=[0.3, 0.35, 0.4],
        converges_to=0.4,
        is_stable=True,
    )
    assert len(f.gini_per_round) == 3


def test_pai_result() -> None:
    p = PAIResult(pai=9.0, pei=0.6, area_pct=0.05, interpretation="9x better")
    assert p.pai == 9.0


def test_cpsat_dispatch() -> None:
    c = CPSATDispatch(
        zone_name="Madiwala",
        officers_assigned=3,
        cis=0.85,
        expected_reduction=50,
        equity_pct=30.0,
    )
    assert c.officers_assigned == 3


def test_anomaly_alert_hour_bounds() -> None:
    with pytest.raises(ValidationError):
        AnomalyAlert(zone="X", hour=25)


def test_enforcement_blind_spot() -> None:
    b = EnforcementBlindSpot(
        zone="X",
        gap_start_hour=22,
        gap_end_hour=6,
        gap_length_hours=8,
    )
    assert b.gap_length_hours == 8
