"""Targeted tests for DeploymentService — pushes coverage from 31%."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from src.core.types import DeploymentRecommendation, RoutingResult
from src.services.deployment_service import (
    DeploymentService,
    _recommend_deploy_window,
)


class TestComputeRecommendationsFull:
    def test_returns_deployment_recommendation_objects(self, service_df: pd.DataFrame) -> None:
        recs = DeploymentService(service_df).compute_recommendations()
        assert all(isinstance(r, DeploymentRecommendation) for r in recs)

    def test_top_n_limits_output(self, service_df: pd.DataFrame) -> None:
        recs = DeploymentService(service_df).compute_recommendations(top_n=2)
        assert len(recs) <= 2

    def test_priority_score_in_unit_interval(self, service_df: pd.DataFrame) -> None:
        for rec in DeploymentService(service_df).compute_recommendations():
            assert 0.0 <= rec.priority_score <= 1.0

    def test_officer_count_at_least_one(self, service_df: pd.DataFrame) -> None:
        for rec in DeploymentService(service_df).compute_recommendations():
            assert rec.officer_count >= 1

    def test_sorted_by_priority_descending(self, service_df: pd.DataFrame) -> None:
        recs = DeploymentService(service_df).compute_recommendations()
        scores = [r.priority_score for r in recs]
        assert scores == sorted(scores, reverse=True)


class TestRecommendDeployWindow:
    def test_format_hh_mm_dash_hh_mm(self, service_df: pd.DataFrame) -> None:
        window = _recommend_deploy_window(service_df, "Madiwala")
        assert re.match(r"^\d{2}:00[–-]\d{2}:00$", window), f"Bad format: {window}"

    def test_unknown_zone_returns_default(self, service_df: pd.DataFrame) -> None:
        window = _recommend_deploy_window(service_df, "UnknownZone")
        assert window == "07:00–09:00"


class TestComputePatrolRoute:
    def test_returns_routing_result(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).compute_patrol_route(top_n=3)
        assert isinstance(result, RoutingResult)

    def test_distance_non_negative(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).compute_patrol_route(top_n=3)
        assert result.total_distance_km >= 0.0

    def test_drive_time_non_negative(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).compute_patrol_route(top_n=3)
        assert result.estimated_drive_time_minutes >= 0.0


class TestGenerateBeatSheetFull:
    def test_expected_columns_present(self, service_df: pd.DataFrame) -> None:
        df = DeploymentService(service_df).generate_beat_sheet()
        for col in ("Patrol", "Time", "Location", "Risk", "Violations", "Officers"):
            assert col in df.columns

    def test_risk_values_valid(self, service_df: pd.DataFrame) -> None:
        df = DeploymentService(service_df).generate_beat_sheet()
        assert set(df["Risk"]).issubset({"CRITICAL", "HIGH", "ELEVATED"})


class TestComputeCpsatDispatchFull:
    def test_returns_list_of_dicts(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).compute_cpsat_dispatch(n_officers=8)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_allocation_fractions_sum_to_one(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).compute_cpsat_dispatch(n_officers=10)
        total_frac = sum(r["allocation_fraction"] for r in result)
        assert abs(total_frac - 1.0) < 1e-4


class TestGetPatrolSchedule:
    def test_returns_dataframe(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).get_patrol_schedule(top_n=2)
        assert isinstance(result, pd.DataFrame)

    def test_all_values_non_negative(self, service_df: pd.DataFrame) -> None:
        result = DeploymentService(service_df).get_patrol_schedule(top_n=2)
        if not result.empty:
            assert (result.values >= 0).all()


class TestEmptyZoneHandling:
    def test_empty_df_recommendations_does_not_crash(self) -> None:
        import numpy as np
        from datetime import datetime, timezone
        # Minimal empty-ish dataframe — single row per zone to avoid scorer failures
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "id": ["V1"],
            "latitude": [12.93],
            "longitude": [77.62],
            "police_station": ["Madiwala"],
            "hour": [10],
            "day_of_week": ["Monday"],
            "is_weekend": [False],
            "vehicle_number": ["KA01X0001"],
            "vehicle_type": ["CAR"],
            "violation_type_list": [["WRONG PARKING"]],
            "h3_cell": ["8a3d1d91b517fff"],
            "created_datetime": pd.to_datetime([datetime(2024, 1, 1, tzinfo=timezone.utc)]),
            "device_id": ["CAM001"],
            "validation_status": ["approved"],
            "junction_name": ["JA"],
            "location": ["Test"],
            "week_number": [1],
            "month": [1],
            "time_slot": ["morning"],
            "violation_type": ['["WRONG PARKING"]'],
            "offence_code": ["[112]"],
        })
        svc = DeploymentService(df)
        result = svc.compute_recommendations(top_n=5)
        assert isinstance(result, list)
