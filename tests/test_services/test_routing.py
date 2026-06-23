"""Unit tests for RoutingService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import PatrolScheduleResult
from src.services.routing_service import RoutingService


class TestGetSchedule:
    def test_returns_patrol_schedule_result(self, service_df: pd.DataFrame) -> None:
        result = RoutingService(service_df).get_schedule()
        assert isinstance(result, PatrolScheduleResult)

    def test_schedule_has_officers(self, service_df: pd.DataFrame) -> None:
        result = RoutingService(service_df).get_schedule(n_officers=2)
        assert len(result.officers) > 0

    def test_n_officers_respected(self, service_df: pd.DataFrame) -> None:
        result = RoutingService(service_df).get_schedule(n_officers=3)
        assert len(result.officers) <= 3
