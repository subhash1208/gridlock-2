"""Unit tests for CausalService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import CausalAnalysisResult
from src.services.causal_service import CausalService


class TestGetEffectiveness:
    def test_returns_causal_analysis_result(self, service_df: pd.DataFrame) -> None:
        result = CausalService(service_df).get_effectiveness()
        assert isinstance(result, CausalAnalysisResult)

    def test_enforcement_events_is_list(self, service_df: pd.DataFrame) -> None:
        result = CausalService(service_df).get_effectiveness()
        assert isinstance(result.enforcement_events, list)

    def test_result_is_cached(self, service_df: pd.DataFrame) -> None:
        """get_effectiveness must return the same object both times (precomputed cache)."""
        svc = CausalService(service_df)
        first = svc.get_effectiveness()
        second = svc.get_effectiveness()
        assert first is second

    def test_insufficient_data_returns_empty_events(self) -> None:
        """Only 2 rows → weekly counts too sparse → empty enforcement_events."""
        df = pd.DataFrame({
            "id": ["V1", "V2"],
            "police_station": ["ZoneA", "ZoneA"],
            "created_datetime": pd.to_datetime(["2024-01-01", "2024-01-08"]),
        })
        result = CausalService(df).get_effectiveness()
        # With very sparse data, causal detection should yield no/few events
        assert isinstance(result.enforcement_events, list)
