"""Unit tests for CorridorService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import CorridorResult
from src.services.corridor_service import CorridorService


class TestGetCorridors:
    def test_returns_list(self, service_df: pd.DataFrame) -> None:
        result = CorridorService(service_df).get_corridors()
        assert isinstance(result, list)

    def test_items_are_corridor_results(self, service_df: pd.DataFrame) -> None:
        result = CorridorService(service_df).get_corridors()
        for item in result:
            assert isinstance(item, CorridorResult)

    def test_corridor_has_at_least_two_zones(self, service_df: pd.DataFrame) -> None:
        result = CorridorService(service_df).get_corridors()
        for corridor in result:
            assert len(corridor.zones) >= 2

    def test_empty_df_returns_empty_list(self) -> None:
        df = pd.DataFrame(columns=["latitude", "longitude", "police_station", "id"])
        result = CorridorService(df).get_corridors()
        assert result == []
