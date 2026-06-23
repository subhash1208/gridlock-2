"""Unit tests for AlertService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import AlertEvent
from src.services.alert_service import AlertService


class TestGetAlerts:
    def test_returns_list(self, service_df: pd.DataFrame) -> None:
        result = AlertService(service_df).get_alerts(hour=8)
        assert isinstance(result, list)

    def test_items_are_alert_events(self, service_df: pd.DataFrame) -> None:
        result = AlertService(service_df).get_alerts(hour=8)
        for item in result:
            assert isinstance(item, AlertEvent)

    def test_explicit_threshold_filters(self, service_df: pd.DataFrame) -> None:
        """With threshold=0, all zones should generate alerts (count >= 0)."""
        result_low = AlertService(service_df).get_alerts(threshold=0, hour=8)
        result_high = AlertService(service_df).get_alerts(threshold=999999, hour=8)
        # Low threshold yields more or equal alerts
        assert len(result_low) >= len(result_high)

    def test_very_high_threshold_no_alerts(self, service_df: pd.DataFrame) -> None:
        result = AlertService(service_df).get_alerts(threshold=999999, hour=8)
        assert result == []

    def test_zone_thresholds_cached_at_init(self, service_df: pd.DataFrame) -> None:
        """zone_p75 thresholds precomputed at init — verify attribute exists."""
        svc = AlertService(service_df)
        assert hasattr(svc, "_zone_p75")
        assert len(svc._zone_p75) > 0
