"""Unit tests for OffenderService."""
from __future__ import annotations

import pandas as pd
import pytest

from src.core.types import OffenderReport
from src.services.offender_service import OffenderService


class TestGetTopOffenders:
    def test_returns_offender_report(self, service_df: pd.DataFrame) -> None:
        result = OffenderService(service_df).get_top_offenders()
        assert isinstance(result, OffenderReport)

    def test_has_summary_field(self, service_df: pd.DataFrame) -> None:
        result = OffenderService(service_df).get_top_offenders()
        assert hasattr(result, "summary")
        assert hasattr(result, "top_offenders")

    def test_top_n_limits_results(self, service_df: pd.DataFrame) -> None:
        result = OffenderService(service_df).get_top_offenders(top_n=3)
        assert len(result.top_offenders) <= 3

    def test_cached_result_for_default_params(self, service_df: pd.DataFrame) -> None:
        """Default params hit precomputed cache — same object returned."""
        svc = OffenderService(service_df)
        first = svc.get_top_offenders()
        second = svc.get_top_offenders()
        assert first is second
