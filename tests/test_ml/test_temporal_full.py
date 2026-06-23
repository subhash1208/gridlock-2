"""Targeted tests for src.ml.temporal — pushes coverage from 50% to ~90%+."""
from __future__ import annotations

import numpy as np
import pytest

from src.ml.temporal import compute_hourly_heatmap, detect_change_points


class TestComputeHourlyHeatmap:
    def test_output_shape(self) -> None:
        hours = np.array([0, 8, 12, 17, 23])
        days = np.array([0, 1, 2, 3, 4])
        out = compute_hourly_heatmap(hours, days)
        assert out.shape == (24, 7)

    def test_count_mode_sums_correctly(self) -> None:
        # Two records at same hour/day should give count=2
        hours = np.array([10, 10, 5])
        days = np.array([3, 3, 1])
        out = compute_hourly_heatmap(hours, days)
        assert out[10, 3] == pytest.approx(2.0)
        assert out[5, 1] == pytest.approx(1.0)

    def test_weighted_mode(self) -> None:
        hours = np.array([8, 8])
        days = np.array([0, 0])
        weights = np.array([1.5, 2.5])
        out = compute_hourly_heatmap(hours, days, weights=weights)
        assert out[8, 0] == pytest.approx(4.0)

    def test_out_of_range_discarded(self) -> None:
        # Hour 25 and day 7 should be silently ignored
        hours = np.array([25, 10])
        days = np.array([7, 2])
        out = compute_hourly_heatmap(hours, days)
        assert out[10, 2] == pytest.approx(1.0)
        assert out.sum() == pytest.approx(1.0)

    def test_empty_input(self) -> None:
        hours = np.array([], dtype=int)
        days = np.array([], dtype=int)
        out = compute_hourly_heatmap(hours, days)
        assert out.shape == (24, 7)
        assert out.sum() == pytest.approx(0.0)

    def test_returns_float(self) -> None:
        hours = np.array([0])
        days = np.array([0])
        out = compute_hourly_heatmap(hours, days)
        assert out.dtype == float


class TestDetectChangePoints:
    def _step_signal(self) -> np.ndarray:
        """A clear step-function signal with one obvious change point."""
        return np.concatenate([np.full(30, 5.0), np.full(30, 50.0)])

    def test_returns_list(self) -> None:
        result = detect_change_points(self._step_signal())
        assert isinstance(result, list)

    def test_last_element_is_signal_length(self) -> None:
        signal = self._step_signal()
        result = detect_change_points(signal)
        assert result[-1] == len(signal)

    def test_detects_at_least_one_change(self) -> None:
        # A clear step function should have at least 1 internal breakpoint
        result = detect_change_points(self._step_signal())
        assert len(result) >= 2  # at least 1 internal + final endpoint

    def test_custom_penalty(self) -> None:
        signal = self._step_signal()
        # Very high penalty → fewer segments (ideally just 1 segment = [len])
        result_high = detect_change_points(signal, penalty=1e6)
        result_low = detect_change_points(signal, penalty=0.1)
        assert len(result_high) <= len(result_low)

    def test_constant_signal(self) -> None:
        signal = np.full(50, 10.0)
        result = detect_change_points(signal)
        # Constant signal should produce minimal segments
        assert result[-1] == 50
