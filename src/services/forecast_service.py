"""Violation count forecasting using Exponential Smoothing (Holt-Winters).

Provides per-zone weekly forecasts and detection of emerging hotspot H3 cells
based on monthly trend slope analysis.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pymannkendall as mk
import yaml

from src.ml.forecasting import exponential_smoothing_forecast
from src.utils.constants import CONFIG_DIR

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_forecast_cfg() -> dict[str, Any]:
    """Load forecast configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with forecast parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("forecast", {})
    return {}


class ForecastService:
    """Per-zone violation count forecasting and emerging-hotspot detection.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
            Must contain columns: ``created_datetime``, ``police_station``,
            ``id``, ``h3_cell``, ``month``.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_forecast_cfg()
        self._forecast_cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def forecast_zone(
        self,
        zone: str,
        periods: int | None = None,
    ) -> pd.DataFrame:
        """Forecast weekly violation counts for a single zone.

        Fits an additive Exponential Smoothing (Holt-Winters) model on the
        zone's historical weekly count series and extrapolates *periods*
        steps ahead.  Confidence intervals are estimated from historical
        residuals (±1.96 × std dev).

        Args:
            zone: Police station name to forecast.
            periods: Number of future weekly periods to forecast.
                Defaults to ``forecast.periods`` in settings (default 4).

        Returns:
            DataFrame with columns:

        Schema:
            week_start (datetime): ISO week start date.
            forecast (float): Predicted violation count.
            lower_95 (float): Lower bound of 95 % confidence interval.
            upper_95 (float): Upper bound of 95 % confidence interval.
            zone (str): Zone name.

        Raises:
            ValueError: If the zone has fewer than ``min_observations``
                weekly data points.
        """
        n_periods = periods if periods is not None else self._cfg.get("periods", 4)
        cache_key = f"{zone}_{n_periods}"
        if cache_key in self._forecast_cache:
            return self._forecast_cache[cache_key]

        min_obs: int = self._cfg.get("min_observations", 8)
        confidence_level: float = self._cfg.get("confidence_level", 0.95)

        weekly = self._weekly_counts(zone)

        if len(weekly) < min_obs:
            raise ValueError(
                f"Zone '{zone}' has only {len(weekly)} weekly bins "
                f"(minimum required: {min_obs})."
            )

        raw = exponential_smoothing_forecast(
            weekly,
            periods=n_periods,
            confidence_level=confidence_level,
        )

        # Rename to service-level column names and attach zone identifier
        result = raw.rename(columns={"lower": "lower_95", "upper": "upper_95"})
        result["zone"] = zone

        logger.info(
            "Forecast for zone '%s': %d periods, last historical week %s",
            zone, n_periods, weekly.index[-1].date(),
        )
        self._forecast_cache[cache_key] = result
        return result

    def detect_emerging_hotspots(
        self,
        significance_level: float | None = None,
    ) -> pd.DataFrame:
        """Identify H3 cells with statistically significant increasing trends.

        Uses the Mann-Kendall nonparametric trend test (pymannkendall) on
        weekly aggregated counts.  Weekly aggregation (vs monthly) provides
        28+ data points over the dataset window, giving the test sufficient
        statistical power.  Cells where the trend is ``"increasing"`` and
        ``p < significance_level`` are flagged.

        Args:
            significance_level: p-value cutoff for the Mann-Kendall test.
                Defaults to ``forecast.emerging_hotspot_significance`` in
                settings (default 0.05).

        Returns:
            DataFrame of emerging H3 cells, sorted by ``trend_pct``
            descending.

        Schema:
            h3_cell (str): H3 cell index.
            lat (float): Cell centroid latitude.
            lon (float): Cell centroid longitude.
            total_count (int): Historical total violations.
            current_count (int): Violations in the latest week.
            weekly_mean (float): Mean weekly violation count.
            trend_slope (float): Mann-Kendall Sen's slope
                (violations / week).
            trend_pct (float): Slope as % of mean (week-over-week growth).
            p_value (float): Mann-Kendall p-value.
            tau (float): Kendall's Tau correlation coefficient.
        """
        sig = (
            significance_level
            if significance_level is not None
            else self._cfg.get("emerging_hotspot_significance", 0.05)
        )

        # Weekly aggregation for better statistical power (28+ points vs ~7 monthly)
        weekly = (
            self._df.assign(
                week=self._df["created_datetime"].dt.tz_localize(None).dt.to_period("W")
            )
            .groupby(["h3_cell", "week"])["id"]
            .count()
            .reset_index(name="count")
            .sort_values(["h3_cell", "week"])
        )

        rows: list[dict[str, Any]] = []
        for cell, grp in weekly.groupby("h3_cell"):
            if len(grp) < 4:  # Mann-Kendall needs at least 4 points
                continue

            series = grp["count"].values.astype(float)
            result = mk.original_test(series)

            if result.trend == "increasing" and result.p < sig:
                from src.utils.geo import h3_to_lat_lon
                lat, lon = h3_to_lat_lon(cell)
                mean_count = float(series.mean())
                trend_pct = (
                    float(result.slope / mean_count * 100)
                    if mean_count > 0
                    else 0.0
                )
                rows.append({
                    "h3_cell": cell,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "total_count": int(series.sum()),
                    "current_count": int(series[-1]),
                    "weekly_mean": round(mean_count, 2),
                    "trend_slope": round(float(result.slope), 4),
                    "trend_pct": round(trend_pct, 2),
                    "p_value": round(float(result.p), 4),
                    "tau": round(float(result.Tau), 4),
                })

        result_df = pd.DataFrame(rows)
        if not result_df.empty:
            result_df = result_df.sort_values(
                "trend_pct", ascending=False
            ).reset_index(drop=True)

        logger.info(
            "Emerging hotspots: %d H3 cells with significant increasing trend (p<%.2f)",
            len(result_df), sig,
        )
        return result_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def detect_cusum_shifts(
        self,
        significance_threshold: float = 5.0,
    ) -> pd.DataFrame:
        """Detect H3 cells with upward level-shifts using CUSUM control charts.

        Complements Mann-Kendall trend detection by answering *when* a zone
        started deteriorating, not just *whether* it is trending.  Uses a
        one-sided upper CUSUM with drift = 0.5 × baseline_std.

        Args:
            significance_threshold: Number of baseline standard deviations
                the cumulative sum must exceed to flag a shift.  Higher
                values produce fewer, more confident detections.

        Returns:
            DataFrame of H3 cells with detected upward shifts, sorted by
            ``pct_increase`` descending.

        Schema:
            h3_cell (str): H3 cell index.
            lat (float): Cell centroid latitude.
            lon (float): Cell centroid longitude.
            shift_week (str): ISO week when the shift was first detected.
            baseline_mean (float): Mean weekly count during baseline period.
            current_mean (float): Mean weekly count after shift point.
            cusum_value (float): CUSUM value at detection point.
            pct_increase (float): % increase from baseline to current.
        """
        # Weekly aggregation per H3 cell
        weekly = (
            self._df.assign(
                week=self._df["created_datetime"].dt.tz_localize(None).dt.to_period("W")
            )
            .groupby(["h3_cell", "week"])["id"]
            .count()
            .reset_index(name="count")
            .sort_values(["h3_cell", "week"])
        )

        rows: list[dict[str, Any]] = []
        for cell, grp in weekly.groupby("h3_cell"):
            series = grp["count"].values.astype(float)
            weeks = grp["week"].values

            if len(series) < 8:
                continue

            # Baseline: first 50% of observations
            split = len(series) // 2
            baseline = series[:split]
            baseline_mean = float(baseline.mean())
            baseline_std = float(baseline.std())

            if baseline_std <= 0:
                continue

            # CUSUM with drift = 0.5 * std
            drift = 0.5 * baseline_std
            threshold = significance_threshold * baseline_std
            cusum = 0.0
            shift_idx: int | None = None

            for i in range(split, len(series)):
                cusum = max(0.0, cusum + series[i] - baseline_mean - drift)
                if cusum >= threshold:
                    shift_idx = i
                    break

            if shift_idx is not None:
                from src.utils.geo import h3_to_lat_lon
                lat, lon = h3_to_lat_lon(cell)
                current_mean = float(series[shift_idx:].mean())
                pct_increase = (
                    (current_mean - baseline_mean) / baseline_mean * 100
                    if baseline_mean > 0 else 0.0
                )
                rows.append({
                    "h3_cell": cell,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "shift_week": str(weeks[shift_idx]),
                    "baseline_mean": round(baseline_mean, 2),
                    "current_mean": round(current_mean, 2),
                    "cusum_value": round(cusum, 2),
                    "pct_increase": round(pct_increase, 1),
                })

        result_df = pd.DataFrame(rows)
        if not result_df.empty:
            result_df = result_df.sort_values(
                "pct_increase", ascending=False
            ).reset_index(drop=True)

        logger.info(
            "CUSUM shift detection: %d H3 cells with upward level-shift (threshold=%.1fσ)",
            len(result_df), significance_threshold,
        )
        return result_df

    def _weekly_counts(self, zone: str) -> pd.Series:
        """Return weekly violation counts for *zone*.

        Args:
            zone: Police station name.

        Returns:
            pd.Series indexed by Monday week-start dates.
        """
        zone_df = self._df[self._df["police_station"] == zone].copy()
        weekly = (
            zone_df.set_index("created_datetime")
            .resample("W-MON")["id"]
            .count()
            .rename(zone)
        )
        return weekly

    def forecast_zone_conformal(
        self,
        zone: str,
        periods: int | None = None,
        coverage: float = 0.90,
    ) -> pd.DataFrame:
        """Forecast with split-conformal calibrated prediction intervals.

        Unlike statsmodels intervals (which assume correctly specified model),
        conformal intervals are distribution-free and provide finite-sample
        coverage guarantees.

        Method: split-conformal (Vovk et al. 2005)
          - Train on first 60% of data
          - Calibrate on next 20% (compute residuals as nonconformity scores)
          - Test/forecast on remaining 20% + future periods
          - Band width = quantile(|residuals|, coverage)

        Args:
            zone: Police station name.
            periods: Future periods to forecast (default from config).
            coverage: Desired coverage level (default 0.90 = 90% CI).

        Returns:
            DataFrame with columns: week_start, forecast, conformal_lower,
            conformal_upper, zone, coverage_level.
        """
        import numpy as np
        from src.ml.forecasting import exponential_smoothing_forecast

        n_periods = periods if periods is not None else self._cfg.get("periods", 4)
        weekly = self._weekly_counts(zone)
        n = len(weekly)

        if n < 12:
            # Fall back to standard forecast if insufficient data
            return self.forecast_zone(zone, periods)

        # Split: 60% train, 20% calibration, 20% held-out
        train_end = int(n * 0.60)
        cal_end = int(n * 0.80)

        train_series = weekly.iloc[:train_end]
        cal_series = weekly.iloc[train_end:cal_end]

        # Fit on training data, predict on calibration window
        cal_length = cal_end - train_end
        try:
            cal_forecast = exponential_smoothing_forecast(
                train_series, periods=cal_length, confidence_level=coverage
            )
        except Exception:
            return self.forecast_zone(zone, periods)

        # Nonconformity scores = |actual - predicted| on calibration set
        cal_actual = cal_series.values
        cal_predicted = cal_forecast["forecast"].values[:len(cal_actual)]
        residuals = np.abs(cal_actual - cal_predicted)

        # Conformal quantile: covers `coverage` fraction of calibration residuals
        q = np.quantile(residuals, coverage)

        # Now forecast future from FULL series
        full_forecast = exponential_smoothing_forecast(
            weekly, periods=n_periods, confidence_level=coverage
        )

        result = full_forecast.rename(columns={"lower": "lower_95", "upper": "upper_95"})
        result["conformal_lower"] = (result["forecast"] - q).clip(lower=0)
        result["conformal_upper"] = result["forecast"] + q
        result["zone"] = zone
        result["coverage_level"] = coverage
        result["calibration_residual_q"] = round(float(q), 2)

        logger.info(
            "Conformal forecast for '%s': q(%.0f%%)=%.1f, %d periods",
            zone, coverage * 100, q, n_periods,
        )
        return result
