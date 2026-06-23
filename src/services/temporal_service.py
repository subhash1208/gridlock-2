"""Temporal pattern mining for parking violation data.

Provides:
- Hour-of-day × day-of-week heatmaps
- Daily violation count time series
- PELT change-point detection (ruptures)
- Peak-hour identification
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.core.types import PeakWindow
from src.ml.temporal import compute_hourly_heatmap
from src.ml.temporal import detect_change_points as _run_pelt
from src.utils.constants import CONFIG_DIR, DAYS_OF_WEEK

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_temporal_cfg() -> dict[str, Any]:
    """Load temporal configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with temporal parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("temporal", {})
    return {}


class TemporalService:
    """Temporal pattern mining for violation data.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
            Must contain columns: ``hour``, ``day_of_week``, ``month``,
            ``id``, ``police_station``, ``created_datetime``.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_temporal_cfg()
        self._heatmap_cache: dict[str | None, pd.DataFrame] = {}
        self._trend_cache: dict[str | None, pd.Series] = {}
        self._peak_cache: dict[str | None, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_heatmap(
        self, zone: str | None = None, weight_col: str | None = None
    ) -> pd.DataFrame:
        """Compute an hour-of-day × day-of-week violation pivot table.

        When ``weight_col`` is provided, cells contain the SUM of that column
        (e.g. ``pcu_weight`` for PCU-weighted congestion heatmap) instead of
        raw violation counts.  This makes a bus at 8 AM count 3× more than a
        motorcycle — reflecting actual road capacity consumed.

        Args:
            zone: Optional police_station name to restrict analysis.
                  ``None`` includes all zones.
            weight_col: Optional column name to sum instead of counting.
                  If None, counts violations. If "pcu_weight", sums PCU values.

        Returns:
            Pivot DataFrame with shape (24, 7):
                - Index: hour [0–23]
                - Columns: day names ordered Monday–Sunday
                - Values: violation count (int, 0 for empty bins)

        Schema:
            index (int): hour of day [0, 23].
            columns (str): day of week name (Monday … Sunday).
            values (int): violation count per hour-day combination.
        """
        cache_key = (zone, weight_col)
        if cache_key in self._heatmap_cache:
            return self._heatmap_cache[cache_key]

        df = self._filter_zone(zone)

        # If weight_col provided, use weighted pivot instead of pure count matrix
        if weight_col is not None and weight_col in df.columns:
            pivot = df.pivot_table(
                index="hour",
                columns="day_of_week",
                values=weight_col,
                aggfunc="sum",
                fill_value=0.0,
            )
            # Reorder columns to Monday–Sunday
            pivot = pivot.reindex(columns=DAYS_OF_WEEK, fill_value=0.0)
            pivot.index.name = "hour"
            # Ensure all 24 hours present
            pivot = pivot.reindex(range(24), fill_value=0.0)
            logger.info(
                "PCU-weighted heatmap computed for zone=%s — shape %s",
                zone, pivot.shape,
            )
            self._heatmap_cache[cache_key] = pivot
            return pivot

        # Map day names → integer indices [0-6] required by compute_hourly_heatmap
        day_name_to_int: dict[str, int] = {
            name: i for i, name in enumerate(DAYS_OF_WEEK)
        }
        hours_arr = df["hour"].to_numpy().astype(np.int64)
        days_int_arr = (
            df["day_of_week"].map(day_name_to_int).fillna(-1).to_numpy().astype(np.int64)
        )

        # Pure function returns (24, 7) count matrix
        matrix = compute_hourly_heatmap(hours_arr, days_int_arr)

        # Wrap in a labelled DataFrame matching the original pivot schema
        pivot = pd.DataFrame(matrix, index=range(24), columns=DAYS_OF_WEEK)
        pivot.index.name = "hour"

        logger.info(
            "Heatmap computed for zone=%s — shape %s", zone, pivot.shape
        )
        self._heatmap_cache[cache_key] = pivot
        return pivot

    def compute_daily_trend(self, zone: str | None = None) -> pd.Series:
        """Compute daily violation counts as an ordered time series.

        Args:
            zone: Optional police_station name filter.

        Returns:
            pd.Series with a daily ``DatetimeTZDtype`` index (IST) and
            integer violation counts as values.  Named ``"violation_count"``.

        Schema:
            index (DatetimeTZDtype[ns, Asia/Kolkata]): date.
            values (int): daily violation count.
        """
        if zone in self._trend_cache:
            return self._trend_cache[zone]

        df = self._filter_zone(zone)
        daily = (
            df.groupby(df["created_datetime"].dt.normalize())["id"]
            .count()
            .rename("violation_count")
            .sort_index()
        )
        logger.info(
            "Daily trend: %d days, zone=%s", len(daily), zone
        )
        self._trend_cache[zone] = daily
        return daily

    def detect_change_points(
        self,
        daily_series: pd.Series,
        penalty: float | None = None,
    ) -> list[int]:
        """Detect change points in a daily count series using PELT (ruptures).

        Uses the ``"l2"`` cost function, which is optimal for count data with
        a Gaussian noise assumption.  When *penalty* is ``None``, the pure
        function applies an adaptive ``log(n) × σ²`` heuristic.

        Args:
            daily_series: Time-ordered daily violation count series
                (as returned by :meth:`compute_daily_trend`).
            penalty: PELT penalty parameter.  Higher values → fewer change
                points.  ``None`` triggers the adaptive heuristic inside
                :func:`src.ml.temporal.detect_change_points`.  Reads from
                ``temporal.change_point_penalty`` in settings when set;
                defaults to ``None`` (adaptive) otherwise.

        Returns:
            List of integer indices marking the end of each segment
            (ruptures convention: last index = len(signal)).
        """
        pen = penalty if penalty is not None else self._cfg.get(
            "change_point_penalty", None
        )
        model: str = self._cfg.get("change_point_model", "l2")

        if len(daily_series) < 4:
            logger.warning(
                "Series too short (%d points) for change-point detection",
                len(daily_series),
            )
            return [len(daily_series)]

        breakpoints = _run_pelt(
            daily_series.values,
            penalty=pen,
            model=model,
        )
        logger.info(
            "PELT detected %d change points (penalty=%s)",
            len(breakpoints) - 1, pen,
        )
        return breakpoints

    def get_peak_hours(self, zone: str | None = None) -> pd.DataFrame:
        """Identify the top-N peak hours by violation volume.

        Args:
            zone: Optional police_station name filter.

        Returns:
            DataFrame with columns ``hour`` (int) and
            ``violation_count`` (int), sorted by count descending,
            limited to ``temporal.peak_hour_top_n`` rows (default 5).

        Schema:
            hour (int): hour of day [0, 23].
            violation_count (int): total violations in that hour.
        """
        if zone in self._peak_cache:
            return self._peak_cache[zone]

        top_n: int = self._cfg.get("peak_hour_top_n", 5)
        df = self._filter_zone(zone)
        result = (
            df.groupby("hour")["id"]
            .count()
            .rename("violation_count")
            .reset_index()
            .sort_values("violation_count", ascending=False)
            .head(top_n)
        )
        self._peak_cache[zone] = result
        return result

    def get_peak_patrol_window(self, zone: str) -> PeakWindow:
        """Return the recommended 2-hour peak patrol window for a zone.

        Computes hourly violation counts for the given zone and identifies
        the hour with the maximum violations.  The patrol window spans that
        hour plus the following hour.

        Args:
            zone: Police station name.

        Returns:
            Dictionary with peak window details.

        Schema:
            zone (str): Police station name.
            peak_window_start (str): Start hour formatted as "HH:00".
            peak_window_end (str): End hour formatted as "HH:00".
            peak_count (int): Violations in the peak 2-hour window.
            pct_of_total (float): Peak window violations as % of zone total.
        """
        df = self._filter_zone(zone)
        if df.empty:
            return PeakWindow(
                zone=zone,
                peak_window_start="07:00",
                peak_window_end="09:00",
                peak_count=0,
                pct_of_total=0.0,
            )

        hourly = df.groupby("hour")["id"].count()
        peak_hour = int(hourly.idxmax())
        end_hour = (peak_hour + 2) % 24

        # Count violations in the 2-hour window
        window_hours = {peak_hour, (peak_hour + 1) % 24}
        peak_count = int(hourly.reindex(list(window_hours), fill_value=0).sum())
        total = int(hourly.sum())
        pct = round(peak_count / total * 100, 1) if total > 0 else 0.0

        return PeakWindow(
            zone=zone,
            peak_window_start=f"{peak_hour:02d}:00",
            peak_window_end=f"{end_hour:02d}:00",
            peak_count=peak_count,
            pct_of_total=pct,
            dispatch_by=f"{peak_hour:02d}:45" if peak_hour > 0 else "23:45",
            dispatch_note=f"Deploy 15 min before peak — arrive by {peak_hour:02d}:00",
        )

    def get_all_peak_windows(self) -> pd.DataFrame:
        """Compute peak patrol windows for every zone.

        Returns:
            DataFrame with one row per zone, sorted by ``peak_count``
            descending.

        Schema:
            zone (str): Police station name.
            peak_window_start (str): Recommended patrol start.
            peak_window_end (str): Recommended patrol end.
            peak_count (int): Violations in the 2-hour window.
            pct_of_total (float): % of zone's violations in window.
        """
        zones = self._df["police_station"].unique()
        rows: list[dict[str, Any]] = []
        for zone in zones:
            rows.append(self.get_peak_patrol_window(str(zone)).model_dump())

        result = pd.DataFrame(rows)
        if not result.empty:
            result = result.sort_values("peak_count", ascending=False).reset_index(drop=True)

        logger.info("Peak patrol windows computed for %d zones", len(result))
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _filter_zone(self, zone: str | None) -> pd.DataFrame:
        """Return a zone-filtered copy of the internal DataFrame.

        Args:
            zone: Police station name, or ``None`` for all zones.

        Returns:
            Filtered DataFrame.
        """
        if zone is None:
            return self._df
        filtered = self._df[self._df["police_station"] == zone]
        if filtered.empty:
            logger.warning("Zone '%s' not found — returning empty DataFrame", zone)
        return filtered


    def detect_enforcement_blind_spots(
        self, min_gap_hours: int = 3
    ) -> pd.DataFrame:
        """Detect temporal enforcement blind spots per zone.

        A blind spot is a contiguous block of ≥min_gap_hours during which a
        zone has significantly fewer violations than expected — suggesting
        patrol absence rather than actual compliance.  If a zone has high
        violations at 10 AM and 5 PM but nothing at 11 AM–4 PM, those 5
        hours are likely an enforcement gap, not actual parking compliance.

        Args:
            min_gap_hours: Minimum consecutive low-activity hours to flag
                as a blind spot (default 3).

        Returns:
            DataFrame with one row per zone, sorted by gap_hours descending.

        Schema:
            police_station (str): Zone name.
            gap_start_hour (int): Hour when the blind spot begins.
            gap_end_hour (int): Hour when the blind spot ends.
            gap_hours (int): Duration of the enforcement gap.
            blind_spot_risk (float): 0-1 score (gap_hours / 24).
            expected_violations_in_gap (float): Estimated violations missed.
            enforcement_coverage_pct (float): % of hours with active enforcement.
        """
        results: list[dict[str, Any]] = []

        for zone, grp in self._df.groupby("police_station"):
            hourly = grp.groupby("hour")["id"].count()
            # Reindex to full 0-23 range
            hourly = hourly.reindex(range(24), fill_value=0)
            daily_mean = float(hourly.mean())

            if daily_mean <= 0:
                continue

            # Find threshold: hours below 20% of mean are "low activity"
            threshold = daily_mean * 0.2

            # Find longest contiguous gap of hours below threshold
            is_low = (hourly < threshold).values
            max_gap = 0
            gap_start = 0
            current_gap = 0
            current_start = 0

            for h in range(24):
                if is_low[h]:
                    if current_gap == 0:
                        current_start = h
                    current_gap += 1
                    if current_gap > max_gap:
                        max_gap = current_gap
                        gap_start = current_start
                else:
                    current_gap = 0

            if max_gap < min_gap_hours:
                continue

            gap_end = (gap_start + max_gap) % 24
            active_hours = int((hourly >= threshold).sum())
            coverage_pct = round(active_hours / 24.0 * 100, 1)
            expected_missed = round(daily_mean * max_gap, 1)

            results.append({
                "police_station": str(zone),
                "gap_start_hour": gap_start,
                "gap_end_hour": gap_end,
                "gap_hours": max_gap,
                "blind_spot_risk": round(max_gap / 24.0, 3),
                "expected_violations_in_gap": round(expected_missed, 1),
                "expected_per_hour_in_gap": round(expected_missed / max(max_gap, 1), 1),
                "predicted_catch_rate": f"{round(expected_missed / max(max_gap, 1), 0):.0f} violations/hr if patrolled",
                "enforcement_coverage_pct": coverage_pct,
            })

        result_df = pd.DataFrame(results)
        if not result_df.empty:
            result_df = result_df.sort_values(
                "gap_hours", ascending=False
            ).reset_index(drop=True)

        logger.info(
            "Enforcement blind spots: %d zones with ≥%dh gaps",
            len(result_df), min_gap_hours,
        )
        return result_df
