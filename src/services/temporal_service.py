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

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_heatmap(self, zone: str | None = None) -> pd.DataFrame:
        """Compute an hour-of-day × day-of-week violation count pivot table.

        Args:
            zone: Optional police_station name to restrict analysis.
                  ``None`` includes all zones.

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
        df = self._filter_zone(zone)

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
