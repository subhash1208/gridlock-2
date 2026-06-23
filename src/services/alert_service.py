"""Real-time alert simulation for parking congestion zones.

Simulates a 15-minute enforcement window by scaling historical hourly counts
to a 15-minute granularity and surfacing zones that exceed a configurable
violation threshold.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from src.core.types import AlertEvent
from src.utils.constants import CONFIG_DIR, SEVERITY_MAP

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_alert_cfg() -> dict[str, Any]:
    """Load alert configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with alert parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("alerts", {})
    return {}


class AlertService:
    """Threshold-based alert generation using simulated time windows.

    The service approximates real-time behaviour by slicing the historical
    dataset by hour-of-day and scaling counts down to a ``window_minutes``
    window (default 15 min).  This lets the dashboard display meaningful
    alert states without a live data feed.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_alert_cfg()
        # Precompute zone-specific p75 thresholds at init (used every request)
        self._zone_p75 = self._compute_zone_thresholds()
        logger.info("AlertService initialized — %d zone thresholds cached", len(self._zone_p75))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_zone_thresholds(self) -> pd.Series:
        """Precompute zone-specific p75 hourly violation thresholds.

        Returns:
            Series indexed by police_station with float p75 hourly counts.
        """
        return (
            self._df.groupby(["police_station", "hour"])["id"]
            .count()
            .groupby("police_station")
            .quantile(0.75)
            .rename("threshold_hourly")
        )

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def simulate_15min_window(
        self,
        hour: int,
        minute: int = 0,
    ) -> pd.DataFrame:
        """Estimate per-zone violation counts for a 15-minute window.

        The scaling factor is ``window_minutes / 60`` applied to the total
        historical count for the given hour.  This assumes violations are
        uniformly distributed across minutes within an hour.

        Args:
            hour: Hour of day [0, 23] to simulate.
            minute: Minute offset (0–59).  Stored in the output for display.

        Returns:
            DataFrame with one row per zone.

        Schema:
            police_station (str): Zone name.
            count (int): Estimated violations in the 15-min window.
            severity (float): Mean severity of zone violations [0, 1].
            centroid_lat (float): Zone mean latitude.
            centroid_lon (float): Zone mean longitude.
            hour (int): Simulated hour.
            minute (int): Simulated minute.
        """
        window_min: int = self._cfg.get("window_minutes", 15)
        scale = window_min / 60.0

        hourly = self._df[self._df["hour"] == hour]

        if hourly.empty:
            logger.warning("No historical data found for hour=%d", hour)
            return pd.DataFrame(columns=[
                "police_station", "count", "severity",
                "centroid_lat", "centroid_lon", "hour", "minute",
            ])

        # Aggregate per zone
        zone_agg = hourly.groupby("police_station").agg(
            raw_count=("id", "count"),
            centroid_lat=("latitude", "mean"),
            centroid_lon=("longitude", "mean"),
        ).reset_index()

        zone_agg["count"] = (zone_agg["raw_count"] * scale).round().astype(int)
        zone_agg["count"] = zone_agg["count"].clip(lower=0)

        # Attach severity per zone
        severity_map: dict[str, float] = {}
        for zone, grp in hourly.groupby("police_station"):
            vtypes: list[str] = []
            for vlist in grp["violation_type_list"]:
                if isinstance(vlist, list):
                    vtypes.extend(vlist)
            weights = [SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in vtypes]
            severity_map[zone] = float(sum(weights) / len(weights)) if weights else SEVERITY_MAP["DEFAULT"]

        zone_agg["severity"] = zone_agg["police_station"].map(severity_map).fillna(
            SEVERITY_MAP["DEFAULT"]
        )
        zone_agg["hour"] = hour
        zone_agg["minute"] = minute

        return zone_agg[[
            "police_station", "count", "severity",
            "centroid_lat", "centroid_lon", "hour", "minute",
        ]]

    def get_alerts(
        self,
        threshold: int | None = None,
        hour: int | None = None,
        minute: int | None = None,
    ) -> list[AlertEvent]:
        """Return zones that exceed the violation threshold in a simulated window.

        Uses the current system hour/minute if *hour* and *minute* are not
        supplied.

        When *threshold* is ``None`` (the default), a zone-specific 75th-
        percentile threshold is derived from each zone's historical hourly
        violation counts, then scaled to a 15-minute window.  This ensures
        roughly 25% of zone-hours exceed the threshold, giving plenty of active
        alerts for the demo at any time of day.

        Uses 75th percentile for demo visibility — in production, this would be
        95th percentile for high-confidence alerts only.

        Args:
            threshold: Minimum violation count to trigger an alert.
                When ``None`` (default), zone-specific 75th-percentile
                thresholds are used instead.
            hour: Hour to simulate.  Defaults to ``datetime.now().hour``.
            minute: Minute to simulate.  Defaults to ``datetime.now().minute``.

        Returns:
            List of alert dicts for zones that exceed the threshold, sorted
            by count descending.

        Schema (per dict):
            zone (str): Police station name.
            count (int): Estimated violations in the 15-min window.
            severity (float): Mean violation severity [0, 1].
            centroid_lat (float): Zone latitude.
            centroid_lon (float): Zone longitude.
            hour (int): Alert hour.
            minute (int): Alert minute.
            timestamp (str): ISO 8601 timestamp of when the alert was generated.
        """
        now = datetime.now(tz=ZoneInfo("Asia/Kolkata"))
        sim_hour = hour if hour is not None else now.hour
        sim_minute = minute if minute is not None else now.minute

        window_df = self.simulate_15min_window(sim_hour, sim_minute)

        if threshold is not None:
            # Explicit threshold provided — absolute comparison across all zones
            alerts_df = window_df[window_df["count"] >= threshold]
        else:
            # Data-driven: zone-specific 75th-percentile threshold (demo-tuned).
            # Thresholds are precomputed at init time for instant lookups.
            window_df = window_df.merge(
                self._zone_p75.reset_index(),
                on="police_station",
                how="left",
            )
            window_df["threshold_15min"] = (window_df["threshold_hourly"] * 0.25).clip(lower=1)
            alerts_df = window_df[window_df["count"] >= window_df["threshold_15min"]]

        alerts_df = alerts_df.sort_values("count", ascending=False)

        ts = now.isoformat(timespec="seconds")
        results: list[AlertEvent] = []
        for _, row in alerts_df.iterrows():
            results.append(AlertEvent(
                zone=row["police_station"],
                count=int(row["count"]),
                severity=round(float(row["severity"]), 3),
                centroid_lat=round(float(row["centroid_lat"]), 6),
                centroid_lon=round(float(row["centroid_lon"]), 6),
                hour=int(row["hour"]),
                minute=int(row["minute"]),
                timestamp=ts,
            ))

        thresh_label: int | str = threshold if threshold is not None else "zone-p75"
        logger.info(
            "Alerts generated: %d zones exceed threshold=%s at %02d:%02d",
            len(results), thresh_label, sim_hour, sim_minute,
        )
        return results
