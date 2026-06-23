"""Patrol routing service — orchestrates zone stats and schedule generation.

Loads data, computes zone-level statistics and hourly demand, then delegates
to the pure ML functions in :mod:`src.ml.routing`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.core.types import OfficerSchedule, PatrolScheduleResult, PatrolSlot as PatrolScheduleSlot
from src.ml.routing import (
    DEFAULT_N_OFFICERS,
    DEFAULT_SHIFT_HOURS,
    DEFAULT_SHIFT_START,
    compute_patrol_schedule,
)
from src.utils.constants import CONFIG_DIR

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_routing_cfg() -> dict[str, Any]:
    """Load routing configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with routing parameters (may be empty if key absent).
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("routing", {})
    return {}


class RoutingService:
    """Patrol schedule generator for Bengaluru parking enforcement.

    Pre-computes zone statistics and per-hour demand from the violations
    DataFrame at initialisation time so that schedule requests are fast.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._cfg = _load_routing_cfg()
        try:
            self._zone_stats, self._hourly_demand = _build_zone_stats(df)
        except Exception:
            logger.exception("RoutingService initialisation failed — zone stats unavailable")
            self._zone_stats = pd.DataFrame()
            self._hourly_demand = pd.DataFrame()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def get_schedule(
        self,
        n_officers: int = DEFAULT_N_OFFICERS,
        shift_start: int = DEFAULT_SHIFT_START,
        shift_hours: int = DEFAULT_SHIFT_HOURS,
    ) -> PatrolScheduleResult:
        """Generate an optimal patrol schedule for a single shift.

        Args:
            n_officers: Number of patrol officers for the shift.
            shift_start: Hour the shift begins (0–23).
            shift_hours: Total hours in the shift.

        Returns:
            Dict with schema::

                {
                    "officers": [
                        {
                            "officer_id": int,
                            "schedule": [
                                {
                                    "zone": str,
                                    "start_hour": int,
                                    "end_hour": int,
                                    "expected_savings_inr": int,
                                },
                                ...
                            ],
                        },
                        ...
                    ],
                    "coverage_pct": float,   # fraction of top zones covered
                    "total_savings_inr": int, # aggregate expected savings
                }
        """
        if self._zone_stats.empty:
            logger.warning("Zone stats unavailable — returning empty schedule")
            return PatrolScheduleResult(officers=[], coverage_pct=0.0, total_savings_inr=0)

        slot_duration: int = self._cfg.get("slot_duration_hours", 2)

        officer_schedules = compute_patrol_schedule(
            zone_stats=self._zone_stats,
            hourly_demand=self._hourly_demand,
            n_officers=n_officers,
            shift_start=shift_start,
            shift_hours=shift_hours,
            slot_duration=slot_duration,
        )

        # Coverage: unique zones covered / total available zones
        all_zones = set(self._zone_stats["zone"].tolist())
        covered_zones: set[str] = set()
        total_savings = 0
        for officer in officer_schedules:
            for slot in officer.schedule:
                covered_zones.add(slot.zone)
                total_savings += slot.expected_savings_inr

        coverage_pct = round(len(covered_zones) / max(len(all_zones), 1) * 100, 1)

        logger.info(
            "Schedule built — %d officers, coverage %.1f%%, savings ₹%d",
            n_officers,
            coverage_pct,
            total_savings,
        )
        return PatrolScheduleResult(
            officers=list(officer_schedules),
            coverage_pct=coverage_pct,
            total_savings_inr=total_savings,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_zone_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate violations into zone statistics and hourly demand.

    Filters rows with zero-valued coordinates and computes:

    * *zone_stats* — one row per police station with centroid, violation
      count, and a normalised priority score.
    * *hourly_demand* — one row per (zone, hour) pair with violation count.

    Args:
        df: Raw or processed violations DataFrame.

    Returns:
        Tuple of ``(zone_stats, hourly_demand)`` DataFrames.

    Schema — zone_stats:
        zone (str): Police station name.
        lat (float): Mean latitude of violations in the zone.
        lon (float): Mean longitude of violations in the zone.
        violation_count (int): Total violations.
        priority_score (float): Normalised violation count [0, 1].

    Schema — hourly_demand:
        zone (str): Police station name.
        hour (int): Hour of day (0–23).
        demand_count (int): Violations recorded in that hour.
    """
    clean = df[(df["latitude"] != 0.0) & (df["longitude"] != 0.0)].copy()

    zone_stats = (
        clean.groupby("police_station")
        .agg(
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
            violation_count=("id", "count"),
        )
        .reset_index()
        .rename(columns={"police_station": "zone"})
    )

    max_count = zone_stats["violation_count"].max()
    zone_stats["priority_score"] = (
        zone_stats["violation_count"] / max(max_count, 1)
    ).round(4)

    hourly_demand = (
        clean.groupby(["police_station", "hour"])["id"]
        .count()
        .reset_index(name="demand_count")
        .rename(columns={"police_station": "zone"})
    )

    logger.info(
        "Zone stats built — %d zones, %d hourly demand rows",
        len(zone_stats),
        len(hourly_demand),
    )
    return zone_stats, hourly_demand
