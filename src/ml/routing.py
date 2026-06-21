"""Optimal multi-zone patrol routing — greedy time-slot assignment.

Pure functions — no I/O, no side effects, no config reads.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

EARTH_RADIUS_KM: float = 6_371.0
"""WGS-84 mean Earth radius in kilometres."""

DEFAULT_N_OFFICERS: int = 5
"""Default number of patrol officers per shift."""

DEFAULT_SHIFT_START: int = 8
"""Default shift start hour (0–23)."""

DEFAULT_SHIFT_HOURS: int = 8
"""Default shift duration in hours."""

DEFAULT_SLOT_DURATION: int = 2
"""Default patrol slot duration in hours."""

MAX_TRAVEL_KM: float = 8.0
"""Default maximum travel distance an officer can cover to reach a zone."""

_CITY_CENTER_LAT: float = 12.9716
_CITY_CENTER_LON: float = 77.5946


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute Haversine great-circle distance in kilometres.

    Args:
        lat1: Latitude of point A in decimal degrees.
        lon1: Longitude of point A in decimal degrees.
        lat2: Latitude of point B in decimal degrees.
        lon2: Longitude of point B in decimal degrees.

    Returns:
        Distance in kilometres.
    """
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(max(a, 0.0)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def greedy_assign_slot(
    available_zones: pd.DataFrame,
    officer_location: tuple[float, float],
    max_travel_km: float = MAX_TRAVEL_KM,
) -> str | None:
    """Pick the highest-priority zone within travel radius.

    Iterates ``available_zones`` in descending priority order (caller is
    responsible for pre-sorting) and returns the first zone whose centroid
    falls within *max_travel_km* of the officer's current position.

    Args:
        available_zones: DataFrame with columns [zone, lat, lon,
            effective_priority] sorted descending by effective_priority.
        officer_location: ``(lat, lon)`` of the officer's current position.
        max_travel_km: Maximum travel distance in kilometres to consider.

    Returns:
        Zone name string of the best reachable assignment, or ``None`` if no
        zone is within range.
    """
    for _, row in available_zones.iterrows():
        dist = _haversine_km(
            officer_location[0],
            officer_location[1],
            float(row["lat"]),
            float(row["lon"]),
        )
        if dist <= max_travel_km:
            return str(row["zone"])
    return None


def compute_patrol_schedule(
    zone_stats: pd.DataFrame,
    hourly_demand: pd.DataFrame,
    n_officers: int = DEFAULT_N_OFFICERS,
    shift_start: int = DEFAULT_SHIFT_START,
    shift_hours: int = DEFAULT_SHIFT_HOURS,
    slot_duration: int = DEFAULT_SLOT_DURATION,
) -> list[dict]:
    """Compute an optimal patrol schedule for *n_officers* across time slots.

    Uses a greedy assignment algorithm: for each officer and time slot, select
    the highest-demand reachable zone (weighted against already-visited zones).
    Officers start each shift at the Bengaluru city centre.

    Args:
        zone_stats: DataFrame with columns
            [zone, lat, lon, violation_count, priority_score].
        hourly_demand: DataFrame with columns
            [zone, hour, demand_count] — violations per zone per hour.
        n_officers: Number of patrol officers available for the shift.
        shift_start: Hour the shift begins (0–23).
        shift_hours: Total hours in a shift.
        slot_duration: Hours per patrol slot.

    Returns:
        List of officer schedule dicts.  Each dict has the schema::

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
            }
    """
    n_slots = max(1, shift_hours // slot_duration)
    slot_hours = [shift_start + i * slot_duration for i in range(n_slots)]

    schedules: list[dict] = []

    for officer_id in range(1, n_officers + 1):
        current_loc: tuple[float, float] = (_CITY_CENTER_LAT, _CITY_CENTER_LON)
        officer_slots: list[dict] = []
        assigned_zones: set[str] = set()

        for start_hour in slot_hours:
            end_hour = start_hour + slot_duration

            # Aggregate demand for this time window across all zones
            slot_demand = (
                hourly_demand[
                    (hourly_demand["hour"] >= start_hour)
                    & (hourly_demand["hour"] < end_hour)
                ]
                .groupby("zone")["demand_count"]
                .sum()
                .reset_index()
            )

            # Merge with zone stats to get spatial coordinates
            candidates = zone_stats.merge(slot_demand, on="zone", how="inner")
            if candidates.empty:
                candidates = zone_stats.copy()
                candidates["demand_count"] = candidates["violation_count"]

            # Deprioritise already-visited zones by 70 % to spread coverage
            candidates = candidates.copy()
            candidates["effective_priority"] = candidates["demand_count"] * np.where(
                candidates["zone"].isin(assigned_zones), 0.3, 1.0
            )
            candidates = candidates.sort_values("effective_priority", ascending=False)

            assigned = greedy_assign_slot(candidates, current_loc)

            if assigned:
                assigned_zones.add(assigned)
                zone_row = zone_stats[zone_stats["zone"] == assigned].iloc[0]
                current_loc = (float(zone_row["lat"]), float(zone_row["lon"]))

                slot_demand_val = int(
                    candidates.loc[candidates["zone"] == assigned, "demand_count"].iloc[0]
                )
                # Savings: 30 % reduction × ₹500 fine per violation
                expected_savings = slot_demand_val * 30 // 100 * 500

                officer_slots.append({
                    "zone": assigned,
                    "start_hour": start_hour,
                    "end_hour": end_hour,
                    "expected_savings_inr": expected_savings,
                })

        schedules.append({
            "officer_id": officer_id,
            "schedule": officer_slots,
        })

    logger.info(
        "Patrol schedule computed — %d officers, %d slots/officer",
        n_officers,
        n_slots,
    )
    return schedules
