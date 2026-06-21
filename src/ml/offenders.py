"""Repeat offender identification and pattern classification.

Identifies vehicles with multiple violations and classifies their spatial
patterns (fixed-location, commuter, city-wide).

Pure functions — no I/O, no side effects, no config reads.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_VIOLATIONS: int = 5
"""Minimum violations for a vehicle to be classified as a repeat offender."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def identify_repeat_offenders(
    df: pd.DataFrame,
    min_violations: int = DEFAULT_MIN_VIOLATIONS,
) -> pd.DataFrame:
    """Identify vehicles with repeat parking violations.

    Groups by vehicle_number, counts violations, and retains only those
    exceeding the threshold.  Collects the distinct zones and coordinates
    visited by each offender.

    Args:
        df: Processed violations DataFrame with columns including
            vehicle_number, police_station, latitude, longitude, id.
        min_violations: Minimum violation count to qualify as a repeat offender.

    Returns:
        DataFrame with columns:
            vehicle_id (str): Vehicle registration number.
            violation_count (int): Number of violations.
            zones (list[str]): Distinct police stations visited.
            coords (list[tuple[float, float]]): Representative (lat, lon) per zone.
            primary_zone (str): Most frequent zone.
    """
    if "vehicle_number" not in df.columns:
        logger.warning("No vehicle_number column — cannot identify repeat offenders")
        return pd.DataFrame(columns=["vehicle_id", "violation_count", "zones", "coords", "primary_zone"])

    # Group by vehicle
    grouped = df.groupby("vehicle_number").agg(
        violation_count=("id", "count"),
        zones=("police_station", lambda x: list(x.unique())),
        primary_zone=("police_station", lambda x: x.mode().iloc[0] if len(x) > 0 else "Unknown"),
    ).reset_index()

    # Filter to repeat offenders
    repeaters = grouped[grouped["violation_count"] >= min_violations].copy()
    repeaters = repeaters.rename(columns={"vehicle_number": "vehicle_id"})

    # Get representative coordinates per vehicle
    coords_agg = (
        df[df["vehicle_number"].isin(repeaters["vehicle_id"])]
        .groupby("vehicle_number")
        .agg(lat=("latitude", "mean"), lon=("longitude", "mean"))
        .reset_index()
    )
    coords_map = {
        row["vehicle_number"]: (float(row["lat"]), float(row["lon"]))
        for _, row in coords_agg.iterrows()
    }
    repeaters["coords"] = repeaters["vehicle_id"].map(
        lambda v: [coords_map.get(v, (0.0, 0.0))]
    )

    repeaters = repeaters.sort_values("violation_count", ascending=False).reset_index(drop=True)

    logger.info(
        "Identified %d repeat offenders (min_violations=%d) from %d unique vehicles",
        len(repeaters), min_violations, grouped.shape[0],
    )
    return repeaters


def classify_pattern(zones: list[str], coords: list[tuple[float, float]]) -> str:
    """Classify a repeat offender's spatial pattern.

    Patterns:
        - "fixed_location": Single zone only
        - "commuter": 2-3 zones (likely home-work route)
        - "city_wide": 4+ zones (habitual offender, multiple areas)

    Args:
        zones: List of distinct zone names the offender visited.
        coords: List of (lat, lon) tuples for the offender's violations.

    Returns:
        Pattern classification string.
    """
    n_zones = len(set(zones))

    if n_zones <= 1:
        return "fixed_location"
    elif n_zones <= 3:
        return "commuter"
    else:
        return "city_wide"


def compute_offender_stats(
    offenders: pd.DataFrame,
    total_violations: int,
) -> dict:
    """Compute aggregate statistics about repeat offenders.

    Args:
        offenders: DataFrame from identify_repeat_offenders().
        total_violations: Total violations in the entire dataset.

    Returns:
        Dict with keys:
            total_repeat_offenders (int): Count of repeat offenders.
            violations_by_repeaters (int): Sum of their violations.
            violations_by_repeaters_pct (float): Percentage of total.
            avg_violations_per_offender (float): Mean violations per offender.
            insight (str): Human-readable summary.
    """
    if offenders.empty:
        return {
            "total_repeat_offenders": 0,
            "violations_by_repeaters": 0,
            "violations_by_repeaters_pct": 0.0,
            "avg_violations_per_offender": 0.0,
            "insight": "No repeat offenders found in the dataset.",
        }

    total_repeater_violations = int(offenders["violation_count"].sum())
    pct = round(total_repeater_violations / max(total_violations, 1) * 100, 1)
    avg = round(float(offenders["violation_count"].mean()), 1)

    insight = (
        f"{len(offenders)} repeat offenders account for {pct}% of all violations "
        f"(avg {avg} violations each). Targeting these vehicles could reduce "
        f"violations by up to {pct}% with focused enforcement."
    )

    logger.info("Offender stats — %d offenders, %d violations (%.1f%%)", len(offenders), total_repeater_violations, pct)

    return {
        "total_repeat_offenders": len(offenders),
        "violations_by_repeaters": total_repeater_violations,
        "violations_by_repeaters_pct": pct,
        "avg_violations_per_offender": avg,
        "insight": insight,
    }
