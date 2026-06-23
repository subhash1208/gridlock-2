"""Enforcement coverage and geographic bias detection.

Identifies underserved zones where violations are high but enforcement
follow-through (validation rate) is low.  Computes equity metrics to
quantify geographic distribution fairness of enforcement resources.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.core.types import EnforcementGap, EquityMetrics, IntegrityScore, WorkloadPlan, WorkloadTransfer

logger = logging.getLogger(__name__)

# Approximate degrees-to-km at Bengaluru latitude (13°N)
_DEG_LAT_KM: float = 111.0
_DEG_LON_KM: float = 85.0  # cos(13°) × 111 ≈ 108, conservative estimate


class AuditService:
    """Enforcement coverage and geographic bias auditing.

    Detects zones that may be underserved (high violations, low validation
    follow-through) and computes equity indices across the city.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_coverage_metrics(self) -> pd.DataFrame:
        """Compute per-zone enforcement coverage statistics.

        Returns:
            DataFrame with one row per police station zone, sorted by
            ``violation_density`` descending.

        Schema:
            police_station (str): Zone identifier.
            violation_count (int): Total violations in zone.
            validation_rate (float): Approved / total validated [0, 1].
            unique_vehicles (int): Distinct vehicle numbers.
            violations_per_vehicle (float): Count / unique vehicles.
            geographic_area_km2 (float): Approximate area from coord spread.
            violation_density (float): Violations per km².
        """
        agg = self._df.groupby("police_station").agg(
            violation_count=("id", "count"),
            unique_vehicles=("vehicle_number", "nunique"),
            lat_min=("latitude", "min"),
            lat_max=("latitude", "max"),
            lon_min=("longitude", "min"),
            lon_max=("longitude", "max"),
        ).reset_index()

        # Violations per vehicle
        agg["violations_per_vehicle"] = (
            agg["violation_count"] / agg["unique_vehicles"].clip(lower=1)
        ).round(2)

        # Geographic area (bounding box approximation)
        lat_span_km = (agg["lat_max"] - agg["lat_min"]) * _DEG_LAT_KM
        lon_span_km = (agg["lon_max"] - agg["lon_min"]) * _DEG_LON_KM
        # Minimum 0.1 km per dimension to avoid division by zero for point zones
        agg["geographic_area_km2"] = (
            lat_span_km.clip(lower=0.1) * lon_span_km.clip(lower=0.1)
        ).round(3)

        # Violation density
        agg["violation_density"] = (
            agg["violation_count"] / agg["geographic_area_km2"]
        ).round(1)

        # Validation rate per zone
        if "validation_status" in self._df.columns:
            val_df = self._df[self._df["validation_status"].notna()]
            if not val_df.empty:
                approved = (
                    val_df[val_df["validation_status"].str.lower().str.contains("approved", na=False)]
                    .groupby("police_station")["id"]
                    .count()
                    .rename("approved_count")
                )
                total_val = (
                    val_df.groupby("police_station")["id"]
                    .count()
                    .rename("total_val")
                )
                val_rate = (approved / total_val.clip(lower=1)).rename("validation_rate")
                agg = agg.merge(val_rate.reset_index(), on="police_station", how="left")
                agg["validation_rate"] = agg["validation_rate"].fillna(0.5)
            else:
                agg["validation_rate"] = 0.5
        else:
            agg["validation_rate"] = 0.5

        result_cols = [
            "police_station", "violation_count", "validation_rate",
            "unique_vehicles", "violations_per_vehicle",
            "geographic_area_km2", "violation_density",
        ]
        result = agg[result_cols].sort_values(
            "violation_density", ascending=False
        ).reset_index(drop=True)

        logger.info("Coverage metrics computed for %d zones", len(result))
        return result

    def detect_enforcement_gaps(self) -> list[EnforcementGap]:
        """Find zones with high violation density but low enforcement follow-through.

        A gap zone has:
        - violation_density above the city median
        - validation_rate below the city median

        These zones receive violations (cameras catch offenders) but
        follow-through is weak (low approval rate suggests inadequate
        processing or staffing).

        Returns:
            List of gap zone dicts sorted by ``gap_severity`` descending.

        Schema (per dict):
            zone (str): Police station name.
            violation_count (int): Total violations.
            validation_rate (float): Approval rate [0, 1].
            density (float): Violations per km².
            gap_severity (float): Composite gap score [0, 1].
        """
        metrics = self.compute_coverage_metrics()
        if metrics.empty:
            return []

        density_median = metrics["violation_density"].median()
        val_rate_median = metrics["validation_rate"].median()

        gaps = metrics[
            (metrics["violation_density"] >= density_median)
            & (metrics["validation_rate"] < val_rate_median)
        ].copy()

        if gaps.empty:
            return []

        # Gap severity: how far above density median AND below validation median
        density_range = metrics["violation_density"].max() - metrics["violation_density"].min()
        val_range = metrics["validation_rate"].max() - metrics["validation_rate"].min()

        gaps["gap_severity"] = (
            0.5 * ((gaps["violation_density"] - density_median) / max(density_range, 1))
            + 0.5 * ((val_rate_median - gaps["validation_rate"]) / max(val_range, 0.01))
        ).clip(0.0, 1.0).round(4)

        result = (
            gaps.sort_values("gap_severity", ascending=False)
            .apply(
                lambda r: {
                    "zone": r["police_station"],
                    "violation_count": int(r["violation_count"]),
                    "validation_rate": round(float(r["validation_rate"]), 3),
                    "density": round(float(r["violation_density"]), 1),
                    "gap_severity": round(float(r["gap_severity"]), 4),
                },
                axis=1,
            )
            .tolist()
        )

        logger.info("Enforcement gaps detected: %d zones", len(result))
        return [EnforcementGap(**d) for d in result]

    def compute_equity_index(self) -> EquityMetrics:
        """Compute city-wide enforcement equity metrics.

        Returns:
            Dictionary with:
                gini_coefficient (float): Gini of violation_density [0, 1].
                    0 = perfectly equal, 1 = all violations in one zone.
                cv_validation_rate (float): Coefficient of variation of
                    validation_rate across zones (std / mean).
                over_patrolled (list[str]): Top 3 zones with highest
                    density relative to city mean.
                under_patrolled (list[str]): Top 3 zones with lowest
                    density relative to city mean.
        """
        metrics = self.compute_coverage_metrics()
        if metrics.empty:
            return EquityMetrics(
                gini_coefficient=0.0,
                cv_validation_rate=0.0,
                over_patrolled=[],
                under_patrolled=[],
            )

        densities = metrics["violation_density"].values
        val_rates = metrics["validation_rate"].values

        # Gini coefficient
        gini = _compute_gini(densities)

        # Coefficient of variation of validation rates
        val_mean = float(val_rates.mean())
        val_std = float(val_rates.std())
        cv = round(val_std / val_mean, 4) if val_mean > 0 else 0.0

        # Over/under-patrolled relative to mean
        city_mean_density = float(densities.mean())
        metrics_sorted = metrics.copy()
        metrics_sorted["density_ratio"] = (
            metrics_sorted["violation_density"] / max(city_mean_density, 1)
        )

        over = (
            metrics_sorted.nlargest(3, "density_ratio")["police_station"].tolist()
        )
        under = (
            metrics_sorted.nsmallest(3, "density_ratio")["police_station"].tolist()
        )

        logger.info(
            "Equity index: Gini=%.3f, CV(validation)=%.3f", gini, cv,
        )
        return EquityMetrics(
            gini_coefficient=round(gini, 4),
            cv_validation_rate=cv,
            over_patrolled=over,
            under_patrolled=under,
        )

    def compute_integrity_score(self) -> IntegrityScore:
        """Compute a single data integrity score (0-100) for the dataset."""
        total = len(self._df)
        if total == 0:
            return IntegrityScore(integrity_score=0.0, rejection_penalty=0.0, night_spike_penalty=0.0, ghost_zone_penalty=0.0, total_records=0, label="No data")

        if "validation_status" in self._df.columns:
            rejected = self._df[
                self._df["validation_status"].str.lower().str.contains("rejected", na=False)
            ].shape[0]
            rejection_pct = rejected / total * 100
        else:
            rejection_pct = 0.0

        if "hour" in self._df.columns:
            night_spike = self._df[self._df["hour"].isin([3, 4, 5])].shape[0]
            night_spike_pct = night_spike / total * 100
        else:
            night_spike_pct = 0.0

        if "is_unnamed" in self._df.columns:
            ghost_pct = float(self._df["is_unnamed"].mean() * 100)
        elif "junction_name" in self._df.columns:
            ghost_zone = self._df[
                self._df["junction_name"].str.lower().str.contains("no junction", na=False)
                | self._df["junction_name"].isna()
            ].shape[0]
            ghost_pct = ghost_zone / total * 100
        else:
            ghost_pct = 0.0

        rejection_penalty = (rejection_pct / 100.0) * 40
        night_spike_penalty = (night_spike_pct / 100.0) * 30
        ghost_zone_penalty = (ghost_pct / 100.0) * 30

        score = round(100.0 - (rejection_penalty + night_spike_penalty + ghost_zone_penalty), 1)
        score = max(0.0, min(100.0, score))

        if score >= 85:
            label = "Excellent"
        elif score >= 70:
            label = "Good"
        elif score >= 50:
            label = "Needs Review"
        else:
            label = "Critical"

        logger.info("Data integrity score: %.1f/100 (%s)", score, label)
        return IntegrityScore(
            integrity_score=score,
            rejection_penalty=round(rejection_penalty, 2),
            night_spike_penalty=round(night_spike_penalty, 2),
            ghost_zone_penalty=round(ghost_zone_penalty, 2),
            total_records=total,
            label=label,
        )

    def compute_workload_rebalancing(self) -> WorkloadPlan:
        """Identify overloaded/underloaded stations and recommend transfers."""
        station_counts = (
            self._df.groupby("police_station")["id"]
            .count()
            .rename("violations")
            .reset_index()
            .sort_values("violations", ascending=False)
        )

        if station_counts.empty:
            return WorkloadPlan(mean_violations_per_station=0.0, balanced=0, imbalance_severity="LOW", transfers=[])

        mean_load = float(station_counts["violations"].mean())
        overloaded: list[dict[str, Any]] = []
        underloaded: list[dict[str, Any]] = []
        balanced_count = 0

        for _, row in station_counts.iterrows():
            ratio = row["violations"] / max(mean_load, 1)
            if ratio > 1.5:
                excess = row["violations"] - mean_load
                overloaded.append({
                    "station": str(row["police_station"]),
                    "violations": int(row["violations"]),
                    "ratio_to_mean": round(ratio, 2),
                    "officers_needed": max(1, int(excess / mean_load * 2)),
                })
            elif ratio < 0.5:
                spare = mean_load - row["violations"]
                underloaded.append({
                    "station": str(row["police_station"]),
                    "violations": int(row["violations"]),
                    "ratio_to_mean": round(ratio, 2),
                    "officers_available": max(1, int(spare / mean_load * 2)),
                })
            else:
                balanced_count += 1

        transfers: list[dict[str, Any]] = []
        available_pool = list(underloaded)

        for over in overloaded:
            needed = over["officers_needed"]
            while needed > 0 and available_pool:
                donor = available_pool[0]
                transfer_count = min(needed, donor["officers_available"])
                if transfer_count > 0:
                    transfers.append({
                        "from_station": donor["station"],
                        "to_station": over["station"],
                        "officers": transfer_count,
                        "reason": (
                            f"{over['station']} has {over['ratio_to_mean']:.1f}× average load; "
                            f"{donor['station']} has only {donor['ratio_to_mean']:.1f}× average"
                        ),
                    })
                    donor["officers_available"] -= transfer_count
                    needed -= transfer_count
                if donor["officers_available"] <= 0:
                    available_pool.pop(0)

        overload_pct = len(overloaded) / max(len(station_counts), 1) * 100
        if overload_pct >= 30:
            severity = "CRITICAL"
        elif overload_pct >= 20:
            severity = "HIGH"
        elif overload_pct >= 10:
            severity = "MODERATE"
        else:
            severity = "LOW"

        logger.info(
            "Workload rebalancing: %d overloaded, %d underloaded, %d balanced, %d transfers",
            len(overloaded), len(underloaded), balanced_count, len(transfers),
        )
        return WorkloadPlan(
            mean_violations_per_station=round(mean_load, 0),
            balanced=balanced_count,
            transfers=[WorkloadTransfer(**t) for t in transfers],
            imbalance_severity=severity,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient for an array of non-negative values.

    Args:
        values: 1-D array of non-negative numbers.

    Returns:
        Gini coefficient in [0, 1].
    """
    if len(values) == 0:
        return 0.0

    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    cumulative = np.cumsum(sorted_vals)
    total = cumulative[-1]

    if total == 0:
        return 0.0

    # Standard Gini formula from Lorenz curve
    gini = (2.0 * np.sum((np.arange(1, n + 1) * sorted_vals))) / (n * total) - (n + 1) / n
    return float(max(0.0, min(1.0, gini)))
