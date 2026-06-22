"""Congestion analysis orchestration service.

Bridges the pure congestion model functions in ``src.ml.congestion`` with
the violations DataFrame to produce zone-level congestion metrics and
what-if enforcement simulations.
"""

import logging
from typing import Any

import pandas as pd

from src.core.types import CitySummary, EnforcementSimulation, ZoneCongestion, ZoneCongestionRanked
from src.ml.congestion import compute_zone_congestion
from src.ml.displacement import build_zone_adjacency, predict_displacement
from src.utils.constants import RUSH_HOURS

logger = logging.getLogger(__name__)


class CongestionService:
    """Congestion analysis for all police-station zones.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._zone_data: list[ZoneCongestionRanked] | None = None
        self.compute_all_zones()

    def compute_all_zones(self) -> list[ZoneCongestionRanked]:
        """Compute congestion metrics for ALL police_station zones.

        For each zone: determines the most common location string,
        classifies the road type, and computes congestion metrics.

        Returns:
            List of zone congestion dicts sorted by congestion_ratio
            descending, with congestion_rank added.
        """
        if self._zone_data is not None:
            return self._zone_data

        rush_mask = self._df["hour"].isin(RUSH_HOURS)
        results: list[dict[str, Any]] = []

        for zone, grp in self._df.groupby("police_station"):
            # Most common location string for road classification
            if "location" in grp.columns and grp["location"].notna().any():
                location = str(grp["location"].mode().iat[0])
            else:
                location = str(zone)

            violation_count = len(grp)
            peak_count = int(grp[rush_mask.loc[grp.index]].shape[0]) if rush_mask.loc[grp.index].any() else 0
            peak_frac = peak_count / max(violation_count, 1)

            metrics = compute_zone_congestion(
                violation_count=violation_count,
                location=location,
                peak_hour_fraction=peak_frac,
                lanes=2,
            )

            results.append({
                "zone": str(zone),
                "violation_count": violation_count,
                **metrics.model_dump(),
            })

        # Sort by congestion_ratio descending and add rank
        results.sort(key=lambda d: d["congestion_ratio"], reverse=True)
        for i, r in enumerate(results, 1):
            r["congestion_rank"] = i
            # Risk tier labels (percentile-based from actual distribution)
            r["risk_tier"] = _classify_risk_tier(
                r["congestion_ratio"], results
            )

        self._zone_data = [ZoneCongestionRanked(**r) for r in results]
        logger.info("Congestion computed for %d zones", len(results))
        return self._zone_data

    def simulate_enforcement(
        self, zone: str, reduction_pct: float,
    ) -> EnforcementSimulation | dict[str, Any]:
        """Simulate the effect of enforcement on a zone's congestion.

        Reduces violation count by reduction_pct% and recomputes metrics.

        Args:
            zone: Police station name.
            reduction_pct: Percentage reduction in violations (0-100).

        Returns:
            EnforcementSimulation with before/after metrics and savings.
        """
        all_zones = self.compute_all_zones()
        before_model = next((z for z in all_zones if z.zone == zone), None)

        if before_model is None:
            return {"error": f"Zone '{zone}' not found"}

        # Compute "after" with reduced violations
        reduced_count = int(before_model.violation_count * (1 - reduction_pct / 100))

        after_metrics = compute_zone_congestion(
            violation_count=reduced_count,
            location=before_model.road_type,
            peak_hour_fraction=0.3,
            lanes=before_model.lanes,
        )
        after_dict = after_metrics.model_dump()

        vehicles_saved = before_model.vehicles_delayed_per_hour - after_dict.get("vehicles_delayed_per_hour", 0)
        hours_saved = (before_model.economic_cost_daily_inr - after_dict.get("economic_cost_daily_inr", 0)) / (2.5 * 60)
        cost_saved = before_model.economic_cost_daily_inr - after_dict.get("economic_cost_daily_inr", 0)

        # Recovery metrics
        capacity_before = before_model.road_capacity_vph
        capacity_recovered = max(0.0, (
            before_model.lane_blockage_pct - after_dict.get("lane_blockage_pct", 0)
        ) / 100.0 * capacity_before)

        recovery = {
            "capacity_recovered_vph": round(capacity_recovered, 1),
            "congestion_ratio_reduction": round(
                max(0, before_model.congestion_ratio - after_dict.get("congestion_ratio", 0)), 4
            ),
            "blockage_reduction_pct": round(
                max(0, before_model.lane_blockage_pct - after_dict.get("lane_blockage_pct", 0)), 2
            ),
            "delay_reduction_minutes": round(
                max(0, before_model.avg_delay_minutes - after_dict.get("avg_delay_minutes", 0)), 2
            ),
        }

        before_cong = ZoneCongestion(
            road_type=before_model.road_type,
            lanes=before_model.lanes,
            road_capacity_vph=before_model.road_capacity_vph,
            congestion_ratio=before_model.congestion_ratio,
            lane_blockage_pct=before_model.lane_blockage_pct,
            vehicles_delayed_per_hour=before_model.vehicles_delayed_per_hour,
            avg_delay_minutes=before_model.avg_delay_minutes,
            economic_cost_daily_inr=before_model.economic_cost_daily_inr,
        )
        after_cong = ZoneCongestion(**{
            k: after_dict[k]
            for k in ZoneCongestion.model_fields
            if k in after_dict
        })

        return EnforcementSimulation(
            zone=zone,
            reduction_pct=reduction_pct,
            before=before_cong,
            after=after_cong,
            vehicles_saved_daily=max(0, int(vehicles_saved * 12)),
            hours_saved_daily=round(max(0, hours_saved), 2),
            cost_saved_daily_inr=round(max(0, cost_saved), 2),
            recovery=recovery,
        )

    def _build_zone_centroids(self) -> pd.DataFrame:
        """Aggregate the violations DataFrame into zone-level centroids.

        Returns:
            DataFrame with columns [zone, lat, lon, violation_count].
            Rows with zero-valued coordinates are excluded.
        """
        centroids = (
            self._df[
                (self._df["latitude"] != 0.0) & (self._df["longitude"] != 0.0)
            ]
            .groupby("police_station")
            .agg(
                lat=("latitude", "mean"),
                lon=("longitude", "mean"),
                violation_count=("id", "count"),
            )
            .reset_index()
            .rename(columns={"police_station": "zone"})
        )
        return centroids

    def simulate_with_displacement(
        self, zone: str, reduction_pct: float
    ) -> dict[str, Any]:
        """Simulate enforcement with displacement spillover effect.

        Builds a zone-adjacency graph from the violation centroids, then
        calls :func:`src.ml.displacement.predict_displacement` to model
        where displaced violations flow when *zone* is enforced.

        Args:
            zone: Police station name to enforce.
            reduction_pct: Expected violation reduction percentage (10–90).

        Returns:
            Dict matching :class:`src.api.schemas.displacement.DisplacementResponse`
            schema with keys: target_zone, reduction_pct,
            target_violations_reduced, displaced_to, net_city_reduction_pct,
            deterred_count, recommendation.
        """
        zone_centroids = self._build_zone_centroids()

        if zone_centroids.empty:
            logger.warning("No valid zone centroids available for displacement simulation")
            return {
                "target_zone": zone,
                "reduction_pct": reduction_pct,
                "target_violations_reduced": 0,
                "displaced_to": [],
                "net_city_reduction_pct": 0.0,
                "deterred_count": 0,
                "recommendation": "No zone data available.",
            }

        graph = build_zone_adjacency(zone_centroids)
        result = predict_displacement(graph, zone, reduction_pct, zone_centroids)
        logger.info(
            "Displacement simulation complete — zone=%s deterred=%d neighbours=%d",
            zone,
            result.deterred_count,
            len(result.displaced_to),
        )
        return result.model_dump()

    def get_city_summary(self) -> CitySummary:
        """City-wide congestion summary with vehicle-hours and carbon KPIs.

        Returns:
            CitySummary with totals, worst 5 zones, vehicle-hours saved potential,
            and CO₂ reduction estimate.
        """
        all_zones = self.compute_all_zones()
        total_cost = sum(z.economic_cost_daily_inr for z in all_zones)
        total_vh = sum(
            z.vehicles_delayed_per_hour * 12 * z.avg_delay_minutes / 60
            for z in all_zones
        )

        # Vehicle-hours saved if top 10 zones enforced (30% reduction)
        top10 = all_zones[:10]
        vh_saved_potential = sum(
            z.vehicles_delayed_per_hour * 12 * z.avg_delay_minutes / 60 * 0.30
            for z in top10
        )

        # Carbon idle reduction estimate
        co2_daily_kg = total_vh * 0.8 * 2.3
        co2_saved_daily_kg = vh_saved_potential * 0.8 * 2.3

        # Blind spot KPI: % of violations in unnamed (No Junction) cells
        unnamed_pct = 0.0
        if "is_unnamed" in self._df.columns:
            unnamed_pct = round(float(self._df["is_unnamed"].mean() * 100), 1)

        return CitySummary(
            total_vehicle_hours_lost=round(total_vh, 1),
            total_economic_cost_daily_inr=round(total_cost, 2),
            zones_analyzed=len(all_zones),
            worst_zones=[z.model_dump() for z in all_zones[:5]],
            vehicle_hours_saved_potential=round(vh_saved_potential, 1),
            co2_idle_daily_kg=round(co2_daily_kg, 1),
            co2_saved_potential_kg=round(co2_saved_daily_kg, 1),
            unnamed_blind_spot_pct=unnamed_pct,
            critical_zones=sum(1 for z in all_zones if z.risk_tier == "CRITICAL"),
            high_zones=sum(1 for z in all_zones if z.risk_tier == "HIGH"),
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _classify_risk_tier(
    congestion_ratio: float,
    all_zones: list[dict[str, Any]],
) -> str:
    """Classify a zone into a risk tier based on percentile thresholds.

    Uses zone-specific percentiles (calibrated from actual data distribution)
    rather than arbitrary fixed thresholds — ensures tiers are meaningful
    regardless of absolute congestion levels.

    Args:
        congestion_ratio: This zone's congestion ratio.
        all_zones: All zone dicts (must have 'congestion_ratio' key).

    Returns:
        One of "CRITICAL", "HIGH", "ELEVATED", "CLEAR".
    """
    import numpy as np
    ratios = np.array([z["congestion_ratio"] for z in all_zones])
    p90 = float(np.percentile(ratios, 90))
    p75 = float(np.percentile(ratios, 75))
    p50 = float(np.percentile(ratios, 50))

    if congestion_ratio >= p90:
        return "CRITICAL"
    elif congestion_ratio >= p75:
        return "HIGH"
    elif congestion_ratio >= p50:
        return "ELEVATED"
    return "CLEAR"
