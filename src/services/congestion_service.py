"""Congestion analysis orchestration service.

Bridges the pure congestion model functions in ``src.ml.congestion`` with
the violations DataFrame to produce zone-level congestion metrics and
what-if enforcement simulations.
"""

import logging
from typing import Any

import pandas as pd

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
        self._zone_data: list[dict[str, Any]] | None = None

    def compute_all_zones(self) -> list[dict[str, Any]]:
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
                **metrics,
            })

        # Sort by congestion_ratio descending and add rank
        results.sort(key=lambda d: d["congestion_ratio"], reverse=True)
        for i, r in enumerate(results, 1):
            r["congestion_rank"] = i

        self._zone_data = results
        logger.info("Congestion computed for %d zones", len(results))
        return results

    def simulate_enforcement(
        self, zone: str, reduction_pct: float,
    ) -> dict[str, Any]:
        """Simulate the effect of enforcement on a zone's congestion.

        Reduces violation count by reduction_pct% and recomputes metrics.

        Args:
            zone: Police station name.
            reduction_pct: Percentage reduction in violations (0-100).

        Returns:
            Dict with before/after metrics and savings.
        """
        all_zones = self.compute_all_zones()
        before = next((z for z in all_zones if z["zone"] == zone), None)

        if before is None:
            return {"error": f"Zone '{zone}' not found"}

        # Compute "after" with reduced violations
        reduced_count = int(before["violation_count"] * (1 - reduction_pct / 100))
        location = before.get("road_type", "secondary")

        after_metrics = compute_zone_congestion(
            violation_count=reduced_count,
            location=location,
            peak_hour_fraction=0.3,
            lanes=before.get("lanes", 2),
        )
        after = {"zone": zone, "violation_count": reduced_count, **after_metrics, "congestion_rank": 0}

        vehicles_saved = before["vehicles_delayed_per_hour"] - after["vehicles_delayed_per_hour"]
        hours_saved = (before["economic_cost_daily_inr"] - after["economic_cost_daily_inr"]) / (2.5 * 60)
        cost_saved = before["economic_cost_daily_inr"] - after["economic_cost_daily_inr"]

        return {
            "zone": zone,
            "reduction_pct": reduction_pct,
            "before": before,
            "after": after,
            "vehicles_saved_daily": max(0, int(vehicles_saved * 12)),
            "hours_saved_daily": round(max(0, hours_saved), 2),
            "cost_saved_daily_inr": round(max(0, cost_saved), 2),
        }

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
            result["deterred_count"],
            len(result["displaced_to"]),
        )
        return result

    def get_city_summary(self) -> dict[str, Any]:
        """City-wide congestion summary.

        Returns:
            Dict with totals and worst 5 zones.
        """
        all_zones = self.compute_all_zones()
        total_cost = sum(z["economic_cost_daily_inr"] for z in all_zones)
        total_vh = sum(
            z["vehicles_delayed_per_hour"] * 12 * z.get("avg_delay_minutes", 0) / 60
            for z in all_zones
        )

        return {
            "total_vehicle_hours_lost": round(total_vh, 1),
            "total_economic_cost_daily_inr": round(total_cost, 2),
            "zones_analyzed": len(all_zones),
            "worst_zones": all_zones[:5],
        }
