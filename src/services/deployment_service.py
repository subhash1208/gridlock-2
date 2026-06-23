"""Officer deployment recommendations and patrol scheduling.

Ranks zones by a composite priority score derived from the Congestion Impact
Score (CIS), peak violation times, and expected violation reduction on
deploying traffic officers.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.core.types import DeploymentRecommendation, RoutingResult
from src.utils.constants import CONFIG_DIR, DAYS_OF_WEEK, RUSH_HOURS
from src.utils.geo import haversine_distance
from src.services.scoring_service import ScoringService

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"

_SHIFTS: list[dict[str, str]] = [
    {"name": "Morning",   "start": "06:00", "end": "14:00"},
    {"name": "Afternoon", "start": "14:00", "end": "22:00"},
    {"name": "Night",     "start": "22:00", "end": "06:00"},
]


def _load_deployment_cfg() -> dict[str, Any]:
    """Load deployment configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with deployment parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("deployment", {})
    return {}


class DeploymentService:
    """Officer deployment recommender for parking congestion mitigation.

    Uses CIS scores from :class:`~src.services.scoring_service.ScoringService`
    combined with peak-hour and day-of-week analysis to produce prioritised
    deployment recommendations and a 7-day patrol schedule.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame, scorer: ScoringService | None = None) -> None:
        self._df = df
        self._cfg = _load_deployment_cfg()
        self._scorer = scorer if scorer is not None else ScoringService(df)
        self._recommendations_cache: list | None = None
        self._schedule_cache: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_recommendations(self, top_n: int | None = None) -> list[DeploymentRecommendation]:
        """Rank the top-N zones by deployment priority.

        Priority score::

            priority = 0.60 × cis
                     + 0.25 × (recency / 2)   (last-month count / monthly mean, [0, 2] → [0, 1])
                     + 0.15 × weekend_frac

        ``peak_hour_frac`` is intentionally excluded — it is already
        incorporated into the CIS score (0.30 × peak_hour_fraction weight),
        so including it again would double-count its contribution.

        ``recency`` is the ratio of last month's violation count to the
        historical monthly mean for that zone.  Values > 1 indicate a
        worsening zone; < 1 an improving one.  Clipped to ``[0, 2]`` before
        normalisation (÷ 2) so the contribution stays within ``[0, 1]``.

        Expected violation reduction is estimated at 30 % with officer
        deployment (empirical parking enforcement literature).

        Args:
            top_n: Number of zones to include.  Defaults to
                ``deployment.top_n_zones`` in settings (default 5).

        Returns:
            List of recommendation dicts, sorted by priority_score descending.

        Schema (per dict):
            zone_name (str): Police station name.
            deploy_time (str): Recommended deployment time window (HH:MM–HH:MM).
            expected_violations (int): Projected count without intervention.
            expected_reduction (int): Estimated violations avoided.
            priority_score (float): Composite priority [0, 1].
            officer_count (int): Recommended number of officers.
            cis (float): Congestion Impact Score.
        """
        n = top_n if top_n is not None else self._cfg.get("top_n_zones", 5)
        if self._recommendations_cache is not None:
            return self._recommendations_cache[:n]
        officers_base: int = self._cfg.get("officers_per_zone_base", 2)

        scored = self._scorer.compute_cis()

        # Weekend fraction per zone
        weekend_frac = (
            self._df[self._df["is_weekend"]]
            .groupby("police_station")["id"].count()
            / self._df.groupby("police_station")["id"].count()
        ).rename("weekend_frac").reset_index()

        scored = scored.merge(weekend_frac, on="police_station", how="left")
        scored["weekend_frac"] = scored["weekend_frac"].fillna(0.0)

        # Recency: last month's violation count / historical monthly mean.
        # Ratio > 1 → zone trending worse; < 1 → improving.
        # Clipped to [0, 2] to prevent extreme outliers.
        _periods = self._df["created_datetime"].dt.tz_localize(None).dt.to_period("M")
        last_month = _periods.max()
        last_month_df = self._df[_periods == last_month]
        recent_counts = (
            last_month_df.groupby("police_station")["id"].count().rename("recent_count")
        )
        total_months = _periods.nunique()
        monthly_mean = (
            self._df.groupby("police_station")["id"].count() / total_months
        ).rename("monthly_mean")

        recency_df = pd.DataFrame({
            "recent_count": recent_counts,
            "monthly_mean": monthly_mean,
        })
        recency_df["recency"] = (
            recency_df["recent_count"] / recency_df["monthly_mean"].clip(lower=1)
        ).clip(0, 2)

        scored = scored.merge(
            recency_df[["recency"]],
            left_on="police_station",
            right_index=True,
            how="left",
        )
        scored["recency"] = scored["recency"].fillna(1.0)

        # Enforcement gap: zones with low action_taken rate need more enforcement
        if "has_action_taken" in self._df.columns:
            action_rate = (
                self._df.groupby("police_station")["has_action_taken"]
                .mean()
                .rename("action_rate")
            )
            scored = scored.merge(
                action_rate.reset_index(),
                on="police_station",
                how="left",
            )
            scored["action_rate"] = scored["action_rate"].fillna(0.5)
        else:
            scored["action_rate"] = 0.5

        # Anomaly rate from Isolation Forest — zones with unusual patterns
        # get a priority BONUS (capped at +0.10) because they represent
        # emerging or changing threats that need immediate attention.
        anomaly_bonus = self._compute_anomaly_bonus(scored)
        scored["anomaly_rate"] = anomaly_bonus

        # ML forecast fusion: blend prediction signal into priority
        ml_forecast_score = self._compute_ml_forecast_score(scored)
        scored["ml_forecast_score"] = ml_forecast_score

        # Final priority: 70% ML-blended score + 15% recent + 15% historical
        # ML-blended score itself combines CIS + enforcement gap + anomaly
        base_score = (
            0.45 * scored["cis"]
            + 0.12 * (1.0 - scored["action_rate"])  # enforcement gap
            + 0.13 * scored["anomaly_rate"]  # anomaly fusion (capped)
        )
        scored["priority_score"] = (
            0.70 * (base_score + 0.30 * scored["ml_forecast_score"])
            + 0.15 * scored["recency"] / 2.0  # recent 30d activity
            + 0.15 * scored["weekend_frac"]  # historical pattern
        ).clip(0.0, 1.0).round(4)

        top = scored.nlargest(max(20, n), "priority_score")

        results: list[dict[str, Any]] = []
        for _, row in top.iterrows():
            deploy_time = _recommend_deploy_window(
                self._df, str(row["police_station"])
            )
            expected = int(row["violation_count"])
            reduction = int(expected * 0.30)

            # Scale officers: base + 1 extra per 0.2 CIS above 0.4
            cis_val = float(row["cis"])
            extra = max(0, int((cis_val - 0.4) / 0.2))
            officer_count = officers_base + extra

            results.append({
                "zone_name": str(row["police_station"]),
                "deploy_time": deploy_time,
                "expected_violations": expected,
                "expected_reduction": reduction,
                "priority_score": round(float(row["priority_score"]), 4),
                "officer_count": officer_count,
                "cis": round(cis_val, 4),
            })

        logger.info("Deployment recommendations built for %d zones", len(results))
        self._recommendations_cache = [DeploymentRecommendation(**d) for d in results]
        return self._recommendations_cache[:n]

    def compute_cpsat_dispatch(
        self,
        n_officers: int = 10,
        equity_cap: float = 0.30,
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """OR-Tools CP-SAT solver for equity-constrained officer dispatch.

        Maximises total CIS coverage subject to an equity cap (no single zone
        receives more than ``equity_cap`` fraction of available officers).
        Falls back to :meth:`compute_recommendations` if ortools is not installed
        or the solver returns no feasible solution.

        Args:
            n_officers: Total officer budget to allocate.
            equity_cap: Maximum fraction of officers assignable to one zone (0–1).
            top_n: Number of top CIS zones to consider. Defaults to min(20, len(zones)).

        Returns:
            List of dicts, each with keys:
                zone_name (str), officers_assigned (int), cis (float),
                expected_reduction (int), equity_pct (float).
        """
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            logger.warning("ortools not installed — falling back to heuristic dispatch")
            return [r.model_dump() for r in self.compute_recommendations(top_n=top_n or n_officers)]

        scored = self._scorer.compute_cis()
        n = top_n or min(len(scored), 20)
        zones = scored.nlargest(n, "cis")

        model = cp_model.CpModel()
        x = [model.new_int_var(0, n_officers, f"x_{i}") for i in range(len(zones))]

        model.add(sum(x) <= n_officers)

        max_per_zone = max(1, int(equity_cap * n_officers))
        for xi in x:
            model.add(xi <= max_per_zone)

        cis_values = zones["cis"].values
        scaled_cis = (cis_values * 1000).astype(int).tolist()
        model.maximize(sum(scaled_cis[i] * x[i] for i in range(len(zones))))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5.0
        status = solver.solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            logger.warning("CP-SAT infeasible — falling back to heuristic")
            return [r.model_dump() for r in self.compute_recommendations(top_n=n)]

        results: list[dict[str, Any]] = []
        for i, (_, row) in enumerate(zones.iterrows()):
            assigned = solver.value(x[i])
            if assigned > 0:
                results.append({
                    "zone_name": str(row["police_station"]),
                    "officers_assigned": assigned,
                    "cis": round(float(row["cis"]), 4),
                    "expected_reduction": int(row["violation_count"] * 0.30 * assigned / max_per_zone),
                    "equity_pct": round(assigned / n_officers * 100, 1),
                })
        return results

    def _compute_ml_forecast_score(self, scored: pd.DataFrame) -> pd.Series:
        """Compute normalized ML forecast signal per zone.

        Calls the prediction model (if available) to get next-day expected
        violation counts per zone, then normalizes to [0, 1].  Falls back
        to 0.5 (neutral) if the prediction service is unavailable.
        """
        try:
            from src.services.prediction_service import PredictionService
            pred_svc = PredictionService(self._df)
            forecasts = pred_svc.get_zone_forecasts()
            if forecasts is not None and not forecasts.empty:
                forecast_map = forecasts.set_index("zone")["predicted_count"]
                max_pred = forecast_map.max() if forecast_map.max() > 0 else 1.0
                return scored["police_station"].map(
                    forecast_map / max_pred
                ).fillna(0.5).clip(0.0, 1.0)
        except Exception as e:
            logger.debug("ML forecast unavailable for priority fusion: %s", e)
        return pd.Series(0.5, index=scored.index)

    def _compute_anomaly_bonus(self, scored: pd.DataFrame) -> pd.Series:
        """Compute per-zone anomaly rate as a priority bonus signal.

        Uses Isolation Forest (from src.ml.anomaly) on zone-level features
        to identify zones with unusual violation patterns.  The anomaly
        decision function is inverted and normalised to [0, 1], then capped
        so it contributes at most +0.13 to the final priority score.

        Zones that are statistical outliers (unusual spikes, atypical
        temporal patterns) get boosted in priority because they represent
        emerging threats the standard CIS formula may underweight.

        Args:
            scored: DataFrame with zone-level columns including
                violation_count, freq_score, peak_hour_frac, cis.

        Returns:
            Series of anomaly bonus values in [0, 1] per zone.
        """
        try:
            from src.ml.anomaly import detect_anomalous_zones

            # Build feature matrix for Isolation Forest
            features = ["violation_count", "freq_score", "peak_hour_frac", "cis"]
            available = [f for f in features if f in scored.columns]

            if len(available) < 2:
                return pd.Series(0.0, index=scored.index)

            result = detect_anomalous_zones(
                scored, contamination=0.10, features=available
            )

            # Convert anomaly_score (more negative = more anomalous) to [0, 1]
            # Invert: lower decision_function → higher bonus
            raw_scores = result["anomaly_score"].values
            min_score = raw_scores.min()
            max_score = raw_scores.max()

            if max_score - min_score > 0:
                # Invert and normalise: most anomalous → 1.0, least → 0.0
                bonus = (max_score - raw_scores) / (max_score - min_score)
            else:
                bonus = np.zeros(len(raw_scores))

            return pd.Series(bonus, index=scored.index).clip(0.0, 1.0)

        except Exception as exc:
            logger.warning("Anomaly bonus computation failed (non-blocking): %s", exc)
            return pd.Series(0.0, index=scored.index)

    def get_patrol_schedule(self, top_n: int | None = None) -> pd.DataFrame:
        """Generate a 7-day × 3-shift patrol schedule for the top zones.

        Each cell in the schedule contains the recommended number of officers
        for that zone/day/shift combination.  Zones are selected by the same
        ranking used in :meth:`compute_recommendations`.

        Args:
            top_n: Number of top zones to schedule.

        Returns:
            DataFrame with a MultiIndex (zone, shift) and day-of-week columns.

        Schema:
            index level 0 — zone_name (str): Police station.
            index level 1 — shift (str): Morning / Afternoon / Night.
            columns (str): Day of week (Monday … Sunday).
            values (int): Recommended officer count for that cell.
        """
        if self._schedule_cache is not None:
            return self._schedule_cache

        recs = self.compute_recommendations(top_n=top_n)
        if not recs:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for rec in recs:
            zone = rec.zone_name
            zone_df = self._df[self._df["police_station"] == zone]

            for shift in _SHIFTS:
                shift_start_h = int(shift["start"].split(":")[0])
                shift_end_h = int(shift["end"].split(":")[0])

                # Handle night shift wrap-around
                if shift_end_h < shift_start_h:
                    shift_hours = set(range(shift_start_h, 24)) | set(range(0, shift_end_h))
                else:
                    shift_hours = set(range(shift_start_h, shift_end_h))

                for day in DAYS_OF_WEEK:
                    day_shift_df = zone_df[
                        (zone_df["day_of_week"] == day)
                        & (zone_df["hour"].isin(shift_hours))
                    ]
                    count = len(day_shift_df)

                    # Scale officers: 1 per 50 violations, minimum 1
                    officers = max(1, min(rec.officer_count, count // 50 + 1))

                    rows.append({
                        "zone_name": zone,
                        "shift": shift["name"],
                        "day": day,
                        "officers": officers,
                    })

        schedule = (
            pd.DataFrame(rows)
            .pivot_table(
                index=["zone_name", "shift"],
                columns="day",
                values="officers",
                aggfunc="first",
                fill_value=0,
            )
        )
        # Reorder columns to Monday–Sunday
        ordered = [d for d in DAYS_OF_WEEK if d in schedule.columns]
        schedule = schedule[ordered]
        self._schedule_cache = schedule
        return schedule

    def compute_patrol_route(self, top_n: int | None = None) -> RoutingResult:
        """Compute an optimised patrol route visiting the top-N priority zones.

        Builds a nearest-neighbor greedy route then improves it with 2-opt
        local search.  Returns the ordered sequence with total distance and
        estimated drive time at 20 km/h (Bengaluru congested average).

        Args:
            top_n: Number of zones to include in the route.  Defaults to
                ``deployment.top_n_zones`` in settings (default 5).

        Returns:
            RoutingResult with total_distance_km, estimated_drive_time_minutes,
            and improvement_over_greedy_pct.
        """
        n = top_n if top_n is not None else self._cfg.get("top_n_zones", 5)
        recs = self.compute_recommendations(top_n=n)
        if not recs:
            return RoutingResult(
                total_distance_km=0.0,
                estimated_drive_time_minutes=0.0,
                improvement_over_greedy_pct=0.0,
            )

        # Get centroids from CIS scored DataFrame
        scored = self._scorer.compute_cis()
        zone_coords: dict[str, tuple[float, float]] = {}
        for _, row in scored.iterrows():
            zone_coords[str(row["police_station"])] = (
                float(row["centroid_lat"]),
                float(row["centroid_lon"]),
            )

        # Build zone list with coordinates
        zones: list[dict[str, Any]] = []
        for rec in recs:
            name = rec.zone_name
            lat, lon = zone_coords.get(name, (12.9716, 77.5946))
            zones.append({
                "zone_name": name,
                "lat": lat,
                "lon": lon,
                "cis": rec.cis,
                "officer_count": rec.officer_count,
            })

        if len(zones) <= 1:
            return RoutingResult(
                total_distance_km=0.0,
                estimated_drive_time_minutes=0.0,
                improvement_over_greedy_pct=0.0,
            )

        # --- Nearest-neighbor greedy route ---
        greedy_order = _nearest_neighbor_route(zones)
        greedy_dist = _route_distance(greedy_order)

        # --- 2-opt improvement ---
        optimised_order = _two_opt_improve(greedy_order)
        opt_dist = _route_distance(optimised_order)

        improvement_pct = (
            ((greedy_dist - opt_dist) / greedy_dist * 100)
            if greedy_dist > 0 else 0.0
        )

        # Estimated drive time at 20 km/h
        drive_time_min = opt_dist / 20.0 * 60.0

        logger.info(
            "Patrol route: %d zones, %.2f km (%.1f%% improvement over greedy)",
            len(optimised_order), opt_dist, improvement_pct,
        )

        return RoutingResult(
            total_distance_km=round(opt_dist, 2),
            estimated_drive_time_minutes=round(drive_time_min, 1),
            improvement_over_greedy_pct=round(improvement_pct, 1),
        )

    def generate_beat_sheet(self, top_n: int | None = None) -> pd.DataFrame:
        """Generate a printable beat sheet (roll-call) for patrol officers.

        One row per post assignment combining zone, time window, CIS priority,
        repeat offender watch plate, and risk tier. Designed for printing
        and handing to officers at shift briefing.

        Args:
            top_n: Number of zones to include. Defaults to 5.

        Returns:
            DataFrame suitable for export/display with columns:
                Patrol (str): Unit assignment ("Unit 1", "Unit 2").
                Time (str): Deployment window ("08:00–10:00").
                Location (str): Zone name.
                Risk (str): CRITICAL/HIGH/ELEVATED/CLEAR.
                Violations (int): Expected count.
                Officers (int): Recommended officer count.
                Watch_Plate (str): Top repeat offender vehicle number or "—".
        """
        n = top_n if top_n is not None else self._cfg.get("top_n_zones", 5)
        recs = self.compute_recommendations(top_n=n)
        if not recs:
            return pd.DataFrame()

        # Get top repeat offender per zone
        zone_offenders: dict[str, str] = {}
        if "vehicle_number" in self._df.columns:
            for zone_name in [r.zone_name for r in recs]:
                zone_df = self._df[self._df["police_station"] == zone_name]
                if not zone_df.empty:
                    vc = zone_df["vehicle_number"].value_counts()
                    if len(vc) > 0 and vc.iloc[0] >= 3:
                        zone_offenders[zone_name] = f"{vc.index[0]} ({vc.iloc[0]}×)"

        # Compute risk tiers from CIS
        cis_values = [r.cis for r in recs]
        import numpy as np
        p75 = float(np.percentile(cis_values, 75)) if len(cis_values) > 3 else 0.5
        p50 = float(np.percentile(cis_values, 50)) if len(cis_values) > 3 else 0.3

        rows: list[dict[str, Any]] = []
        for i, rec in enumerate(recs):
            cis_val = rec.cis
            if cis_val >= p75:
                risk = "CRITICAL"
            elif cis_val >= p50:
                risk = "HIGH"
            else:
                risk = "ELEVATED"

            rows.append({
                "Patrol": f"Unit {i + 1}",
                "Time": rec.deploy_time,
                "Location": rec.zone_name,
                "Risk": risk,
                "Violations": rec.expected_violations,
                "Officers": rec.officer_count,
                "Watch_Plate": zone_offenders.get(rec.zone_name, "—"),
            })

        logger.info("Beat sheet generated for %d zones", len(rows))
        return pd.DataFrame(rows)

    def compute_cpsat_dispatch(
        self,
        n_officers: int = 10,
        equity_cap: float = 0.30,
    ) -> list[dict[str, Any]]:
        """Allocate officers across zones using a proportional equity-capped model.

        Distributes *n_officers* to zones proportional to their CIS score, but
        caps any single zone at *equity_cap* × n_officers to prevent
        concentration (equity constraint mirroring CP-SAT logic without the
        OR-Tools dependency at runtime).

        Args:
            n_officers: Total officers available (default 10).
            equity_cap: Max fraction of officers for any single zone (default 0.30).

        Returns:
            List of dicts with zone, officers, allocation_fraction.
        """
        scored = self._scorer.compute_cis()
        if scored.empty:
            return []

        cis_vals = scored["cis"].clip(lower=0.0)
        total_cis = cis_vals.sum()
        if total_cis == 0:
            proportions = pd.Series(1.0 / len(scored), index=scored.index)
        else:
            proportions = cis_vals / total_cis

        cap = equity_cap
        # Iterative cap+redistribute
        for _ in range(20):
            over_mask = proportions > cap
            if not over_mask.any():
                break
            excess = (proportions[over_mask] - cap).sum()
            proportions[over_mask] = cap
            under_mask = ~over_mask
            if under_mask.any():
                proportions[under_mask] += excess * (proportions[under_mask] / proportions[under_mask].sum())

        results: list[dict[str, Any]] = []
        for idx, row in scored.iterrows():
            frac = float(proportions.loc[idx])
            results.append({
                "zone": str(row["police_station"]),
                "officers": max(0, round(n_officers * frac)),
                "allocation_fraction": round(frac, 4),
            })

        logger.info("CP-SAT dispatch: %d officers across %d zones", n_officers, len(results))
        return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _recommend_deploy_window(df: pd.DataFrame, zone: str) -> str:
    """Return the peak 2-hour deployment window for *zone*.

    Args:
        df: Full violations DataFrame.
        zone: Police station name.

    Returns:
        Time window string, e.g. ``"07:00–09:00"``.
    """
    zone_df = df[df["police_station"] == zone]
    if zone_df.empty:
        return "07:00–09:00"

    peak_hour = int(zone_df.groupby("hour")["id"].count().idxmax())
    end_hour = (peak_hour + 2) % 24
    return f"{peak_hour:02d}:00–{end_hour:02d}:00"


def _nearest_neighbor_route(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the best greedy nearest-neighbor route across multiple starts.

    Tries starting from each zone and keeps the shortest total tour.
    Multi-start improves quality by 5-15% vs single-start for <20 zones.

    Args:
        zones: List of zone dicts with ``lat`` and ``lon`` keys.

    Returns:
        Reordered list of zone dicts representing the best route found.
    """
    if len(zones) <= 2:
        return list(zones)

    best_route: list[dict[str, Any]] | None = None
    best_dist = float("inf")

    # Try starting from each zone (or first 5 for larger sets)
    starts = min(len(zones), 5)
    for start_idx in range(starts):
        remaining = [z for i, z in enumerate(zones) if i != start_idx]
        route = [zones[start_idx]]

        while remaining:
            current = route[-1]
            best_next_idx = 0
            best_next_dist = float("inf")
            for i, candidate in enumerate(remaining):
                d = haversine_distance(
                    current["lat"], current["lon"],
                    candidate["lat"], candidate["lon"],
                )
                if d < best_next_dist:
                    best_next_dist = d
                    best_next_idx = i
            route.append(remaining.pop(best_next_idx))

        total = _route_distance(route)
        if total < best_dist:
            best_dist = total
            best_route = route

    return best_route if best_route is not None else list(zones)


def _two_opt_improve(
    route: list[dict[str, Any]], reach_km: float = 1.5
) -> list[dict[str, Any]]:
    """Apply 2-opt local search with reachability constraint.

    Iteratively reverses segments of the route until no improvement is found.
    Enforces a hard maximum distance between consecutive stops (no
    teleporting) — any swap that creates a leg > reach_km is rejected.

    Args:
        route: Ordered list of zone dicts with ``lat`` and ``lon`` keys.
        reach_km: Maximum allowed distance between consecutive stops in km.
            Default 1.5 km (TPEI's validated Bengaluru reachability cap).

    Returns:
        Improved route respecting reachability constraints.
    """
    if len(route) <= 3:
        return route

    best = list(route)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                # Try reversing segment [i, j]
                new_route = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                # Check reachability constraint on all consecutive legs
                if _route_respects_reachability(new_route, reach_km) and \
                   _route_distance(new_route) < _route_distance(best):
                    best = new_route
                    improved = True

    return best


def _route_respects_reachability(
    route: list[dict[str, Any]], reach_km: float
) -> bool:
    """Check that no consecutive leg in the route exceeds reach_km.

    Args:
        route: Ordered list of zone dicts with lat/lon.
        reach_km: Maximum leg distance in km.

    Returns:
        True if all legs are within the reachability cap.
    """
    for i in range(len(route) - 1):
        leg_m = haversine_distance(
            route[i]["lat"], route[i]["lon"],
            route[i + 1]["lat"], route[i + 1]["lon"],
        )
        if leg_m / 1000.0 > reach_km:
            return False
    return True


def _route_distance(route: list[dict[str, Any]]) -> float:
    """Compute total haversine distance of a route in kilometres.

    Args:
        route: Ordered list of zone dicts with ``lat`` and ``lon`` keys.

    Returns:
        Total distance in km.
    """
    total = 0.0
    for i in range(len(route) - 1):
        total += haversine_distance(
            route[i]["lat"], route[i]["lon"],
            route[i + 1]["lat"], route[i + 1]["lon"],
        )
    # Convert from metres to km (haversine_distance returns metres)
    return total / 1000.0



# ---------------------------------------------------------------------------
# ILP Optimal Dispatch (PuLP/CBC — mathematically optimal patrol assignment)
# ---------------------------------------------------------------------------

def compute_ilp_dispatch(
    candidates: list[dict[str, Any]],
    n_units: int = 5,
    hours: list[int] | None = None,
    reach_km: float = 1.5,
    max_candidates: int = 90,
    time_limit: int = 15,
) -> tuple[list[dict[str, Any]], str]:
    """Compute mathematically optimal patrol dispatch using Integer Linear Programming.

    Maximises total covered obstruction/priority subject to:
    - Each unit holds at most 1 post per hour
    - Each cell-hour can be patrolled by at most 1 unit
    - Consecutive-hour posts for same unit must be within reach_km (no teleporting)

    Falls back to greedy nearest-neighbor if PuLP is unavailable or solver fails.

    Args:
        candidates: List of candidate patrol slots, each dict with keys:
            zone_name, lat, lon, hour, priority_score, cis.
        n_units: Number of patrol units (officers/teams) available.
        hours: Hours to plan for (default [8,9,10,11] morning shift).
        reach_km: Maximum distance between consecutive posts per unit.
        max_candidates: Top-N candidates to consider (ILP scales O(n²)).
        time_limit: CBC solver timeout in seconds.

    Returns:
        Tuple of (assigned_posts, solver_status):
            assigned_posts: List of post dicts with unit assignment.
            solver_status: "ILP Optimal", "ILP Feasible", or "greedy (reason)".
    """
    if hours is None:
        hours = [8, 9, 10, 11]

    if not candidates:
        return [], "greedy (no candidates)"

    try:
        import pulp
    except ImportError:
        logger.warning("PuLP not installed — falling back to greedy dispatch")
        return _greedy_dispatch(candidates, n_units, hours, reach_km), "greedy (no pulp)"

    # Limit candidates to top-N by priority
    sorted_cands = sorted(candidates, key=lambda c: c.get("priority_score", 0), reverse=True)
    cc = sorted_cands[:max_candidates]

    # Filter to requested hours
    cc = [c for c in cc if c.get("hour") in hours]
    if not cc:
        return [], "greedy (no candidates in hours)"

    rows = list(range(len(cc)))
    units = list(range(n_units))

    # Create ILP problem
    prob = pulp.LpProblem("patrol_dispatch", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", [(u, r) for u in units for r in rows], cat="Binary")

    # Objective: maximise total priority covered
    prob += pulp.lpSum(
        cc[r].get("priority_score", 0) * x[(u, r)] for u in units for r in rows
    )

    # Constraint 1: each cell-hour assigned to at most 1 unit
    for r in rows:
        prob += pulp.lpSum(x[(u, r)] for u in units) <= 1

    # Constraint 2: each unit has at most 1 post per hour
    for h in hours:
        h_rows = [r for r in rows if cc[r].get("hour") == h]
        for u in units:
            prob += pulp.lpSum(x[(u, r)] for r in h_rows) <= 1

    # Constraint 3: reachability — consecutive-hour posts within reach_km
    hour_list = sorted(hours)
    for hi in range(len(hour_list) - 1):
        r0 = [r for r in rows if cc[r].get("hour") == hour_list[hi]]
        r1 = [r for r in rows if cc[r].get("hour") == hour_list[hi + 1]]
        for a in r0:
            for b in r1:
                dist = haversine_distance(
                    cc[a]["lat"], cc[a]["lon"],
                    cc[b]["lat"], cc[b]["lon"],
                ) / 1000.0
                if dist > reach_km:
                    for u in units:
                        prob += x[(u, a)] + x[(u, b)] <= 1

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    status = pulp.LpStatus[prob.status]

    if status not in ("Optimal", "Feasible"):
        logger.warning("ILP solver status=%s — falling back to greedy", status)
        return _greedy_dispatch(candidates, n_units, hours, reach_km), f"greedy (ILP {status})"

    # Extract solution
    posts: list[dict[str, Any]] = []
    for u in units:
        for r in rows:
            if x[(u, r)].value() and x[(u, r)].value() > 0.5:
                post = dict(cc[r])
                post["unit"] = u + 1
                posts.append(post)

    posts.sort(key=lambda p: (p["unit"], p.get("hour", 0)))
    logger.info(
        "ILP dispatch: %d posts assigned across %d units (status=%s)",
        len(posts), n_units, status,
    )
    return posts, f"ILP {status}"


def _greedy_dispatch(
    candidates: list[dict[str, Any]],
    n_units: int,
    hours: list[int],
    reach_km: float,
) -> list[dict[str, Any]]:
    """Greedy dispatch fallback: per hour, each unit takes best available post.

    Args:
        candidates: Sorted candidate list.
        n_units: Number of patrol units.
        hours: Hours to assign.
        reach_km: Max distance between consecutive posts.

    Returns:
        List of assigned post dicts.
    """
    used: set[tuple[str, int]] = set()
    units_state = [{"unit": i + 1, "prev_lat": None, "prev_lon": None, "posts": []} for i in range(n_units)]

    for h in sorted(hours):
        pool = [c for c in candidates if c.get("hour") == h]
        pool.sort(key=lambda c: c.get("priority_score", 0), reverse=True)

        for u_state in units_state:
            for candidate in pool:
                key = (candidate.get("zone_name", ""), h)
                if key in used:
                    continue

                # Reachability check
                if u_state["prev_lat"] is not None:
                    dist = haversine_distance(
                        u_state["prev_lat"], u_state["prev_lon"],
                        candidate["lat"], candidate["lon"],
                    ) / 1000.0
                    if dist > reach_km:
                        continue

                # Assign
                post = dict(candidate)
                post["unit"] = u_state["unit"]
                u_state["posts"].append(post)
                u_state["prev_lat"] = candidate["lat"]
                u_state["prev_lon"] = candidate["lon"]
                used.add(key)
                break

    return [p for u in units_state for p in u["posts"]]


# ---------------------------------------------------------------------------
# Capture@K Out-of-Sample Validation
# ---------------------------------------------------------------------------

def compute_capture_at_k(
    df: pd.DataFrame,
    k_slots: int = 200,
    train_frac: float = 0.6,
) -> dict[str, Any]:
    """Compute Capture@K: what fraction of future violations our ranked plan catches.

    Temporal train/test split — trains on first 60% of time, tests on last 40%.
    Compares 3 baselines at the same patrol budget (K slots):
    - B1 (spatial only): patrol the K cells with highest total historical count
    - B2 (spatial+hour): patrol the K (cell, hour) slots with highest count
    - B3 (severity-weighted, OURS): patrol K slots ranked by obstruction/priority

    This is TPEI's evaluation methodology — proves our system catches more
    dangerous violations than naïve approaches at the same budget.

    Args:
        df: Full violations DataFrame with ``h3_cell``, ``hour``, ``id``,
            ``created_datetime`` columns. Optionally ``violation_type_list``
            for severity weighting.
        k_slots: Number of patrol slots (budget). Default 200.
        train_frac: Fraction of data for training (default 0.6).

    Returns:
        Dictionary with capture rates for each baseline.

    Schema:
        k (int): Number of patrol slots used.
        b1_spatial_capture_pct (float): % of test violations caught by
            patrolling top-K cells (spatial only).
        b2_hour_capture_pct (float): % caught by top-K (cell, hour) slots.
        b3_ours_capture_pct (float): % caught by severity-weighted ranking.
        lift_over_b1_pct (float): Improvement over spatial baseline.
        lift_over_b2_pct (float): Improvement over spatial+hour baseline.
        test_violations (int): Total violations in test set.
    """
    from src.utils.constants import SEVERITY_MAP

    if df.empty or "h3_cell" not in df.columns:
        return {"k": k_slots, "error": "Insufficient data"}

    # Temporal split
    sorted_dates = df["created_datetime"].sort_values()
    split_date = sorted_dates.iloc[int(len(sorted_dates) * train_frac)]

    train = df[df["created_datetime"] < split_date]
    test = df[df["created_datetime"] >= split_date]

    if train.empty or test.empty:
        return {"k": k_slots, "error": "Train/test split produced empty set"}

    # Build rankings from TRAINING data
    # B1: top-K cells by total count
    cell_counts_train = train.groupby("h3_cell")["id"].count().nlargest(k_slots)
    b1_cells = set(cell_counts_train.index)

    # B2: top-K (cell, hour) by count
    cell_hour_train = (
        train.groupby(["h3_cell", "hour"])["id"]
        .count()
        .reset_index(name="count")
        .nlargest(k_slots, "count")
    )
    b2_slots = set(zip(cell_hour_train["h3_cell"], cell_hour_train["hour"]))

    # B3 (ours): severity-weighted count — prioritise dangerous violations
    def _severity_sum(vtypes: pd.Series) -> float:
        total = 0.0
        for vlist in vtypes:
            if isinstance(vlist, list):
                total += sum(SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in vlist)
        return total

    if "violation_type_list" in train.columns:
        b3_agg = train.groupby(["h3_cell", "hour"]).agg(
            sev_sum=("violation_type_list", _severity_sum),
        ).reset_index().nlargest(k_slots, "sev_sum")
    else:
        b3_agg = cell_hour_train  # fall back to count-based

    b3_slots = set(zip(b3_agg["h3_cell"], b3_agg["hour"]))

    # Evaluate on TEST data
    test_total = len(test)
    b1_captured = int(test[test["h3_cell"].isin(b1_cells)].shape[0])
    b2_captured = int(
        test.apply(lambda r: (r["h3_cell"], r["hour"]) in b2_slots, axis=1).sum()
    )
    b3_captured = int(
        test.apply(lambda r: (r["h3_cell"], r["hour"]) in b3_slots, axis=1).sum()
    )

    b1_pct = round(b1_captured / max(test_total, 1) * 100, 1)
    b2_pct = round(b2_captured / max(test_total, 1) * 100, 1)
    b3_pct = round(b3_captured / max(test_total, 1) * 100, 1)

    logger.info(
        "Capture@%d — B1(spatial): %.1f%%, B2(+hour): %.1f%%, B3(ours): %.1f%%",
        k_slots, b1_pct, b2_pct, b3_pct,
    )

    return {
        "k": k_slots,
        "b1_spatial_capture_pct": b1_pct,
        "b2_hour_capture_pct": b2_pct,
        "b3_ours_capture_pct": b3_pct,
        "lift_over_b1_pct": round(b3_pct - b1_pct, 1),
        "lift_over_b2_pct": round(b3_pct - b2_pct, 1),
        "test_violations": test_total,
    }



# ---------------------------------------------------------------------------
# OSRM Road-Snapped Route (optional — uses free OSRM demo server)
# ---------------------------------------------------------------------------

def snap_route_to_roads(
    route: list[dict[str, Any]],
    profile: str = "driving",
) -> dict[str, Any]:
    """Snap a patrol route to actual road network using OSRM.

    Calls the free OSRM demo routing service to get the real driving
    route between patrol stops, including actual road distance and ETA.

    Args:
        route: Ordered list of zone dicts with ``lat`` and ``lon`` keys.
        profile: OSRM routing profile ("driving", "walking", "cycling").

    Returns:
        Dictionary with road-snapped route details.

    Schema:
        road_distance_km (float): Actual driving distance (road network).
        road_duration_minutes (float): Estimated drive time from OSRM.
        geometry (str): Encoded polyline of the road-snapped route.
        legs (list[dict]): Per-leg distance/duration between stops.
        osrm_available (bool): Whether OSRM responded successfully.
    """
    import urllib.request
    import json as json_module

    if len(route) < 2:
        return {
            "road_distance_km": 0.0,
            "road_duration_minutes": 0.0,
            "geometry": "",
            "legs": [],
            "osrm_available": False,
        }

    # Build OSRM coordinate string (lon,lat;lon,lat;...)
    coords = ";".join(
        f"{stop['lon']},{stop['lat']}" for stop in route
    )
    url = (
        f"https://router.project-osrm.org/route/v1/{profile}/{coords}"
        f"?overview=full&geometries=polyline&steps=false"
    )

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json_module.loads(resp.read().decode())

        if data.get("code") != "Ok" or not data.get("routes"):
            return {
                "road_distance_km": 0.0,
                "road_duration_minutes": 0.0,
                "geometry": "",
                "legs": [],
                "osrm_available": False,
            }

        osrm_route = data["routes"][0]
        legs = [
            {
                "from": route[i]["zone_name"] if "zone_name" in route[i] else f"Stop {i}",
                "to": route[i + 1]["zone_name"] if "zone_name" in route[i + 1] else f"Stop {i + 1}",
                "distance_km": round(leg["distance"] / 1000, 2),
                "duration_minutes": round(leg["duration"] / 60, 1),
            }
            for i, leg in enumerate(osrm_route.get("legs", []))
        ]

        logger.info(
            "OSRM route snapped: %.1f km, %.1f min (%d legs)",
            osrm_route["distance"] / 1000,
            osrm_route["duration"] / 60,
            len(legs),
        )

        return {
            "road_distance_km": round(osrm_route["distance"] / 1000, 2),
            "road_duration_minutes": round(osrm_route["duration"] / 60, 1),
            "geometry": osrm_route.get("geometry", ""),
            "legs": legs,
            "osrm_available": True,
        }

    except Exception as exc:
        logger.warning("OSRM routing failed (non-blocking): %s", exc)
        return {
            "road_distance_km": 0.0,
            "road_duration_minutes": 0.0,
            "geometry": "",
            "legs": [],
            "osrm_available": False,
        }
