"""Congestion Impact Scoring (CIS) per zone.

Formula (configurable via ``config/settings.yaml``)::

    CIS = 0.35 × Frequency
        + 0.20 × Severity
        + 0.30 × PeakHourFraction
        + 0.15 × Centrality

All component scores are normalised to [0, 1].
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.ml.scoring import compute_cis_scores
from src.utils.constants import (
    BENGALURU_CENTER,
    CONFIG_DIR,
    RUSH_HOURS,
    SEVERITY_MAP,
)
from src.utils.geo import haversine_distance

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_scoring_cfg() -> dict[str, Any]:
    """Load scoring configuration from ``config/settings.yaml``.

    Returns:
        Dictionary containing ``weights`` and ``economic`` sub-dicts.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("scoring", {})
    return {}


def _mean_severity(vtype_lists: pd.Series) -> float:
    """Compute the mean severity weight for a column of violation-type lists.

    Args:
        vtype_lists: Series of ``list[str]`` violation type arrays.

    Returns:
        Mean severity in [0.0, 1.0].
    """
    weights: list[float] = []
    for vlist in vtype_lists:
        if isinstance(vlist, list) and vlist:
            weights.extend(
                SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in vlist
            )
    return float(np.mean(weights)) if weights else SEVERITY_MAP["DEFAULT"]


class ScoringService:
    """Congestion Impact Scoring per police-station zone.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_scoring_cfg()
        self._weights: dict[str, float] = self._cfg.get("weights", {
            "frequency": 0.35,
            "severity": 0.20,
            "peak_hour_fraction": 0.30,
            "centrality": 0.15,
        })
        self._econ: dict[str, float] = self._cfg.get("economic", {
            "avg_duration_minutes": 45.0,
            "congestion_multiplier": 5.0,
            "cost_per_minute_inr": 2.5,
        })
        self._cis_cache: pd.DataFrame | None = None
        self._top_zones_cache: pd.DataFrame | None = None
        self._rank_cache: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_cis(self) -> pd.DataFrame:
        """Compute Congestion Impact Score for each zone.

        Operates on the internal DataFrame supplied at construction time.

        Returns:
            DataFrame with one row per zone and columns:

        Schema:
            police_station (str): Zone identifier.
            violation_count (int): Total violations in zone.
            centroid_lat (float): Mean latitude.
            centroid_lon (float): Mean longitude.
            freq_score (float): Normalised frequency [0, 1].
            severity_score (float): Mean severity weight [0, 1].
            peak_hour_frac (float): Rush-hour fraction [0, 1].
            centrality_score (float): Proximity-to-centre score [0, 1].
            cis (float): Congestion Impact Score [0, 1].
        """
        if self._cis_cache is not None:
            return self._cis_cache

        agg = self._build_zone_aggregates()

        # --- Distance to city centre (needed by pure function) ---
        agg["dist_to_centre"] = agg.apply(
            lambda r: haversine_distance(
                r["centroid_lat"], r["centroid_lon"],
                BENGALURU_CENTER[0], BENGALURU_CENTER[1],
            ),
            axis=1,
        )

        # --- Build zone_stats for the pure compute_cis_scores function ---
        zone_stats = pd.DataFrame({
            "zone": agg["police_station"].values,
            "violation_count": agg["violation_count"].values,
            "avg_severity": agg["severity"].values,
            "peak_hour_fraction": (
                agg["rush_hour_count"] / agg["violation_count"].clip(lower=1)
            ).values,
            "distance_to_center": agg["dist_to_centre"].values,
            "persistence": agg["persistence"].values,
            "evidence_confidence": agg["validation_rate"].values,
            "peak_concentration": self._compute_peak_concentration(agg),
        })

        # Bias correction: adjust violation_count for patrol exposure
        try:
            from src.ml.bias_correction import apply_bias_correction, compute_time_weights
            time_weights = compute_time_weights(self._df)
            zone_stats = apply_bias_correction(zone_stats, time_weights)
            if "corrected_count" in zone_stats.columns:
                zone_stats["violation_count"] = zone_stats["corrected_count"]
        except Exception as exc:
            logger.warning("Bias correction skipped: %s", exc)

        scored = compute_cis_scores(zone_stats, self._weights)

        # --- Reconstruct output with service-level schema ---
        result = agg[["police_station", "violation_count", "centroid_lat", "centroid_lon"]].copy()
        result["freq_score"] = scored["freq_score"].values
        result["severity_score"] = scored["severity_score"].values
        result["peak_hour_frac"] = scored["peak_hour_frac"].values
        result["centrality_score"] = scored["centrality_score"].values
        result["cis"] = scored["cis"].values
        result["contrastive_explanation"] = scored["contrastive_explanation"].values

        # --- Validation quality adjustment ---
        result["validation_rate"] = agg["validation_rate"].values
        result["cis"] = (
            result["cis"] * (0.5 + 0.5 * result["validation_rate"])
        ).clip(0.0, 1.0).round(4)

        # --- Structural Intervention Zones ---
        result = self._flag_structural_intervention_zones(result)

        cols = [
            "police_station", "violation_count",
            "centroid_lat", "centroid_lon",
            "freq_score", "severity_score", "peak_hour_frac",
            "centrality_score", "cis", "contrastive_explanation",
            "validation_rate", "structural_intervention",
            "structural_recommendation",
        ]
        self._cis_cache = result[cols].sort_values("cis", ascending=False).reset_index(drop=True)
        return self._cis_cache

    def get_top_zones(self, n: int = 10) -> pd.DataFrame:
        """Return the top-N zones ranked by CIS with economic impact.

        Economic impact formula::

            impact_inr = violation_count
                         × avg_duration_minutes
                         × congestion_multiplier
                         × cost_per_minute_inr

        Args:
            n: Number of top zones to return.

        Returns:
            DataFrame with CIS scores and economic impact columns.

        Schema (extends :meth:`compute_cis` output):
            economic_impact_inr (float): Estimated economic cost in ₹.
            economic_impact_label (str): Human-readable ₹ (e.g. "₹12.3 L").
            rank (int): 1-based rank by CIS.
        """
        if self._top_zones_cache is None or len(self._top_zones_cache) < min(20, len(self.compute_cis())):
            full = self.compute_cis().head(20).copy()
            econ = self._econ
            full["economic_impact_inr"] = (
                full["violation_count"]
                * econ["avg_duration_minutes"]
                * econ["congestion_multiplier"]
                * econ["cost_per_minute_inr"]
            )
            full["economic_impact_label"] = full["economic_impact_inr"].apply(_format_inr)
            full["rank"] = range(1, len(full) + 1)
            self._top_zones_cache = full
        if n <= len(self._top_zones_cache):
            result = self._top_zones_cache.head(n).copy()
            result["rank"] = range(1, len(result) + 1)
            return result
        # n > cached size — recompute
        scored = self.compute_cis().head(n).copy()
        econ = self._econ
        scored["economic_impact_inr"] = (
            scored["violation_count"]
            * econ["avg_duration_minutes"]
            * econ["congestion_multiplier"]
            * econ["cost_per_minute_inr"]
        )
        scored["economic_impact_label"] = scored["economic_impact_inr"].apply(_format_inr)
        scored["rank"] = range(1, len(scored) + 1)
        return scored

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _flag_structural_intervention_zones(
        self, result: pd.DataFrame
    ) -> pd.DataFrame:
        """Flag zones where enforcement alone cannot solve parking congestion.

        A Structural Intervention Zone meets ALL of:
        - freq_score >= 90th percentile across all zones
        - recurrence >= 90th percentile (last-month count / monthly mean)

        These zones need policy-level changes: road redesign, permit
        controls, off-street supply expansion, or loading-window enforcement.

        Args:
            result: Scored DataFrame from compute_cis with freq_score column.

        Returns:
            DataFrame with ``structural_intervention`` (bool) and
            ``structural_recommendation`` (str) columns added.
        """
        # Compute recurrence per zone (last month / monthly mean)
        _periods = self._df["created_datetime"].dt.tz_localize(None).dt.to_period("M")
        last_month = _periods.max()
        last_month_df = self._df[_periods == last_month]
        recent_counts = (
            last_month_df.groupby("police_station")["id"]
            .count()
            .rename("recent_count")
        )
        total_months = _periods.nunique()
        monthly_mean = (
            self._df.groupby("police_station")["id"].count() / max(total_months, 1)
        ).rename("monthly_mean")

        recurrence = (recent_counts / monthly_mean.clip(lower=1)).rename("recurrence")
        result = result.merge(
            recurrence.reset_index().rename(columns={"police_station": "police_station"}),
            on="police_station",
            how="left",
        )
        result["recurrence"] = result["recurrence"].fillna(1.0)

        # 90th percentile thresholds
        freq_p90 = result["freq_score"].quantile(0.90)
        recurrence_p90 = result["recurrence"].quantile(0.90)

        is_structural = (
            (result["freq_score"] >= freq_p90)
            & (result["recurrence"] >= recurrence_p90)
        )
        result["structural_intervention"] = is_structural

        # Policy recommendations for structural zones
        result["structural_recommendation"] = result["structural_intervention"].apply(
            lambda flag: (
                "Review off-street parking supply, implement permit controls, "
                "designate loading windows, consider road redesign or one-way conversion"
                if flag else ""
            )
        )

        # Drop temporary recurrence column
        result = result.drop(columns=["recurrence"])

        logger.info(
            "Structural intervention zones flagged: %d of %d",
            is_structural.sum(), len(result),
        )
        return result

    def _compute_peak_concentration(self, agg: pd.DataFrame) -> np.ndarray:
        """Fraction of violations in each zone's top-3 busiest hours.

        High peak concentration means violations are sharply focused in a
        small time window — making targeted patrol more effective.
        """
        zone_list = agg["police_station"].values
        concentrations = []
        for zone in zone_list:
            zone_df = self._df[self._df["police_station"] == zone]
            if len(zone_df) == 0:
                concentrations.append(0.0)
                continue
            hour_counts = zone_df["hour"].value_counts()
            top3_sum = hour_counts.nlargest(3).sum()
            concentrations.append(top3_sum / len(zone_df))
        return np.array(concentrations, dtype=float)

    def _build_zone_aggregates(self) -> pd.DataFrame:
        """Aggregate the violation DataFrame to zone level.

        Avoids copying the full 289K-row DataFrame. Computes rush-hour counts
        using a boolean mask directly on ``self._df``.

        Returns:
            DataFrame with one row per police_station zone.
        """
        rush_mask = self._df["hour"].isin(RUSH_HOURS)

        agg = self._df.groupby("police_station").agg(
            violation_count=("id", "count"),
            centroid_lat=("latitude", "mean"),
            centroid_lon=("longitude", "mean"),
            vehicle_breadth=("vehicle_type", "nunique"),
        ).reset_index()

        rush_agg = (
            self._df[rush_mask]
            .groupby("police_station")["id"]
            .count()
            .rename("rush_hour_count")
        )
        agg = agg.merge(rush_agg, on="police_station", how="left")
        agg["rush_hour_count"] = agg["rush_hour_count"].fillna(0).astype(int)

        # Severity: compute per zone without copying the full DataFrame
        severity_per_zone: dict[str, float] = {}
        for zone, grp in self._df.groupby("police_station"):
            severity_per_zone[zone] = _mean_severity(grp["violation_type_list"])
        agg["severity"] = agg["police_station"].map(severity_per_zone)

        # Validation quality rate per zone (approved / total)
        if "validation_status" in self._df.columns:
            val_df = self._df[self._df["validation_status"].notna()]
            if not val_df.empty:
                approved_counts = (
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
                val_rate = (approved_counts / total_val.clip(lower=1)).rename("validation_rate")
                agg = agg.merge(
                    val_rate.reset_index(),
                    on="police_station",
                    how="left",
                )
                agg["validation_rate"] = agg["validation_rate"].fillna(0.5)
            else:
                agg["validation_rate"] = 0.5
        else:
            agg["validation_rate"] = 0.5

        # Temporal persistence: active days / total date range per zone
        if "created_datetime" in self._df.columns:
            date_range_days = max(
                (self._df["created_datetime"].max() - self._df["created_datetime"].min()).days, 1
            )
            active_days = (
                self._df.groupby("police_station")["created_datetime"]
                .apply(lambda x: x.dt.date.nunique())
                .rename("active_days")
            )
            agg = agg.merge(active_days.reset_index(), on="police_station", how="left")
            agg["active_days"] = agg["active_days"].fillna(1)
            agg["persistence"] = (agg["active_days"] / date_range_days).clip(0.0, 1.0)
        else:
            agg["persistence"] = 0.5

        return agg


    def compute_rank_comparison(self) -> pd.DataFrame:
        """Compare naive (count-based) ranking vs CIS priority ranking.

        Shows which zones move UP (underestimated by raw count) or DOWN
        (overestimated) when proper scoring is applied.  Large rank shifts
        validate that the CIS system adds value beyond simple counting.

        Returns:
            DataFrame sorted by absolute rank shift descending.

        Schema:
            police_station (str): Zone name.
            violation_count (int): Raw violation count.
            naive_rank (int): Rank by raw count (1 = highest count).
            priority_rank (int): Rank by CIS (1 = highest CIS).
            rank_shift (int): naive_rank - priority_rank.
                Positive = zone is MORE important than count suggests.
                Negative = zone is LESS important than count suggests.
            cis (float): Final Congestion Impact Score.
        """
        if self._rank_cache is not None:
            return self._rank_cache

        scored = self.compute_cis()
        result = scored[["police_station", "violation_count", "cis"]].copy()

        # Naive rank = by raw violation count
        result["naive_rank"] = result["violation_count"].rank(
            ascending=False, method="min"
        ).astype(int)

        # Priority rank = by CIS
        result["priority_rank"] = result["cis"].rank(
            ascending=False, method="min"
        ).astype(int)

        # Rank shift: positive = underestimated by count
        result["rank_shift"] = result["naive_rank"] - result["priority_rank"]

        result = result.sort_values(
            "rank_shift", key=abs, ascending=False
        ).reset_index(drop=True)

        logger.info(
            "Rank comparison: max shift = %d positions (zones reordered by CIS vs count)",
            int(result["rank_shift"].abs().max()) if not result.empty else 0,
        )
        self._rank_cache = result
        return result


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _format_inr(amount: float) -> str:
    """Format a rupee amount into a human-readable label.

    Args:
        amount: Amount in ₹.

    Returns:
        String like ``"₹12.3 L"`` (lakhs) or ``"₹1.2 Cr"`` (crores).
    """
    if amount >= 1_00_00_000:  # 1 crore
        return f"₹{amount / 1_00_00_000:.1f} Cr"
    if amount >= 1_00_000:     # 1 lakh
        return f"₹{amount / 1_00_000:.1f} L"
    return f"₹{amount:,.0f}"
