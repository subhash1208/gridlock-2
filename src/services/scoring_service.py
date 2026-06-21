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
        })

        scored = compute_cis_scores(zone_stats, self._weights)

        # --- Reconstruct output with service-level schema ---
        result = agg[["police_station", "violation_count", "centroid_lat", "centroid_lon"]].copy()
        result["freq_score"] = scored["freq_score"].values
        result["severity_score"] = scored["severity_score"].values
        result["peak_hour_frac"] = scored["peak_hour_frac"].values
        result["centrality_score"] = scored["centrality_score"].values
        result["cis"] = scored["cis"].values

        cols = [
            "police_station", "violation_count",
            "centroid_lat", "centroid_lon",
            "freq_score", "severity_score", "peak_hour_frac",
            "centrality_score", "cis",
        ]
        return result[cols].sort_values("cis", ascending=False).reset_index(drop=True)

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
        scored = self.compute_cis().head(n)
        econ = self._econ
        scored = scored.copy()
        scored["economic_impact_inr"] = (
            scored["violation_count"]
            * econ["avg_duration_minutes"]
            * econ["congestion_multiplier"]
            * econ["cost_per_minute_inr"]
        )
        scored["economic_impact_label"] = scored["economic_impact_inr"].apply(
            _format_inr
        )
        scored["rank"] = range(1, len(scored) + 1)
        return scored

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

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

        return agg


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
