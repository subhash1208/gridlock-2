"""Congestion corridor detection service.

Aggregates violation data into zone-level centroids, builds a proximity graph,
and delegates corridor detection to :mod:`src.ml.corridors`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.core.types import CorridorResult
from src.ml.corridors import (
    MAX_DISTANCE_KM,
    build_violation_graph,
    detect_corridors,
)
from src.utils.constants import CONFIG_DIR

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_corridors_cfg() -> dict[str, Any]:
    """Load corridor detection configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with corridor parameters (may be empty if key absent).
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("corridors", {})
    return {}


class CorridorService:
    """Congestion corridor detector for the Bengaluru violations dataset.

    Pre-computes zone centroid statistics at initialisation time so that
    corridor requests are fast.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._cfg = _load_corridors_cfg()
        try:
            self._zone_centroids = _build_zone_centroids(df)
        except Exception:
            logger.exception("CorridorService initialisation failed — zone centroids unavailable")
            self._zone_centroids = pd.DataFrame()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def get_corridors(
        self,
        top_n: int = 5,
        max_distance_km: float = MAX_DISTANCE_KM,
    ) -> list[CorridorResult]:
        """Build the proximity graph and return the top congestion corridors.

        Args:
            top_n: Maximum number of corridors to return.
            max_distance_km: Maximum Haversine distance to connect two zone
                nodes in the proximity graph.

        Returns:
            List of corridor dicts as documented in
            :func:`src.ml.corridors.detect_corridors`.

        Schema (per dict):
            corridor_id (int): 1-based identifier.
            name (str): Human-readable corridor label.
            zones (list[str]): Ordered zone names in the corridor.
            total_violations (int): Aggregate violations across all zones.
            length_km (float): Sum of inter-zone edge distances.
            vehicles_affected_daily (int): Estimated daily vehicles affected.
            congestion_cost_daily_inr (int): Estimated daily congestion cost.
        """
        if self._zone_centroids.empty:
            logger.warning("Zone centroids not available — returning empty corridor list")
            return []

        # Allow config to override max_distance_km as a default floor
        cfg_max_km = self._cfg.get("max_distance_km", max_distance_km)
        effective_max_km = max_distance_km if max_distance_km != MAX_DISTANCE_KM else cfg_max_km

        graph = build_violation_graph(self._zone_centroids, max_distance_km=effective_max_km)
        corridors = detect_corridors(graph, top_n=top_n)

        logger.info("CorridorService returning %d corridors", len(corridors))
        return corridors


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_zone_centroids(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate violations into zone centroid statistics.

    Filters out zero-coordinate rows, then groups by police station to compute
    mean latitude/longitude and violation count.

    Args:
        df: Raw or processed violations DataFrame.

    Returns:
        DataFrame with columns [zone, lat, lon, violation_count].

    Schema:
        zone (str): Police station name.
        lat (float): Mean latitude of violations in the zone.
        lon (float): Mean longitude of violations in the zone.
        violation_count (int): Total violations.
    """
    clean = df[(df["latitude"] != 0.0) & (df["longitude"] != 0.0)]

    centroids = (
        clean.groupby("police_station")
        .agg(
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
            violation_count=("id", "count"),
        )
        .reset_index()
        .rename(columns={"police_station": "zone"})
    )

    logger.info("Zone centroids built — %d zones", len(centroids))
    return centroids
