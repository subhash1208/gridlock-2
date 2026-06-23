"""Spatial hotspot detection using HDBSCAN clustering and Getis-Ord Gi*.

Uses the standalone ``hdbscan`` package (not sklearn's built-in) for better
performance on the 298 K Bengaluru dataset with its high spatial density
variation across central and suburban zones.
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.core.types import GeoPoint, HotspotCluster
from src.ml.clustering import run_hdbscan
from src.ml.spatial_stats import getis_ord_gi_star, empirical_bayes_shrinkage
from src.utils.constants import (
    CONFIG_DIR,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    SEVERITY_MAP,
)
from src.utils.geo import h3_to_lat_lon

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"


def _load_clustering_cfg() -> dict[str, Any]:
    """Load clustering configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with clustering parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("clustering", {})
    return {}


def _violation_severity(vtype_list: list[str]) -> float:
    """Compute mean severity weight for a list of violation types.

    Args:
        vtype_list: List of violation type strings (uppercase).

    Returns:
        Mean severity weight in [0.0, 1.0].
    """
    if not vtype_list:
        return SEVERITY_MAP["DEFAULT"]
    weights = [SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in vtype_list]
    return float(np.mean(weights))


class HotspotService:
    """Spatial hotspot detection via HDBSCAN + Getis-Ord Gi*.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_clustering_cfg()
        self._clustered_df: pd.DataFrame | None = None
        self._h3_stats: pd.DataFrame | None = None
        self.compute_clusters()
        self.get_hotspot_summary()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_clusters(
        self,
        min_cluster_size: int | None = None,
    ) -> pd.DataFrame:
        """Run HDBSCAN on H3-aggregated cell centroids and map labels back.

        Pre-aggregates 298K violations to H3 cell centroids (~5-10K unique
        cells), then clusters those centroids.  This avoids the O(n²)
        distance matrix that raw-point HDBSCAN would require.

        Coordinates are converted to radians before clustering so that the
        ``haversine`` metric produces correct great-circle distances.

        Cluster label ``-1`` denotes noise (not a hotspot).

        Args:
            min_cluster_size: Minimum cluster size (in cells, not points).
                Defaults to ``HDBSCAN_MIN_CLUSTER_SIZE`` from constants
                (overridable via ``config/settings.yaml``).

        Returns:
            Copy of the internal DataFrame with a new ``cluster`` (int)
            column.

        Schema added:
            cluster (int): HDBSCAN cluster label; -1 = noise.
        """
        min_size = min_cluster_size or self._cfg.get(
            "hdbscan_min_cluster_size", HDBSCAN_MIN_CLUSTER_SIZE
        )
        min_samples: int = self._cfg.get("hdbscan_min_samples", HDBSCAN_MIN_SAMPLES)
        metric = self._cfg.get("hdbscan_metric", "haversine")

        # --- Step 1: Aggregate to H3 cell centroids ---
        h3_agg = (
            self._df.groupby("h3_cell")
            .agg(
                lat=("latitude", "mean"),
                lon=("longitude", "mean"),
                count=("id", "count"),
            )
            .reset_index()
        )
        n_cells = len(h3_agg)
        logger.info(
            "Running HDBSCAN (min_cluster_size=%d, min_samples=%d, metric=%s) on %d H3 cells "
            "(aggregated from %d points)",
            min_size, min_samples, metric, n_cells, len(self._df),
        )

        # --- Step 2: Cluster cell centroids ---
        coords_rad = np.radians(h3_agg[["lat", "lon"]].values)
        cell_labels = run_hdbscan(
            coords_rad,
            min_cluster_size=min_size,
            min_samples=min_samples,
            metric=metric,
        )
        h3_agg["cluster"] = cell_labels

        # --- Step 3: Map cluster labels back to original DataFrame ---
        cell_to_cluster = dict(zip(h3_agg["h3_cell"], h3_agg["cluster"]))
        result = self._df.copy()
        result["cluster"] = result["h3_cell"].map(cell_to_cluster).fillna(-1).astype(int)
        self._clustered_df = result

        n_clustered = int((result["cluster"] >= 0).sum())
        n_noise = int((result["cluster"] == -1).sum())
        n_unique_clusters = len(set(cell_labels)) - (1 if -1 in cell_labels else 0)
        logger.info(
            "HDBSCAN complete — %d clustered points, %d noise points, "
            "%d unique clusters (from %d H3 cells)",
            n_clustered, n_noise, n_unique_clusters, n_cells,
        )
        return result

    def compute_gi_star(
        self,
        h3_counts: pd.DataFrame | None = None,
        k_neighbors: int = 6,
    ) -> pd.DataFrame:
        """Compute Getis-Ord Gi* z-scores on H3 cell violation counts.

        Uses ``esda.getisord.G_Local`` with a k-nearest-neighbour spatial
        weights matrix built from H3 cell centroids.

        Args:
            h3_counts: Pre-computed H3 cell counts DataFrame with columns
                ``h3_cell`` and ``count``.  If ``None``, computed from the
                internal DataFrame.
            k_neighbors: Number of neighbours for the KNN weights matrix.

        Returns:
            DataFrame with columns:
                h3_cell (str), count (int), lat (float), lon (float),
                z_score (float), p_sim (float), is_hotspot (bool).

        Schema:
            h3_cell (str): H3 cell index.
            count (int): Total violations in that cell.
            lat (float): Cell centroid latitude.
            lon (float): Cell centroid longitude.
            z_score (float): Getis-Ord Gi* z-score (higher = hotter).
            p_sim (float): Simulated p-value.
            is_hotspot (bool): True when p_sim < 0.05 and z_score > 0.
        """
        if h3_counts is None:
            h3_counts = (
                self._df.groupby("h3_cell")["id"]
                .count()
                .reset_index(name="count")
            )

        # Attach centroids
        latlons = [h3_to_lat_lon(c) for c in h3_counts["h3_cell"]]
        centroids = pd.DataFrame(latlons, columns=["lat", "lon"], index=h3_counts.index)
        stats_df = pd.concat([h3_counts, centroids], axis=1)
        stats_df = stats_df.dropna(subset=["lat", "lon"])

        if len(stats_df) < k_neighbors + 1:
            logger.warning(
                "Insufficient H3 cells (%d) for Gi* with k=%d; skipping",
                len(stats_df), k_neighbors,
            )
            stats_df["z_score"] = 0.0
            stats_df["p_sim"] = 1.0
            stats_df["fdr_certified"] = False
            stats_df["is_hotspot"] = False
            stats_df["shrunk_rate"] = stats_df["count"].astype(float)
            self._h3_stats = stats_df
            return stats_df

        # Apply Empirical-Bayes shrinkage to stabilise sparse cell estimates
        raw_counts = stats_df["count"].values.astype(float)
        shrunk_rates = empirical_bayes_shrinkage(raw_counts)
        stats_df = stats_df.copy()
        stats_df["shrunk_rate"] = shrunk_rates

        # getis_ord_gi_star expects (lon, lat) order — libpysal treats col 0 as x (east)
        coords_xy = stats_df[["lon", "lat"]].values
        z_scores, p_values, fdr_significant = getis_ord_gi_star(
            stats_df["count"].values,
            coords_xy,
            k_neighbors=k_neighbors,
            permutations=99,
        )

        stats_df = stats_df.copy()
        stats_df["z_score"] = z_scores
        stats_df["p_sim"] = p_values
        stats_df["fdr_certified"] = fdr_significant
        stats_df["is_hotspot"] = (p_values < 0.05) & (z_scores > 0)
        self._h3_stats = stats_df

        logger.info(
            "Gi* complete — %d raw significant (p<0.05), %d FDR-certified hotspot cells",
            int(stats_df["is_hotspot"].sum()),
            int(stats_df["fdr_certified"].sum()),
        )
        return stats_df

    def get_hotspot_summary(self) -> list[HotspotCluster]:
        """Build a ranked hotspot summary from HDBSCAN cluster results.

        Must be called after :meth:`compute_clusters`.

        Returns:
            List of dicts, one per non-noise cluster, sorted by violation
            count descending.

        Schema (per dict):
            cluster_id (int): HDBSCAN cluster label.
            centroid_lat (float): Mean latitude of cluster.
            centroid_lon (float): Mean longitude of cluster.
            violation_count (int): Number of violations in cluster.
            severity (float): Mean severity score [0, 1].
            dominant_violation (str): Most frequent violation type.
            zone (str): Most common police_station in cluster.
        """
        if self._clustered_df is None:
            logger.info("compute_clusters not yet called — running now")
            self.compute_clusters()

        if self._clustered_df is None:
            raise RuntimeError(
                "Clustering failed — compute_clusters() did not produce results."
            )
        clustered = self._clustered_df[self._clustered_df["cluster"] >= 0]

        if clustered.empty:
            logger.warning("No HDBSCAN clusters found — returning empty summary")
            return []

        summaries: list[HotspotCluster] = []
        for cluster_id, grp in clustered.groupby("cluster"):
            all_vtypes: list[str] = []
            for vlist in grp["violation_type_list"]:
                if hasattr(vlist, "__iter__") and not isinstance(vlist, str):
                                    all_vtypes.extend(vlist)

            dominant = (
                Counter(all_vtypes).most_common(1)[0][0]
                if all_vtypes else "UNKNOWN"
            )
            severity = _violation_severity(all_vtypes)

            summaries.append(HotspotCluster(
                cluster_id=int(cluster_id),
                centroid=GeoPoint(
                    lat=float(grp["latitude"].mean()),
                    lon=float(grp["longitude"].mean()),
                ),
                violation_count=int(len(grp)),
                severity=round(severity, 3),
                dominant_violation=dominant,
                police_station=grp["police_station"].mode().iat[0]
                    if not grp["police_station"].empty else "UNKNOWN",
                validated_pct=round(
                    float(grp["is_approved"].mean() * 100) if "is_approved" in grp.columns else 100.0, 1
                ),
                repeat_ratio=round(
                    float(len(grp) / max(grp["vehicle_number"].nunique(), 1)), 2
                ),
            ))

        summaries.sort(key=lambda d: d.violation_count, reverse=True)
        logger.info("Hotspot summary built — %d clusters", len(summaries))
        return summaries

    def get_cluster_detail(self, cluster_id: int) -> dict[str, Any] | None:
        """Get enriched detail for a single cluster.

        Args:
            cluster_id: HDBSCAN cluster label to look up.

        Returns:
            Dict with all HotspotResponse fields plus vehicle_types,
            peak_hours, top_violations; or None if cluster not found.
        """
        if self._clustered_df is None:
            self.compute_clusters()
        if self._clustered_df is None:
            return None
        grp = self._clustered_df[self._clustered_df["cluster"] == cluster_id]
        if grp.empty:
            return None

        vehicle_types: dict[str, int] = grp["vehicle_type"].value_counts().head(10).to_dict()
        peak_hours: list[int] = sorted(grp["hour"].value_counts().head(5).index.tolist())

        all_v: list[str] = []
        for vlist in grp["violation_type_list"]:
            if hasattr(vlist, "__iter__") and not isinstance(vlist, str):
                            all_v.extend(vlist)
        top_violations: list[str] = [v for v, _ in Counter(all_v).most_common(5)]

        return {
            "cluster_id": int(cluster_id),
            "lat": float(grp["latitude"].mean()),
            "lon": float(grp["longitude"].mean()),
            "violation_count": len(grp),
            "severity": round(float(sum(SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in all_v) / max(len(all_v), 1)), 3),
            "zone": grp["police_station"].mode().iat[0] if not grp["police_station"].empty else "UNKNOWN",
            "h3_cell": grp["h3_cell"].mode().iat[0] if "h3_cell" in grp.columns and not grp["h3_cell"].empty else "",
            "vehicle_types": vehicle_types,
            "peak_hours": peak_hours,
            "top_violations": top_violations,
        }
