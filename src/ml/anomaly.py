"""Anomaly detection for parking violation patterns.

Uses Isolation Forest to identify zones or time-windows with abnormal
violation activity — either unusual spikes (enforcement failures) or
unusual quiet periods (possible data gaps).

Also provides ASTRAM event cross-correlation to quantify the relationship
between parking violations and traffic incidents per zone.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.core.types import AstramCorrelation

logger = logging.getLogger(__name__)


def detect_anomalous_zones(
    zone_stats: pd.DataFrame,
    contamination: float = 0.05,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Identify anomalous zones using Isolation Forest.

    Zones that are statistical outliers in their feature profile are flagged.
    These may indicate enforcement failures, data quality issues, or
    genuinely unusual parking patterns worth investigating.

    Args:
        zone_stats: DataFrame with one row per zone. Must contain numeric
            columns suitable for anomaly detection.
        contamination: Expected fraction of anomalies (default 5%).
        features: Column names to use for detection. If None, uses all
            numeric columns.

    Returns:
        Input DataFrame with added columns:
            anomaly_score (float): Isolation Forest decision function
                (more negative = more anomalous).
            is_anomaly (bool): True for detected anomalies.
    """
    from sklearn.ensemble import IsolationForest

    if zone_stats.empty:
        zone_stats = zone_stats.copy()
        zone_stats["anomaly_score"] = 0.0
        zone_stats["is_anomaly"] = False
        return zone_stats

    if features is None:
        features = zone_stats.select_dtypes(include=[np.number]).columns.tolist()

    if not features:
        zone_stats = zone_stats.copy()
        zone_stats["anomaly_score"] = 0.0
        zone_stats["is_anomaly"] = False
        return zone_stats

    X = zone_stats[features].fillna(0).values

    iso = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X)

    result = zone_stats.copy()
    result["anomaly_score"] = iso.decision_function(X)
    result["is_anomaly"] = iso.predict(X) == -1

    n_anomalies = int(result["is_anomaly"].sum())
    logger.info(
        "Isolation Forest: %d anomalous zones detected (%.1f%% of %d)",
        n_anomalies, n_anomalies / max(len(result), 1) * 100, len(result),
    )
    return result


def detect_temporal_anomalies(
    hourly_counts: pd.Series,
    contamination: float = 0.05,
) -> pd.DataFrame:
    """Detect anomalous time windows in the violation time series.

    Identifies hours/days with abnormally high or low violation counts
    relative to the historical pattern.

    Args:
        hourly_counts: Time-indexed Series of violation counts.
        contamination: Expected anomaly fraction.

    Returns:
        DataFrame with timestamp index and columns:
            count (int), anomaly_score (float), is_anomaly (bool).
    """
    from sklearn.ensemble import IsolationForest

    if hourly_counts.empty:
        return pd.DataFrame(columns=["count", "anomaly_score", "is_anomaly"])

    X = hourly_counts.values.reshape(-1, 1)

    iso = IsolationForest(contamination=contamination, random_state=42)
    iso.fit(X)

    result = pd.DataFrame({
        "count": hourly_counts.values,
        "anomaly_score": iso.decision_function(X),
        "is_anomaly": iso.predict(X) == -1,
    }, index=hourly_counts.index)

    logger.info(
        "Temporal anomalies: %d flagged out of %d time windows",
        int(result["is_anomaly"].sum()), len(result),
    )
    return result


def compute_astram_correlation(
    violations_df: pd.DataFrame,
    events_df: pd.DataFrame,
    zone_col: str = "police_station",
) -> AstramCorrelation:
    """Cross-correlate parking violations with ASTRAM traffic events.

    Computes Pearson correlation between per-zone violation counts and
    per-zone incident counts. Even weak correlations (r=0.1-0.3) provide
    evidence that parking violations and traffic incidents co-locate.

    Args:
        violations_df: Violations DataFrame with zone_col column.
        events_df: ASTRAM events DataFrame with zone_col column.
            Expected to have latitude, longitude, and zone assignment.
        zone_col: Column to group by (default "police_station").

    Returns:
        AstramCorrelation with Pearson r, p-value, and zone comparison data.
    """
    from scipy.stats import pearsonr

    if violations_df.empty or events_df.empty:
        return AstramCorrelation(
            pearson_r=0.0,
            p_value=1.0,
            n_zones=0,
            interpretation="Insufficient data for correlation analysis.",
            zone_comparison=[],
        )

    # Aggregate per zone
    v_counts = violations_df.groupby(zone_col)["id"].count().rename("violations")
    e_counts = events_df.groupby(zone_col).size().rename("incidents")

    merged = pd.DataFrame({"violations": v_counts, "incidents": e_counts}).dropna()

    if len(merged) < 3:
        return AstramCorrelation(
            pearson_r=0.0,
            p_value=1.0,
            n_zones=len(merged),
            interpretation="Too few zones with both violations and events.",
            zone_comparison=[],
        )

    r, p = pearsonr(merged["violations"], merged["incidents"])

    # Interpretation
    abs_r = abs(r)
    if abs_r >= 0.5:
        strength = "strong"
    elif abs_r >= 0.3:
        strength = "moderate"
    elif abs_r >= 0.1:
        strength = "weak"
    else:
        strength = "negligible"

    direction = "positive" if r > 0 else "negative"
    sig = "statistically significant" if p < 0.05 else "not statistically significant"

    interpretation = (
        f"{strength.capitalize()} {direction} correlation (r={r:.3f}, p={p:.4f}). "
        f"The relationship is {sig}. "
        f"{'Zones with more parking violations tend to have more traffic incidents.' if r > 0.1 else 'No clear linear relationship between parking violations and traffic incidents.'}"
    )

    # Per-zone comparison for the top 10
    merged = merged.sort_values("violations", ascending=False)
    zone_comparison = [
        {
            "zone": str(idx),
            "violations": int(row["violations"]),
            "incidents": int(row["incidents"]),
        }
        for idx, row in merged.head(10).iterrows()
    ]

    logger.info(
        "ASTRAM correlation: r=%.3f, p=%.4f, n_zones=%d (%s)",
        r, p, len(merged), strength,
    )

    return AstramCorrelation(
        pearson_r=round(float(r), 4),
        p_value=round(float(p), 4),
        n_zones=len(merged),
        interpretation=interpretation,
        zone_comparison=zone_comparison,
    )


# ---------------------------------------------------------------------------
# Compound Zone Detection (parking + incident spatial intersection)
# ---------------------------------------------------------------------------

# Major Bengaluru hospitals (lat, lon, name) for ambulance-route proximity
_BENGALURU_HOSPITALS: list[tuple[float, float, str]] = [
    (12.9352, 77.6245, "Manipal Hospital"),
    (12.9716, 77.5946, "Victoria Hospital"),
    (12.9563, 77.5855, "MS Ramaiah Hospital"),
    (12.9279, 77.6271, "Apollo Hospital Bannerghatta"),
    (12.9698, 77.7500, "Columbia Asia Whitefield"),
    (12.9141, 77.5950, "BGS Global Hospital"),
    (12.9767, 77.5960, "Bowring Hospital"),
    (13.0070, 77.5658, "KC General Hospital"),
    (12.9850, 77.5717, "Vani Vilas Hospital"),
    (12.9600, 77.6400, "Narayana Health"),
    (12.9350, 77.6100, "Fortis Hospital"),
    (12.9950, 77.5500, "NIMHANS"),
]


def detect_compound_zones(
    parking_clusters: pd.DataFrame,
    events_df: pd.DataFrame,
    proximity_m: float = 500.0,
) -> pd.DataFrame:
    """Detect compound gridlock zones where parking AND incidents co-locate.

    Spatially intersects parking violation clusters with ASTRAM traffic
    incident locations.  Zones where BOTH parking violations AND traffic
    incidents cluster are compound threats — enforcement here prevents
    BOTH parking congestion AND incident-related delays.

    This is strictly better than station-level Pearson correlation (which
    gives r=-0.14 globally) because it finds LOCAL spatial overlaps that
    aggregate statistics miss.

    Args:
        parking_clusters: DataFrame with parking cluster centroids.
            Required columns: cluster_id, centroid_lat, centroid_lon,
            violation_count.
        events_df: ASTRAM events DataFrame with latitude, longitude columns.
        proximity_m: Distance threshold for "co-located" (default 500m).

    Returns:
        DataFrame of compound zones (parking clusters near incidents).

    Schema:
        cluster_id (int): Parking cluster ID.
        centroid_lat (float): Cluster centroid latitude.
        centroid_lon (float): Cluster centroid longitude.
        violation_count (int): Parking violations in this cluster.
        nearby_incidents (int): ASTRAM incidents within proximity_m.
        compound_score (float): Combined severity (0-1).
        is_compound_zone (bool): True if both parking AND incidents present.
        nearest_hospital_m (float): Distance to nearest hospital.
        blocks_ambulance (bool): True if near hospital AND high-violation.
    """
    from src.utils.geo import haversine_distance

    if parking_clusters.empty or events_df.empty:
        logger.warning("Insufficient data for compound zone detection")
        return pd.DataFrame()

    # Count incidents near each parking cluster
    results: list[dict[str, Any]] = []

    for _, cluster in parking_clusters.iterrows():
        c_lat = float(cluster.get("centroid_lat", cluster.get("lat", 0)))
        c_lon = float(cluster.get("centroid_lon", cluster.get("lon", 0)))
        c_id = int(cluster.get("cluster_id", 0))
        v_count = int(cluster.get("violation_count", 0))

        # Count ASTRAM incidents within proximity
        if "latitude" in events_df.columns and "longitude" in events_df.columns:
            nearby = 0
            for _, evt in events_df.iterrows():
                e_lat = float(evt.get("latitude", 0))
                e_lon = float(evt.get("longitude", 0))
                if e_lat == 0 or e_lon == 0:
                    continue
                dist = haversine_distance(c_lat, c_lon, e_lat, e_lon)
                if dist <= proximity_m:
                    nearby += 1
        else:
            nearby = 0

        # Hospital proximity
        nearest_hosp_m = float("inf")
        for h_lat, h_lon, _ in _BENGALURU_HOSPITALS:
            d = haversine_distance(c_lat, c_lon, h_lat, h_lon)
            if d < nearest_hosp_m:
                nearest_hosp_m = d

        # Compound score: combines parking density + incident proximity
        max_violations = max(parking_clusters.get("violation_count", pd.Series([1])).max(), 1)
        parking_norm = v_count / max_violations
        incident_norm = min(nearby / 10.0, 1.0)  # Cap at 10 incidents = 1.0
        compound_score = 0.6 * parking_norm + 0.4 * incident_norm

        is_compound = nearby >= 2 and v_count >= 50
        blocks_ambulance = nearest_hosp_m <= 1000 and v_count >= 100

        results.append({
            "cluster_id": c_id,
            "centroid_lat": c_lat,
            "centroid_lon": c_lon,
            "violation_count": v_count,
            "nearby_incidents": nearby,
            "compound_score": round(compound_score, 4),
            "is_compound_zone": is_compound,
            "nearest_hospital_m": round(nearest_hosp_m, 0),
            "blocks_ambulance": blocks_ambulance,
        })

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values(
            "compound_score", ascending=False
        ).reset_index(drop=True)

    n_compound = int(result_df["is_compound_zone"].sum()) if not result_df.empty else 0
    n_ambulance = int(result_df["blocks_ambulance"].sum()) if not result_df.empty else 0
    logger.info(
        "Compound zones: %d detected, %d block ambulance routes",
        n_compound, n_ambulance,
    )

    return result_df
