"""Anomaly detection endpoints — zone anomalies and ASTRAM correlation."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from src.api.schemas.anomaly import (
    AnomalousZone,
    AnomalousZonesResponse,
    AstramCorrelationResponse,
    ZoneComparison,
    CorrelationRow,
)
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["anomaly"])


@router.get(
    "/anomaly/zones",
    response_model=AnomalousZonesResponse,
    summary="Detect anomalous zones using Isolation Forest",
)
async def get_anomalous_zones() -> AnomalousZonesResponse:
    """Identify zones with statistically abnormal violation patterns.

    Returns:
        AnomalousZonesResponse with all zones and anomaly flags.

    Raises:
        HTTPException: 503 if service unavailable; 500 on error.
    """
    scoring = get_context().scoring_service
    if scoring is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Anomaly service initializing — please retry.",
        )
    try:
        # Return precomputed cache if available
        ctx = get_context()
        if ctx.anomaly_zones_cache is not None:
            return ctx.anomaly_zones_cache

        from src.ml.anomaly import detect_anomalous_zones
        zone_stats = scoring.compute_cis()
        result_df = detect_anomalous_zones(zone_stats)
    except Exception:
        logger.exception("Anomaly zone detection failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Anomaly detection unavailable.",
        )

    import numpy as np
    counts = result_df["violation_count"].astype(float)
    mean_count = float(counts.mean()) if not counts.empty else 0.0
    std_count = float(counts.std()) if not counts.empty and len(counts) > 1 else 1.0
    if std_count == 0.0:
        std_count = 1.0

    zones = []
    for _, row in result_df.iterrows():
        actual = int(row["violation_count"])
        z_val = (actual - mean_count) / std_count
        anom_type = "SPIKE" if actual > mean_count else "DIP"
        zones.append(
            AnomalousZone(
                police_station=str(row["police_station"]),
                violation_count=actual,
                anomaly_score=float(row["anomaly_score"]),
                is_anomaly=bool(row["is_anomaly"]),
                zone=str(row["police_station"]),
                expected_count=round(mean_count, 1),
                actual_count=actual,
                z_score=round(z_val, 2),
                anomaly_type=anom_type,
            )
        )
    
    # Sort anomalies to the top
    zones.sort(key=lambda z: (z.is_anomaly, abs(z.z_score)), reverse=True)

    return AnomalousZonesResponse(
        zones=zones,
        total_zones=len(zones),
        anomaly_count=sum(1 for z in zones if z.is_anomaly),
    )


@router.get(
    "/anomaly/astram",
    response_model=AstramCorrelationResponse,
    summary="Cross-correlate parking violations with ASTRAM traffic events",
)
async def get_astram_correlation() -> AstramCorrelationResponse:
    """Compute Pearson correlation between violations and ASTRAM incidents per zone.

    Returns:
        AstramCorrelationResponse with r, p-value, and per-zone comparison.

    Raises:
        HTTPException: 503 if service unavailable; 500 on error.
    """
    ctx = get_context()
    if ctx.df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Anomaly service initializing — please retry.",
        )
    try:
        from src.data.loader import get_astram_events_df
        from src.ml.anomaly import compute_astram_correlation
        events_df = get_astram_events_df()
        result = compute_astram_correlation(ctx.df, events_df)
    except Exception:
        logger.exception("ASTRAM correlation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ASTRAM correlation unavailable.",
        )

    import pandas as pd
    import numpy as np

    correlations = []
    if ctx.df is not None and events_df is not None and not ctx.df.empty and not events_df.empty:
        v_df = ctx.df.copy()
        v_df["date"] = pd.to_datetime(v_df["created_datetime"], format="mixed").dt.date
        v_counts = v_df.groupby(["police_station", "date"]).size().unstack(fill_value=0)

        e_df = events_df.copy()
        e_df["date"] = pd.to_datetime(e_df["start_datetime"], format="mixed").dt.date
        e_counts = e_df.groupby(["police_station", "date"]).size().unstack(fill_value=0)

        from scipy.stats import pearsonr
        for z_comp in result.zone_comparison:
            zone_name = z_comp["zone"]
            if zone_name in v_counts.index and zone_name in e_counts.index:
                v_series = v_counts.loc[zone_name]
                e_series = e_counts.loc[zone_name]
                common_dates = v_series.index.intersection(e_series.index)
                if len(common_dates) >= 5:
                    v_aligned = v_series.loc[common_dates]
                    e_aligned = e_series.loc[common_dates]
                    if v_aligned.std() > 0 and e_aligned.std() > 0:
                        r_val, p_val = pearsonr(v_aligned, e_aligned)
                        if not np.isnan(r_val):
                            correlations.append(CorrelationRow(
                                zone=zone_name,
                                correlation=round(float(r_val), 3),
                                p_value=round(float(p_val), 4),
                                event_count=int(z_comp["incidents"])
                            ))
                            continue
            correlations.append(CorrelationRow(
                zone=zone_name,
                correlation=0.0,
                p_value=1.0,
                event_count=int(z_comp.get("incidents", 0))
            ))

    return AstramCorrelationResponse(
        pearson_r=result.pearson_r,
        p_value=result.p_value,
        n_zones=result.n_zones,
        interpretation=result.interpretation,
        zone_comparison=[ZoneComparison(**z) for z in result.zone_comparison],
        correlations=correlations,
    )


@router.get(
    "/anomaly/compound-zones",
    summary="Compound gridlock zones where parking AND incidents co-locate",
)
async def get_compound_zones(
    proximity_m: float = 500.0,
) -> dict:
    """Detect zones where parking violations and traffic incidents spatially overlap.

    Args:
        proximity_m: Co-location distance threshold in metres.

    Returns:
        List of compound zone dicts with cluster_id, centroid, violation_count,
        nearby_incidents, compound_score, is_compound_zone.
    """
    ctx = get_context()
    scoring = ctx.scoring_service
    if scoring is None or ctx.df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Anomaly service initializing — please retry.",
        )
    try:
        # Return precomputed cache if available
        if ctx.compound_zones_cache is not None:
            return ctx.compound_zones_cache

        from src.data.loader import get_astram_events_df
        from src.ml.anomaly import detect_compound_zones

        events_df = get_astram_events_df()

        # Build parking_clusters from zone-level CIS aggregates
        zone_stats = scoring.compute_cis()
        parking_clusters = zone_stats[
            ["police_station", "centroid_lat", "centroid_lon", "violation_count"]
        ].copy()
        # Keep police_station column and add cluster_id for detect_compound_zones
        parking_clusters["cluster_id"] = range(len(parking_clusters))

        result_df = detect_compound_zones(
            parking_clusters=parking_clusters,
            events_df=events_df,
            proximity_m=proximity_m,
        )
        
        zones_list = []
        if not result_df.empty:
            id_to_zone = {row["cluster_id"]: row["police_station"] for _, row in parking_clusters.iterrows()}
            for _, row in result_df.iterrows():
                c_id = int(row["cluster_id"])
                zone_name = id_to_zone.get(c_id, f"Zone {c_id}")
                
                # Map metrics to visual signals for frontend
                signals = []
                if bool(row["is_compound_zone"]):
                    signals.append("spike")
                if bool(row["blocks_ambulance"]):
                    signals.append("cluster_growth")
                if int(row["nearby_incidents"]) >= 3:
                    signals.append("temporal_shift")
                if int(row["violation_count"]) < 100:
                    signals.append("low_validation")
                
                if not signals:
                    signals.append("spike")
                
                zones_list.append({
                    "zone": zone_name,
                    "anomaly_signals": signals,
                    "composite_score": float(row["compound_score"]),
                })
        return {"zones": zones_list}
    except Exception:
        logger.exception("Compound zone detection failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Compound zone detection unavailable.",
        )
