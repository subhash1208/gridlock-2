"""Per-violation risk scoring endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["scoring"])


@router.get(
    "/scoring/violation-risk",
    summary="Per-violation risk scores for a zone",
)
async def get_violation_risk(
    zone: str = Query(..., description="Police station zone name"),
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict[str, Any]]:
    """Score individual violations by risk level within a zone.

    Args:
        zone: Police station name to filter violations.
        limit: Maximum number of violations to return.

    Returns:
        List of violation dicts with risk_score, risk_category, explanation,
        recommended_action, action_label, and breakdown fields.
    """
    ctx = get_context()
    df = ctx.df
    if df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not loaded — please retry.",
        )

    try:
        from src.ml.scoring import score_violation_risk
        from src.utils.constants import RUSH_HOURS, SEVERITY_MAP

        zone_df = df[df["police_station"] == zone].head(limit)
        if zone_df.empty:
            return []

        # Precompute location counts for density normalization
        location_counts = df.groupby("police_station")["id"].count()
        max_loc_count = int(location_counts.max()) if not location_counts.empty else 500

        # Identify repeat vehicles
        vehicle_counts = df["vehicle_number"].value_counts()

        results: list[dict[str, Any]] = []
        for _, row in zone_df.iterrows():
            vehicle = str(row.get("vehicle_number", ""))
            violation_types: list[str] = row.get("violation_type_list") or []
            severity = max(
                (SEVERITY_MAP.get(v.upper(), SEVERITY_MAP["DEFAULT"]) for v in violation_types),
                default=SEVERITY_MAP["DEFAULT"],
            )
            hour = int(row.get("hour", 0))
            v_type = str(row.get("vehicle_type", "")).upper()

            scored = score_violation_risk(
                violation_count_at_location=int(location_counts.get(zone, 1)),
                is_repeat_vehicle=bool(vehicle_counts.get(vehicle, 0) > 2),
                severity_weight=severity,
                is_peak_hour=hour in RUSH_HOURS,
                is_at_junction=bool(
                    row.get("junction_name")
                    and str(row.get("junction_name", "")).lower() not in ("", "no junction", "nan")
                ),
                is_heavy_vehicle=any(t in v_type for t in ("BUS", "TRUCK", "LORRY", "HMV")),
                max_location_count=max_loc_count,
            )
            scored["id"] = str(row.get("id", ""))
            scored["vehicle_number"] = vehicle
            scored["zone"] = zone
            results.append(scored)

        return results
    except Exception:
        logger.exception("Violation risk scoring failed for zone %s", zone)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Violation risk scoring unavailable.",
        )



@router.get(
    "/scoring/rank-comparison",
    summary="Compare raw vs bias-corrected zone rankings",
)
async def get_rank_comparison() -> dict:
    """Return zone rankings comparing naive count vs CIS-weighted priority.

    Returns:
        Dict with 'zones' list and 'total_zones' count.
    """
    svc = get_context().scoring_service
    if svc is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Scoring service initializing.")
    try:
        df = svc.compute_rank_comparison()
        records = df.to_dict(orient="records")
        return {"zones": records, "total_zones": len(records)}
    except Exception:
        logger.exception("Rank comparison failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Rank comparison unavailable.")


@router.get(
    "/scoring/zone-risk",
    summary="Aggregated forward-looking violation risk per zone",
)
async def get_zone_risk(
    top_n: int = Query(default=10, ge=1, le=50, description="Number of zones to return"),
) -> dict:
    """Return aggregated risk scores for the top N zones.

    Computes risk at zone level by scoring a sample of violations per zone
    and averaging, then annotating trend and contributing factors.

    Returns:
        Dict with 'zones' list containing zone, risk_score, trend, factors.
    """
    ctx = get_context()
    df = ctx.df
    if df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not loaded — please retry.",
        )

    try:
        from src.ml.scoring import score_violation_risk
        from src.utils.constants import RUSH_HOURS, SEVERITY_MAP

        location_counts = df.groupby("police_station")["id"].count()
        max_loc_count = int(location_counts.max()) if not location_counts.empty else 500
        vehicle_counts = df["vehicle_number"].value_counts()

        zone_risks: list[dict] = []
        for zone_name, count in location_counts.nlargest(top_n * 2).items():
            zone_df = df[df["police_station"] == zone_name].head(50)
            if zone_df.empty:
                continue

            scores: list[float] = []
            peak_frac = 0.0
            heavy_frac = 0.0
            repeat_frac = 0.0

            for _, row in zone_df.iterrows():
                vehicle = str(row.get("vehicle_number", ""))
                raw_vt = row.get("violation_type_list")
                violation_types: list[str] = list(raw_vt) if raw_vt is not None else []
                severity = max(
                    (SEVERITY_MAP.get(v.upper(), SEVERITY_MAP["DEFAULT"]) for v in violation_types),
                    default=SEVERITY_MAP["DEFAULT"],
                )
                hour = int(row.get("hour", 0))
                v_type = str(row.get("vehicle_type", "")).upper()
                is_peak = hour in RUSH_HOURS
                is_heavy = any(t in v_type for t in ("BUS", "TRUCK", "LORRY", "HMV"))
                is_repeat = bool(vehicle_counts.get(vehicle, 0) > 2)

                scored = score_violation_risk(
                    violation_count_at_location=int(location_counts.get(zone_name, 1)),
                    is_repeat_vehicle=is_repeat,
                    severity_weight=severity,
                    is_peak_hour=is_peak,
                    is_at_junction=bool(
                        row.get("junction_name")
                        and str(row.get("junction_name", "")).lower() not in ("", "no junction", "nan")
                    ),
                    is_heavy_vehicle=is_heavy,
                    max_location_count=max_loc_count,
                )
                scores.append(scored["risk_score"])
                if is_peak:
                    peak_frac += 1
                if is_heavy:
                    heavy_frac += 1
                if is_repeat:
                    repeat_frac += 1

            if not scores:
                continue

            n = len(scores)
            avg_risk = round(sum(scores) / n / 100.0, 4)  # normalize 0-100 → 0-1
            factors: list[str] = []
            if peak_frac / n > 0.3:
                factors.append("peak_hour")
            if heavy_frac / n > 0.2:
                factors.append("heavy_vehicles")
            if repeat_frac / n > 0.2:
                factors.append("repeat_offenders")
            if int(location_counts.get(zone_name, 0)) > max_loc_count * 0.5:
                factors.append("high_density")
            if not factors:
                factors.append("general_violations")

            # Simple trend: compare first vs second half of sample
            half = n // 2 or 1
            first_half_avg = sum(scores[:half]) / half
            second_half_avg = sum(scores[half:]) / max(n - half, 1)
            if second_half_avg > first_half_avg * 1.05:
                trend = "increasing"
            elif second_half_avg < first_half_avg * 0.95:
                trend = "decreasing"
            else:
                trend = "stable"

            zone_risks.append({
                "zone": zone_name,
                "risk_score": round(avg_risk, 4),
                "trend": trend,
                "factors": factors,
            })

            if len(zone_risks) >= top_n:
                break

        zone_risks.sort(key=lambda z: z["risk_score"], reverse=True)
        return {"zones": zone_risks}

    except Exception:
        logger.exception("Zone risk scoring failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Zone risk scoring unavailable.",
        )
