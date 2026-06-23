"""Diffusion model endpoints — forecast and coverage curve."""

from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter, HTTPException, status

from src.api.schemas.diffusion import (
    CoverageCurveResponse,
    CoveragePoint,
    DiffusionForecastResponse,
    DiffusionZone,
    CoverageGap,
)
from src.core.context import get_context

logger = logging.getLogger(__name__)

router = APIRouter(tags=["diffusion"])


def _get_zone_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract zone lats, lons, and hourly intensity from violations df.

    Returns:
        Tuple of (zone_lats, zone_lons, hourly_intensity) numpy arrays.
        hourly_intensity shape: (n_zones, 24).
    """
    ctx = get_context()
    scoring = ctx.scoring_service
    df = ctx.df
    scored = scoring.compute_cis()
    zones = scored["police_station"].values
    zone_lats = scored["centroid_lat"].values.astype(float)
    zone_lons = scored["centroid_lon"].values.astype(float)

    # Build hourly intensity matrix (n_zones, 24)
    hourly = (
        df.groupby(["police_station", "hour"])["id"]
        .count()
        .unstack(fill_value=0)
        .reindex(columns=range(24), fill_value=0)
    )
    hourly = hourly.reindex(zones, fill_value=0)
    hourly_intensity = hourly.values.astype(float)

    return zone_lats, zone_lons, hourly_intensity


@router.get(
    "/diffusion/forecast",
    response_model=DiffusionForecastResponse,
    summary="Train graph-diffusion model and return parameters",
)
async def get_diffusion_forecast() -> DiffusionForecastResponse:
    """Fit the graph-Laplacian diffusion model and return learned parameters.

    Returns:
        DiffusionForecastResponse with alpha, beta, sigma_m and skill metrics.

    Raises:
        HTTPException: 503 if data is unavailable; 500 on computation error.
    """
    ctx = get_context()
    if ctx.scoring_service is None or ctx.df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Diffusion service initializing — please retry.",
        )
    try:
        # Return precomputed cache if available
        if ctx.diffusion_cache is not None:
            return ctx.diffusion_cache

        from src.ml.diffusion import train_diffusion_model, diffuse_step, build_adjacency_matrix
        zone_lats, zone_lons, hourly_intensity = _get_zone_arrays()
        result = train_diffusion_model(zone_lats, zone_lons, hourly_intensity)

        # Get zone names and current violation stats
        scored = ctx.scoring_service.compute_cis()
        zones = scored["police_station"].values
        current_violations = hourly_intensity.sum(axis=1)

        # Build learned W matrix and run forecast diffusion step
        W = build_adjacency_matrix(zone_lats, zone_lons, sigma_m=result.sigma_m)
        predicted = diffuse_step(current_violations, W, result.alpha, result.beta)

        # Calculate spread probability (normalized positive incoming flow)
        spread_flow = result.beta * (W @ current_violations)
        max_flow = spread_flow.max()
        if max_flow > 0:
            spread_probs = np.clip(spread_flow / max_flow, 0.0, 1.0)
        else:
            spread_probs = np.zeros_like(spread_flow)

        zones_list = [
            DiffusionZone(
                zone=str(zones[i]),
                current_violations=int(current_violations[i]),
                predicted_next_week=max(0, int(round(predicted[i]))),
                spread_probability=round(float(spread_probs[i]), 3),
            )
            for i in range(len(zones))
        ]
        # Sort by predicted next week violations descending to put most impacted zones first
        zones_list.sort(key=lambda z: z.predicted_next_week, reverse=True)
    except Exception:
        logger.exception("Diffusion forecast failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Diffusion forecast unavailable.",
        )
    return DiffusionForecastResponse(
        alpha=result.alpha,
        beta=result.beta,
        sigma_m=result.sigma_m,
        skill_pct=result.skill_pct,
        skill_pct_test=result.skill_pct_test,
        direction_accuracy_pct=result.direction_accuracy_pct,
        zones=zones_list,
    )


@router.get(
    "/diffusion/coverage",
    response_model=CoverageCurveResponse,
    summary="Compute patrol fleet diminishing-returns coverage curve",
)
async def get_coverage_curve() -> CoverageCurveResponse:
    """Greedy max-coverage curve for optimal patrol fleet sizing.

    Returns:
        CoverageCurveResponse with curve points and recommended fleet size.

    Raises:
        HTTPException: 503 if data is unavailable; 500 on computation error.
    """
    ctx = get_context()
    if ctx.scoring_service is None or ctx.df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Diffusion service initializing — please retry.",
        )
    try:
        from src.ml.diffusion import compute_coverage_curve
        zone_lats, zone_lons, hourly_intensity = _get_zone_arrays()
        zone_impacts = hourly_intensity.sum(axis=1)
        raw = compute_coverage_curve(zone_impacts, zone_lats, zone_lons)
    except Exception:
        logger.exception("Coverage curve computation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Coverage curve unavailable.",
        )

    curve_list = raw["curve"]
    marginal_list = raw["marginal"]
    total = raw["total_impact"]

    points = [
        CoveragePoint(
            k=i + 1,
            cumulative_impact=curve_list[i],
            marginal_impact=marginal_list[i],
            coverage_pct=round(curve_list[i] / total * 100, 1) if total > 0 else 0.0,
        )
        for i in range(len(curve_list))
    ]

    # Calculate coverage gaps for zones
    from src.utils.geo import haversine_distance
    from src.ml.diffusion import build_adjacency_matrix

    scored = ctx.scoring_service.compute_cis()
    zones = scored["police_station"].values
    chosen_indices = raw["chosen_zones"]

    # Build W matrix for spillover risk estimation
    W = build_adjacency_matrix(zone_lats, zone_lons, sigma_m=400.0)
    current_violations = hourly_intensity.sum(axis=1)
    mean_v = current_violations.mean() if len(current_violations) > 0 else 1.0
    if mean_v == 0:
        mean_v = 1.0

    gaps = []
    for i in range(len(zones)):
        # Skip chosen (patrolled) zones
        if i in chosen_indices:
            continue

        # Distance to nearest patrol (chosen zone)
        min_dist = float("inf")
        for ch_idx in chosen_indices:
            d = haversine_distance(zone_lats[i], zone_lons[i], zone_lats[ch_idx], zone_lons[ch_idx])
            if d < min_dist:
                min_dist = d
        dist_km = min_dist / 1000.0 if min_dist != float("inf") else 99.9

        # Spillover risk from other zones
        spill_flow = sum(W[i, j] * current_violations[j] for j in range(len(zones)) if j != i)
        spillover = min(1.0, spill_flow / mean_v)

        if spillover >= 0.7:
            action = "Deploy Mobile Patrol"
        elif spillover >= 0.4:
            action = "Increase Surveillance"
        else:
            action = "Routine Check"

        gaps.append(
            CoverageGap(
                zone=str(zones[i]),
                spillover_risk=round(spillover, 3),
                nearest_patrol_km=round(dist_km, 2),
                recommended_action=action,
            )
        )

    # Sort gaps by spillover risk descending
    gaps.sort(key=lambda g: g.spillover_risk, reverse=True)

    return CoverageCurveResponse(
        curve=points,
        recommended_k=raw["recommended_k"],
        total_impact=raw["total_impact"],
        coverage_at_recommended=raw["coverage_at_recommended"],
        chosen_zones=raw["chosen_zones"],
        gaps=gaps,
    )
