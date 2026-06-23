"""Enforcement displacement model — game-theory spatial spillover prediction.

Models how enforcement crackdowns in one zone push violations into adjacent
zones, applying a deterrence factor to account for violations that are
genuinely stopped rather than displaced.

Pure functions only — no I/O, no side effects, no config reads.
"""

from __future__ import annotations

import logging
import math

import networkx as nx
import pandas as pd

from src.core.types import DisplacementResult, SpilloverTarget

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DETERRENCE_FACTOR: float = 0.30
"""Fraction of reduced violations that are genuinely deterred (not displaced)."""

DEFAULT_THRESHOLD_KM: float = 3.0
"""Default zone-adjacency radius in kilometres."""

_EARTH_RADIUS_KM: float = 6_371.0
"""WGS-84 mean Earth radius used for Haversine distance computation."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute Haversine great-circle distance in kilometres.

    Args:
        lat1: Latitude of point A in decimal degrees.
        lon1: Longitude of point A in decimal degrees.
        lat2: Latitude of point B in decimal degrees.
        lon2: Longitude of point B in decimal degrees.

    Returns:
        Distance in kilometres.
    """
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(max(a, 0.0)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_zone_adjacency(
    zone_centroids: pd.DataFrame,
    threshold_km: float = DEFAULT_THRESHOLD_KM,
) -> nx.Graph:
    """Build adjacency graph — zones within threshold_km are connected.

    Iterates over every pair of zone centroids and adds an undirected edge
    when their Haversine distance is strictly less than *threshold_km*.

    Args:
        zone_centroids: DataFrame with columns [zone, lat, lon, violation_count].
        threshold_km: Maximum distance for two zones to be considered adjacent.

    Returns:
        NetworkX Graph with zone names as nodes and ``distance_km`` as an
        edge attribute.  Node attributes: ``violation_count``, ``lat``, ``lon``.
    """
    graph: nx.Graph = nx.Graph()

    # Add all nodes first so isolated zones are present in the graph.
    for _, row in zone_centroids.iterrows():
        graph.add_node(
            str(row["zone"]),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            violation_count=int(row["violation_count"]),
        )

    records = zone_centroids.to_dict("records")
    edge_count = 0

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            z1, z2 = records[i], records[j]
            dist_km = _haversine_km(
                float(z1["lat"]), float(z1["lon"]),
                float(z2["lat"]), float(z2["lon"]),
            )
            if dist_km < threshold_km and dist_km > 0.0:
                graph.add_edge(
                    str(z1["zone"]),
                    str(z2["zone"]),
                    distance_km=round(dist_km, 4),
                )
                edge_count += 1

    logger.info(
        "Built zone adjacency graph: %d nodes, %d edges (threshold %.1f km)",
        graph.number_of_nodes(),
        edge_count,
        threshold_km,
    )
    return graph


def predict_displacement(
    graph: nx.Graph,
    target_zone: str,
    reduction_pct: float,
    zone_stats: pd.DataFrame,
) -> DisplacementResult:
    """Predict where displaced violations go when target_zone is enforced.

    Spillover logic:
      - ``displaced_total`` = target_violations × (reduction_pct / 100) × (1 − DETERRENCE_FACTOR)
      - For each neighbor: ``weight`` = (1 / distance_km²) × neighbor_capacity_ratio
      - Each neighbor absorbs: ``displaced_total × (weight / Σ weights)``

    Args:
        graph: Zone adjacency graph from :func:`build_zone_adjacency`.
        target_zone: Zone receiving enforcement action.
        reduction_pct: Expected violation reduction (10–90).
        zone_stats: DataFrame with columns [zone, violation_count, lat, lon].

    Returns:
        DisplacementResult with spillover predictions and recommendation.

    Raises:
        ValueError: If target_zone is not present in the graph.
    """
    if target_zone not in graph.nodes:
        raise ValueError(f"Zone '{target_zone}' not found in adjacency graph.")

    target_violations: int = graph.nodes[target_zone].get("violation_count", 0)
    violations_reduced: int = int(target_violations * reduction_pct / 100)

    # Split reduction into deterred vs displaced
    deterred_count: int = int(violations_reduced * DETERRENCE_FACTOR)
    displaced_total: int = violations_reduced - deterred_count

    total_city_violations: int = int(zone_stats["violation_count"].sum()) if len(zone_stats) > 0 else 1
    neighbors = list(graph.neighbors(target_zone))

    # Early return when no neighbours or nothing displaced
    if not neighbors or displaced_total == 0:
        net_pct = round(deterred_count / max(total_city_violations, 1) * 100, 2)
        recommendation = (
            f"Enforce {target_zone}: {violations_reduced} fewer violations, "
            f"{deterred_count} permanently deterred. No adjacent zones to absorb spillover."
        )
        return DisplacementResult(
            target_zone=target_zone,
            reduction_pct=reduction_pct,
            target_violations_reduced=violations_reduced,
            displaced_to=[],
            net_city_reduction_pct=net_pct,
            deterred_count=deterred_count,
            recommendation=recommendation,
        )

    # Compute inverse-square-distance weights, scaled by neighbour capacity
    weights: dict[str, float] = {}
    for nbr in neighbors:
        dist_km: float = graph[target_zone][nbr].get("distance_km", 1.0)
        nbr_count: int = graph.nodes[nbr].get("violation_count", 0)
        capacity_ratio: float = nbr_count / max(total_city_violations, 1)
        if dist_km > 0.0:
            weights[nbr] = (1.0 / dist_km ** 2) * capacity_ratio
        else:
            weights[nbr] = 0.0

    total_weight: float = sum(weights.values())

    spillover: list[SpilloverTarget] = []
    for nbr, w in weights.items():
        fraction: float = (w / total_weight) if total_weight > 0.0 else (1.0 / len(neighbors))
        additional: int = int(displaced_total * fraction)
        nbr_count_: int = graph.nodes[nbr].get("violation_count", 1)
        increase_pct: float = round((additional / max(nbr_count_, 1)) * 100, 2)
        dist_km_: float = graph[target_zone][nbr].get("distance_km", 0.0)

        spillover.append(SpilloverTarget(
            zone=nbr,
            increase_pct=increase_pct,
            additional_violations=additional,
            distance_km=round(dist_km_, 2),
        ))

    spillover.sort(key=lambda x: x.additional_violations, reverse=True)

    net_city_reduction_pct: float = round(
        deterred_count / max(total_city_violations, 1) * 100, 2
    )

    # Generate actionable recommendation
    worst = spillover[0] if spillover else None
    if worst and worst.increase_pct > 20.0:
        recommendation = (
            f"Enforce {target_zone} but pre-position officers at {worst.zone} "
            f"to counter the expected {worst.increase_pct:.1f}% spillover. "
            f"Net city reduction: {net_city_reduction_pct:.1f}% ({deterred_count} violations deterred)."
        )
    else:
        recommendation = (
            f"Enforce {target_zone}: effective with low spillover risk. "
            f"Net city reduction: {net_city_reduction_pct:.1f}% "
            f"({deterred_count} violations deterred, {displaced_total} dispersed to {len(spillover)} zones)."
        )

    logger.info(
        "Displacement prediction — zone=%s reduction_pct=%.1f deterred=%d displaced=%d neighbours=%d",
        target_zone,
        reduction_pct,
        deterred_count,
        displaced_total,
        len(neighbors),
    )

    return DisplacementResult(
        target_zone=target_zone,
        reduction_pct=reduction_pct,
        target_violations_reduced=violations_reduced,
        displaced_to=spillover,
        net_city_reduction_pct=net_city_reduction_pct,
        deterred_count=deterred_count,
        recommendation=recommendation,
    )


def predict_displacement_diffusion(
    W: "np.ndarray",
    zone_names: list[str],
    target_zone: str,
    reduction_pct: float,
    zone_violations: dict[str, int],
    steps: int = 4,
    decay: float = 0.7,
) -> DisplacementResult:
    """Predict displacement using learned diffusion W matrix (graph random walk).

    Instead of inverse-distance weighting, uses the adjacency matrix learned
    by ``src.ml.diffusion.train_diffusion_model``.  The learned W encodes
    actual hour-to-hour congestion flow patterns from historical data —
    more accurate than geometric proximity alone.

    Args:
        W: Learned row-stochastic adjacency matrix (n×n) from diffusion model.
        zone_names: Zone identifier list aligned with W matrix rows.
        target_zone: Zone receiving enforcement.
        reduction_pct: Expected violation reduction (10–90).
        zone_violations: Dict mapping zone name → violation count.
        steps: Random walk steps (default 4 hops).
        decay: Per-step decay factor (default 0.7).

    Returns:
        DisplacementResult with target_zone, displaced_to, deterred_count,
        net_city_reduction_pct, recommendation.
    """
    import numpy as np

    if target_zone not in zone_names:
        raise ValueError(f"Zone '{target_zone}' not in zone_names list.")

    n = len(zone_names)
    source_idx = zone_names.index(target_zone)
    target_violations = zone_violations.get(target_zone, 0)
    violations_reduced = int(target_violations * reduction_pct / 100)
    deterred_count = int(violations_reduced * DETERRENCE_FACTOR)
    displaced_total = violations_reduced - deterred_count
    total_city = sum(zone_violations.values()) or 1

    # Random walk: put unit mass on source, propagate via W^T
    p = np.zeros(n)
    p[source_idx] = 1.0
    absorbed = np.zeros(n)
    w = 1.0
    for _ in range(max(1, steps)):
        p = W.T @ p
        w *= decay
        absorbed += w * p
    absorbed[source_idx] = 0.0

    # Normalize to get share per receiver
    total_absorbed = absorbed.sum() or 1.0
    spillover: list[SpilloverTarget] = []
    for i in np.argsort(absorbed)[::-1]:
        if absorbed[i] <= 0:
            break
        share = absorbed[i] / total_absorbed
        additional = int(displaced_total * share)
        if additional == 0:
            continue
        nbr_count = zone_violations.get(zone_names[i], 1)
        spillover.append(SpilloverTarget(
            zone=zone_names[i],
            increase_pct=round((additional / max(nbr_count, 1)) * 100, 2),
            additional_violations=additional,
            share=round(float(share), 4),
        ))
        if len(spillover) >= 12:
            break

    net_pct = round(deterred_count / max(total_city, 1) * 100, 2)
    worst = spillover[0] if spillover else None
    recommendation = (
        f"Enforce {target_zone} (diffusion model): {violations_reduced} reduced, "
        f"{deterred_count} deterred. {'Pre-position at ' + worst.zone + ' (spillover ' + str(worst.increase_pct) + '%).' if worst and worst.increase_pct > 15 else 'Low spillover risk.'}"
    )

    return DisplacementResult(
        target_zone=target_zone,
        reduction_pct=reduction_pct,
        target_violations_reduced=violations_reduced,
        displaced_to=spillover,
        net_city_reduction_pct=net_pct,
        deterred_count=deterred_count,
        model="learned_diffusion",
        recommendation=recommendation,
    )
