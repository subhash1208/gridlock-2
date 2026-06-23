"""Congestion corridor detection via graph analysis on violation hotspots.

Builds a proximity graph from zone centroids, then identifies corridor chains
using both connected-component analysis and linear-chain extraction.

Pure functions — no I/O, no side effects, no config reads.
"""

from __future__ import annotations

import logging
import math

import networkx as nx
import pandas as pd

from src.core.types import CorridorResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

EARTH_RADIUS_KM: float = 6_371.0
"""WGS-84 mean Earth radius in kilometres."""

MAX_DISTANCE_KM: float = 2.0
"""Default maximum edge distance to connect two hotspot nodes (km)."""

MIN_CHAIN_LENGTH: int = 3
"""Default minimum number of nodes to constitute a corridor chain."""

_COST_PER_VEHICLE_INR: int = 500
"""Estimated daily congestion cost per violation-derived vehicle (INR)."""

_VIOLATION_WINDOW_DAYS: int = 30
"""Assumed data window in days used to compute daily vehicle estimates."""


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
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(max(a, 0.0)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_violation_graph(
    hotspot_centroids: pd.DataFrame,
    max_distance_km: float = MAX_DISTANCE_KM,
) -> nx.Graph:
    """Build a proximity graph from zone/hotspot centroids.

    Each zone becomes a node; zones closer than *max_distance_km* receive an
    undirected edge with the Haversine distance as the ``distance_km`` edge
    attribute.

    Args:
        hotspot_centroids: DataFrame with columns
            [zone, lat, lon, violation_count].
        max_distance_km: Maximum Haversine distance to connect two nodes.

    Returns:
        NetworkX undirected graph.  Node attributes: ``lat``, ``lon``,
        ``violation_count``.  Edge attributes: ``distance_km``.
    """
    graph: nx.Graph = nx.Graph()

    for _, row in hotspot_centroids.iterrows():
        graph.add_node(
            str(row["zone"]),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            violation_count=int(row["violation_count"]),
        )

    records = hotspot_centroids.to_dict("records")
    edge_count = 0

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            dist = _haversine_km(
                float(records[i]["lat"]),
                float(records[i]["lon"]),
                float(records[j]["lat"]),
                float(records[j]["lon"]),
            )
            if 0.0 < dist < max_distance_km:
                graph.add_edge(
                    str(records[i]["zone"]),
                    str(records[j]["zone"]),
                    distance_km=round(dist, 3),
                )
                edge_count += 1

    logger.info(
        "Violation graph built — %d nodes, %d edges (max_distance_km=%.1f)",
        graph.number_of_nodes(),
        edge_count,
        max_distance_km,
    )
    return graph


def extract_linear_chains(
    graph: nx.Graph,
    min_length: int = MIN_CHAIN_LENGTH,
) -> list[list[str]]:
    """Find linear chains (path segments without branching) in the graph.

    A node is part of a linear chain when its degree is ≤ 2.  Starting from
    each unvisited low-degree node, the algorithm greedily extends the chain
    by following single unvisited low-degree neighbours.

    Args:
        graph: Violation proximity graph from :func:`build_violation_graph`.
        min_length: Minimum number of nodes for a chain to be returned.

    Returns:
        List of node-name lists, each representing one linear corridor chain.
    """
    chains: list[list[str]] = []
    visited: set[str] = set()

    for node in graph.nodes():
        if node in visited:
            continue
        if graph.degree(node) > 2:
            continue

        chain: list[str] = [node]
        visited.add(node)
        current = node

        while True:
            unvisited_low_degree = [
                n
                for n in graph.neighbors(current)
                if n not in visited and graph.degree(n) <= 2
            ]
            if len(unvisited_low_degree) == 1:
                nxt = unvisited_low_degree[0]
                chain.append(nxt)
                visited.add(nxt)
                current = nxt
            else:
                break

        if len(chain) >= min_length:
            chains.append(chain)

    logger.debug("Linear chain extraction found %d chains (min_length=%d)", len(chains), min_length)
    return chains


def detect_corridors(
    graph: nx.Graph,
    top_n: int = 5,
) -> list[CorridorResult]:
    """Detect congestion corridors — connected high-violation paths.

    Combines two strategies:

    1. **Connected components** — any connected subgraph with ≥ 2 nodes is a
       candidate corridor.
    2. **Linear chains** — path segments without branching extracted by
       :func:`extract_linear_chains`.

    Corridors are ranked by total violations.  Duplicate corridors (zone sets
    that are proper subsets of an already-selected corridor) are removed.

    Args:
        graph: Violation proximity graph from :func:`build_violation_graph`.
        top_n: Maximum number of corridors to return.

    Returns:
        List of CorridorResult instances sorted by total_violations descending.
    """
    if graph.number_of_nodes() == 0:
        return []

    candidates: list[dict] = []

    # --- Strategy 1: connected components ---
    for comp in nx.connected_components(graph):
        if len(comp) < 2:
            continue
        zones = sorted(
            comp,
            key=lambda z: graph.nodes[z].get("violation_count", 0),
            reverse=True,
        )
        total_v = sum(graph.nodes[z].get("violation_count", 0) for z in zones)
        subgraph = graph.subgraph(comp)
        length_km = round(
            sum(d.get("distance_km", 0.0) for _, _, d in subgraph.edges(data=True)),
            2,
        )
        vehicles_daily = total_v // _VIOLATION_WINDOW_DAYS
        candidates.append({
            "zones": zones,
            "total_violations": total_v,
            "length_km": length_km,
            "vehicles_affected_daily": vehicles_daily,
            "congestion_cost_daily_inr": vehicles_daily * _COST_PER_VEHICLE_INR,
        })

    # --- Strategy 2: linear chains ---
    for chain in extract_linear_chains(graph):
        total_v = sum(graph.nodes[z].get("violation_count", 0) for z in chain)
        subg = graph.subgraph(chain)
        length_km = round(
            sum(d.get("distance_km", 0.0) for _, _, d in subg.edges(data=True)),
            2,
        )
        vehicles_daily = total_v // _VIOLATION_WINDOW_DAYS
        candidates.append({
            "zones": chain,
            "total_violations": total_v,
            "length_km": length_km,
            "vehicles_affected_daily": vehicles_daily,
            "congestion_cost_daily_inr": vehicles_daily * _COST_PER_VEHICLE_INR,
        })

    # --- Rank and deduplicate ---
    candidates.sort(key=lambda c: c["total_violations"], reverse=True)

    final: list[CorridorResult] = []
    used_zones: set[str] = set()

    for corr in candidates:
        zone_set = set(corr["zones"])
        if not zone_set.issubset(used_zones):
            corridor_id = len(final) + 1
            final.append(CorridorResult(
                corridor_id=corridor_id,
                name=f"{corr['zones'][0]} → {corr['zones'][-1]} Corridor",
                zones=corr["zones"],
                total_violations=corr["total_violations"],
                length_km=corr["length_km"],
                vehicles_affected_daily=corr["vehicles_affected_daily"],
                congestion_cost_daily_inr=corr["congestion_cost_daily_inr"],
            ))
            used_zones.update(zone_set)
        if len(final) >= top_n:
            break

    logger.info(
        "Detected %d corridors from %d candidates (top_n=%d)",
        len(final),
        len(candidates),
        top_n,
    )
    return final
