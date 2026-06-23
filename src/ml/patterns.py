"""Violation pattern mining — co-occurrence and vehicle-type analysis.

Pure functions with zero I/O and zero side effects.  Operates on the
``violation_type_list`` column (list[str] per row) from the processed
violations DataFrame.
"""

import logging
from itertools import combinations
from typing import Any

import pandas as pd

from src.core.types import CooccurrencePair

logger = logging.getLogger(__name__)


def compute_cooccurrence_matrix(violation_lists: pd.Series) -> pd.DataFrame:
    """Build a symmetric co-occurrence matrix of violation types.

    For each record containing 2+ violation types, every unordered pair
    increments the corresponding cell.  Diagonal values are self-occurrence
    counts (total appearances of each type).

    Args:
        violation_lists: Series of ``list[str]`` violation type arrays
            (the ``violation_type_list`` column from processed data).

    Returns:
        Symmetric DataFrame indexed and columned by violation type names,
        with integer co-occurrence counts.
    """
    pair_counts: dict[tuple[str, str], int] = {}
    type_counts: dict[str, int] = {}

    for vlist in violation_lists:
        if not isinstance(vlist, list) or len(vlist) < 1:
            continue

        # Count individual types
        unique_types = sorted(set(vlist))
        for vtype in unique_types:
            type_counts[vtype] = type_counts.get(vtype, 0) + 1

        # Count pairs (only when 2+ distinct types)
        if len(unique_types) >= 2:
            for pair in combinations(unique_types, 2):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    # Build all known types
    all_types = sorted(type_counts.keys())
    if not all_types:
        return pd.DataFrame()

    # Construct symmetric matrix
    matrix = pd.DataFrame(0, index=all_types, columns=all_types, dtype=int)

    # Fill diagonal with total counts
    for vtype, count in type_counts.items():
        matrix.loc[vtype, vtype] = count

    # Fill off-diagonal with pair co-occurrences
    for (a, b), count in pair_counts.items():
        matrix.loc[a, b] = count
        matrix.loc[b, a] = count

    logger.info(
        "Co-occurrence matrix: %d types, %d non-zero pairs",
        len(all_types), len(pair_counts),
    )
    return matrix


def get_top_cooccurrence_pairs(
    matrix: pd.DataFrame, top_n: int = 10
) -> list[CooccurrencePair]:
    """Extract the top-N most frequently co-occurring violation pairs.

    Only considers the upper triangle (excludes diagonal self-counts).

    Args:
        matrix: Symmetric co-occurrence matrix from
            :func:`compute_cooccurrence_matrix`.
        top_n: Number of top pairs to return.

    Returns:
        List of CooccurrencePair instances sorted by count descending.
    """
    if matrix.empty:
        return []

    pairs: list[dict[str, Any]] = []
    types = list(matrix.index)
    total_pairs = 0

    for i in range(len(types)):
        for j in range(i + 1, len(types)):
            count = int(matrix.iloc[i, j])
            if count > 0:
                pairs.append({
                    "type_a": types[i],
                    "type_b": types[j],
                    "count": count,
                })
                total_pairs += count

    # Compute percentages
    for pair in pairs:
        pair["pct_of_total"] = (
            round(pair["count"] / total_pairs * 100, 2)
            if total_pairs > 0 else 0.0
        )

    # Sort and trim
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return [CooccurrencePair(**p) for p in pairs[:top_n]]


def compute_vehicle_violation_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the dominant violation type per vehicle type.

    Groups by ``vehicle_type``, explodes ``violation_type_list``, and
    finds the mode (most frequent violation) for each vehicle category.

    Args:
        df: Processed violations DataFrame with columns
            ``vehicle_type`` and ``violation_type_list``.

    Returns:
        DataFrame sorted by count descending.

    Schema:
        vehicle_type (str): Vehicle category (CAR, MAXI-CAB, etc.).
        dominant_violation (str): Most common violation for this type.
        count (int): Number of times this combination occurred.
        pct (float): Percentage within that vehicle type.
    """
    if "vehicle_type" not in df.columns or "violation_type_list" not in df.columns:
        return pd.DataFrame(columns=["vehicle_type", "dominant_violation", "count", "pct"])

    # Explode violation lists to one row per (vehicle_type, violation)
    exploded = df[["vehicle_type", "violation_type_list"]].explode("violation_type_list")
    exploded = exploded.dropna(subset=["violation_type_list", "vehicle_type"])
    exploded = exploded.rename(columns={"violation_type_list": "violation"})

    if exploded.empty:
        return pd.DataFrame(columns=["vehicle_type", "dominant_violation", "count", "pct"])

    # Count per (vehicle_type, violation)
    counts = (
        exploded.groupby(["vehicle_type", "violation"])
        .size()
        .rename("count")
        .reset_index()
    )

    # Total per vehicle type
    totals = counts.groupby("vehicle_type")["count"].sum().rename("total")

    # Find dominant (mode) per vehicle type
    idx_max = counts.groupby("vehicle_type")["count"].idxmax()
    dominant = counts.loc[idx_max].copy()
    dominant = dominant.merge(totals, on="vehicle_type")
    dominant["pct"] = (dominant["count"] / dominant["total"] * 100).round(1)
    dominant = dominant.rename(columns={"violation": "dominant_violation"})

    result = dominant[["vehicle_type", "dominant_violation", "count", "pct"]].sort_values(
        "count", ascending=False
    ).reset_index(drop=True)

    logger.info("Vehicle-violation profiles computed for %d vehicle types", len(result))
    return result
