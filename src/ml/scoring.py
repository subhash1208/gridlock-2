"""Pure Congestion Impact Scoring functions.

Contains zero I/O operations and zero side effects.  Accepts pre-computed
zone statistics DataFrames and returns the same DataFrame with score columns
appended.  All weights are explicit arguments — no config reads.
"""

import math

import numpy as np
import pandas as pd


# Default CIS component weights.  Kept at module level as a named constant
# so the service can reference them without re-specifying values.
DEFAULT_CIS_WEIGHTS: dict[str, float] = {
    "frequency": 0.35,
    "severity": 0.20,           # reduced from 0.25 — type of violation matters less than timing
    "peak_hour_fraction": 0.30, # raised from 0.25 — peak timing is more impactful on congestion
    "centrality": 0.15,
}


def compute_cis_scores(
    zone_stats: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute Congestion Impact Scores for each zone.

    Normalises each component to [0, 1] and combines them into a weighted
    composite CIS score.  The ``violation_count`` column is normalised
    relative to the maximum across all zones; ``distance_to_center`` is
    inverted so that centrally-located zones score higher.

    Args:
        zone_stats: DataFrame with one row per zone.  Required columns:

            - ``zone`` (str): Zone identifier (e.g. police station name).
            - ``violation_count`` (int): Total violations in the zone.
            - ``avg_severity`` (float): Mean violation severity weight [0, 1].
            - ``peak_hour_fraction`` (float): Fraction of violations during
              rush hours [0, 1].
            - ``distance_to_center`` (float): Haversine distance from zone
              centroid to city centre, in metres.

        weights: CIS component weights.  Keys must be ``"frequency"``,
            ``"severity"``, ``"peak_hour_fraction"``, ``"centrality"``.
            Must sum to 1.0 for a properly scaled score.  Defaults to
            ``DEFAULT_CIS_WEIGHTS``.

    Returns:
        Copy of ``zone_stats`` with five additional columns:

    Schema added:
        freq_score (float): Normalised violation frequency [0, 1].
            Equal to ``violation_count / max(violation_count)`` across zones.
        severity_score (float): Mean severity weight [0, 1].
            Equal to ``avg_severity``.
        peak_hour_frac (float): Rush-hour fraction [0, 1].
            Equal to ``peak_hour_fraction``.
        centrality_score (float): Proximity-to-centre score [0, 1].
            Equal to ``1 - distance_to_center / max(distance_to_center)``;
            0.5 when all zones are equidistant from the centre.
        cis (float): Composite Congestion Impact Score, clipped to [0, 1]
            and rounded to 4 decimal places.
    """
    w = weights if weights is not None else DEFAULT_CIS_WEIGHTS
    total = sum(w.values())
    if not math.isclose(total, 1.0, abs_tol=1e-4):
        raise ValueError(
            f"CIS weights must sum to 1.0; got {total:.4f}"
        )
    result = zone_stats.copy()

    # --- Frequency (normalised 0–1) ---
    max_count = result["violation_count"].max()
    result["freq_score"] = (
        result["violation_count"] / max_count if max_count > 0 else 0.0
    )

    # --- Severity --- (already in [0, 1])
    result["severity_score"] = result["avg_severity"]

    # --- Peak-hour fraction --- (pass-through; already in [0, 1])
    result["peak_hour_frac"] = result["peak_hour_fraction"]

    # --- Centrality (inverted normalised distance) ---
    max_dist = result["distance_to_center"].max()
    result["centrality_score"] = (
        1.0 - (result["distance_to_center"] / max_dist)
        if max_dist > 0 else 0.5
    )

    # --- CIS composite ---
    result["cis"] = (
        w["frequency"]            * result["freq_score"]
        + w["severity"]           * result["severity_score"]
        + w["peak_hour_fraction"] * result["peak_hour_frac"]
        + w["centrality"]         * result["centrality_score"]
    ).clip(0.0, 1.0).round(4)

    return result
