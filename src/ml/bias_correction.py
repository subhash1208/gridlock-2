"""Patrol exposure bias correction and fairness simulation.

Corrects violation counts for patrol density — zones with more officer
hours will record more violations even if underlying behavior is equal.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_patrol_exposure(df: pd.DataFrame) -> pd.DataFrame:
    """Count device-days per (zone, hour_bucket) to measure patrol coverage.

    Groups violations by police_station and hour, counting unique
    (device_id, date) pairs as a proxy for officer-hours deployed.

    Args:
        df: Violations DataFrame with columns ``police_station``, ``hour``,
            ``device_id``, ``created_datetime``.

    Returns:
        DataFrame with columns:
            zone (str): Police station name.
            hour (int): Hour of day [0, 23].
            device_days (int): Unique (device, date) pairs in that hour.
            exposure_density (float): device_days / mean(device_days) across all cells.
    """
    if "device_id" not in df.columns or "created_datetime" not in df.columns:
        logger.warning("compute_patrol_exposure: required columns missing, returning empty")
        return pd.DataFrame(columns=["zone", "hour", "device_days", "exposure_density"])

    date_col = df["created_datetime"].dt.date

    exposure = (
        df.assign(_date=date_col)
        .groupby(["police_station", "hour"])
        .apply(lambda g: g[["device_id", "_date"]].drop_duplicates().shape[0])
        .reset_index(name="device_days")
        .rename(columns={"police_station": "zone"})
    )

    mean_dd = exposure["device_days"].mean()
    exposure["exposure_density"] = exposure["device_days"] / max(mean_dd, 1.0)
    logger.info("Patrol exposure computed: %d zone×hour cells", len(exposure))
    return exposure


def compute_time_weights(df: pd.DataFrame) -> pd.Series:
    """Inverse patrol density weights per zone.

    Zones with MORE violations (indicating higher patrol density) are
    DOWN-weighted so under-patrolled zones are not penalised. Weights
    are bounded to [0.3, 3.0] to prevent extreme corrections.

    Args:
        df: Violations DataFrame with ``police_station`` column.

    Returns:
        Series indexed by police_station with weight values in [0.3, 3.0].
    """
    zone_counts = df.groupby("police_station").size().astype(float)
    mean_count = zone_counts.mean()
    if mean_count <= 0:
        return pd.Series(1.0, index=zone_counts.index)

    density = zone_counts / mean_count
    weights = (1.0 / density.clip(lower=1e-6)).clip(lower=0.3, upper=3.0)
    logger.info(
        "Time weights computed for %d zones — range [%.2f, %.2f]",
        len(weights), float(weights.min()), float(weights.max()),
    )
    return weights


def apply_bias_correction(
    zone_stats: pd.DataFrame,
    exposure: "pd.Series | pd.DataFrame",
) -> pd.DataFrame:
    """Multiply raw violation counts by patrol-exposure time weight.

    Merges zone_stats with per-zone time weights and produces a
    ``corrected_count`` column representing patrol-adjusted violations.

    Args:
        zone_stats: DataFrame with ``zone`` and ``violation_count`` columns.
        exposure: Series indexed by zone name (police_station) containing
            weight values, as returned by :func:`compute_time_weights`.

    Returns:
        Copy of zone_stats with ``corrected_count`` column added.
    """
    result = zone_stats.copy()

    if isinstance(exposure, pd.Series):
        weight_map = exposure.rename("_weight")
    else:
        # DataFrame fallback: use first numeric column as weight
        num_cols = exposure.select_dtypes(include="number").columns.tolist()
        weight_map = exposure.set_index(exposure.columns[0])[num_cols[0]].rename("_weight") if num_cols else pd.Series(dtype=float)

    result["_weight"] = result["zone"].map(weight_map).fillna(1.0)
    result["corrected_count"] = (
        (result["violation_count"] * result["_weight"]).round(2)
    )
    result = result.drop(columns=["_weight"])
    logger.info("Bias correction applied to %d zones", len(result))
    return result


def simulate_feedback_loop(
    zone_scores: np.ndarray,
    n_rounds: int = 10,
    enforcement_boost: float = 0.3,
    top_frac: float = 0.2,
) -> dict[str, Any]:
    """Simulate iterative enforcement deployment to check for runaway concentration.

    Each round the top-scoring zones receive an enforcement boost (more
    observations → higher scores in the next round). Tracks the Gini
    coefficient each round to detect runaway concentration.

    Args:
        zone_scores: 1-D array of zone CIS scores.
        n_rounds: Number of simulation rounds.
        enforcement_boost: Fractional score increase for top zones per round.
        top_frac: Fraction of zones considered "top" each round.

    Returns:
        Dictionary with keys:
            gini_per_round (list[float]): Gini coefficient after each round.
            converges_to (float): Final Gini coefficient.
            is_stable (bool): True if final Gini < 0.5.
    """
    scores = zone_scores.copy().astype(float)
    gini_per_round = []
    for _ in range(n_rounds):
        gini_per_round.append(_gini(scores))
        k = max(1, int(len(scores) * top_frac))
        top_idx = np.argsort(scores)[-k:]
        scores[top_idx] *= (1.0 + enforcement_boost)
        scores = scores / scores.max()  # renormalize to [0, 1]
    gini_per_round.append(_gini(scores))
    return {
        "gini_per_round": [round(g, 4) for g in gini_per_round],
        "converges_to": round(gini_per_round[-1], 4),
        "is_stable": gini_per_round[-1] < 0.5,
    }


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of a 1-D array.

    Args:
        values: Non-negative 1-D array.

    Returns:
        Gini coefficient in [0, 1]. 0 = perfect equality, 1 = total concentration.
    """
    sorted_v = np.sort(values)
    n = len(sorted_v)
    index = np.arange(1, n + 1)
    return float(((2 * index - n - 1) * sorted_v).sum() / (n * sorted_v.sum() + 1e-10))
