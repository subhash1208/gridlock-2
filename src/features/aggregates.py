"""Aggregate statistics feature engineering for traffic demand prediction.

Computes per-group demand statistics and derived ratio features used in the
GridSense-AI v3 pipeline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_aggregate_stats(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-group demand statistics from training data.

    All statistics are derived from training data only to prevent leakage.
    After merging, fills all NaN with training-set column medians.

    Grouping keys and aggregations:
        - geohash: mean, std, median, max, min
        - time_slot: mean, std
        - geo_p4: mean, std
        - RoadType: mean
        - NumberofLanes: mean, std
        - Weather: mean
        - hour: mean, std

    Derived ratio features (added after stats merge):
        - ``lag_to_geo_mean_ratio``: demand_d48 / (geohash_mean + ε)
        - ``lag_minus_geo_median``: demand_d48 - geohash_median
        - ``corrected_to_geo_ratio``: demand_d48_corrected / (geohash_mean + ε)
        - ``d49_mean_to_geo_ratio``: demand_d49_mean / (geohash_mean + ε)

    Temperature bin:
        - ``temp_bin``: pd.cut into 4 bins [-999,15,22,30,999] → labels 0,1,2,3

    Args:
        train: Training DataFrame with demand and all grouping columns.
        test: Test DataFrame with all grouping columns.

    Returns:
        Tuple of (train, test) with aggregate stat columns added.
    """
    logger.info("[agg] Computing aggregate statistics...")

    agg_configs: list[tuple[str, list[str]]] = [
        ("geohash", ["mean", "std", "median", "max", "min"]),
        ("time_slot", ["mean", "std"]),
        ("geo_p4", ["mean", "std"]),
        ("RoadType", ["mean"]),
        ("NumberofLanes", ["mean", "std"]),
        ("Weather", ["mean"]),
        ("hour", ["mean", "std"]),
    ]

    for key, aggs in agg_configs:
        if key not in train.columns:
            logger.warning(f"[agg] Skipping '{key}' — column not found")
            continue
        stats = (
            train.groupby(key)["demand"]
            .agg(aggs)
            .add_prefix(f"{key}_")
            .reset_index()
        )
        train = train.merge(stats, on=key, how="left")
        test = test.merge(stats, on=key, how="left")

    eps = 1e-6
    for df in [train, test]:
        if "geohash_mean" in df.columns:
            df["lag_to_geo_mean_ratio"] = (
                df["demand_d48"] / (df["geohash_mean"] + eps)
            )
            df["lag_minus_geo_median"] = (
                df["demand_d48"] - df.get("geohash_median", df["geohash_mean"])
            )
            df["corrected_to_geo_ratio"] = (
                df["demand_d48_corrected"] / (df["geohash_mean"] + eps)
            )
            df["d49_mean_to_geo_ratio"] = (
                df["demand_d49_mean"] / (df["geohash_mean"] + eps)
            )

        df["temp_bin"] = pd.cut(
            df["Temperature"],
            bins=[-999, 15, 22, 30, 999],
            labels=[0, 1, 2, 3],
        ).astype(float)

    # Fill all NaN with training-set column medians
    train_medians = train.select_dtypes(include=[np.number]).median()
    train = train.fillna(train_medians)
    test = test.fillna(train_medians)

    logger.info("[agg] Aggregate statistics complete")
    return train, test
