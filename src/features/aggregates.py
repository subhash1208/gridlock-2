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

    Per-timestamp spatial neighbor features (geo_p4 × timestamp, Day 48 only):
        - ``p4_ts_demand_mean``: mean demand of all geohashes sharing the same
          geo_p4 prefix at the same timestamp on Day 48.
        - ``p4_ts_demand_std``: std of demand across p4-neighbours at same
          timestamp.
        - ``p4_ts_demand_max``: max demand in the p4 area at same timestamp.
        - ``neighbor_demand_ratio``: demand_d48 / (p4_ts_demand_mean + ε) —
          how this geohash compares to its area at the same time.

    Per-timestamp spatial neighbor features at p5 level (geo_p5 × timestamp, Day 48 only):
        - ``p5_ts_demand_mean``: mean demand of all geohashes sharing the same
          geo_p5 prefix at the same timestamp on Day 48 (finer granularity than p4).
        - ``p5_ts_demand_std``: std of demand across p5-neighbours at same timestamp.

    Full historical stats per (geohash, time_slot) — from all training data:
        - ``gh_ts_demand_median``: median demand at this exact geohash × time_slot.
        - ``gh_ts_demand_std``: std of demand at this exact geohash × time_slot.
        - ``gh_ts_demand_min``: min demand at this exact geohash × time_slot.
        - ``gh_ts_demand_max``: max demand at this exact geohash × time_slot.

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

    # ── Per-timestamp spatial neighbor demand (geo_p4 × timestamp) ────────────
    # Captures "what was the demand in this geographic area at this exact time
    # on Day 48?" — a direct raw lookup, distinct from the static geo_p4_mean
    # (all-time average) and geo_p4_x_time_slot_enc (OOF target encoding).
    #
    # Leakage note: Day-48 training rows have demand_d48 = NaN (self-leakage
    # prevention already applied in lag.py), so the mild group-mean inclusion
    # is harmless.  For Day-49 rows (the LB target) there is zero leakage.
    logger.info("[agg] Computing per-timestamp spatial neighbor stats...")

    day48_train = (
        train[train["day"] == 48].copy()
        if "day" in train.columns
        else train.copy()
    )

    if "geo_p4" in day48_train.columns and "timestamp" in day48_train.columns:
        p4_ts_stats = (
            day48_train.groupby(["geo_p4", "timestamp"])["demand"]
            .agg(
                p4_ts_demand_mean="mean",
                p4_ts_demand_std="std",
                p4_ts_demand_max="max",
            )
            .reset_index()
        )

        global_mean = float(day48_train["demand"].mean())

        for df in [train, test]:
            if "geo_p4" not in df.columns or "timestamp" not in df.columns:
                logger.warning(
                    "[agg] Skipping p4_ts merge — geo_p4 or timestamp missing"
                )
                continue
            df_merged = df.merge(
                p4_ts_stats, on=["geo_p4", "timestamp"], how="left"
            )
            for col in [
                "p4_ts_demand_mean",
                "p4_ts_demand_std",
                "p4_ts_demand_max",
            ]:
                df[col] = df_merged[col].values

        for df in [train, test]:
            if "p4_ts_demand_mean" not in df.columns:
                continue
            df["p4_ts_demand_mean"] = df["p4_ts_demand_mean"].fillna(
                global_mean
            )
            df["p4_ts_demand_std"] = df["p4_ts_demand_std"].fillna(0.0)
            df["p4_ts_demand_max"] = df["p4_ts_demand_max"].fillna(
                global_mean
            )

        eps = 1e-6
        for df in [train, test]:
            if "demand_d48" in df.columns and "p4_ts_demand_mean" in df.columns:
                df["neighbor_demand_ratio"] = df["demand_d48"] / (
                    df["p4_ts_demand_mean"] + eps
                )

        logger.info("[agg] Per-timestamp spatial neighbor stats complete")
    else:
        logger.warning(
            "[agg] Skipping p4_ts stats — geo_p4 or timestamp not in day48_train"
        )

    # ── Per-timestamp spatial neighbor demand at p5 level ─────────────────
    logger.info("[agg] Computing p5-level per-timestamp spatial stats...")

    if "geo_p5" in day48_train.columns and "timestamp" in day48_train.columns:
        p5_ts_stats = (
            day48_train.groupby(["geo_p5", "timestamp"])["demand"]
            .agg(
                p5_ts_demand_mean="mean",
                p5_ts_demand_std="std",
            )
            .reset_index()
        )

        for df in [train, test]:
            if "geo_p5" in df.columns and "timestamp" in df.columns:
                df_merged = df.merge(p5_ts_stats, on=["geo_p5", "timestamp"], how="left")
                for col in ["p5_ts_demand_mean", "p5_ts_demand_std"]:
                    df[col] = df_merged[col].values

        global_mean_p5 = float(day48_train["demand"].mean())
        for df in [train, test]:
            df["p5_ts_demand_mean"] = df["p5_ts_demand_mean"].fillna(global_mean_p5)
            df["p5_ts_demand_std"] = df["p5_ts_demand_std"].fillna(0.0)

        logger.info("[agg] p5-level spatial stats complete")

    # NOTE: gh_ts_demand_* features (per geohash×time_slot historical stats)
    # were REMOVED — they cause severe target leakage (OOF 99.78 but GT 87.46).
    # The model memorizes training demand via these features and fails to generalize.

    # Fill all NaN with training-set column medians
    train_medians = train.select_dtypes(include=[np.number]).median()
    train = train.fillna(train_medians)
    test = test.fillna(train_medians)

    logger.info("[agg] Aggregate statistics complete")
    return train, test
