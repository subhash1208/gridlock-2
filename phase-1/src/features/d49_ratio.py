"""Day-49 ratio / drift feature engineering for traffic demand prediction.

Computes per-geohash Day-49 drift factors from early-morning training rows,
the key leakage-free signal in the GridSense-AI v3 pipeline.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def add_d49_features(
    train_raw: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-geohash Day-49 drift features from early-morning training rows.

    Uses Day-49 training rows (time_slot 0–8, i.e. 0:00–2:00) to quantify
    how Day 49 differs from Day 48 for each geohash. This is 100% leakage-free
    because the test window starts at 2:15, after all Day-49 training data.

    Features produced:
        - ``demand_d49_mean``: per-geohash mean demand during 0:00–2:00 on Day 49
        - ``demand_d49_last``: per-geohash demand at the last known slot (2:00)
        - ``d49_d48_ratio``: demand_d49_mean / demand_d48_early, clipped [0.1, 10.0]
        - ``d49_d48_p4_ratio``: same ratio at geo_p4 level (fallback)
        - ``demand_d48_corrected``: demand_d48 × d49_d48_ratio (key corrected predictor)

    Cascading fill order for d49_d48_ratio:
        geohash → geo_p4 → global median

    Args:
        train_raw: Original unmodified training data (ratio source).
        train: Working training DataFrame (already has demand_d48).
        test: Working test DataFrame (already has demand_d48).

    Returns:
        Tuple of (train, test) with Day-49 ratio columns added.
    """
    logger.info("[d49] Computing Day-49 ratio / drift features...")

    d49_tr = train_raw[train_raw["day"] == 49][
        ["geohash", "time_slot", "demand"]
    ].copy()
    d48_early = (
        train_raw[
            (train_raw["day"] == 48) & (train_raw["time_slot"] <= 8)
        ][["geohash", "demand"]]
        .copy()
    )

    # Geohash-level aggregates
    d49_geo_mean = d49_tr.groupby("geohash")["demand"].mean().rename("demand_d49_mean")
    d48_geo_early = d48_early.groupby("geohash")["demand"].mean().rename("demand_d48_early")

    ratio_df = pd.concat([d49_geo_mean, d48_geo_early], axis=1).dropna()
    ratio_df["d49_d48_ratio"] = (
        ratio_df["demand_d49_mean"] / (ratio_df["demand_d48_early"] + 1e-6)
    ).clip(0.1, 10.0)

    d49_last = (
        d49_tr[d49_tr["time_slot"] == 8]
        .groupby("geohash")["demand"]
        .mean()
        .rename("demand_d49_last")
    )

    # geo_p4 aggregates for unseen geohashes
    d49_tr["geo_p4"] = d49_tr["geohash"].str[:4]
    d48_early["geo_p4"] = d48_early["geohash"].str[:4]
    d49_p4_mean = d49_tr.groupby("geo_p4")["demand"].mean()
    d48_p4_early = d48_early.groupby("geo_p4")["demand"].mean()
    d49_d48_p4 = (d49_p4_mean / (d48_p4_early + 1e-6)).clip(0.1, 10.0)

    global_ratio = float(ratio_df["d49_d48_ratio"].median())

    for df in [train, test]:
        df["demand_d49_mean"] = df["geohash"].map(d49_geo_mean)
        df["demand_d49_last"] = df["geohash"].map(d49_last)
        df["d49_d48_ratio"] = df["geohash"].map(ratio_df["d49_d48_ratio"])
        df["d49_d48_p4_ratio"] = df["geo_p4"].map(d49_d48_p4)

        # Cascading fill for ratio: geohash → geo_p4 → global median
        mask = df["d49_d48_ratio"].isna()
        df.loc[mask, "d49_d48_ratio"] = df.loc[mask, "geo_p4"].map(d49_d48_p4)
        df["d49_d48_ratio"] = df["d49_d48_ratio"].fillna(global_ratio)
        df["d49_d48_p4_ratio"] = df["d49_d48_p4_ratio"].fillna(global_ratio)

        # Fill demand_d49_mean: geohash → geo_p4 → demand_d48
        mask = df["demand_d49_mean"].isna()
        df.loc[mask, "demand_d49_mean"] = df.loc[mask, "geo_p4"].map(d49_p4_mean)
        df["demand_d49_mean"] = df["demand_d49_mean"].fillna(df["demand_d48"])
        df["demand_d49_last"] = df["demand_d49_last"].fillna(df["demand_d49_mean"])

        # Key corrected predictor
        df["demand_d48_corrected"] = df["demand_d48"] * df["d49_d48_ratio"]

    logger.info(
        f"[d49] d49_d48_ratio — median={global_ratio:.3f}  "
        f"std={ratio_df['d49_d48_ratio'].std():.3f}  "
        f"coverage={ratio_df.shape[0]} geohashes"
    )
    return train, test
