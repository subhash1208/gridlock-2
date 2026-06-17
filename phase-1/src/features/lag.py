"""Lag and neighbour slot feature engineering for traffic demand prediction.

Builds Day-48 primary lag and ±1/±4 slot neighbour features used in the
GridSense-AI v3 pipeline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_lag_features(
    train_raw: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build demand_d48 primary lag and neighbour slot features.

    Primary lag:
        ``demand_d48``: Day-48 demand at same geohash+timestamp.
        For Day 48 training rows, set to NaN to prevent self-leakage
        (forces the model to learn from other features for those rows).

    Neighbour lags (all filled with demand_d48 on NaN):
        ``demand_d48_t-1``, ``demand_d48_t+1``: ±1 slot (±15 min)
        ``demand_d48_t-4``, ``demand_d48_t+4``: ±4 slots (±1 hour)
        ``demand_d48_roll3``: rolling 3-slot centred mean on Day 48
        ``demand_prev_slot``: previous time_slot within Day 48

    Hierarchical fill for demand_d48 NaN:
        geohash median → (geo_p4, timestamp) median → timestamp median
        → global Day-48 median

    Args:
        train_raw: Original unmodified training data (lag source).
        train: Working training DataFrame.
        test: Working test DataFrame.

    Returns:
        Tuple of (train, test) with lag columns added.
    """
    logger.info("[lag] Building lag + neighbour features...")

    day48 = (
        train_raw[train_raw["day"] == 48][
            ["geohash", "timestamp", "time_slot", "demand"]
        ]
        .rename(columns={"demand": "demand_d48"})
        .copy()
    )

    # Primary lag merge
    train = train.merge(
        day48[["geohash", "timestamp", "demand_d48"]],
        on=["geohash", "timestamp"],
        how="left",
    )
    # Self-leakage prevention: Day 48 rows cannot use their own demand as lag
    train.loc[train["day"] == 48, "demand_d48"] = np.nan

    test = test.merge(
        day48[["geohash", "timestamp", "demand_d48"]],
        on=["geohash", "timestamp"],
        how="left",
    )

    # Hierarchical fill for demand_d48
    day48["geo_p4"] = day48["geohash"].astype(str).str[:4]
    geo_median = day48.groupby("geohash")["demand_d48"].median()
    geo_p4_ts_med = day48.groupby(["geo_p4", "timestamp"])["demand_d48"].median()
    ts_med = day48.groupby("timestamp")["demand_d48"].median()
    global_med = float(day48["demand_d48"].median())

    # Vectorised (geo_p4, timestamp) fill via merge — replaces O(n) apply
    geo_p4_ts_df = geo_p4_ts_med.reset_index()
    geo_p4_ts_df.columns = pd.Index(["geo_p4", "timestamp", "_fill_val"])

    def _hierarchical_fill(df: pd.DataFrame) -> pd.DataFrame:
        """Fill demand_d48 NaNs using geohash → (geo_p4, timestamp) → timestamp → global."""
        df["demand_d48"] = df["demand_d48"].fillna(df["geohash"].map(geo_median))
        if df["demand_d48"].isna().any():
            df["_geo_p4_lag"] = df["geohash"].astype(str).str[:4]
            # Rename lookup columns to avoid collision with existing geo_p4
            lkp = geo_p4_ts_df.rename(columns={"geo_p4": "_geo_p4_lag"})
            df = df.merge(
                lkp,
                on=["_geo_p4_lag", "timestamp"],
                how="left",
            )
            fill_mask = df["demand_d48"].isna()
            df.loc[fill_mask, "demand_d48"] = df.loc[fill_mask, "_fill_val"]
            df = df.drop(columns=["_fill_val", "_geo_p4_lag"])
        df["demand_d48"] = df["demand_d48"].fillna(df["timestamp"].map(ts_med))
        df["demand_d48"] = df["demand_d48"].fillna(global_med)
        return df

    train = _hierarchical_fill(train)
    test = _hierarchical_fill(test)

    # Neighbour lags: look up Day 48 at time_slot ± offset
    # Vectorised via MultiIndex.reindex — replaces O(n) apply per offset
    lag_series = day48.set_index(["geohash", "time_slot"])["demand_d48"]

    for offset in [-1, 1, -4, 4]:
        col = f"demand_d48_t{offset:+d}"
        for df in [train, test]:
            keys = pd.MultiIndex.from_arrays(
                [df["geohash"].values, (df["time_slot"] + offset).values]
            )
            df[col] = lag_series.reindex(keys).values
            df[col] = df[col].fillna(df["demand_d48"])

    # Rolling 3-slot centred mean on Day 48
    # Vectorised via MultiIndex.reindex — replaces O(n) apply
    d48_roll = day48.sort_values(["geohash", "time_slot"]).copy()
    d48_roll["demand_d48_roll3"] = d48_roll.groupby("geohash")[
        "demand_d48"
    ].transform(lambda x: x.rolling(3, center=True, min_periods=1).mean())
    roll_map_series = d48_roll.set_index(["geohash", "time_slot"])["demand_d48_roll3"]

    for df in [train, test]:
        keys = pd.MultiIndex.from_arrays(
            [df["geohash"].values, df["time_slot"].values]
        )
        df["demand_d48_roll3"] = roll_map_series.reindex(keys).values
        df["demand_d48_roll3"] = df["demand_d48_roll3"].fillna(df["demand_d48"])

    # Previous slot within Day 48
    # Vectorised via MultiIndex.reindex — replaces O(n) apply
    prev_map_series = (
        d48_roll.assign(
            demand_prev_slot=lambda d: d.groupby("geohash")["demand_d48"].shift(1)
        )
        .set_index(["geohash", "time_slot"])["demand_prev_slot"]
    )

    for df in [train, test]:
        keys = pd.MultiIndex.from_arrays(
            [df["geohash"].values, df["time_slot"].values]
        )
        df["demand_prev_slot"] = prev_map_series.reindex(keys).values
        df["demand_prev_slot"] = df["demand_prev_slot"].fillna(df["demand_d48"])

    logger.info(
        f"[lag] NaN in train demand_d48: {train['demand_d48'].isna().sum()} | "
        f"test: {test['demand_d48'].isna().sum()}"
    )
    return train, test
