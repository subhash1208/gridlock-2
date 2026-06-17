"""Interaction features for traffic demand prediction.

Creates explicit multiplicative and combinatorial interaction features that
tree-based models cannot learn efficiently on their own. Inspired by
hari-om09 (rank ~37) and other top competitor approaches.

Features added:
    - road_lanes: RoadType × 10 + NumberofLanes (combined road capacity)
    - is_highway: binary flag for Highway road type
    - highway_hour: is_highway × hour (highway temporal pattern)
    - highway_slot: is_highway × time_slot (finer highway temporal)
    - weather_temp: Weather_enc × Temperature (weather-temperature interaction)
    - lanes_sq: NumberofLanes² (non-linear capacity signal)
    - d48_vs_geo_mean: demand_d48 - geohash_mean (deviation from location average)
    - lanes_temp: NumberofLanes × Temperature (capacity-weather interaction)
    - temp_sq: Temperature² (non-linear temperature effect)
    - geo_last_demand: last known demand per geohash (recency signal)
    - geo_last4_mean: mean of last 4 demand observations per geohash (recency signal)
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def add_interaction_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add explicit interaction features to train and test DataFrames.

    These features capture multiplicative relationships that gradient-boosted
    trees cannot learn efficiently from raw features alone. Each interaction
    is computed identically on train and test to prevent leakage.

    Requires that the following columns already exist:
        - RoadType (label-encoded as int or raw string)
        - NumberofLanes (int)
        - Temperature (float, already imputed)
        - Weather (label-encoded as int or raw string)
        - hour, time_slot (from temporal features)
        - day (integer day number, e.g. 48 or 49)
        - demand_d48 (from lag features)
        - geohash_mean (from aggregate stats)
        - geohash (location identifier)
        - demand (training DataFrame only; absent from test)

    Note: This function should be called AFTER aggregate stats are computed
    (since d48_vs_geo_mean depends on geohash_mean).

    Recency features (geo_last_demand, geo_last4_mean) are derived solely
    from the training DataFrame and then mapped onto both train and test,
    so there is no target leakage.

    Args:
        train: Training DataFrame with required columns.
        test: Test DataFrame with required columns.

    Returns:
        Tuple of (train, test) with interaction columns added.
    """
    logger.info("[interactions] Adding interaction features...")

    for df in [train, test]:
        # Road capacity interactions
        # Note: RoadType/Weather may still be strings at this point (encoded later)
        if "RoadType" in df.columns and "NumberofLanes" in df.columns:
            # Map road types to numeric for interaction
            road_map = {"Residential": 0, "Street": 1, "Highway": 2}
            road_numeric = df["RoadType"].astype(str).map(road_map).fillna(-1).astype(int)
            df["road_lanes"] = road_numeric * 10 + df["NumberofLanes"]
            df["is_highway"] = (road_numeric == 2).astype(int)
            df["lanes_sq"] = df["NumberofLanes"] ** 2

        # Highway × temporal interactions
        if "is_highway" in df.columns and "hour" in df.columns:
            df["highway_hour"] = df["is_highway"] * df["hour"]
        if "is_highway" in df.columns and "time_slot" in df.columns:
            df["highway_slot"] = df["is_highway"] * df["time_slot"]

        # Weather × temperature interaction
        if "Weather" in df.columns and "Temperature" in df.columns:
            weather_map = {"Sunny": 0, "Foggy": 1, "Rainy": 2, "Snowy": 3}
            weather_numeric = df["Weather"].astype(str).map(weather_map).fillna(-1).astype(int)
            df["weather_temp"] = weather_numeric * df["Temperature"]

        # Lanes × temperature (capacity under weather conditions)
        if "NumberofLanes" in df.columns and "Temperature" in df.columns:
            df["lanes_temp"] = df["NumberofLanes"] * df["Temperature"]
            df["temp_sq"] = df["Temperature"] ** 2

        # Deviation: how unusual was Day-48 demand vs location average
        if "demand_d48" in df.columns and "geohash_mean" in df.columns:
            df["d48_vs_geo_mean"] = df["demand_d48"] - df["geohash_mean"]

    # ------------------------------------------------------------------
    # Recency features — computed from training data only, then mapped
    # onto both train and test to avoid target leakage.
    # continuous_time orders observations globally: earlier day/slot → lower.
    # ------------------------------------------------------------------
    if "demand" in train.columns and "geohash" in train.columns:
        # Build a continuous time axis so we can sort chronologically
        continuous_time: pd.Series = (train["day"] - 48) * 96 + train["time_slot"]
        sorted_train = train.assign(_ct=continuous_time).sort_values("_ct")

        # Last known demand per geohash
        geo_last: pd.Series = (
            sorted_train.groupby("geohash")["demand"].last()
        )

        # Mean of last 4 observations per geohash
        geo_last4: pd.Series = (
            sorted_train.groupby("geohash")["demand"]
            .apply(lambda s: s.iloc[-4:].mean())
        )

        global_mean: float = float(train["demand"].mean())

        train["geo_last_demand"] = train["geohash"].map(geo_last).fillna(global_mean)
        train["geo_last4_mean"] = train["geohash"].map(geo_last4).fillna(global_mean)
        test["geo_last_demand"] = test["geohash"].map(geo_last).fillna(global_mean)
        test["geo_last4_mean"] = test["geohash"].map(geo_last4).fillna(global_mean)

    n_features = sum(
        1 for col in ["road_lanes", "is_highway", "lanes_sq", "highway_hour",
                      "highway_slot", "weather_temp", "lanes_temp", "temp_sq",
                      "d48_vs_geo_mean", "geo_last_demand", "geo_last4_mean"]
        if col in train.columns
    )
    logger.info(f"[interactions] Added {n_features} interaction features")
    return train, test
