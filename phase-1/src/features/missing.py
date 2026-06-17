"""Missing value imputation for traffic demand prediction.

Fills RoadType, Weather, and Temperature using geo-level statistics derived
from training data, matching the GridSense-AI v3 fill_missing step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fill_missing(
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing RoadType, Weather, and Temperature values.

    Uses geo_p4-level mode/median from training data as the primary fill,
    with global fallback. Mirrors the GridSense-AI v3 fill_missing step.

    Args:
        train: Training DataFrame (modified in-place).
        test: Test DataFrame (modified in-place).
        train_raw: Original unmodified training data used as the statistics
            source (avoids contamination from any prior in-place edits).

    Returns:
        Tuple of (train, test) with missing values filled.
    """
    src = train_raw

    for col in ["RoadType", "Weather"]:
        geo_mode = (
            src.dropna(subset=[col])
            .groupby("geo_p4")[col]
            .agg(lambda x: x.mode()[0] if len(x) > 0 else np.nan)
        )
        for df in [train, test]:
            mask = df[col].isna()
            df.loc[mask, col] = df.loc[mask, "geo_p4"].map(geo_mode)
            df[col] = df[col].fillna(src[col].mode()[0])

    geo_day_med = (
        src.dropna(subset=["Temperature"])
        .groupby(["geohash", "day"])["Temperature"]
        .median()
    )
    for df in [train, test]:
        df["Temperature"] = df["Temperature"].fillna(
            df.apply(
                lambda r: geo_day_med.get((r["geohash"], r["day"]), np.nan),
                axis=1,
            )
        )
        df["Temperature"] = df["Temperature"].fillna(src["Temperature"].median())

    return train, test
