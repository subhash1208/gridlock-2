"""Temporal feature engineering for traffic demand prediction.

Parses timestamps and derives cyclical, binary, and ordinal time features
used in the GridSense-AI v3 pipeline.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal features using string-split timestamp parsing.

    Parses timestamps like '2:15' or '0:0' via string-split, not
    pd.to_datetime (which mis-parses '2:15' as Feb-15 on some platforms).

    Features added:
        - ``hour``: integer hour (0–23)
        - ``minute``: integer minute (0, 15, 30, 45)
        - ``time_slot``: 0–95 index (hour * 4 + minute // 15)
        - ``is_day49``: 1 if day == 49 (replaces raw day in model)
        - ``is_peak``: 1 if hour in morning/evening peak windows
        - ``is_night``: 1 if hour >= 22 or hour <= 5
        - ``is_morning``: 1 if hour in [6,7,8,9,10]
        - ``is_day``: 1 if hour in [10,11,12,13,14,15,16]
        - ``sin_hour``, ``cos_hour``: cyclical hour encoding
        - ``sin_timeslot``, ``cos_timeslot``: cyclical time-slot encoding
        - ``sin_day``, ``cos_day``: cyclical day-of-week encoding

    Args:
        df: DataFrame with ``timestamp`` and ``day`` columns.

    Returns:
        DataFrame with temporal feature columns added in-place (modifies df).
    """
    ts = df["timestamp"].astype(str)
    df["hour"] = ts.str.split(":").str[0].astype(int)
    df["minute"] = ts.str.split(":").str[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15

    df["is_day49"] = (df["day"] == 49).astype(int)
    df["is_peak"] = df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_morning"] = df["hour"].isin([6, 7, 8, 9, 10]).astype(int)
    df["is_day"] = df["hour"].isin([10, 11, 12, 13, 14, 15, 16]).astype(int)

    df["sin_hour"] = np.sin(2 * pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * pi * df["hour"] / 24)
    df["sin_timeslot"] = np.sin(2 * pi * df["time_slot"] / 96)
    df["cos_timeslot"] = np.cos(2 * pi * df["time_slot"] / 96)
    df["sin_day"] = np.sin(2 * pi * df["day"] / 7)
    df["cos_day"] = np.cos(2 * pi * df["day"] / 7)

    return df
