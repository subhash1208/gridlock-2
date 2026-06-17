"""Geospatial feature engineering for traffic demand prediction.

Derives geohash prefix columns and optional lat/lon coordinates used in
the GridSense-AI v3 pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add geohash prefix string columns and lat/lon coordinates.

    Prefix columns are kept as strings here; label encoding happens later
    in ``encode_categoricals`` so all splits see the same vocabulary.

    Features added:
        - ``geo_p3``, ``geo_p4``, ``geo_p5``, ``geo_p6``: geohash prefixes
        - ``lat``, ``lon``: decoded coordinates (NaN if pygeohash unavailable)

    Args:
        df: DataFrame with a ``geohash`` column.

    Returns:
        DataFrame with geo feature columns added in-place (modifies df).
    """
    gh = df["geohash"].astype(str)
    df["geo_p3"] = gh.str[:3]
    df["geo_p4"] = gh.str[:4]
    df["geo_p5"] = gh.str[:5]
    df["geo_p6"] = gh.str[:6]

    try:
        import pygeohash as pgh

        coords = gh.apply(
            lambda x: pgh.decode(x) if len(x) >= 4 else (np.nan, np.nan)
        )
        df["lat"] = coords.apply(lambda x: x[0])
        df["lon"] = coords.apply(lambda x: x[1])
    except ImportError:
        df["lat"] = np.nan
        df["lon"] = np.nan

    return df
