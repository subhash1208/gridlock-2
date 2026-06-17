"""OOF target encoding for traffic demand prediction.

Applies 14-key out-of-fold mean target encoding matching the GridSense-AI v3
pipeline plus geo_p6 additions. No Bayesian smoothing — simple OOF mean only.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)


def add_target_encoding(
    train: pd.DataFrame,
    test: pd.DataFrame,
    kf: KFold,
    train_raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply OOF target encoding for 12 interaction keys (GridSense-AI v3).

    Uses simple OOF mean (no Bayesian smoothing) matching the v3 reference.
    Test rows use the full-training mean. NaN filled with global mean.

    Encoding keys (12 total):
        1.  geohash
        2.  geo_p4
        3.  (geohash, time_slot)
        4.  (geohash, day)
        5.  (geohash, hour)
        6.  (geo_p4, time_slot)
        7.  (geo_p4, hour)
        8.  (day, time_slot)
        9.  (RoadType, time_slot)
        10. (geohash, is_peak)
        11. (Weather, time_slot)
        12. (Weather, hour)

    Args:
        train: Training DataFrame with ``demand`` and all key columns.
        test: Test DataFrame with all key columns.
        kf: KFold splitter (shared with training loop for consistency).
        train_raw: Optional raw training data used as the full-train source
            for test encoding. Falls back to ``train`` if None.

    Returns:
        Tuple of (train, test) with ``*_enc`` columns added.
    """
    logger.info("[te] Target encoding (12 keys, OOF)...")
    target = train["demand"]
    global_mean = float(target.mean())
    src = train_raw if train_raw is not None else train

    encode_keys: list[str | tuple[str, str]] = [
        "geohash",
        "geo_p4",
        "geo_p6",
        ("geohash", "time_slot"),
        ("geohash", "day"),
        ("geohash", "hour"),
        ("geo_p4", "time_slot"),
        ("geo_p4", "hour"),
        ("geo_p6", "time_slot"),
        ("day", "time_slot"),
        ("RoadType", "time_slot"),
        ("geohash", "is_peak"),
        ("Weather", "time_slot"),
        ("Weather", "hour"),
    ]

    for key in encode_keys:
        if isinstance(key, tuple):
            col_name = "_x_".join(key) + "_enc"
            cols = list(key)
            train["_key"] = (
                train[cols].fillna(-1).astype(str).agg("_".join, axis=1)
            )
            test["_key"] = (
                test[cols].fillna(-1).astype(str).agg("_".join, axis=1)
            )
            src["_key"] = (
                src[cols].fillna(-1).astype(str).agg("_".join, axis=1)
            )
        else:
            col_name = key + "_enc"
            train["_key"] = train[key].astype(str)
            test["_key"] = test[key].astype(str)
            src["_key"] = src[key].astype(str)

        # Check all required columns exist
        if isinstance(key, tuple):
            missing = [c for c in key if c not in train.columns]
        else:
            missing = [key] if key not in train.columns else []
        if missing:
            logger.warning(f"[te] Skipping {key} — missing columns: {missing}")
            continue

        train[col_name] = np.nan
        for _, (tr_idx, val_idx) in enumerate(kf.split(train)):
            mapping = train.iloc[tr_idx].groupby("_key")["demand"].mean()
            train.loc[val_idx, col_name] = train.loc[val_idx, "_key"].map(mapping)

        full_map = src.groupby("_key")["demand"].mean()
        test[col_name] = test["_key"].map(full_map)

        train[col_name] = train[col_name].fillna(global_mean)
        test[col_name] = test[col_name].fillna(global_mean)

    for df in [train, test, src]:
        if "_key" in df.columns:
            df.drop(columns=["_key"], inplace=True)

    logger.info(
        f"[te] Done — {len([k for k in encode_keys])} encoding keys applied"
    )
    return train, test
