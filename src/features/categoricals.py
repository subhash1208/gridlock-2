"""Categorical encoding for traffic demand prediction.

Label-encodes categorical columns using combined train+test vocabulary,
matching the GridSense-AI v3 encode_categoricals step.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def encode_categoricals(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns using combined train+test vocabulary.

    Fits on the union of train and test values so no unseen categories appear
    at inference time. Matches the GridSense-AI v3 encode_categoricals step.

    Columns encoded:
        geohash, geo_p3, geo_p4, geo_p5, geo_p6,
        RoadType, Weather, LargeVehicles, Landmarks

    Args:
        train: Training DataFrame.
        test: Test DataFrame.

    Returns:
        Tuple of (encoded_train, encoded_test, encoders_dict).
    """
    cat_cols = [
        "geohash", "geo_p3", "geo_p4", "geo_p5", "geo_p6",
        "RoadType", "Weather", "LargeVehicles", "Landmarks",
    ]
    cat_cols = [c for c in cat_cols if c in train.columns]
    encoders: dict[str, LabelEncoder] = {}

    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat(
            [train[col].astype(str), test[col].astype(str)]
        )
        le.fit(combined)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))
        encoders[col] = le

    logger.info(f"[enc] Label-encoded {len(cat_cols)} categorical columns")
    return train, test, encoders
