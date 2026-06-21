"""Standalone training script — trains the LightGBM violation prediction model.

Run from the Gridlock-2/ directory:
    python scripts/train_prediction.py

Produces: models/prediction_model.pkl
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import get_violations_df  # noqa: E402
from src.ml.prediction import (  # noqa: E402
    MODEL_PATH,
    build_prediction_features,
    save_model,
    train_predictor,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Train the optimized LightGBM prediction model and save to pickle."""
    logger.info("=" * 60)
    logger.info("TRAINING VIOLATION PREDICTION MODEL (Optimized LightGBM)")
    logger.info("=" * 60)

    start = time.time()

    # Load data
    logger.info("Loading violations data...")
    df = get_violations_df()
    logger.info("Loaded %d records", len(df))

    # Build features
    logger.info("Building features (temporal lags, rolling stats, cyclical encoding)...")
    features, target = build_prediction_features(df)
    logger.info("Features: %d samples × %d columns", features.shape[0], features.shape[1])

    # Train with multi-seed averaging
    logger.info("Training with Optuna-tuned params + 3-seed averaging...")
    models, metrics = train_predictor(features, target)

    logger.info("-" * 40)
    logger.info("RESULTS:")
    logger.info("  RMSE:             %.3f", metrics["rmse"])
    logger.info("  R²:               %.4f", metrics["r2"])
    logger.info("  Validation size:  %d", metrics["validation_samples"])
    logger.info("  Seeds:            %d", metrics["n_seeds"])
    logger.info("  Best iterations:  %s", metrics["best_iterations"])
    logger.info("  Features:         %d", metrics["n_features"])
    logger.info("-" * 40)

    # Build zone stats for prediction grid
    logger.info("Building zone stats for inference...")
    zones = sorted(df["police_station"].unique())
    zone_map = {z: i for i, z in enumerate(zones)}
    zone_totals = df.groupby("police_station")["id"].count().to_dict()

    import pandas as pd
    import numpy as np

    df_work = df.copy()
    df_work["date"] = pd.to_datetime(df_work["created_datetime"]).dt.date

    hourly_agg = (
        df_work.groupby(["police_station", "date", "hour"])["id"]
        .count()
        .reset_index(name="count")
    )
    hourly_stats = (
        hourly_agg.groupby(["police_station", "hour"])["count"]
        .agg(["mean", "std"])
        .reset_index()
    )
    hourly_stats.columns = ["police_station", "hour", "zone_hourly_mean", "zone_hourly_std"]
    hourly_stats["zone_hourly_std"] = hourly_stats["zone_hourly_std"].fillna(0)
    hourly_stats["zone"] = hourly_stats["police_station"]
    hourly_stats["zone_encoded"] = hourly_stats["police_station"].map(zone_map)
    hourly_stats["zone_total_violations"] = hourly_stats["police_station"].map(zone_totals)

    # Save
    save_model(models, metrics, hourly_stats, MODEL_PATH)

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("DONE — Model saved to %s (%.1f seconds)", MODEL_PATH, elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
