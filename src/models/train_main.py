"""Traffic demand prediction — main training pipeline (GridSense-AI v3).

LightGBM with Day-49 ratio features, neighbour slot lags, OOF target
encoding (12 keys), aggregate statistics, and categorical encoding.
Implements the GridSense-AI v3 approach that scored 91.86 on the leaderboard.

Key techniques:
  - Day-49 ratio features: per-geohash drift factor from Day 48 → Day 49
  - Neighbour slot lags from Day 48 (±1 slot, ±4 slots, rolling-3 mean)
  - Day 48 self-leakage prevention: demand_d48 set to NaN for Day 48 rows
  - 12 OOF target-encoded interaction features (simple mean, no Bayesian)
  - Aggregate demand statistics at multiple spatial/temporal granularities
  - Day-49 sample weighting (×2.0) to align with test-day distribution
  - Day-49-only OOF reporting as honest leaderboard proxy

Pipeline order (matching v3 exactly):
  load → temporal+geo → fill_missing → lag+neighbours → d49_ratio
  → target_encoding → aggregate_stats → encode_categoricals → train

Run from the gridlock-2/ directory:
    python src/models/train_main.py
"""

import logging
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.features.aggregates import add_aggregate_stats
from src.features.categoricals import encode_categoricals
from src.features.d49_ratio import add_d49_features
from src.features.geo import add_geo_features
from src.features.interactions import add_interaction_features
from src.features.lag import add_lag_features
from src.features.missing import fill_missing
from src.features.target_encoding import add_target_encoding
from src.features.temporal import add_temporal_features
from src.utils.config import load_config
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — GridSense-AI v3 exact config
# ---------------------------------------------------------------------------
MODEL_TAG: str = "lgbm-v3"
FEATURE_TAG: str = "d49-ratio-neighbor-lags-interactions"
SUBMISSION_FILENAME: str = "submission_main.csv"
MODEL_DIR: str = "models"

# GridSense-AI v3 conservative LightGBM hyperparameters (exact match)
LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 5000,
    "learning_rate": 0.02,
    "num_leaves": 255,
    "max_depth": -1,
    "min_child_samples": 15,
    "subsample": 0.75,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.05,
    "reg_lambda": 0.1,
    "min_split_gain": 0.01,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

EARLY_STOPPING_PATIENCE: int = 300
N_FOLDS: int = 5
SEED: int = 42
D49_SAMPLE_WEIGHT: float = 2.0


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------

def build_v3_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, LabelEncoder]]:
    """Run the full GridSense-AI v3 feature engineering pipeline.

    Pipeline order (exact v3 match):
        1. Temporal features (string-split parsing)
        2. Geo features (prefix strings + lat/lon)
        3. Fill missing (RoadType, Weather, Temperature)
        4. Lag + neighbour features (demand_d48, ±1/±4 slots, roll3, prev)
        5. Day-49 ratio features (drift factor, corrected predictor)
        6. Target encoding (12 keys, OOF simple mean)
        7. Aggregate statistics (7 grouping keys + derived ratios)
        8. Encode categoricals (label-encode with combined vocab)

    Args:
        train_raw: Raw training DataFrame from load_raw_data.
        test_raw: Raw test DataFrame from load_raw_data.

    Returns:
        Tuple of:
            - train: Feature-engineered training DataFrame
            - test: Feature-engineered test DataFrame
            - feature_cols: Ordered list of feature column names for training
            - encoders: Dict of fitted LabelEncoders keyed by column name
    """
    # Work on copies; keep train_raw pristine as the statistics source
    train = train_raw.copy().reset_index(drop=True)
    test = test_raw.copy().reset_index(drop=True)

    logger.info("[pipeline] Step 1: Temporal features...")
    for df in [train_raw, train, test]:
        add_temporal_features(df)

    logger.info("[pipeline] Step 2: Geo features...")
    for df in [train_raw, train, test]:
        add_geo_features(df)

    logger.info("[pipeline] Step 3: Fill missing values...")
    train, test = fill_missing(train, test, train_raw=train_raw)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    logger.info("[pipeline] Step 4: Lag + neighbour features...")
    train, test = add_lag_features(train_raw, train, test)

    logger.info("[pipeline] Step 5: Day-49 ratio features...")
    train, test = add_d49_features(train_raw, train, test)

    logger.info("[pipeline] Step 6: Target encoding (14 keys)...")
    train, test = add_target_encoding(train, test, kf, train_raw=train_raw)

    logger.info("[pipeline] Step 7: Aggregate statistics...")
    train, test = add_aggregate_stats(train, test)

    logger.info("[pipeline] Step 7b: Interaction features...")
    train, test = add_interaction_features(train, test)

    logger.info("[pipeline] Step 8: Encode categoricals...")
    train, test, encoders = encode_categoricals(train, test)

    # Build feature column list — drop non-feature columns.
    # v3 drops 'hour' and 'minute' from the feature list (raw values
    # are redundant given sin_hour/cos_hour and time_slot).
    drop_cols = {
        "Index", "demand", "timestamp", "hour", "minute",
        "_key", "_gh5", "_gh4", "_geo_p4_str",
    }
    feature_cols = [
        c for c in train.columns
        if c not in drop_cols and not c.startswith("_")
    ]

    # Verify test has all feature columns
    missing_in_test = [c for c in feature_cols if c not in test.columns]
    if missing_in_test:
        logger.warning(
            f"[pipeline] Feature columns missing in test, dropping: "
            f"{missing_in_test}"
        )
        feature_cols = [c for c in feature_cols if c in test.columns]

    logger.info(
        f"[pipeline] Complete — {len(feature_cols)} features | "
        f"train: {train.shape}, test: {test.shape}"
    )
    logger.info(f"[pipeline] Feature list: {feature_cols}")

    return train, test, feature_cols, encoders


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_and_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Train LightGBM with 5-fold CV using GridSense-AI v3 hyperparameters.

    Key v3 differences vs v2:
        - Day-49 rows get sample_weight=2.0 (aligns with test-day distribution)
        - Early stopping patience = 300 (more patient than v2's 200)
        - Per-fold Day-49-only OOF score logged as honest LB proxy

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column (``'demand'``).

    Returns:
        Tuple of:
            - test_preds: Averaged test predictions across all folds (shape N,).
            - oof_preds: OOF predictions on training set (shape M,).
            - cv_r2: Overall out-of-fold R² score.
            - models: List of fitted LGBMRegressor objects (one per fold).
    """
    logger.info(f"[train] Starting LightGBM {N_FOLDS}-fold CV...")
    logger.info(f"[train] Features: {len(feature_cols)}")
    logger.info(f"[train] Feature list sample: {feature_cols[:10]} ...")

    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]

    # Day-49 rows weighted ×2.0 — same day as test, more relevant
    sample_weights = np.where(train["day"] == 49, D49_SAMPLE_WEIGHT, 1.0)

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_scores: list[float] = []
    models: list[lgb.LGBMRegressor] = []
    d49_mask = (train["day"] == 49).values

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_PATIENCE, verbose=False),
                lgb.log_evaluation(500),
            ],
        )
        models.append(model)

        oof_preds[val_idx] = model.predict(X.iloc[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS

        fold_r2 = r2_score(y.iloc[val_idx], oof_preds[val_idx])
        fold_score = max(0.0, 100.0 * fold_r2)
        fold_scores.append(fold_score)

        # Day-49-only OOF — honest proxy for online leaderboard score
        d49_val = d49_mask[val_idx]
        elapsed = time.time() - t0
        if d49_val.sum() > 0:
            d49_r2 = r2_score(
                y.iloc[val_idx][d49_val], oof_preds[val_idx][d49_val]
            )
            d49_score = max(0.0, 100.0 * d49_r2)
            logger.info(
                f"  Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"D49-OOF: {d49_score:.2f} | "
                f"Trees: {model.best_iteration_} | "
                f"Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"  Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )

    cv_r2 = r2_score(y, oof_preds)
    competition_score = max(0.0, 100.0 * cv_r2)

    logger.info(f"\n  ── OOF Score (all data):  {competition_score:.4f} ──")
    if d49_mask.sum() > 0:
        d49_oof_r2 = r2_score(y[d49_mask], oof_preds[d49_mask])
        d49_oof_score = max(0.0, 100.0 * d49_oof_r2)
        logger.info(
            f"  ── OOF Score (Day 49):    {d49_oof_score:.4f}"
            f"  ← best proxy for online score ──"
        )
    logger.info(
        f"  ── Fold Scores: {[f'{s:.2f}' for s in fold_scores]} ──"
    )

    return test_preds, oof_preds, cv_r2, models


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------

def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the submission CSV in the format expected by HackerEarth.

    Raw predictions go directly to submission (no calibration applied).
    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of raw predicted demand values (same length as test_df).
        config: Config dict with ``paths.submissions``.
        cv_r2: Local out-of-fold R² used for version tagging in metadata.

    Returns:
        Path to the saved submission CSV file.
    """
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    submission_path, metadata_path, timestamp_tag = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        cv_r2=cv_r2,
    )

    submission = pd.DataFrame(
        {
            "Index": test_df["Index"].values,
            "demand": predictions,
        }
    )

    submission.to_csv(submission_path, index=False)
    write_submission_metadata(
        metadata_path,
        csv_path=submission_path,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        cv_r2=cv_r2,
        config=config,
        row_count=len(submission),
        model_name="LightGBM",
    )

    logger.info(
        f"Submission saved → {submission_path} "
        f"({len(submission)} rows, columns: {list(submission.columns)})"
    )
    logger.info(
        f"Metadata saved → {metadata_path} "
        f"(model={MODEL_TAG}, feature_tag={FEATURE_TAG}, ts={timestamp_tag})"
    )
    return submission_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """End-to-end pipeline: load → engineer features → train → save → submit."""
    t_start = time.time()

    # 1. Config
    config = load_config()
    logger.info(
        f"Config loaded — seed={config['seed']}, n_folds={config['n_folds']}"
    )

    # 2. Seed everything for reproducibility
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass  # PyTorch not required for tabular training
    logger.info(f"Seeds set to {SEED}")

    logger.info("=" * 60)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Traffic Demand Prediction v3")
    logger.info("=" * 60)

    # 3. Raw data
    logger.info("Loading raw data...")
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"Train: {train_raw.shape} "
        f"(Day 48: {(train_raw['day'] == 48).sum()} rows, "
        f"Day 49: {(train_raw['day'] == 49).sum()} rows) | "
        f"Test: {test_raw.shape}"
    )

    # 4. v3 feature engineering pipeline
    logger.info("Running GridSense-AI v3 feature engineering pipeline...")
    train, test, feature_cols, _encoders = build_v3_features(train_raw, test_raw)
    logger.info(
        f"Feature engineering complete — {len(feature_cols)} features"
    )

    # 5. Train + CV
    target: str = config["target"]
    logger.info(
        f"Starting LightGBM {N_FOLDS}-fold CV "
        f"(num_leaves={LGBM_PARAMS['num_leaves']}, "
        f"max_depth={LGBM_PARAMS['max_depth']}, "
        f"reg_lambda={LGBM_PARAMS['reg_lambda']}, "
        f"patience={EARLY_STOPPING_PATIENCE}, "
        f"n_estimators={LGBM_PARAMS['n_estimators']}, "
        f"d49_weight={D49_SAMPLE_WEIGHT})..."
    )
    test_preds, oof_preds, cv_r2, models = train_and_predict(
        train, test, feature_cols, target
    )

    # 6. Save models to disk
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = Path(MODEL_DIR) / "lgbm_models.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(
            {
                "models": models,
                "feature_cols": feature_cols,
                "oof_score": cv_r2,
                "model_tag": MODEL_TAG,
                "feature_tag": FEATURE_TAG,
            },
            f,
        )
    logger.info(f"Models saved → {save_path}")

    # 7. Save submission
    submission_path = save_submission(test, test_preds, config, cv_r2)

    # 8. Final summary
    competition_score = max(0.0, 100.0 * cv_r2)
    total_time = time.time() - t_start
    logger.info("=" * 60)
    logger.info(f"  Model              : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Features used      : {len(feature_cols)}")
    logger.info(f"  CV R²              : {cv_r2:.6f}")
    logger.info(f"  Competition score  : {competition_score:.4f}")
    logger.info(f"  Models saved       : {save_path}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
