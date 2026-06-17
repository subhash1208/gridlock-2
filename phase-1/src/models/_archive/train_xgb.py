"""XGBoost training script for Flipkart Gridlock 2.0.

Trains a 5-fold cross-validated XGBoost model using the same feature
engineering pipeline as train_lgbm.py and saves a submission CSV to
submissions/submission_xgb.csv.

Run from the gridlock-2/ directory:
    python src/models/train_xgb.py
"""

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.features.lag_features import LAG_COL, build_features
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
# Constants
# ---------------------------------------------------------------------------
SUBMISSION_FILENAME: str = "submission_xgb.csv"


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

def get_feature_columns(config: dict[str, Any]) -> list[str]:
    """Build the ordered list of feature columns used for training/inference.

    Mirrors the feature set used in train_lgbm.py for ensemble compatibility.

    Args:
        config: Config dict with ``features`` sub-keys.

    Returns:
        List of column names in a stable order.
    """
    cat_cols: list[str] = config["features"]["categorical"]
    num_cols: list[str] = config["features"]["numerical"]

    # Golden lag feature + cyclical time encodings + categorical + numerical
    feature_cols: list[str] = (
        [LAG_COL]
        + ["hour_sin", "hour_cos", "minute_sin", "minute_cos"]
        + cat_cols
        + num_cols
    )
    return feature_cols


# ---------------------------------------------------------------------------
# XGBoost helpers
# ---------------------------------------------------------------------------

def build_xgb_params(config: dict[str, Any]) -> dict[str, Any]:
    """Extract XGBoost hyperparameters from config.

    Args:
        config: Config dict with an ``xgboost`` sub-key.

    Returns:
        Dictionary of XGBRegressor init parameters (excludes n_estimators and
        early_stopping_rounds which are handled separately).
    """
    xgb_cfg: dict[str, Any] = config["xgboost"]
    params: dict[str, Any] = {
        "learning_rate": xgb_cfg["learning_rate"],
        "max_depth": xgb_cfg["max_depth"],
        "subsample": xgb_cfg["subsample"],
        "colsample_bytree": xgb_cfg["colsample_bytree"],
        "reg_alpha": xgb_cfg["reg_alpha"],
        "reg_lambda": xgb_cfg["reg_lambda"],
        "verbosity": xgb_cfg["verbosity"],
        "tree_method": "hist",  # fast histogram-based algorithm
        "random_state": config["seed"],
        "n_jobs": -1,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
    }
    return params


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> tuple[np.ndarray, float]:
    """Train XGBoost with K-fold CV and generate test predictions.

    Uses out-of-fold (OOF) predictions to compute the CV R² score, then
    averages test predictions across all folds.

    Args:
        train_df: Feature-engineered training DataFrame (must contain
            ``feature_cols`` and the target column from config).
        test_df: Feature-engineered test DataFrame (must contain
            ``feature_cols``).
        feature_cols: Ordered list of feature column names.
        config: Config dict with seed, n_folds, target, and xgboost params.

    Returns:
        Tuple of:
            - test_preds: numpy array of averaged test predictions (shape N,).
            - cv_r2: Out-of-fold R² score across all folds.
    """
    target: str = config["target"]
    n_folds: int = config["n_folds"]
    seed: int = config["seed"]
    xgb_cfg: dict[str, Any] = config["xgboost"]

    X = train_df[feature_cols].values
    y = train_df[target].values
    X_test = test_df[feature_cols].values

    oof_preds = np.zeros(len(train_df))
    test_preds = np.zeros(len(test_df))

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    params = build_xgb_params(config)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = XGBRegressor(
            n_estimators=xgb_cfg["n_estimators"],
            early_stopping_rounds=xgb_cfg["early_stopping_rounds"],
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds

        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"Fold {fold_idx}/{n_folds} — "
            f"best iteration: {model.best_iteration}, "
            f"val R²: {fold_r2:.6f}"
        )

        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    competition_score = max(0.0, 100.0 * cv_r2)
    logger.info(f"OOF CV R²: {cv_r2:.6f}")
    logger.info(f"Competition score (max(0, 100 * R²)): {competition_score:.4f}")

    return test_preds, cv_r2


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

    The output has exactly two columns: ``Index`` and ``demand``, with one
    row per test sample.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of predicted demand values (same length as test_df).
        config: Config dict with paths.submissions.
        cv_r2: Local out-of-fold R² used for version tagging.

    Returns:
        Path to the saved submission file.
    """
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    submission_path, metadata_path, timestamp_tag = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag="xgboost",
        feature_tag="lag-only",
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
        model_tag="xgboost",
        feature_tag="lag-only",
        cv_r2=cv_r2,
        config=config,
        row_count=len(submission),
    )
    logger.info(
        f"Submission saved → {submission_path} "
        f"({len(submission)} rows, columns: {list(submission.columns)})"
    )
    logger.info(
        f"Submission metadata saved → {metadata_path} "
        f"(feature_tag=lag-only, timestamp={timestamp_tag})"
    )
    return submission_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """End-to-end pipeline: load → engineer features → train → submit."""
    # 1. Config
    config = load_config()
    logger.info(f"Config loaded — seed={config['seed']}, n_folds={config['n_folds']}")

    # 2. Raw data
    logger.info("Loading raw data...")
    train_df, test_df = load_raw_data(config)
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    # 3. Feature engineering
    logger.info("Running feature engineering pipeline...")
    train_df, test_df = build_features(train_df, test_df, config)

    # 4. Feature columns
    feature_cols = get_feature_columns(config)
    # Drop any feature columns that don't exist (graceful degradation)
    available = [c for c in feature_cols if c in train_df.columns and c in test_df.columns]
    missing_cols = set(feature_cols) - set(available)
    if missing_cols:
        logger.warning(f"Feature columns not found, skipping: {missing_cols}")
    feature_cols = available
    logger.info(f"Using {len(feature_cols)} features: {feature_cols}")

    # 5. Train + CV
    logger.info("Starting XGBoost 5-fold cross-validation training...")
    test_preds, cv_r2 = train_and_predict(train_df, test_df, feature_cols, config)

    # 6. Save submission
    submission_path = save_submission(test_df, test_preds, config, cv_r2)

    # 7. Final summary
    competition_score = max(0.0, 100.0 * cv_r2)
    logger.info("=" * 60)
    logger.info(f"  CV R²              : {cv_r2:.6f}")
    logger.info(f"  Competition score  : {competition_score:.4f}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
