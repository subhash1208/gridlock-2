"""Traffic demand prediction — residual training pipeline.

ARCHIVED — superseded by src/models/train_pipeline.py (lgbm-v6-stacked).

Trains LightGBM on the residual target:
    y_residual = demand - demand_d48

At inference time the Day-48 anchor is added back:
    final_pred = residual_pred + demand_d48

Run from the gridlock-2/ directory:
    python src/models/train_residual.py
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.models.train_main import (
    EARLY_STOPPING_PATIENCE,
    LGBM_PARAMS,
    N_FOLDS,
    SEED,
    D49_SAMPLE_WEIGHT,
    build_v3_features,
)
from src.utils.config import load_config
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_TAG: str = "lgbm-v4-residual"
FEATURE_TAG: str = "residual-target-100feat"
SUBMISSION_FILENAME: str = "submission_residual.csv"
MODEL_DIR: str = "models"


def train_and_predict_residual(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Train LightGBM on the residual target (demand - demand_d48).

    OOF and test predictions are reconstructed by adding demand_d48 back,
    then clipped to [0, 1].

    Args:
        train: Feature-engineered training DataFrame (must contain
            demand and demand_d48 columns).
        test: Feature-engineered test DataFrame (must contain demand_d48).
        feature_cols: Ordered list of feature column names.

    Returns:
        Tuple of (test_preds, oof_preds, cv_r2, models).
    """
    logger.info(f"[residual-train] Starting {N_FOLDS}-fold CV on residual target...")
    X = train[feature_cols]
    y_residual = train["demand"] - train["demand_d48"]
    y_true = train["demand"].values
    d48_train = train["demand_d48"].values
    X_test = test[feature_cols]
    d48_test = test["demand_d48"].values
    sample_weights = np.where(train["day"] == 49, D49_SAMPLE_WEIGHT, 1.0)
    oof_residual = np.zeros(len(train))
    test_residual = np.zeros(len(test))
    fold_scores: list[float] = []
    models: list[lgb.LGBMRegressor] = []
    d49_mask = (train["day"] == 49).values
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X.iloc[tr_idx], y_residual.iloc[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X.iloc[val_idx], y_residual.iloc[val_idx])],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_PATIENCE, verbose=False),
                lgb.log_evaluation(500),
            ],
        )
        models.append(model)
        oof_residual[val_idx] = model.predict(X.iloc[val_idx])
        test_residual += model.predict(X_test) / N_FOLDS
        oof_fold_demand = np.clip(oof_residual[val_idx] + d48_train[val_idx], 0.0, 1.0)
        fold_r2 = r2_score(y_true[val_idx], oof_fold_demand)
        fold_score = max(0.0, 100.0 * fold_r2)
        fold_scores.append(fold_score)
        d49_val = d49_mask[val_idx]
        elapsed = time.time() - t0
        if d49_val.sum() > 0:
            d49_r2 = r2_score(y_true[val_idx][d49_val], oof_fold_demand[d49_val])
            logger.info(
                f"  Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"D49-OOF: {max(0.0, 100.0 * d49_r2):.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"  Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
    oof_preds = np.clip(oof_residual + d48_train, 0.0, 1.0)
    test_preds = np.clip(test_residual + d48_test, 0.0, 1.0)
    cv_r2 = r2_score(y_true, oof_preds)
    logger.info(f"\n  ── OOF Score: {max(0.0, 100.0 * cv_r2):.4f} ──")
    return test_preds, oof_preds, cv_r2, models


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the submission CSV in the format expected by HackerEarth.

    Args:
        test_df: Test DataFrame containing the original Index column.
        predictions: Array of predicted demand values.
        config: Config dict with paths.submissions.
        cv_r2: Local out-of-fold R² used for version tagging.

    Returns:
        Path to the saved submission CSV file.
    """
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)
    submission_path, metadata_path, _ = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        cv_r2=cv_r2,
    )
    submission = pd.DataFrame({"Index": test_df["Index"].values, "demand": predictions})
    submission.to_csv(submission_path, index=False)
    write_submission_metadata(
        metadata_path,
        csv_path=submission_path,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        cv_r2=cv_r2,
        config=config,
        row_count=len(submission),
        model_name="LightGBM-Residual",
    )
    logger.info(f"Submission saved → {submission_path} ({len(submission)} rows)")
    return submission_path


def main() -> None:
    """End-to-end residual pipeline (archived — use train_pipeline.py)."""
    t_start = time.time()
    config = load_config()
    random.seed(SEED)
    np.random.seed(SEED)
    train_raw, test_raw = load_raw_data(config)
    train, test, feature_cols, _ = build_v3_features(train_raw, test_raw)
    test_preds, oof_preds, cv_r2, models = train_and_predict_residual(
        train, test, feature_cols
    )
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = Path(MODEL_DIR) / "lgbm_residual_models.pkl"
    with open(save_path, "wb") as f:
        pickle.dump({"models": models, "feature_cols": feature_cols, "oof_score": cv_r2}, f)
    submission_path = save_submission(test, test_preds, config, cv_r2)
    logger.info(
        f"Done — OOF: {max(0.0, 100.0 * cv_r2):.4f} | "
        f"time: {(time.time() - t_start) / 60:.1f} min | "
        f"submission: {submission_path}"
    )


if __name__ == "__main__":
    main()
