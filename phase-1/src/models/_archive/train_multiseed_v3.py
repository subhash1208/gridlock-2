"""Multi-seed averaging for the GridSense-AI v3 feature pipeline.

ARCHIVED — superseded by src/models/train_pipeline.py (lgbm-v6-stacked).

Runs the same v3 feature engineering pipeline as train_main.py (deterministic,
executed once), then trains LightGBM 5-fold CV with 5 different seeds
[42, 49, 56, 63, 70].  The 5 test prediction arrays are averaged into a final
submission.

Run from the gridlock-2/ directory:
    python src/models/train_multiseed_v3.py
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
    D49_SAMPLE_WEIGHT,
    EARLY_STOPPING_PATIENCE,
    LGBM_PARAMS,
    N_FOLDS,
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

MODEL_TAG: str = "lgbm-v3-multiseed"
FEATURE_TAG: str = "d49-ratio-5seeds"
SUBMISSION_FILENAME: str = "submission_multiseed_v3.csv"
MODEL_SAVE_PATH: str = "models/lgbm_multiseed_models.pkl"
MULTI_SEEDS: list[int] = [42, 49, 56, 63, 70]


def set_all_seeds(seed: int) -> None:
    """Set seeds for Python, NumPy, and (if available) PyTorch.

    Args:
        seed: Integer seed value for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # noqa: PLC0415
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    logger.debug(f"All seeds set to {seed}")


def train_one_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Train LightGBM 5-fold CV for a single seed using v3 hyperparameters.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column.
        seed: Random seed for KFold and LGBM random_state.

    Returns:
        Tuple of (test_preds, oof_preds, cv_r2, models).
    """
    set_all_seeds(seed)
    params: dict[str, Any] = {**LGBM_PARAMS, "random_state": seed}
    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]
    sample_weights = np.where(train["day"] == 49, D49_SAMPLE_WEIGHT, 1.0)
    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_scores: list[float] = []
    models: list[lgb.LGBMRegressor] = []
    d49_mask = (train["day"] == 49).values
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X.iloc[tr_idx], y.iloc[tr_idx],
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
        d49_val = d49_mask[val_idx]
        elapsed = time.time() - t0
        if d49_val.sum() > 0:
            d49_r2 = r2_score(y.iloc[val_idx][d49_val], oof_preds[val_idx][d49_val])
            logger.info(
                f"    Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"D49-OOF: {max(0.0, 100.0 * d49_r2):.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"    Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
    cv_r2 = r2_score(y, oof_preds)
    logger.info(f"  ── Seed {seed} OOF: {max(0.0, 100.0 * cv_r2):.4f} ──")
    return test_preds, oof_preds, cv_r2, models


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the multi-seed averaged submission CSV with artifact metadata.

    Args:
        test_df: Test DataFrame containing the original Index column.
        predictions: Array of averaged demand predictions.
        config: Config dict with paths.submissions.
        cv_r2: Averaged OOF R² across all seeds.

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
        model_name="LightGBM-MultiSeed-v3",
    )
    logger.info(f"Submission saved → {submission_path} ({len(submission)} rows)")
    return submission_path


def main() -> None:
    """End-to-end multi-seed v3 pipeline (archived — use train_pipeline.py)."""
    t_start = time.time()
    config = load_config()
    train_raw, test_raw = load_raw_data(config)
    train, test, feature_cols, _ = build_v3_features(train_raw, test_raw)
    target: str = config["target"]
    y = train[target]
    d49_mask = (train["day"] == 49).values
    all_oof_preds: list[np.ndarray] = []
    all_test_preds: list[np.ndarray] = []
    all_models: list[dict[str, Any]] = []
    for seed in MULTI_SEEDS:
        test_preds, oof_preds, cv_r2, models = train_one_seed(
            train, test, feature_cols, target, seed
        )
        all_oof_preds.append(oof_preds)
        all_test_preds.append(test_preds)
        all_models.append({"seed": seed, "models": models})
    final_test_preds = np.mean(np.stack(all_test_preds, axis=0), axis=0)
    final_oof_preds = np.mean(np.stack(all_oof_preds, axis=0), axis=0)
    avg_r2 = float(r2_score(y, final_oof_preds))
    save_path = Path(MODEL_SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump({"seeds": MULTI_SEEDS, "seed_models": all_models, "feature_cols": feature_cols}, f)
    submission_path = save_submission(test, final_test_preds, config, avg_r2)
    logger.info(
        f"Done — avg OOF: {max(0.0, 100.0 * avg_r2):.4f} | "
        f"time: {(time.time() - t_start) / 60:.1f} min | "
        f"submission: {submission_path}"
    )


if __name__ == "__main__":
    main()
