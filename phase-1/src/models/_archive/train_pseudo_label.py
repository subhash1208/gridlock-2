"""Traffic demand prediction — pseudo-labeling pipeline (GridSense-AI v3).

Two-round training strategy that gives the feature pipeline access to Day-49
demand patterns it cannot see during normal training:

  Round 1 — Train on original 77,299 rows → predict all 41,778 test rows.
  Round 2 — Concatenate original train + pseudo-labeled test (119,077 rows),
             re-run the full v3 feature pipeline on the expanded dataset so
             that target encoding, aggregate stats, and D49/D48 ratios all
             absorb Day-49 signal, then retrain and produce the final
             submission.

Key design decisions:
  - ALL test rows are pseudo-labeled (no confidence threshold) — the Round-1
    model is already at R²≈0.91, so predictions are reliable enough.
  - Original rows: weight = 1.0 (verified labels); Day-49 original rows get the
    standard ×D49_SAMPLE_WEIGHT boost on top.
  - Pseudo-labeled rows: weight = PSEUDO_WEIGHT (default 0.5) — less confident
    than verified labels but still informative.
  - Feature pipeline is re-run from scratch in Round 2 with the expanded
    training set so all statistics (target encoding, aggregates, D49 ratios)
    incorporate the pseudo-labeled Day-49 demand values.
  - Hyperparameters are identical between rounds (imported from train_main).
  - Only one pseudo-labeling iteration — diminishing returns and error
    amplification risk make additional rounds counterproductive.

ARCHIVED — superseded by src/models/train_pipeline.py (lgbm-v6-stacked).

Run from the gridlock-2/ directory:
    python src/models/train_pseudo_label.py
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

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.data.preprocess import run_feature_pipeline
from src.models.train_main import (
    D49_SAMPLE_WEIGHT,
    EARLY_STOPPING_PATIENCE,
    LGBM_PARAMS,
    N_FOLDS,
    SEED,
)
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
MODEL_TAG: str = "lgbm-v3-pseudo"
FEATURE_TAG: str = "pseudo-labeled-119k"
SUBMISSION_FILENAME: str = "submission_pseudo_label.csv"
MODEL_SAVE_PATH: str = "models/lgbm_pseudo_models.pkl"

PSEUDO_WEIGHT: float = 0.5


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


def _run_cv(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    sample_weights: np.ndarray,
    round_label: str,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Run LightGBM 5-fold CV and return predictions + diagnostics.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column.
        sample_weights: Per-row sample weights aligned with train index.
        round_label: Human-readable label for log messages.

    Returns:
        Tuple of (test_preds, oof_preds, cv_r2, models).
    """
    logger.info(
        f"[{round_label}] Starting LightGBM {N_FOLDS}-fold CV | "
        f"train rows: {len(train):,} | features: {len(feature_cols)}"
    )
    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]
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
                f"  [{round_label}] Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | D49-OOF: {max(0.0, 100.0 * d49_r2):.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"  [{round_label}] Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
    cv_r2 = r2_score(y, oof_preds)
    logger.info(f"\n  ── [{round_label}] OOF Score: {max(0.0, 100.0 * cv_r2):.4f} ──")
    return test_preds, oof_preds, cv_r2, models


def run_round1(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, pd.DataFrame, pd.DataFrame, list[str]]:
    """Run Round 1: standard v3 pipeline on original training data.

    Args:
        train_raw: Original raw training DataFrame.
        test_raw: Raw test DataFrame.
        target: Name of the target column.

    Returns:
        Tuple of (test_preds_r1, oof_preds_r1, cv_r2_r1, train_r1, test_r1, feature_cols_r1).
    """
    train_r1, test_r1, feature_cols_r1 = run_feature_pipeline(
        train_raw, test_raw, n_folds=N_FOLDS, seed=SEED
    )
    sample_weights_r1 = np.where(train_r1["day"] == 49, D49_SAMPLE_WEIGHT, 1.0)
    test_preds_r1, oof_preds_r1, cv_r2_r1, _ = _run_cv(
        train_r1, test_r1, feature_cols_r1, target, sample_weights_r1, "Round 1"
    )
    return test_preds_r1, oof_preds_r1, cv_r2_r1, train_r1, test_r1, feature_cols_r1


def build_expanded_train_raw(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    test_preds_r1: np.ndarray,
) -> pd.DataFrame:
    """Concatenate original training data with pseudo-labeled test rows.

    Args:
        train_raw: Original raw training DataFrame.
        test_raw: Raw test DataFrame.
        test_preds_r1: Round-1 test predictions used as pseudo-labels.

    Returns:
        Expanded raw training DataFrame with demand column for every row.
    """
    pseudo_test = test_raw.copy()
    pseudo_test["demand"] = test_preds_r1
    expanded = pd.concat([train_raw, pseudo_test], ignore_index=True)
    logger.info(
        f"[Round 2] Expanded: {len(train_raw):,} + {len(pseudo_test):,} = {len(expanded):,} rows"
    )
    return expanded


def build_round2_sample_weights(
    expanded_train: pd.DataFrame,
    n_original: int,
) -> np.ndarray:
    """Compute per-row sample weights for Round 2 training.

    Args:
        expanded_train: Feature-engineered expanded training DataFrame.
        n_original: Number of original training rows.

    Returns:
        NumPy array of sample weights aligned with expanded_train rows.
    """
    n_total = len(expanded_train)
    is_pseudo = np.zeros(n_total, dtype=np.float64)
    is_pseudo[n_original:] = 1.0
    return np.where(
        is_pseudo == 1.0,
        PSEUDO_WEIGHT,
        np.where(expanded_train["day"].values == 49, D49_SAMPLE_WEIGHT, 1.0),
    )


def run_round2(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    test_preds_r1: np.ndarray,
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor], list[str]]:
    """Run Round 2: pseudo-labeled pipeline on expanded training data.

    Args:
        train_raw: Original raw training DataFrame.
        test_raw: Raw test DataFrame.
        test_preds_r1: Round-1 test predictions used as pseudo-labels.
        target: Name of the target column.

    Returns:
        Tuple of (test_preds_r2, oof_preds_r2, cv_r2_r2, models_r2, feature_cols_r2).
    """
    n_original = len(train_raw)
    expanded_train_raw = build_expanded_train_raw(train_raw, test_raw, test_preds_r1)
    train_r2, test_r2, feature_cols_r2 = run_feature_pipeline(
        expanded_train_raw, test_raw, n_folds=N_FOLDS, seed=SEED
    )
    sample_weights_r2 = build_round2_sample_weights(train_r2, n_original)
    test_preds_r2, oof_preds_r2, cv_r2_r2, models_r2 = _run_cv(
        train_r2, test_r2, feature_cols_r2, target, sample_weights_r2, "Round 2"
    )
    return test_preds_r2, oof_preds_r2, cv_r2_r2, models_r2, feature_cols_r2


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the pseudo-label submission CSV with artifact metadata.

    Args:
        test_df: Test DataFrame containing the original Index column.
        predictions: Array of Round-2 demand predictions.
        config: Config dict with paths.submissions.
        cv_r2: Round-2 OOF R² used for version tagging.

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
        model_name="LightGBM-PseudoLabel-v3",
    )
    logger.info(f"Submission saved → {submission_path} ({len(submission)} rows)")
    return submission_path


def main() -> None:
    """End-to-end pseudo-labeling pipeline (archived — use train_pipeline.py)."""
    t_start = time.time()
    config = load_config()
    set_all_seeds(SEED)
    train_raw, test_raw = load_raw_data(config)
    target: str = config["target"]
    test_preds_r1, _, cv_r2_r1, _, _, _ = run_round1(train_raw, test_raw, target)
    test_preds_r2, _, cv_r2_r2, models_r2, feature_cols_r2 = run_round2(
        train_raw, test_raw, test_preds_r1, target
    )
    save_path = Path(MODEL_SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump({"models": models_r2, "feature_cols": feature_cols_r2}, f)
    submission_path = save_submission(test_raw, test_preds_r2, config, cv_r2_r2)
    logger.info(
        f"Done — R1: {max(0.0, 100.0 * cv_r2_r1):.4f} | "
        f"R2: {max(0.0, 100.0 * cv_r2_r2):.4f} | "
        f"time: {(time.time() - t_start) / 60:.1f} min | "
        f"submission: {submission_path}"
    )


if __name__ == "__main__":
    main()
