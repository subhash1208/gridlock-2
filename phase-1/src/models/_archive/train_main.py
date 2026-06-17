"""Traffic demand prediction — slim training script (lgbm-v5).

Loads pre-processed features from data/processed/ (produced by
src/data/preprocess.py) and trains LightGBM with 5-fold CV.

Run from the gridlock-2/ directory:
    python src/models/train_main.py
"""

import logging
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
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.model_registry import RUNS_DIR, register_run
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
MODEL_TAG: str = "lgbm-v5"
FEATURE_TAG: str = "v5-83feat"
SUBMISSION_FILENAME: str = "submission_main.csv"
MODEL_DIR: str = "models"

# LightGBM hyperparameters (conservative, same as v3)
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
# Data loading
# ---------------------------------------------------------------------------

def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load pre-processed train and test data from data/processed/.

    Expects files created by src/data/preprocess.py:
        - data/processed/train_processed.parquet
        - data/processed/test_processed.parquet
        - data/processed/feature_cols.json

    Returns:
        Tuple of (train_df, test_df, feature_cols).

    Raises:
        FileNotFoundError: If processed files don't exist. Run preprocess.py first.
    """
    import json

    processed_dir = PROJECT_ROOT / "data" / "processed"
    train_path = processed_dir / "train_processed.parquet"
    test_path = processed_dir / "test_processed.parquet"
    cols_path = processed_dir / "feature_cols.json"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {train_path}. "
            "Run `python src/data/preprocess.py` first."
        )

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    with open(cols_path, "r") as f:
        feature_cols = json.load(f)

    logger.info(
        f"Loaded processed data — train: {train.shape}, test: {test.shape}, "
        f"features: {len(feature_cols)}"
    )
    return train, test, feature_cols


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

    oof_preds = np.clip(oof_preds, 0.0, 1.0)
    test_preds = np.clip(test_preds, 0.0, 1.0)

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
    """Load pre-processed data, train LightGBM, and save submission."""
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
    logger.info("  GRIDLOCK HACKATHON 2.0 — Traffic Demand Prediction v5")
    logger.info("=" * 60)

    # 3. Load pre-processed data (no feature engineering here)
    logger.info("Loading pre-processed data from data/processed/...")
    train, test, feature_cols = load_processed_data()

    # 4. Train + CV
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

    # 5. Save models in native LightGBM format (cross-version safe)
    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{MODEL_TAG}__{timestamp_tag}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    for i, model in enumerate(models):
        model.booster_.save_model(str(run_dir / f"fold_{i}.txt"))

    # Save feature columns alongside model
    import json as _json
    (run_dir / "feature_cols.json").write_text(
        _json.dumps(feature_cols, indent=2), encoding="utf-8"
    )
    logger.info(f"Models saved → {run_dir} ({len(models)} folds)")

    # 6. Save submission
    submission_path = save_submission(test, test_preds, config, cv_r2)

    # 7. Register in model registry
    d49_mask = (train["day"] == 49).values
    d49_score: float | None = None
    if d49_mask.sum() > 0:
        from sklearn.metrics import r2_score as _r2
        d49_score = max(0.0, 100.0 * _r2(train.loc[d49_mask, "demand"], oof_preds[d49_mask]))

    register_run(
        run_id=run_id,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        competition_score=max(0.0, 100.0 * cv_r2),
        d49_score=d49_score,
        feature_count=len(feature_cols),
        train_rows=len(train),
        submission_csv=str(submission_path.name),
        notes="",
    )

    # 8. Final summary
    competition_score = max(0.0, 100.0 * cv_r2)
    total_time = time.time() - t_start
    logger.info("=" * 60)
    logger.info(f"  Model              : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Features used      : {len(feature_cols)}")
    logger.info(f"  CV R²              : {cv_r2:.6f}")
    logger.info(f"  Competition score  : {competition_score:.4f}")
    logger.info(f"  Models saved       : {run_dir}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
