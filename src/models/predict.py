"""Load saved ensemble models and generate predictions without retraining.

Loads the 5-fold LightGBM + XGBoost + CatBoost models from a saved run
directory, loads pre-processed test features, and produces a blended
submission CSV.

Usage (from gridlock-2/):
    python src/models/predict.py
    python src/models/predict.py --run-id ensemble-v7__20260605_092323
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from src.data.load_data import load_raw_data
from src.data.preprocess import run_feature_pipeline
from src.utils.config import load_config
from src.utils.training import load_processed_data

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
MODELS_DIR: Path = PROJECT_ROOT / "models" / "runs"
N_FOLDS: int = 5
BLEND_WEIGHTS: tuple[float, float, float] = (0.0, 0.50, 0.50)  # LGB, XGB, CB


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def find_latest_run() -> str:
    """Find the most recent run directory by name (timestamp-sorted).

    Returns:
        Run ID string (directory name under models/runs/).

    Raises:
        FileNotFoundError: If no run directories exist.
    """
    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Models directory not found: {MODELS_DIR}")

    runs = sorted(
        [d.name for d in MODELS_DIR.iterdir() if d.is_dir()],
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError(
            f"No saved runs found in {MODELS_DIR}. "
            "Run `python src/models/train_main.py` first."
        )
    return runs[0]


def load_ensemble(run_id: str) -> tuple[list, list, list, list[str]]:
    """Load all fold models from a saved run directory.

    Args:
        run_id: Name of the run directory (e.g. 'ensemble-v7__20260605_092323').

    Returns:
        Tuple of (lgb_models, xgb_models, cb_models, feature_cols).

    Raises:
        FileNotFoundError: If run directory or model files don't exist.
    """
    run_dir = MODELS_DIR / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # Load feature columns
    feat_path = run_dir / "feature_cols.json"
    with feat_path.open("r", encoding="utf-8") as f:
        feature_cols: list[str] = json.load(f)

    # Load LightGBM models
    lgb_models = []
    for i in range(N_FOLDS):
        path = run_dir / f"lgb_fold_{i}.txt"
        if path.exists():
            lgb_models.append(lgb.Booster(model_file=str(path)))
    logger.info(f"[load] LightGBM: {len(lgb_models)} folds loaded")

    # Load XGBoost models
    xgb_models = []
    for i in range(N_FOLDS):
        path = run_dir / f"xgb_fold_{i}.json"
        if path.exists():
            model = xgb.XGBRegressor()
            model.load_model(str(path))
            xgb_models.append(model)
    logger.info(f"[load] XGBoost:  {len(xgb_models)} folds loaded")

    # Load CatBoost models
    cb_models = []
    for i in range(N_FOLDS):
        path = run_dir / f"cb_fold_{i}.cbm"
        if path.exists():
            model = CatBoostRegressor()
            model.load_model(str(path))
            cb_models.append(model)
    logger.info(f"[load] CatBoost: {len(cb_models)} folds loaded")

    logger.info(f"[load] Features: {len(feature_cols)} columns from {feat_path.name}")
    return lgb_models, xgb_models, cb_models, feature_cols


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_ensemble(
    lgb_models: list,
    xgb_models: list,
    cb_models: list,
    X: np.ndarray,
    blend_weights: tuple[float, float, float] = BLEND_WEIGHTS,
) -> np.ndarray:
    """Generate blended predictions from all fold models.

    Averages predictions across folds within each algorithm, then applies
    blend weights across algorithms.

    Args:
        lgb_models: List of loaded LightGBM Booster models.
        xgb_models: List of loaded XGBRegressor models.
        cb_models: List of loaded CatBoostRegressor models.
        X: Feature matrix (numpy array, shape [n_samples, n_features]).
        blend_weights: (w_lgb, w_xgb, w_cb) weights summing to 1.0.

    Returns:
        Blended prediction array clipped to [0, 1].
    """
    w_lgb, w_xgb, w_cb = blend_weights

    # LightGBM predictions (averaged across folds)
    lgb_pred = np.zeros(len(X))
    if lgb_models and w_lgb > 0:
        for model in lgb_models:
            lgb_pred += model.predict(X) / len(lgb_models)

    # XGBoost predictions (averaged across folds)
    xgb_pred = np.zeros(len(X))
    if xgb_models and w_xgb > 0:
        for model in xgb_models:
            xgb_pred += model.predict(X) / len(xgb_models)

    # CatBoost predictions (averaged across folds)
    cb_pred = np.zeros(len(X))
    if cb_models and w_cb > 0:
        for model in cb_models:
            cb_pred += model.predict(X) / len(cb_models)

    blended = w_lgb * lgb_pred + w_xgb * xgb_pred + w_cb * cb_pred
    return np.clip(blended, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Load saved models, run feature pipeline, predict, and save submission."""
    parser = argparse.ArgumentParser(
        description="Generate predictions from saved ensemble models",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Specific run ID to load (default: latest run)",
    )
    args = parser.parse_args()

    t_start = time.time()

    # Resolve run ID
    run_id = args.run_id or find_latest_run()
    logger.info(f"Using run: {run_id}")

    # Load models
    lgb_models, xgb_models, cb_models, feature_cols = load_ensemble(run_id)

    # Load processed test data (already has features)
    logger.info("Loading processed data...")
    _train, test, _feat_cols = load_processed_data()

    # Verify feature alignment
    missing = [c for c in feature_cols if c not in test.columns]
    if missing:
        logger.warning(f"Missing {len(missing)} features in test: {missing[:5]}...")

    # Predict
    logger.info("Generating ensemble predictions...")
    X_test = test[feature_cols].values
    predictions = predict_ensemble(lgb_models, xgb_models, cb_models, X_test)
    logger.info(
        f"Predictions — mean={predictions.mean():.5f}, "
        f"std={predictions.std():.5f}, "
        f"min={predictions.min():.5f}, max={predictions.max():.5f}"
    )

    # Save submission
    config = load_config()
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    out_path = submissions_dir / f"submission_predict__{run_id}.csv"
    submission = pd.DataFrame({
        "Index": test["Index"].values if "Index" in test.columns else range(len(test)),
        "demand": predictions,
    })
    submission.to_csv(out_path, index=False)

    elapsed = time.time() - t_start
    logger.info(f"Submission saved → {out_path} ({len(submission)} rows)")
    logger.info(f"Total inference time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
