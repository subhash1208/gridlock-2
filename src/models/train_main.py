"""Multi-algorithm ensemble: LightGBM + XGBoost + CatBoost blend.

All three models train on the SAME 89 features. Diversity comes from
algorithm differences (ordered boosting vs leaf-wise vs depth-wise), not
feature disjointness. Blend weights are hardcoded from the Kaggle 200-trial
Optuna sweep: LGB=0.00, XGB=0.50, CB=0.50.

Pipeline:
  1. Load processed data from data/processed/
  2. Load optimized params from src/configs/optimized_params.json
  3. Train LightGBM, XGBoost, CatBoost with 5-fold CV
  4. Apply hardcoded blend weights (LGB=0.00, XGB=0.50, CB=0.50)
  5. Apply pseudo-labeling + bidirectional smoothing on blended predictions
  6. Save final submission and register run

Run from the gridlock-2/ directory:
    python src/models/ensemble_blend.py
    python src/models/ensemble_blend.py --skip-pseudo
    python src/models/ensemble_blend.py --skip-smooth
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
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Optional dependency guards — fail fast with a clear install hint
# ---------------------------------------------------------------------------
try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError("LightGBM not found. Run: pip install lightgbm==4.6.0") from exc

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError("XGBoost not found. Run: pip install xgboost==3.2.0") from exc

try:
    from catboost import CatBoostRegressor, Pool
except ImportError as exc:
    raise ImportError("CatBoost not found. Run: pip install catboost==1.2.10") from exc

from src.data.load_data import load_raw_data
from src.data.preprocess import run_feature_pipeline
from src.utils.training import (
    bidirectional_smooth,
    load_params,
    load_processed_data,
    set_all_seeds,
)
from src.utils.config import load_config
from src.utils.model_registry import register_run
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

# ---------------------------------------------------------------------------
# Logging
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
MODEL_TAG: str = "ensemble-v7"
FEATURE_TAG: str = "lgb-xgb-cb-blend"
SUBMISSION_FILENAME: str = "submission_ensemble_blend.csv"

N_FOLDS: int = 5
SEED: int = 42
EARLY_STOPPING_PATIENCE: int = 100
SMOOTH_ALPHA: float = 0.55
PSEUDO_WEIGHT: float = 0.5

OPTIMIZED_PARAMS_PATH: Path = PROJECT_ROOT / "src" / "configs" / "optimized_params.json"

# ---------------------------------------------------------------------------
# XGBoost params (loaded from Optuna-tuned config if available)
# ---------------------------------------------------------------------------
OPTIMIZED_XGB_PATH: Path = PROJECT_ROOT / "src" / "configs" / "optimized_xgb_params.json"

def _load_xgb_params() -> tuple[dict[str, Any], float]:
    """Load Optuna-tuned XGB params if available, else use defaults.

    Returns:
        Tuple of (xgb_params_dict, d49_sample_weight).
    """
    if OPTIMIZED_XGB_PATH.exists():
        data = json.loads(OPTIMIZED_XGB_PATH.read_text(encoding="utf-8"))
        params = dict(data["best_params"])
        use_tweedie = data.get("use_tweedie", False)
        if use_tweedie:
            tweedie_power = data.get("tweedie_variance_power", 1.5)
            params["objective"] = "reg:tweedie"
            params["tweedie_variance_power"] = tweedie_power
            params["eval_metric"] = f"tweedie-nloglik@{tweedie_power}"
        else:
            params["objective"] = "reg:squarederror"
        params["random_state"] = SEED
        params["n_jobs"] = -1
        params["verbosity"] = 0
        params["tree_method"] = "hist"
        d49w = data.get("d49_sample_weight", 4.9)
        logger.info(f"[xgb] Loaded tuned params from {OPTIMIZED_XGB_PATH.name} (score={data['best_score']:.4f}, d49w={d49w:.2f})")
        return params, d49w
    logger.info("[xgb] No optimized XGB params found — using defaults")
    return XGB_PARAMS.copy(), 4.9

XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "n_estimators": 3000,
    "learning_rate": 0.015,
    "max_depth": 7,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.53,
    "reg_alpha": 0.001,
    "reg_lambda": 0.001,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": 0,
    "tree_method": "hist",
}

# ---------------------------------------------------------------------------
# CatBoost params (ordered boosting — fundamentally different from LGB/XGB)
# ---------------------------------------------------------------------------
OPTIMIZED_CB_PATH: Path = PROJECT_ROOT / "src" / "configs" / "optimized_cb_params.json"

CB_PARAMS: dict[str, Any] = {
    "iterations": 3000,
    "learning_rate": 0.015,
    "depth": 7,
    "l2_leaf_reg": 0.01,
    "random_strength": 0.5,
    "bagging_temperature": 0.8,
    "random_seed": SEED,
    "verbose": 0,
    "allow_writing_files": False,
}


def _load_cb_params() -> dict[str, Any]:
    """Load Optuna-tuned CatBoost params if available, else use defaults."""
    if OPTIMIZED_CB_PATH.exists():
        data = json.loads(OPTIMIZED_CB_PATH.read_text(encoding="utf-8"))
        params = dict(data["best_params"])
        params["random_seed"] = SEED
        params["verbose"] = 0
        params["allow_writing_files"] = False
        logger.info(f"[cb] Loaded tuned params from {OPTIMIZED_CB_PATH.name} (score={data['best_score']:.4f})")
        return params
    logger.info("[cb] No optimized CB params found — using defaults")
    return CB_PARAMS.copy()


def _get_cb_d49_weight() -> float:
    """Get CatBoost-specific d49_sample_weight from tuned params."""
    if OPTIMIZED_CB_PATH.exists():
        data = json.loads(OPTIMIZED_CB_PATH.read_text(encoding="utf-8"))
        return data.get("d49_sample_weight", 4.78)
    return 4.78





# ---------------------------------------------------------------------------
# LightGBM training
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# LightGBM training
# ---------------------------------------------------------------------------

def train_lightgbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    params: dict[str, Any],
    d49_weight: float,
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train LightGBM with 5-fold CV and return averaged test predictions.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column.
        params: LightGBM hyperparameter dict (must include objective, metric).
        d49_weight: Sample weight multiplier for Day-49 rows.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``LGBMRegressor`` instances.
    """
    logger.info("[lgb] Starting LightGBM 5-fold CV...")
    set_all_seeds(SEED)

    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]
    sample_weights = np.where(train["day"].values == 49, d49_weight, 1.0)

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_scores: list[float] = []
    fold_models: list[lgb.LGBMRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**params)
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
        oof_preds[val_idx] = model.predict(X.iloc[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)

        fold_r2 = r2_score(y.iloc[val_idx], oof_preds[val_idx])
        fold_score = max(0.0, 100.0 * fold_r2)
        fold_scores.append(fold_score)
        logger.info(
            f"  [lgb] Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
            f"Trees: {model.best_iteration_} | Time: {time.time() - t0:.1f}s"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    logger.info(
        f"[lgb] CV complete — OOF R²: {cv_r2:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2):.4f}) | "
        f"folds: {[f'{s:.2f}' for s in fold_scores]}"
    )
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


# ---------------------------------------------------------------------------
# XGBoost training
# ---------------------------------------------------------------------------

def train_xgboost(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    d49_weight: float,
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train XGBoost with 5-fold CV and return averaged test predictions.

    Uses depth-wise tree growth (``tree_method='hist'``) which differs
    fundamentally from LightGBM's leaf-wise strategy, providing algorithmic
    diversity on the same feature set.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column.
        d49_weight: Sample weight multiplier for Day-49 rows.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``XGBRegressor`` instances.
    """
    logger.info("[xgb] Starting XGBoost 5-fold CV...")
    set_all_seeds(SEED)

    X = train[feature_cols].values
    y = train[target].values
    X_test = test[feature_cols].values
    # Use XGB-specific d49_weight from Optuna if available
    xgb_init_params, xgb_d49w = _load_xgb_params()
    sample_weights = np.where(train["day"].values == 49, xgb_d49w, 1.0)

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_scores: list[float] = []
    fold_models: list[xgb.XGBRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = xgb.XGBRegressor(**xgb_init_params, early_stopping_rounds=EARLY_STOPPING_PATIENCE)
        model.fit(
            X[tr_idx],
            y[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            verbose=False,
        )
        oof_preds[val_idx] = model.predict(X[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)

        fold_r2 = r2_score(y[val_idx], oof_preds[val_idx])
        fold_score = max(0.0, 100.0 * fold_r2)
        fold_scores.append(fold_score)
        logger.info(
            f"  [xgb] Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
            f"Trees: {model.best_iteration} | Time: {time.time() - t0:.1f}s"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    logger.info(
        f"[xgb] CV complete — OOF R²: {cv_r2:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2):.4f}) | "
        f"folds: {[f'{s:.2f}' for s in fold_scores]}"
    )
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


# ---------------------------------------------------------------------------
# CatBoost training
# ---------------------------------------------------------------------------

def train_catboost(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    d49_weight: float,
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train CatBoost with 5-fold CV and return averaged test predictions.

    CatBoost uses ordered boosting (target statistics computed on a random
    permutation of the training set), which is fundamentally different from
    both LightGBM's leaf-wise and XGBoost's depth-wise strategies.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column.
        d49_weight: Sample weight multiplier for Day-49 rows.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``CatBoostRegressor`` instances.
    """
    logger.info("[cb] Starting CatBoost 5-fold CV...")
    set_all_seeds(SEED)

    X = train[feature_cols].values
    y = train[target].values
    X_test = test[feature_cols].values
    # Use CB-specific d49_weight from Optuna if available
    cb_d49w = _get_cb_d49_weight()
    sample_weights = np.where(train["day"].values == 49, cb_d49w, 1.0)

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_scores: list[float] = []
    fold_models: list[CatBoostRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cb_params = _load_cb_params()

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = CatBoostRegressor(**cb_params)

        train_pool = Pool(
            data=X[tr_idx],
            label=y[tr_idx],
            weight=sample_weights[tr_idx],
        )
        val_pool = Pool(data=X[val_idx], label=y[val_idx])

        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=EARLY_STOPPING_PATIENCE,
            use_best_model=True,
        )
        oof_preds[val_idx] = model.predict(X[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)

        fold_r2 = r2_score(y[val_idx], oof_preds[val_idx])
        fold_score = max(0.0, 100.0 * fold_r2)
        fold_scores.append(fold_score)
        logger.info(
            f"  [cb] Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
            f"Trees: {model.best_iteration_} | Time: {time.time() - t0:.1f}s"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    logger.info(
        f"[cb] CV complete — OOF R²: {cv_r2:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2):.4f}) | "
        f"folds: {[f'{s:.2f}' for s in fold_scores]}"
    )
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


# ---------------------------------------------------------------------------
# Pseudo-labeling (single-round, flat weights — mirrors train_pipeline.py)
# ---------------------------------------------------------------------------

def run_pseudo_label(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    round1_preds: np.ndarray,
    target: str,
    lgb_params: dict[str, Any],
    d49_weight: float,
    blend_weights: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, list, list, list]:
    """Expand training with pseudo-labeled test rows and retrain all 3 models.

    Attaches Round-1 blended predictions as ``demand`` on test rows,
    concatenates with original training data, re-runs the full feature
    pipeline on the expanded dataset, then trains LGB + XGB + CB with flat
    pseudo-label weights (``PSEUDO_WEIGHT=0.5``). Returns the blended
    Round-2 predictions using the Round-1 blend weights when provided,
    or equal weights (1/3 each) as fallback.

    Args:
        train_raw: Original raw training DataFrame.
        test_raw: Raw test DataFrame.
        round1_preds: Round-1 blended test predictions used as pseudo-labels.
        target: Name of the target column (``'demand'``).
        lgb_params: LightGBM hyperparameter dict.
        d49_weight: Sample weight multiplier for original Day-49 rows.
        blend_weights: Optional ``(w_lgb, w_xgb, w_cb)`` blend weights from
            Round 1. When provided, Round 2 predictions use
            these weights. When None, uses equal weights (1/3 each).

    Returns:
        Tuple of ``(blended_preds, oof_preds_lgb, cv_r2_lgb, lgb_models,
        xgb_models, cb_models)`` where the model lists are the 5 Round-2
        fold models for each algorithm.
    """
    logger.info("=" * 60)
    logger.info("  PSEUDO-LABEL — Round 2")
    logger.info(
        f"  Expanding {len(train_raw):,} train rows with "
        f"{len(test_raw):,} pseudo-labeled test rows"
    )
    logger.info("=" * 60)

    n_original = len(train_raw)
    pseudo_test = test_raw.copy()
    pseudo_test[target] = round1_preds
    expanded_raw = pd.concat([train_raw, pseudo_test], ignore_index=True)

    logger.info("[pseudo] Re-running feature pipeline on expanded dataset...")
    t_fe = time.time()
    expanded_train, expanded_test, feat_cols = run_feature_pipeline(
        expanded_raw, test_raw, n_folds=N_FOLDS, seed=SEED
    )
    logger.info(
        f"[pseudo] Feature pipeline complete — {len(feat_cols)} features | "
        f"expanded_train: {expanded_train.shape} | "
        f"time: {time.time() - t_fe:.1f}s"
    )

    # Build combined sample weights: pseudo rows get PSEUDO_WEIGHT, D49 get d49_weight
    n_total = len(expanded_train)
    weights = np.where(
        np.arange(n_total) >= n_original,
        PSEUDO_WEIGHT,
        np.where(expanded_train["day"].values == 49, d49_weight, 1.0),
    )

    # Temporarily inject weights into train for the training functions
    expanded_train = expanded_train.copy()
    expanded_train["_sample_weight"] = weights

    # Retrain all three models on expanded data
    lgb_preds2, lgb_oof2, lgb_r2_2, lgb_models2 = _train_lgb_with_weights(
        expanded_train, expanded_test, feat_cols, target, lgb_params
    )
    xgb_preds2, _, _, xgb_models2 = _train_xgb_with_weights(
        expanded_train, expanded_test, feat_cols, target
    )
    cb_preds2, _, _, cb_models2 = _train_cb_with_weights(
        expanded_train, expanded_test, feat_cols, target
    )

    # Use Round 1 blend weights if provided, else equal weights
    if blend_weights is not None:
        w_lgb, w_xgb, w_cb = blend_weights
        logger.info(
            f"[pseudo] Round 2 blend using R1 weights: "
            f"LGB={w_lgb:.2f} | XGB={w_xgb:.2f} | CB={w_cb:.2f}"
        )
        blended_r2 = np.clip(
            w_lgb * lgb_preds2 + w_xgb * xgb_preds2 + w_cb * cb_preds2, 0.0, 1.0
        )
    else:
        blended_r2 = np.clip(
            (lgb_preds2 + xgb_preds2 + cb_preds2) / 3.0, 0.0, 1.0
        )
    logger.info(
        f"[pseudo] Round 2 complete — LGB OOF R²: {lgb_r2_2:.6f} "
        f"(score: {max(0.0, 100.0 * lgb_r2_2):.4f})"
    )
    return blended_r2, lgb_oof2, lgb_r2_2, lgb_models2, xgb_models2, cb_models2


# ---------------------------------------------------------------------------
# Internal helpers: train with pre-computed _sample_weight column
# ---------------------------------------------------------------------------

def _train_lgb_with_weights(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train LightGBM using the ``_sample_weight`` column already in ``train``.

    Args:
        train: Training DataFrame with a ``_sample_weight`` column.
        test: Test DataFrame.
        feature_cols: Feature column names.
        target: Target column name.
        params: LightGBM hyperparameter dict.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``LGBMRegressor`` instances.
    """
    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]
    sample_weights = train["_sample_weight"].values

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_models: list[lgb.LGBMRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        model = lgb.LGBMRegressor(**params)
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
        oof_preds[val_idx] = model.predict(X.iloc[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)
        fold_r2 = r2_score(y.iloc[val_idx], oof_preds[val_idx])
        logger.info(
            f"  [lgb-r2] Fold {fold}/{N_FOLDS} | OOF: {max(0.0, 100.0 * fold_r2):.2f}"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


def _train_xgb_with_weights(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train XGBoost using the ``_sample_weight`` column already in ``train``.

    Args:
        train: Training DataFrame with a ``_sample_weight`` column.
        test: Test DataFrame.
        feature_cols: Feature column names.
        target: Target column name.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``XGBRegressor`` instances.
    """
    X = train[feature_cols].values
    y = train[target].values
    X_test = test[feature_cols].values
    sample_weights = train["_sample_weight"].values

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_models: list[xgb.XGBRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    xgb_params, _ = _load_xgb_params()

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=EARLY_STOPPING_PATIENCE)
        model.fit(
            X[tr_idx], y[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            verbose=False,
        )
        oof_preds[val_idx] = model.predict(X[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)
        fold_r2 = r2_score(y[val_idx], oof_preds[val_idx])
        logger.info(
            f"  [xgb-r2] Fold {fold}/{N_FOLDS} | OOF: {max(0.0, 100.0 * fold_r2):.2f}"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


def _train_cb_with_weights(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, list]:
    """Train CatBoost using the ``_sample_weight`` column already in ``train``.

    Args:
        train: Training DataFrame with a ``_sample_weight`` column.
        test: Test DataFrame.
        feature_cols: Feature column names.
        target: Target column name.

    Returns:
        Tuple of ``(test_preds, oof_preds, cv_r2, fold_models)`` where
        ``fold_models`` is a list of 5 trained ``CatBoostRegressor`` instances.
    """
    X = train[feature_cols].values
    y = train[target].values
    X_test = test[feature_cols].values
    sample_weights = train["_sample_weight"].values

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_models: list[CatBoostRegressor] = []
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cb_params = _load_cb_params()

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        model = CatBoostRegressor(**cb_params)
        train_pool = Pool(data=X[tr_idx], label=y[tr_idx], weight=sample_weights[tr_idx])
        val_pool = Pool(data=X[val_idx], label=y[val_idx])
        model.fit(
            train_pool, eval_set=val_pool,
            early_stopping_rounds=EARLY_STOPPING_PATIENCE,
            use_best_model=True,
        )
        oof_preds[val_idx] = model.predict(X[val_idx])
        test_preds += model.predict(X_test) / N_FOLDS
        fold_models.append(model)
        fold_r2 = r2_score(y[val_idx], oof_preds[val_idx])
        logger.info(
            f"  [cb-r2] Fold {fold}/{N_FOLDS} | OOF: {max(0.0, 100.0 * fold_r2):.2f}"
        )

    cv_r2 = float(r2_score(y, oof_preds))
    return np.clip(test_preds, 0.0, 1.0), oof_preds, cv_r2, fold_models


# ---------------------------------------------------------------------------
# Model persistence — native formats only (no pickle)
# ---------------------------------------------------------------------------

def save_models(
    lgb_models: list,
    xgb_models: list,
    cb_models: list,
    feature_cols: list[str],
    run_id: str,
) -> Path:
    """Save trained models in native library formats.

    Saves each fold model in the format native to its library so the files
    remain loadable across library versions. Also saves the ordered feature
    column list needed for inference.

    Formats:
        - LightGBM: ``.txt`` (``model.booster_.save_model()``)
        - XGBoost: ``.json`` (``model.save_model()``)
        - CatBoost: ``.cbm`` (``model.save_model()``)

    The output directory is ``models/runs/{run_id}/`` relative to the
    project root and is created if it does not exist.

    Args:
        lgb_models: List of trained ``LGBMRegressor`` instances (one per fold).
        xgb_models: List of trained ``XGBRegressor`` instances (one per fold).
        cb_models: List of trained ``CatBoostRegressor`` instances (one per fold).
        feature_cols: Ordered list of feature column names used during training.
        run_id: Unique run identifier used as the subdirectory name.

    Returns:
        Path to the directory where all model files were saved.
    """
    run_dir = PROJECT_ROOT / "models" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save LightGBM fold models (.txt)
    for fold_idx, model in enumerate(lgb_models):
        save_path = run_dir / f"lgb_fold_{fold_idx}.txt"
        model.booster_.save_model(str(save_path))
    logger.info(f"[save_models] LightGBM — {len(lgb_models)} folds → {run_dir}")

    # Save XGBoost fold models (.json)
    for fold_idx, model in enumerate(xgb_models):
        save_path = run_dir / f"xgb_fold_{fold_idx}.json"
        model.save_model(str(save_path))
    logger.info(f"[save_models] XGBoost  — {len(xgb_models)} folds → {run_dir}")

    # Save CatBoost fold models (.cbm)
    for fold_idx, model in enumerate(cb_models):
        save_path = run_dir / f"cb_fold_{fold_idx}.cbm"
        model.save_model(str(save_path))
    logger.info(f"[save_models] CatBoost — {len(cb_models)} folds → {run_dir}")

    # Save feature column list alongside the models
    feature_cols_path = run_dir / "feature_cols.json"
    feature_cols_path.write_text(
        json.dumps(feature_cols, indent=2), encoding="utf-8"
    )
    logger.info(
        f"[save_models] feature_cols.json ({len(feature_cols)} features) → {run_dir}"
    )

    total_files = len(lgb_models) + len(xgb_models) + len(cb_models) + 1
    logger.info(
        f"[save_models] Done — {total_files} files saved to {run_dir}"
    )
    return run_dir


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------

def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
    blend_weights: tuple[float, float, float],
) -> Path:
    """Write the blended submission CSV and JSON metadata sidecar.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Final prediction array aligned with ``test_df`` rows.
        config: Loaded config dict (provides ``paths.submissions``).
        cv_r2: LightGBM OOF R² used for version tagging.
        blend_weights: ``(w_lgb, w_xgb, w_cb)`` triplet used for blending.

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
        model_name="LGB+XGB+CatBoost-Blend",
    )

    # Append blend-specific fields to the metadata sidecar
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta["blend_weights"] = {
        "lgb": blend_weights[0],
        "xgb": blend_weights[1],
        "cb": blend_weights[2],
    }
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        f"[save] Submission → {submission_path} ({len(submission)} rows)"
    )
    logger.info(f"[save] Metadata   → {metadata_path}")
    return submission_path


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the ensemble blend pipeline.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Multi-algorithm ensemble: LGB + XGB + CatBoost blend",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--skip-pseudo",
        action="store_true",
        help="Skip pseudo-labeling step (faster run, slightly lower score)",
    )
    parser.add_argument(
        "--skip-smooth",
        action="store_true",
        help="Skip bidirectional smoothing step",
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the full multi-algorithm ensemble blend pipeline end-to-end.

    Pipeline steps:
        1. Load pre-processed data from data/processed/.
        2. Load optimized LightGBM params from src/configs/optimized_params.json.
        3. Train LightGBM, XGBoost, CatBoost with 5-fold CV on ALL features.
        4. Apply hardcoded blend weights (LGB=0.00, XGB=0.50, CB=0.50).
        5. Apply pseudo-labeling on blended predictions (optional).
        6. Apply bidirectional smoothing (optional).
        7. Save final submission CSV and register run in model registry.
    """
    t_start = time.time()
    args = _build_arg_parser().parse_args()

    set_all_seeds(SEED)

    logger.info("=" * 70)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Multi-Algorithm Ensemble Blend v7")
    logger.info(f"  skip_pseudo={args.skip_pseudo} | skip_smooth={args.skip_smooth}")
    logger.info("=" * 70)

    # ── Step 1: Load config + processed data ────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 1 — Load pre-processed data")
    logger.info("─" * 70)
    config = load_config()
    train, test, feature_cols = load_processed_data()
    target: str = config["target"]
    logger.info(
        f"[step1] train: {train.shape} | test: {test.shape} | "
        f"features: {len(feature_cols)}"
    )

    # ── Step 2: Load optimized params ───────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 2 — Load optimized params")
    logger.info("─" * 70)
    lgb_params, d49_weight = load_params()
    logger.info(
        f"[step2] d49_weight={d49_weight:.4f} | "
        f"n_estimators={lgb_params.get('n_estimators')} | "
        f"num_leaves={lgb_params.get('num_leaves')} | "
        f"lr={lgb_params.get('learning_rate'):.6f}"
    )

    # ── Step 3: Train all three models ──────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 3 — Train LightGBM + XGBoost + CatBoost (all 89 features)")
    logger.info("─" * 70)

    logger.info("[step3] Training LightGBM...")
    t0 = time.time()
    lgb_preds, lgb_oof, lgb_r2, lgb_models_r1 = train_lightgbm(
        train, test, feature_cols, target, lgb_params, d49_weight
    )
    logger.info(f"[step3] LightGBM done — {(time.time() - t0) / 60:.1f} min")

    logger.info("[step3] Training XGBoost...")
    t0 = time.time()
    xgb_preds, xgb_oof, xgb_r2, xgb_models_r1 = train_xgboost(
        train, test, feature_cols, target, d49_weight
    )
    logger.info(f"[step3] XGBoost done — {(time.time() - t0) / 60:.1f} min")

    logger.info("[step3] Training CatBoost...")
    t0 = time.time()
    cb_preds, cb_oof, cb_r2, cb_models_r1 = train_catboost(
        train, test, feature_cols, target, d49_weight
    )
    logger.info(f"[step3] CatBoost done — {(time.time() - t0) / 60:.1f} min")

    # ── Step 4: Hardcoded blend weights ─────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 4 — Apply blend weights (LGB=0.00, XGB=0.50, CB=0.50)")
    logger.info("─" * 70)
    # Weights sourced from 200-trial Optuna sweep on Kaggle.
    best_weights: tuple[float, float, float] = (0.0, 0.50, 0.50)

    # Apply best blend weights to full test predictions
    w_lgb, w_xgb, w_cb = best_weights
    blended_preds = np.clip(
        w_lgb * lgb_preds + w_xgb * xgb_preds + w_cb * cb_preds, 0.0, 1.0
    )
    logger.info(
        f"[blend] Applied weights — LGB: {w_lgb:.2f} | XGB: {w_xgb:.2f} | CB: {w_cb:.2f}"
    )

    # Use LGB OOF R² as the primary CV metric for registry / metadata
    final_cv_r2 = lgb_r2
    final_preds = blended_preds
    final_train_rows = len(train)
    # Track which round's models will be saved (updated to R2 if pseudo-labeling runs)
    final_lgb_models = lgb_models_r1
    final_xgb_models = xgb_models_r1
    final_cb_models = cb_models_r1
    notes_parts: list[str] = [
        f"lgb={w_lgb:.2f}",
        f"xgb={w_xgb:.2f}",
        f"cb={w_cb:.2f}",
    ]

    # ── Step 5: Pseudo-labeling ──────────────────────────────────────────────
    if not args.skip_pseudo:
        logger.info("─" * 70)
        logger.info("  STEP 5 — Pseudo-labeling")
        logger.info("─" * 70)
        t0 = time.time()
        train_raw, test_raw = load_raw_data(config)

        pl_preds, pl_oof, pl_r2, pl_lgb_models, pl_xgb_models, pl_cb_models = run_pseudo_label(
            train_raw=train_raw,
            test_raw=test_raw,
            round1_preds=blended_preds,
            target=target,
            lgb_params=lgb_params,
            d49_weight=d49_weight,
            blend_weights=best_weights,
        )
        delta = np.abs(pl_preds - blended_preds)
        logger.info(
            f"[step5] Prediction drift R1→R2 — "
            f"mean|Δ|={delta.mean():.4f}  max|Δ|={delta.max():.4f}"
        )
        final_preds = pl_preds
        final_cv_r2 = pl_r2
        final_train_rows = len(train_raw) + len(test_raw)
        # Round 2 models produced the final predictions — use them for saving
        final_lgb_models = pl_lgb_models
        final_xgb_models = pl_xgb_models
        final_cb_models = pl_cb_models
        notes_parts.append("pseudo-label")
        logger.info(
            f"[step5] Pseudo-label complete — OOF R²: {pl_r2:.6f} "
            f"(score: {max(0.0, 100.0 * pl_r2):.4f}) | "
            f"elapsed: {(time.time() - t0) / 60:.1f} min"
        )
    else:
        logger.info("[step5] Skipped (--skip-pseudo)")

    # ── Step 6: Bidirectional smoothing ─────────────────────────────────────
    if not args.skip_smooth:
        logger.info("─" * 70)
        logger.info(f"  STEP 6 — Bidirectional smoothing (α={SMOOTH_ALPHA})")
        logger.info("─" * 70)
        if "geohash" in test.columns and "time_slot" in test.columns:
            smooth_ref = test
        else:
            logger.warning(
                "[step6] geohash/time_slot not in processed test — "
                "loading raw test for smoothing reference"
            )
            _cfg = load_config()
            _, smooth_ref = load_raw_data(_cfg)

        final_preds = bidirectional_smooth(
            test_df=smooth_ref,
            predictions=final_preds,
            alpha=SMOOTH_ALPHA,
        )
        notes_parts.append(f"bidi-smooth-a{int(SMOOTH_ALPHA * 10)}")
        logger.info("[step6] Smoothing complete")
    else:
        logger.info("[step6] Skipped (--skip-smooth)")

    # ── Step 7: Save + register ──────────────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 7 — Save submission + register run")
    logger.info("─" * 70)

    submission_path = save_submission(
        test_df=test,
        predictions=final_preds,
        config=config,
        cv_r2=final_cv_r2,
        blend_weights=best_weights,
    )

    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{MODEL_TAG}__{timestamp_tag}"

    d49_mask = (train["day"] == 49).values
    d49_score: float | None = None
    if d49_mask.sum() > 0:
        d49_r2 = float(r2_score(train.loc[d49_mask, target], lgb_oof[d49_mask]))
        d49_score = max(0.0, 100.0 * d49_r2)

    register_run(
        run_id=run_id,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        competition_score=max(0.0, 100.0 * final_cv_r2),
        d49_score=d49_score,
        feature_count=len(feature_cols),
        train_rows=final_train_rows,
        submission_csv=str(submission_path.name),
        notes=" | ".join(notes_parts),
    )

    # ── Step 8: Save trained models ─────────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 8 — Save trained models (native formats)")
    logger.info("─" * 70)
    pseudo_ran = not args.skip_pseudo
    logger.info(
        f"[step8] Saving {'Round 2 (pseudo-label)' if pseudo_ran else 'Round 1'} models"
    )
    models_dir = save_models(
        lgb_models=final_lgb_models,
        xgb_models=final_xgb_models,
        cb_models=final_cb_models,
        feature_cols=feature_cols,
        run_id=run_id,
    )
    logger.info(f"[step8] Models saved → {models_dir}")

    # ── Final summary ────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    logger.info("=" * 70)
    logger.info("  ENSEMBLE BLEND v7 — COMPLETE")
    logger.info("=" * 70)
    logger.info(f"  Model tag          : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Features used      : {len(feature_cols)}")
    logger.info(f"  LightGBM OOF score : {max(0.0, 100.0 * lgb_r2):.4f}")
    logger.info(f"  XGBoost  OOF score : {max(0.0, 100.0 * xgb_r2):.4f}")
    logger.info(f"  CatBoost OOF score : {max(0.0, 100.0 * cb_r2):.4f}")
    logger.info(
        f"  Blend weights      : LGB={w_lgb:.2f} | XGB={w_xgb:.2f} | CB={w_cb:.2f}"
    )
    logger.info(f"  Pseudo-labeling    : {'yes' if not args.skip_pseudo else 'skipped'}")
    logger.info(
        f"  Bidi smoothing     : {'yes (α=' + str(SMOOTH_ALPHA) + ')' if not args.skip_smooth else 'skipped'}"
    )
    logger.info(f"  Final OOF R²       : {final_cv_r2:.6f}")
    logger.info(f"  Final score        : {max(0.0, 100.0 * final_cv_r2):.4f}")
    if d49_score is not None:
        logger.info(f"  D49 OOF score      : {d49_score:.4f}  ← best LB proxy")
    logger.info(f"  Run ID             : {run_id}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Models directory   : {models_dir}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
