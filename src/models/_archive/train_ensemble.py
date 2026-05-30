"""Ensemble training script for Flipkart Gridlock 2.0 — Phase B.

Trains LightGBM, XGBoost, and CatBoost with 5-fold CV, then uses Optuna to
find optimal blend weights that maximise OOF R².  Saves the final blended
submission to submissions/submission_ensemble.csv.

Run from the gridlock-2/ directory:
    python src/models/train_ensemble.py
"""

import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# sys.path patch — ensures local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from src.data.load_data import load_raw_data
from src.features.lag_features import LAG_COL, build_features
from src.utils.config import load_config
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

# ---------------------------------------------------------------------------
# Attempt to import advanced_features — graceful fallback if not yet created
# ---------------------------------------------------------------------------
try:
    from src.features.advanced_features import build_advanced_features  # type: ignore[import]

    # NOTE: Advanced features HURT LB (86.71 vs 87.95 without them).
    # They overfit to Day 48 patterns. Disabled until we fix the CV-LB gap.
    # Set to True to re-enable for experimentation.
    _ADVANCED_FEATURES_AVAILABLE: bool = False
except ImportError:
    _ADVANCED_FEATURES_AVAILABLE = False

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
SUBMISSION_FILENAME: str = "submission_ensemble.csv"
OPTUNA_SEED: int = 42


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------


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
        pass  # PyTorch not required for tabular training
    logger.info(f"All seeds set to {seed}")


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------


def run_feature_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run both feature engineering pipelines and merge results.

    Step 1: ``build_features`` (lag_features module) — adds demand_lag_day48,
    cyclical time encodings, and label-encoded categoricals.

    Step 2: ``build_advanced_features`` (advanced_features module, optional)
    — adds target encoding, geohash lat/lon decode, and aggregate stats.
    Falls back gracefully if the module is not yet available.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        config: Config dict loaded from train_config.yaml.

    Returns:
        Tuple of (feature-engineered train_df, feature-engineered test_df)
        with all available feature columns merged in.
    """
    # --- Step 1: lag features (always available) ---------------------------
    logger.info("Running lag_features pipeline...")
    train_df, test_df = build_features(train_df, test_df, config)
    logger.info(
        f"After lag_features — train: {train_df.shape}, test: {test_df.shape}"
    )

    # --- Step 2: advanced features (optional) ------------------------------
    if _ADVANCED_FEATURES_AVAILABLE:
        logger.info("Running advanced_features pipeline...")
        try:
            train_df, test_df = build_advanced_features(train_df, test_df, config)
            logger.info(
                f"After advanced_features — train: {train_df.shape}, "
                f"test: {test_df.shape}"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"advanced_features pipeline raised an exception — "
                f"falling back to lag features only. Error: {exc}"
            )
    else:
        logger.warning(
            "src.features.advanced_features not found — "
            "running with lag features only. "
            "Create advanced_features.py to unlock target encoding, "
            "geohash decode, and aggregate stats."
        )

    return train_df, test_df


def get_feature_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> list[str]:
    """Build a comprehensive, dynamic feature column list.

    Starts from a known priority list (lag feature, cyclical time, label-
    encoded categoricals, numerical columns) then appends any additional
    numeric columns that exist in both train and test and are not the target,
    index, day, or timestamp columns.

    Args:
        train_df: Feature-engineered training DataFrame.
        test_df: Feature-engineered test DataFrame.
        config: Config dict with ``features`` and ``target`` keys.

    Returns:
        Ordered, deduplicated list of feature column names available in both
        train and test DataFrames.
    """
    target: str = config["target"]
    cat_cols: list[str] = config["features"]["categorical"]
    num_cols: list[str] = config["features"]["numerical"]

    # Priority feature list (order matters for interpretability)
    priority: list[str] = (
        [LAG_COL]
        + ["hour_sin", "hour_cos", "minute_sin", "minute_cos"]
        + cat_cols
        + num_cols
    )

    # Columns to always exclude from features
    exclude: set[str] = {target, "Index", "day", "timestamp", "geohash_raw"}

    # Collect all numeric columns present in both splits
    train_numeric = set(train_df.select_dtypes(include="number").columns)
    test_numeric = set(test_df.select_dtypes(include="number").columns)
    shared_numeric = train_numeric & test_numeric - exclude

    # Build final list: priority first, then any remaining numeric columns
    seen: set[str] = set()
    feature_cols: list[str] = []

    for col in priority:
        if col in shared_numeric and col not in seen:
            feature_cols.append(col)
            seen.add(col)

    # Append remaining numeric columns not already in the list
    for col in sorted(shared_numeric - seen):
        feature_cols.append(col)
        seen.add(col)

    # Warn about priority columns that are missing
    missing = [c for c in priority if c not in seen]
    if missing:
        logger.warning(f"Priority feature columns not found in data: {missing}")

    logger.info(f"Final feature set: {len(feature_cols)} columns")
    logger.debug(f"Feature columns: {feature_cols}")
    return feature_cols


# ---------------------------------------------------------------------------
# Model parameter builders
# ---------------------------------------------------------------------------


def _lgbm_params(config: dict[str, Any]) -> dict[str, Any]:
    """Extract LightGBM parameters from config.

    Args:
        config: Config dict with a ``lightgbm`` sub-key.

    Returns:
        Dict of LightGBM constructor parameters (excludes n_estimators and
        early_stopping_rounds which are passed to fit()).
    """
    cfg: dict[str, Any] = config["lightgbm"]
    params: dict[str, Any] = {
        "learning_rate": cfg["learning_rate"],
        "max_depth": cfg["max_depth"],
        "num_leaves": cfg["num_leaves"],
        "subsample": cfg["subsample"],
        "colsample_bytree": cfg["colsample_bytree"],
        "reg_alpha": cfg["reg_alpha"],
        "reg_lambda": cfg["reg_lambda"],
        "verbosity": cfg["verbosity"],
        "random_state": config["seed"],
        "n_jobs": -1,
        "objective": "regression",
        "metric": "rmse",
    }
    # Optional: min_child_samples for regularization (post-leakage-fix)
    if "min_child_samples" in cfg:
        params["min_child_samples"] = cfg["min_child_samples"]
    return params


def _xgb_params(config: dict[str, Any]) -> dict[str, Any]:
    """Extract XGBoost parameters from config.

    Args:
        config: Config dict with an ``xgboost`` sub-key.

    Returns:
        Dict of XGBoost constructor parameters (excludes n_estimators and
        early_stopping_rounds).
    """
    cfg: dict[str, Any] = config["xgboost"]
    params: dict[str, Any] = {
        "learning_rate": cfg["learning_rate"],
        "max_depth": cfg["max_depth"],
        "subsample": cfg["subsample"],
        "colsample_bytree": cfg["colsample_bytree"],
        "reg_alpha": cfg["reg_alpha"],
        "reg_lambda": cfg["reg_lambda"],
        "verbosity": cfg["verbosity"],
        "random_state": config["seed"],
        "n_jobs": -1,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
    }
    # Optional: min_child_weight for regularization (post-leakage-fix)
    if "min_child_weight" in cfg:
        params["min_child_weight"] = cfg["min_child_weight"]
    return params


def _catboost_params(config: dict[str, Any]) -> dict[str, Any]:
    """Extract CatBoost parameters from config.

    Args:
        config: Config dict with a ``catboost`` sub-key.

    Returns:
        Dict of CatBoostRegressor constructor parameters (excludes iterations
        and early_stopping_rounds).
    """
    cfg: dict[str, Any] = config["catboost"]
    return {
        "learning_rate": cfg["learning_rate"],
        "depth": cfg["depth"],
        "l2_leaf_reg": cfg["l2_leaf_reg"],
        "verbose": cfg["verbose"],
        "random_seed": config["seed"],
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "thread_count": -1,
    }


# ---------------------------------------------------------------------------
# Per-model CV training
# ---------------------------------------------------------------------------


def train_lgbm_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    config: dict[str, Any],
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train LightGBM with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with lightgbm and n_folds keys.
        kf: Pre-configured KFold splitter (shared across models for fairness).

    Returns:
        Tuple of:
            - oof_preds: Out-of-fold predictions (shape: len(X),).
            - test_preds: Averaged test predictions (shape: len(X_test),).
            - cv_r2: OOF R² score.
    """
    lgbm_cfg: dict[str, Any] = config["lightgbm"]
    n_folds: int = config["n_folds"]
    params = _lgbm_params(config)

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=lgbm_cfg["n_estimators"],
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=lgbm_cfg["early_stopping_rounds"],
                    verbose=False,
                ),
                lgb.log_evaluation(period=-1),
            ],
        )

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds
        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"  [LightGBM] Fold {fold_idx}/{n_folds} — "
            f"best_iter={model.best_iteration_}, R²={fold_r2:.6f}"
        )
        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    return oof_preds, test_preds, cv_r2


def train_xgb_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    config: dict[str, Any],
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train XGBoost with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with xgboost and n_folds keys.
        kf: Pre-configured KFold splitter.

    Returns:
        Tuple of:
            - oof_preds: Out-of-fold predictions (shape: len(X),).
            - test_preds: Averaged test predictions (shape: len(X_test),).
            - cv_r2: OOF R² score.
    """
    xgb_cfg: dict[str, Any] = config["xgboost"]
    n_folds: int = config["n_folds"]
    params = _xgb_params(config)

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBRegressor(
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
            f"  [XGBoost]   Fold {fold_idx}/{n_folds} — "
            f"best_iter={model.best_iteration}, R²={fold_r2:.6f}"
        )
        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    return oof_preds, test_preds, cv_r2


def train_catboost_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    config: dict[str, Any],
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train CatBoost with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with catboost and n_folds keys.
        kf: Pre-configured KFold splitter.

    Returns:
        Tuple of:
            - oof_preds: Out-of-fold predictions (shape: len(X),).
            - test_preds: Averaged test predictions (shape: len(X_test),).
            - cv_r2: OOF R² score.
    """
    cb_cfg: dict[str, Any] = config["catboost"]
    n_folds: int = config["n_folds"]
    params = _catboost_params(config)

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = CatBoostRegressor(
            iterations=cb_cfg["iterations"],
            early_stopping_rounds=cb_cfg["early_stopping_rounds"],
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds
        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"  [CatBoost]  Fold {fold_idx}/{n_folds} — "
            f"best_iter={model.best_iteration_}, R²={fold_r2:.6f}"
        )
        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    return oof_preds, test_preds, cv_r2


# ---------------------------------------------------------------------------
# Optuna ensemble weight optimisation
# ---------------------------------------------------------------------------


def optimise_ensemble_weights(
    oof_lgbm: np.ndarray,
    oof_xgb: np.ndarray,
    oof_catboost: np.ndarray,
    y_true: np.ndarray,
    config: dict[str, Any],
) -> tuple[float, float, float]:
    """Use Optuna to find blend weights that maximise OOF R².

    Searches over (w_lgbm, w_xgb, w_catboost) subject to the constraint that
    all weights are non-negative and sum to 1.0.  The third weight is derived
    as 1 - w_lgbm - w_xgb so the search space is 2-dimensional.

    Args:
        oof_lgbm: LightGBM OOF predictions.
        oof_xgb: XGBoost OOF predictions.
        oof_catboost: CatBoost OOF predictions.
        y_true: Ground-truth training targets.
        config: Config dict with optuna.n_trials key.

    Returns:
        Tuple of (w_lgbm, w_xgb, w_catboost) optimal blend weights that sum
        to 1.0.
    """
    n_trials: int = config.get("optuna", {}).get("n_trials", 100)

    def objective(trial: optuna.Trial) -> float:
        w_lgbm = trial.suggest_float("w_lgbm", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0 - w_lgbm)
        w_catboost = 1.0 - w_lgbm - w_xgb

        blended = w_lgbm * oof_lgbm + w_xgb * oof_xgb + w_catboost * oof_catboost
        return float(r2_score(y_true, blended))

    # Suppress Optuna's per-trial logging to keep output clean
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = optuna.samplers.TPESampler(seed=OPTUNA_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    w_lgbm: float = best["w_lgbm"]
    w_xgb: float = best["w_xgb"]
    w_catboost: float = 1.0 - w_lgbm - w_xgb

    logger.info(
        f"Optuna best weights — "
        f"LightGBM: {w_lgbm:.4f}, XGBoost: {w_xgb:.4f}, "
        f"CatBoost: {w_catboost:.4f} "
        f"(sum={w_lgbm + w_xgb + w_catboost:.6f})"
    )
    logger.info(f"Optuna best OOF R²: {study.best_value:.6f}")

    return w_lgbm, w_xgb, w_catboost


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the ensemble submission CSV.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of blended demand predictions (same length as test_df).
        config: Config dict with paths.submissions key.
        cv_r2: Local ensemble OOF R² used for version tagging.

    Returns:
        Path to the saved submission file.
    """
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    feature_tag = "lag-plus-advanced" if _ADVANCED_FEATURES_AVAILABLE else "lag-only"
    submission_path, metadata_path, timestamp_tag = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag="ensemble",
        feature_tag=feature_tag,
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
        model_tag="ensemble",
        feature_tag=feature_tag,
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
        f"(feature_tag={feature_tag}, timestamp={timestamp_tag})"
    )
    return submission_path


# ---------------------------------------------------------------------------
# Summary reporter
# ---------------------------------------------------------------------------


def _print_summary(
    r2_lgbm: float,
    r2_xgb: float,
    r2_catboost: float,
    r2_ensemble: float,
    w_lgbm: float,
    w_xgb: float,
    w_catboost: float,
    submission_path: Path,
) -> None:
    """Log a formatted summary of all model scores and ensemble improvement.

    Args:
        r2_lgbm: LightGBM OOF R² score.
        r2_xgb: XGBoost OOF R² score.
        r2_catboost: CatBoost OOF R² score.
        r2_ensemble: Blended ensemble OOF R² score.
        w_lgbm: Optimal LightGBM blend weight.
        w_xgb: Optimal XGBoost blend weight.
        w_catboost: Optimal CatBoost blend weight.
        submission_path: Path where the submission CSV was saved.
    """
    best_single = max(r2_lgbm, r2_xgb, r2_catboost)
    improvement = r2_ensemble - best_single

    sep = "=" * 65
    logger.info(sep)
    logger.info("  ENSEMBLE TRAINING SUMMARY")
    logger.info(sep)
    logger.info(f"  LightGBM  OOF R²  : {r2_lgbm:.6f}  "
                f"(score: {max(0.0, 100.0 * r2_lgbm):.4f})")
    logger.info(f"  XGBoost   OOF R²  : {r2_xgb:.6f}  "
                f"(score: {max(0.0, 100.0 * r2_xgb):.4f})")
    logger.info(f"  CatBoost  OOF R²  : {r2_catboost:.6f}  "
                f"(score: {max(0.0, 100.0 * r2_catboost):.4f})")
    logger.info(sep)
    logger.info(f"  Ensemble  OOF R²  : {r2_ensemble:.6f}  "
                f"(score: {max(0.0, 100.0 * r2_ensemble):.4f})")
    logger.info(f"  Best single model : {best_single:.6f}")
    logger.info(
        f"  Improvement       : {improvement:+.6f}  "
        f"({improvement * 100:+.4f} competition points)"
    )
    logger.info(sep)
    logger.info(f"  Blend weights     : LGBM={w_lgbm:.4f}, "
                f"XGB={w_xgb:.4f}, CB={w_catboost:.4f}")
    logger.info(f"  Submission file   : {submission_path}")
    logger.info(sep)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """End-to-end ensemble pipeline: load → features → train → blend → submit."""
    # 1. Config + seeds
    config = load_config()
    seed: int = config["seed"]
    set_all_seeds(seed)
    logger.info(
        f"Config loaded — seed={seed}, n_folds={config['n_folds']}, "
        f"advanced_features={'available' if _ADVANCED_FEATURES_AVAILABLE else 'NOT FOUND (fallback)'}"
    )

    # 2. Raw data
    logger.info("Loading raw data...")
    train_df, test_df = load_raw_data(config)
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    # 3. Feature engineering (lag + advanced, with fallback)
    logger.info("Running feature engineering pipelines...")
    train_df, test_df = run_feature_pipeline(train_df, test_df, config)

    # 4. Build feature column list dynamically
    feature_cols = get_feature_columns(train_df, test_df, config)
    logger.info(f"Using {len(feature_cols)} features")

    # 5. Prepare arrays
    target: str = config["target"]
    X: np.ndarray = train_df[feature_cols].values.astype(np.float32)
    y: np.ndarray = train_df[target].values.astype(np.float32)
    X_test: np.ndarray = test_df[feature_cols].values.astype(np.float32)

    n_folds: int = config["n_folds"]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # 6. Train all three models
    logger.info("=" * 65)
    logger.info("Training LightGBM...")
    oof_lgbm, test_lgbm, r2_lgbm = train_lgbm_cv(X, y, X_test, config, kf)
    logger.info(f"LightGBM OOF R²: {r2_lgbm:.6f}")

    logger.info("=" * 65)
    logger.info("Training XGBoost...")
    oof_xgb, test_xgb, r2_xgb = train_xgb_cv(X, y, X_test, config, kf)
    logger.info(f"XGBoost OOF R²: {r2_xgb:.6f}")

    logger.info("=" * 65)
    logger.info("Training CatBoost...")
    oof_catboost, test_catboost, r2_catboost = train_catboost_cv(
        X, y, X_test, config, kf
    )
    logger.info(f"CatBoost OOF R²: {r2_catboost:.6f}")

    # 7. Optimise ensemble weights with Optuna
    logger.info("=" * 65)
    logger.info("Optimising ensemble weights with Optuna...")
    w_lgbm, w_xgb, w_catboost = optimise_ensemble_weights(
        oof_lgbm, oof_xgb, oof_catboost, y, config
    )

    # 8. Compute final ensemble OOF R² and test predictions
    oof_ensemble = w_lgbm * oof_lgbm + w_xgb * oof_xgb + w_catboost * oof_catboost
    r2_ensemble = float(r2_score(y, oof_ensemble))

    test_ensemble = (
        w_lgbm * test_lgbm + w_xgb * test_xgb + w_catboost * test_catboost
    )

    # 9. Save submission
    submission_path = save_submission(test_df, test_ensemble, config, r2_ensemble)

    # 10. Print summary
    _print_summary(
        r2_lgbm=r2_lgbm,
        r2_xgb=r2_xgb,
        r2_catboost=r2_catboost,
        r2_ensemble=r2_ensemble,
        w_lgbm=w_lgbm,
        w_xgb=w_xgb,
        w_catboost=w_catboost,
        submission_path=submission_path,
    )


if __name__ == "__main__":
    main()
