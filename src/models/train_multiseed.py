"""Multi-seed ensemble training for Flipkart Gridlock 2.0 — Phase B.

Trains LightGBM + XGBoost + CatBoost with 5-fold CV across 5 different random
seeds [42, 49, 56, 63, 70], Optuna-blends the three models per seed, then
averages the 5 blended test predictions into a final submission.

Inspired by naksshhh's multi-seed averaging approach: variance reduction via
seed diversity rather than model diversity.

Run from the gridlock-2/ directory:
    python src/models/train_multiseed.py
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
# Advanced features: intentionally disabled (hurts LB — see train_ensemble.py)
# ---------------------------------------------------------------------------
_ADVANCED_FEATURES_AVAILABLE: bool = False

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
SUBMISSION_FILENAME: str = "submission_multiseed.csv"
MULTI_SEEDS: list[int] = [42, 49, 56, 63, 70]
OPTUNA_SEED: int = 42
MODEL_TAG: str = "multiseed-ensemble"
FEATURE_TAG: str = "lag-only-5seeds"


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
    logger.debug(f"All seeds set to {seed}")


# ---------------------------------------------------------------------------
# Feature pipeline (lag-only, advanced features disabled)
# ---------------------------------------------------------------------------


def run_feature_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the lag_features pipeline only (advanced features disabled).

    Advanced features are intentionally disabled here — they were found to
    hurt leaderboard score (86.71 vs 87.95 without them) due to overfitting
    to Day 48 patterns.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        config: Config dict loaded from train_config.yaml.

    Returns:
        Tuple of (feature-engineered train_df, feature-engineered test_df).
    """
    logger.info("Running lag_features pipeline (advanced features disabled)...")
    train_df, test_df = build_features(train_df, test_df, config)
    logger.info(
        f"After lag_features — train: {train_df.shape}, test: {test_df.shape}"
    )
    return train_df, test_df


def get_feature_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> list[str]:
    """Build the 15-feature column list (lag-only, no advanced features).

    Starts from a priority list (lag feature, cyclical time, label-encoded
    categoricals, numerical columns) then appends any remaining shared numeric
    columns, excluding target/index/day/timestamp columns.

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

    priority: list[str] = (
        [LAG_COL]
        + ["hour_sin", "hour_cos", "minute_sin", "minute_cos"]
        + cat_cols
        + num_cols
    )

    exclude: set[str] = {target, "Index", "day", "timestamp", "geohash_raw"}

    train_numeric = set(train_df.select_dtypes(include="number").columns)
    test_numeric = set(test_df.select_dtypes(include="number").columns)
    shared_numeric = train_numeric & test_numeric - exclude

    seen: set[str] = set()
    feature_cols: list[str] = []

    for col in priority:
        if col in shared_numeric and col not in seen:
            feature_cols.append(col)
            seen.add(col)

    for col in sorted(shared_numeric - seen):
        feature_cols.append(col)
        seen.add(col)

    missing = [c for c in priority if c not in seen]
    if missing:
        logger.warning(f"Priority feature columns not found in data: {missing}")

    logger.info(f"Final feature set: {len(feature_cols)} columns — {feature_cols}")
    return feature_cols


# ---------------------------------------------------------------------------
# Model parameter builders (seed-aware — override config seed per iteration)
# ---------------------------------------------------------------------------


def _lgbm_params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Extract LightGBM parameters from config, overriding random_state.

    Args:
        config: Config dict with a ``lightgbm`` sub-key.
        seed: Seed to use for this training run (overrides config seed).

    Returns:
        Dict of LightGBM constructor parameters.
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
        "random_state": seed,
        "n_jobs": -1,
        "objective": "regression",
        "metric": "rmse",
    }
    if "min_child_samples" in cfg:
        params["min_child_samples"] = cfg["min_child_samples"]
    return params


def _xgb_params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Extract XGBoost parameters from config, overriding random_state.

    Args:
        config: Config dict with an ``xgboost`` sub-key.
        seed: Seed to use for this training run.

    Returns:
        Dict of XGBoost constructor parameters.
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
        "random_state": seed,
        "n_jobs": -1,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
    }
    if "min_child_weight" in cfg:
        params["min_child_weight"] = cfg["min_child_weight"]
    return params


def _catboost_params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Extract CatBoost parameters from config, overriding random_seed.

    Args:
        config: Config dict with a ``catboost`` sub-key.
        seed: Seed to use for this training run.

    Returns:
        Dict of CatBoostRegressor constructor parameters.
    """
    cfg: dict[str, Any] = config["catboost"]
    return {
        "learning_rate": cfg["learning_rate"],
        "depth": cfg["depth"],
        "l2_leaf_reg": cfg["l2_leaf_reg"],
        "verbose": cfg["verbose"],
        "random_seed": seed,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "thread_count": -1,
    }


# ---------------------------------------------------------------------------
# Per-model CV training (seed-aware)
# ---------------------------------------------------------------------------


def train_lgbm_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    config: dict[str, Any],
    kf: KFold,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train LightGBM with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with lightgbm and n_folds keys.
        kf: Pre-configured KFold splitter for this seed.
        seed: Current seed (used for model random_state).

    Returns:
        Tuple of (oof_preds, test_preds, cv_r2).
    """
    lgbm_cfg: dict[str, Any] = config["lightgbm"]
    n_folds: int = config["n_folds"]
    params = _lgbm_params(config, seed)

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(n_estimators=lgbm_cfg["n_estimators"], **params)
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
            f"    [LGBM]  Fold {fold_idx}/{n_folds} — "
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
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train XGBoost with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with xgboost and n_folds keys.
        kf: Pre-configured KFold splitter for this seed.
        seed: Current seed (used for model random_state).

    Returns:
        Tuple of (oof_preds, test_preds, cv_r2).
    """
    xgb_cfg: dict[str, Any] = config["xgboost"]
    n_folds: int = config["n_folds"]
    params = _xgb_params(config, seed)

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
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds
        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"    [XGB]   Fold {fold_idx}/{n_folds} — "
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
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train CatBoost with K-fold CV and return OOF + test predictions.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        config: Config dict with catboost and n_folds keys.
        kf: Pre-configured KFold splitter for this seed.
        seed: Current seed (used for model random_seed).

    Returns:
        Tuple of (oof_preds, test_preds, cv_r2).
    """
    cb_cfg: dict[str, Any] = config["catboost"]
    n_folds: int = config["n_folds"]
    params = _catboost_params(config, seed)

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
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds
        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"    [CB]    Fold {fold_idx}/{n_folds} — "
            f"best_iter={model.best_iteration_}, R²={fold_r2:.6f}"
        )
        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    return oof_preds, test_preds, cv_r2


# ---------------------------------------------------------------------------
# Optuna blend weight optimisation (per-seed)
# ---------------------------------------------------------------------------


def optimise_ensemble_weights(
    oof_lgbm: np.ndarray,
    oof_xgb: np.ndarray,
    oof_catboost: np.ndarray,
    y_true: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[float, float, float]:
    """Use Optuna to find blend weights that maximise OOF R² for one seed.

    Searches over (w_lgbm, w_xgb, w_catboost) with all weights ≥ 0 and
    summing to 1.0. The third weight is derived as 1 - w_lgbm - w_xgb so
    the search space is 2-dimensional.

    Args:
        oof_lgbm: LightGBM OOF predictions.
        oof_xgb: XGBoost OOF predictions.
        oof_catboost: CatBoost OOF predictions.
        y_true: Ground-truth training targets.
        config: Config dict with optuna.n_trials key.
        seed: Current training seed (used for Optuna sampler reproducibility).

    Returns:
        Tuple of (w_lgbm, w_xgb, w_catboost) optimal blend weights summing
        to 1.0.
    """
    n_trials: int = config.get("optuna", {}).get("n_trials", 50)

    def objective(trial: optuna.Trial) -> float:
        w_lgbm = trial.suggest_float("w_lgbm", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0 - w_lgbm)
        w_catboost = 1.0 - w_lgbm - w_xgb
        blended = w_lgbm * oof_lgbm + w_xgb * oof_xgb + w_catboost * oof_catboost
        return float(r2_score(y_true, blended))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Use seed-derived sampler so each seed's Optuna run is also reproducible
    sampler = optuna.samplers.TPESampler(seed=OPTUNA_SEED + seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    w_lgbm: float = best["w_lgbm"]
    w_xgb: float = best["w_xgb"]
    w_catboost: float = 1.0 - w_lgbm - w_xgb

    logger.info(
        f"  Optuna weights — LGBM: {w_lgbm:.4f}, XGB: {w_xgb:.4f}, "
        f"CB: {w_catboost:.4f}  |  blended OOF R²: {study.best_value:.6f}"
    )
    return w_lgbm, w_xgb, w_catboost


# ---------------------------------------------------------------------------
# Single-seed training run
# ---------------------------------------------------------------------------


def train_one_seed(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run the full LightGBM + XGBoost + CatBoost CV pipeline for one seed.

    Creates a KFold splitter with the given seed, trains all three models,
    Optuna-blends their OOF predictions, and returns the blended test
    predictions along with the blended OOF R².

    Args:
        X: Training feature matrix (float32).
        y: Training target array (float32).
        X_test: Test feature matrix (float32).
        config: Config dict with model hyperparameters and n_folds.
        seed: Random seed for KFold, model random states, and Optuna.

    Returns:
        Tuple of:
            - oof_blended: Optuna-blended OOF predictions (shape: len(X),).
            - test_blended: Optuna-blended test predictions (shape: len(X_test),).
            - r2_blended: OOF R² of the blended predictions.
    """
    set_all_seeds(seed)
    n_folds: int = config["n_folds"]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    logger.info(f"  Training LightGBM (seed={seed})...")
    oof_lgbm, test_lgbm, r2_lgbm = train_lgbm_cv(X, y, X_test, config, kf, seed)
    logger.info(f"  LightGBM OOF R²: {r2_lgbm:.6f}")

    logger.info(f"  Training XGBoost (seed={seed})...")
    oof_xgb, test_xgb, r2_xgb = train_xgb_cv(X, y, X_test, config, kf, seed)
    logger.info(f"  XGBoost OOF R²:  {r2_xgb:.6f}")

    logger.info(f"  Training CatBoost (seed={seed})...")
    oof_catboost, test_catboost, r2_catboost = train_catboost_cv(
        X, y, X_test, config, kf, seed
    )
    logger.info(f"  CatBoost OOF R²: {r2_catboost:.6f}")

    logger.info(f"  Optimising blend weights with Optuna (seed={seed})...")
    w_lgbm, w_xgb, w_catboost = optimise_ensemble_weights(
        oof_lgbm, oof_xgb, oof_catboost, y, config, seed
    )

    oof_blended = (
        w_lgbm * oof_lgbm + w_xgb * oof_xgb + w_catboost * oof_catboost
    )
    test_blended = (
        w_lgbm * test_lgbm + w_xgb * test_xgb + w_catboost * test_catboost
    )
    r2_blended = float(r2_score(y, oof_blended))

    return oof_blended, test_blended, r2_blended


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the multi-seed averaged submission CSV with artifact metadata.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of averaged demand predictions (same length as test_df).
        config: Config dict with paths.submissions key.
        cv_r2: Average OOF R² across all seeds (used for version tagging).

    Returns:
        Path to the saved submission CSV.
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
    )

    logger.info(
        f"Submission saved → {submission_path} "
        f"({len(submission)} rows, columns: {list(submission.columns)})"
    )
    logger.info(f"Metadata saved   → {metadata_path}")
    return submission_path


# ---------------------------------------------------------------------------
# Summary reporter
# ---------------------------------------------------------------------------


def _print_summary(
    seed_results: list[dict[str, Any]],
    avg_r2: float,
    submission_path: Path,
) -> None:
    """Log a formatted per-seed and final averaged summary.

    Args:
        seed_results: List of dicts with keys ``seed`` and ``r2`` for each
            completed seed run.
        avg_r2: Average OOF R² across all seeds (from averaged predictions).
        submission_path: Path where the final submission CSV was saved.
    """
    sep = "=" * 70
    logger.info(sep)
    logger.info("  MULTI-SEED ENSEMBLE TRAINING SUMMARY")
    logger.info(f"  Seeds: {MULTI_SEEDS}")
    logger.info(sep)
    for result in seed_results:
        s = result["seed"]
        r2 = result["r2"]
        score = max(0.0, 100.0 * r2)
        logger.info(
            f"  Seed {s:>3d}  OOF R²: {r2:.6f}  "
            f"(competition score hint: {score:.4f})"
        )
    logger.info(sep)
    avg_score = max(0.0, 100.0 * avg_r2)
    logger.info(
        f"  Averaged OOF R²  : {avg_r2:.6f}  "
        f"(competition score hint: {avg_score:.4f})"
    )
    logger.info(
        f"  Note: averaged OOF R² is computed on the mean of all seed OOF "
        f"predictions — the actual LB gain comes from prediction variance "
        f"reduction across seeds."
    )
    logger.info(sep)
    logger.info(f"  Submission file  : {submission_path}")
    logger.info(sep)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """End-to-end multi-seed pipeline: load → features → 5×train → average → submit.

    Pipeline steps:
        1. Load config and raw data (done once — feature engineering is
           deterministic so we only need to run it once).
        2. Run the lag_features pipeline to build the 15-feature set.
        3. For each seed in MULTI_SEEDS:
           a. Set all random seeds.
           b. Train LightGBM + XGBoost + CatBoost with 5-fold CV.
           c. Optuna-blend the three models' test predictions.
           d. Record the blended OOF R² for this seed.
        4. Average the 5 blended test prediction arrays → final submission.
        5. Compute the averaged OOF R² (mean of per-seed OOF predictions).
        6. Save submission CSV + JSON metadata artifact.
        7. Print a clear per-seed and final summary.
    """
    # 1. Config
    config = load_config()
    logger.info(
        f"Config loaded — n_folds={config['n_folds']}, "
        f"seeds={MULTI_SEEDS}, features=lag-only"
    )

    # 2. Raw data (loaded once — feature engineering is deterministic)
    logger.info("Loading raw data...")
    train_df_raw, test_df_raw = load_raw_data(config)
    logger.info(f"Train: {train_df_raw.shape}, Test: {test_df_raw.shape}")

    # 3. Feature engineering (run once — same features for all seeds)
    logger.info("Running feature engineering pipeline (lag-only)...")
    train_df, test_df = run_feature_pipeline(train_df_raw, test_df_raw, config)

    # 4. Build feature column list
    feature_cols = get_feature_columns(train_df, test_df, config)
    logger.info(f"Using {len(feature_cols)} features")

    # 5. Prepare numpy arrays
    target: str = config["target"]
    X: np.ndarray = train_df[feature_cols].values.astype(np.float32)
    y: np.ndarray = train_df[target].values.astype(np.float32)
    X_test: np.ndarray = test_df[feature_cols].values.astype(np.float32)
    logger.info(f"X: {X.shape}, y: {y.shape}, X_test: {X_test.shape}")

    # 6. Multi-seed training loop
    all_oof_preds: list[np.ndarray] = []
    all_test_preds: list[np.ndarray] = []
    seed_results: list[dict[str, Any]] = []

    for i, seed in enumerate(MULTI_SEEDS, start=1):
        logger.info("=" * 70)
        logger.info(f"SEED {seed}  ({i}/{len(MULTI_SEEDS)})")
        logger.info("=" * 70)

        oof_blended, test_blended, r2_blended = train_one_seed(
            X, y, X_test, config, seed
        )

        all_oof_preds.append(oof_blended)
        all_test_preds.append(test_blended)
        seed_results.append({"seed": seed, "r2": r2_blended})

        logger.info(
            f"Seed {seed} complete — blended OOF R²: {r2_blended:.6f}  "
            f"(score hint: {max(0.0, 100.0 * r2_blended):.4f})"
        )

    # 7. Average predictions across all seeds
    logger.info("=" * 70)
    logger.info("Averaging predictions across all seeds...")
    final_test_preds: np.ndarray = np.mean(np.stack(all_test_preds, axis=0), axis=0)
    final_oof_preds: np.ndarray = np.mean(np.stack(all_oof_preds, axis=0), axis=0)
    avg_r2: float = float(r2_score(y, final_oof_preds))
    logger.info(f"Averaged OOF R²: {avg_r2:.6f}")

    # 8. Save submission
    submission_path = save_submission(test_df, final_test_preds, config, avg_r2)

    # 9. Print summary
    _print_summary(seed_results, avg_r2, submission_path)


if __name__ == "__main__":
    main()
