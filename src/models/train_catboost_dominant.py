"""CatBoost-dominant ensemble training script for Flipkart Gridlock 2.0.

Implements hari-om09's finding: CatBoost dominates at 84% weight in the
optimal ensemble blend.  Trains LightGBM, XGBoost, and a stronger CatBoost
(deeper, higher LR, less regularisation) with 5-fold CV, then evaluates:

  - Blend A : 0.84 CB + 0.16 LGB + 0.00 XGB  (hari-om09 optimal)
  - Blend B : 0.70 CB + 0.20 LGB + 0.10 XGB  (slightly more diverse)
  - Blend C : 0.50 CB + 0.30 LGB + 0.20 XGB  (balanced-ish)
  - Optuna  : searched optimal weights
  - Seed-avg: 3-seed CatBoost average (seeds 42, 123, 2024) blended with LGB

The best-scoring blend is saved as the final submission.

Run from the gridlock-2/ directory:
    python src/models/train_catboost_dominant.py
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
from src.utils.submission_artifacts import build_submission_paths, write_submission_metadata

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
SUBMISSION_FILENAME: str = "submission_catboost_dominant.csv"
MODEL_TAG: str = "catboost-dominant"
FEATURE_TAG: str = "lag-only-cb84"
OPTUNA_SEED: int = 42

# hari-om09's stronger CatBoost params — higher LR, deeper, less regularisation
CB_STRONG_PARAMS: dict[str, Any] = {
    "iterations": 2000,
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 3,
    "random_strength": 0.5,
    "bagging_temperature": 0.8,
    "border_count": 254,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "verbose": 0,
    "random_seed": 42,  # overridden per-seed in multi-seed runs
}

# Fixed blend weight candidates: (w_cb, w_lgb, w_xgb)
FIXED_BLENDS: dict[str, tuple[float, float, float]] = {
    "Blend A (CB84)":    (0.84, 0.16, 0.00),
    "Blend B (CB70)":    (0.70, 0.20, 0.10),
    "Blend C (CB50)":    (0.50, 0.30, 0.20),
}

# Seeds for multi-seed CatBoost averaging (hari-om09)
CB_SEEDS: list[int] = [42, 123, 2024]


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
        pass
    logger.info(f"All seeds set to {seed}")


# ---------------------------------------------------------------------------
# Feature pipeline (lag-only — no advanced features, same as train_ensemble)
# ---------------------------------------------------------------------------


def run_feature_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the lag_features pipeline only (no advanced features).

    Mirrors the fallback path in train_ensemble.py: ``build_features`` from
    lag_features adds demand_lag_day48, aggregate demand stats, cyclical time
    encodings, and label-encoded categoricals.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        config: Config dict loaded from train_config.yaml.

    Returns:
        Tuple of (feature-engineered train_df, feature-engineered test_df).
    """
    logger.info("Running lag_features pipeline (lag-only mode)...")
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
    """Build a dynamic, deduplicated feature column list.

    Priority order: lag feature → cyclical time → categoricals → numericals →
    any remaining shared numeric columns.  Mirrors train_ensemble.py logic.

    Args:
        train_df: Feature-engineered training DataFrame.
        test_df: Feature-engineered test DataFrame.
        config: Config dict with ``features`` and ``target`` keys.

    Returns:
        Ordered, deduplicated list of feature column names present in both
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
    shared_numeric = (train_numeric & test_numeric) - exclude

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

    logger.info(f"Final feature set: {len(feature_cols)} columns")
    logger.debug(f"Feature columns: {feature_cols}")
    return feature_cols


# ---------------------------------------------------------------------------
# Model parameter builders (LGB + XGB from config; CB uses CB_STRONG_PARAMS)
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
    if "min_child_weight" in cfg:
        params["min_child_weight"] = cfg["min_child_weight"]
    return params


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
        kf: Pre-configured KFold splitter shared across all models.

    Returns:
        Tuple of (oof_preds, test_preds, cv_r2).
    """
    lgbm_cfg: dict[str, Any] = config["lightgbm"]
    n_folds: int = config["n_folds"]
    params = _lgbm_params(config)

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
        Tuple of (oof_preds, test_preds, cv_r2).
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
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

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
    kf: KFold,
    n_folds: int,
    cb_params: dict[str, Any],
    early_stopping_rounds: int,
    label: str = "CatBoost",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train CatBoost with K-fold CV and return OOF + test predictions.

    Accepts explicit ``cb_params`` so the same function can be called with
    different seeds (for multi-seed averaging) or different hyperparameters.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        kf: Pre-configured KFold splitter.
        n_folds: Number of CV folds (used only for logging).
        cb_params: Full CatBoostRegressor constructor kwargs (must include
            ``iterations`` and ``random_seed``).
        early_stopping_rounds: Patience for early stopping.
        label: Display label used in log messages.

    Returns:
        Tuple of (oof_preds, test_preds, cv_r2).
    """
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = CatBoostRegressor(**cb_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=(X_val, y_val),
            early_stopping_rounds=early_stopping_rounds,
            use_best_model=True,
        )

        val_preds = model.predict(X_val)
        oof_preds[val_idx] = val_preds
        fold_r2 = r2_score(y_val, val_preds)
        logger.info(
            f"  [{label}] Fold {fold_idx}/{n_folds} — "
            f"best_iter={model.best_iteration_}, R²={fold_r2:.6f}"
        )
        test_preds += model.predict(X_test) / n_folds

    cv_r2 = r2_score(y, oof_preds)
    return oof_preds, test_preds, cv_r2


# ---------------------------------------------------------------------------
# Multi-seed CatBoost averaging (hari-om09: seeds 42, 123, 2024)
# ---------------------------------------------------------------------------


def train_catboost_multiseed(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    kf: KFold,
    n_folds: int,
    early_stopping_rounds: int,
    seeds: list[int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train CatBoost with multiple seeds and average the predictions.

    Each seed produces independent OOF and test predictions.  The final
    predictions are the unweighted mean across all seeds, which reduces
    variance without changing the expected value.

    Args:
        X: Training feature matrix.
        y: Training target array.
        X_test: Test feature matrix.
        kf: Pre-configured KFold splitter (same folds for all seeds).
        n_folds: Number of CV folds (used for logging).
        early_stopping_rounds: Patience for early stopping.
        seeds: List of random seeds to average over.

    Returns:
        Tuple of (oof_preds_avg, test_preds_avg, cv_r2_avg) where predictions
        are the mean across all seeds.
    """
    all_oof: list[np.ndarray] = []
    all_test: list[np.ndarray] = []

    for seed in seeds:
        params = {**CB_STRONG_PARAMS, "random_seed": seed}
        logger.info(f"  Training CatBoost seed={seed}...")
        oof, test_p, r2 = train_catboost_cv(
            X, y, X_test, kf, n_folds,
            cb_params=params,
            early_stopping_rounds=early_stopping_rounds,
            label=f"CB seed={seed}",
        )
        logger.info(f"  CatBoost seed={seed} OOF R²: {r2:.6f}")
        all_oof.append(oof)
        all_test.append(test_p)

    oof_avg = np.mean(all_oof, axis=0)
    test_avg = np.mean(all_test, axis=0)
    cv_r2_avg = float(r2_score(y, oof_avg))
    return oof_avg, test_avg, cv_r2_avg


# ---------------------------------------------------------------------------
# Optuna ensemble weight optimisation
# ---------------------------------------------------------------------------


def optimise_ensemble_weights(
    oof_cb: np.ndarray,
    oof_lgb: np.ndarray,
    oof_xgb: np.ndarray,
    y_true: np.ndarray,
    n_trials: int,
) -> tuple[float, float, float, float]:
    """Use Optuna to find blend weights that maximise OOF R².

    Searches over (w_cb, w_lgb, w_xgb) subject to all weights ≥ 0 and
    summing to 1.0.  The XGB weight is derived as 1 - w_cb - w_lgb so the
    search space is 2-dimensional.

    Args:
        oof_cb: CatBoost OOF predictions.
        oof_lgb: LightGBM OOF predictions.
        oof_xgb: XGBoost OOF predictions.
        y_true: Ground-truth training targets.
        n_trials: Number of Optuna trials.

    Returns:
        Tuple of (w_cb, w_lgb, w_xgb, best_r2).
    """

    def objective(trial: optuna.Trial) -> float:
        w_cb = trial.suggest_float("w_cb", 0.0, 1.0)
        w_lgb = trial.suggest_float("w_lgb", 0.0, 1.0 - w_cb)
        w_xgb = 1.0 - w_cb - w_lgb
        blended = w_cb * oof_cb + w_lgb * oof_lgb + w_xgb * oof_xgb
        return float(r2_score(y_true, blended))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=OPTUNA_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    w_cb: float = best["w_cb"]
    w_lgb: float = best["w_lgb"]
    w_xgb: float = 1.0 - w_cb - w_lgb
    best_r2: float = study.best_value

    logger.info(
        f"Optuna best weights — CB: {w_cb:.4f}, LGB: {w_lgb:.4f}, "
        f"XGB: {w_xgb:.4f} (sum={w_cb + w_lgb + w_xgb:.6f})"
    )
    logger.info(f"Optuna best OOF R²: {best_r2:.6f}")
    return w_cb, w_lgb, w_xgb, best_r2


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
    blend_label: str,
) -> Path:
    """Write the blended submission CSV with versioned artifact naming.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of blended demand predictions (same length as test_df).
        config: Config dict with paths.submissions key.
        cv_r2: Local ensemble OOF R² used for version tagging.
        blend_label: Human-readable blend name for log messages.

    Returns:
        Path to the saved submission file.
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
        f"[{blend_label}] Submission saved → {submission_path} "
        f"({len(submission)} rows)"
    )
    logger.info(f"[{blend_label}] Metadata saved → {metadata_path}")
    return submission_path


# ---------------------------------------------------------------------------
# Summary reporter
# ---------------------------------------------------------------------------


def _print_summary(
    r2_lgb: float,
    r2_xgb: float,
    r2_cb: float,
    r2_cb_multiseed: float,
    blend_results: dict[str, float],
    best_blend_label: str,
    best_r2: float,
    submission_path: Path,
) -> None:
    """Log a formatted summary of all model and blend scores.

    Args:
        r2_lgb: LightGBM OOF R².
        r2_xgb: XGBoost OOF R².
        r2_cb: Single-seed CatBoost OOF R².
        r2_cb_multiseed: Multi-seed averaged CatBoost OOF R².
        blend_results: Dict mapping blend label → OOF R².
        best_blend_label: Label of the winning blend.
        best_r2: OOF R² of the winning blend.
        submission_path: Path where the winning submission was saved.
    """
    sep = "=" * 70
    logger.info(sep)
    logger.info("  CATBOOST-DOMINANT ENSEMBLE — TRAINING SUMMARY")
    logger.info(sep)
    logger.info(f"  LightGBM  (single seed)  OOF R²: {r2_lgb:.6f}  "
                f"→ score {max(0.0, 100.0 * r2_lgb):.4f}")
    logger.info(f"  XGBoost   (single seed)  OOF R²: {r2_xgb:.6f}  "
                f"→ score {max(0.0, 100.0 * r2_xgb):.4f}")
    logger.info(f"  CatBoost  (single seed)  OOF R²: {r2_cb:.6f}  "
                f"→ score {max(0.0, 100.0 * r2_cb):.4f}")
    logger.info(f"  CatBoost  (3-seed avg)   OOF R²: {r2_cb_multiseed:.6f}  "
                f"→ score {max(0.0, 100.0 * r2_cb_multiseed):.4f}")
    logger.info(sep)
    logger.info("  BLEND COMPARISON:")
    for label, r2 in blend_results.items():
        marker = " ◄ BEST" if label == best_blend_label else ""
        logger.info(f"    {label:<35} R²: {r2:.6f}  "
                    f"→ score {max(0.0, 100.0 * r2):.4f}{marker}")
    logger.info(sep)
    logger.info(f"  Best blend  : {best_blend_label}")
    logger.info(f"  Best OOF R² : {best_r2:.6f}  "
                f"→ score {max(0.0, 100.0 * best_r2):.4f}")
    logger.info(f"  Submission  : {submission_path}")
    logger.info(sep)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """End-to-end CatBoost-dominant ensemble pipeline.

    Steps:
        1. Load config and set seeds.
        2. Load raw data.
        3. Run lag-only feature pipeline.
        4. Train LightGBM, XGBoost, and CatBoost (stronger params) with 5-fold CV.
        5. Train 3-seed CatBoost average.
        6. Evaluate all fixed blends (A, B, C).
        7. Run Optuna to find optimal weights.
        8. Build seed-avg CB + LGB blend (no XGB).
        9. Pick the best blend by OOF R² and save submission.
    """
    # 1. Config + seeds
    config = load_config()
    seed: int = config["seed"]
    set_all_seeds(seed)
    n_folds: int = config["n_folds"]
    cb_early_stop: int = config["catboost"]["early_stopping_rounds"]
    optuna_trials: int = config.get("optuna", {}).get("n_trials", 100)

    logger.info(
        f"Config loaded — seed={seed}, n_folds={n_folds}, "
        f"CB_early_stop={cb_early_stop}, optuna_trials={optuna_trials}"
    )
    logger.info(f"CatBoost strong params: {CB_STRONG_PARAMS}")

    # 2. Raw data
    logger.info("Loading raw data...")
    train_df, test_df = load_raw_data(config)
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    # 3. Feature engineering (lag-only)
    logger.info("Running feature engineering pipeline (lag-only)...")
    train_df, test_df = run_feature_pipeline(train_df, test_df, config)

    # 4. Build feature column list
    feature_cols = get_feature_columns(train_df, test_df, config)
    logger.info(f"Using {len(feature_cols)} features: {feature_cols}")

    # 5. Prepare arrays
    target: str = config["target"]
    X: np.ndarray = train_df[feature_cols].values.astype(np.float32)
    y: np.ndarray = train_df[target].values.astype(np.float32)
    X_test: np.ndarray = test_df[feature_cols].values.astype(np.float32)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # 6. Train LightGBM
    logger.info("=" * 70)
    logger.info("Training LightGBM (config params)...")
    oof_lgb, test_lgb, r2_lgb = train_lgbm_cv(X, y, X_test, config, kf)
    logger.info(f"LightGBM OOF R²: {r2_lgb:.6f}")

    # 7. Train XGBoost
    logger.info("=" * 70)
    logger.info("Training XGBoost (config params)...")
    oof_xgb, test_xgb, r2_xgb = train_xgb_cv(X, y, X_test, config, kf)
    logger.info(f"XGBoost OOF R²: {r2_xgb:.6f}")

    # 8. Train CatBoost (single seed, strong params)
    logger.info("=" * 70)
    logger.info("Training CatBoost (strong params, single seed=42)...")
    cb_params_seed42 = {**CB_STRONG_PARAMS, "random_seed": 42}
    oof_cb, test_cb, r2_cb = train_catboost_cv(
        X, y, X_test, kf, n_folds,
        cb_params=cb_params_seed42,
        early_stopping_rounds=cb_early_stop,
        label="CatBoost-strong",
    )
    logger.info(f"CatBoost (strong, seed=42) OOF R²: {r2_cb:.6f}")

    # 9. Train CatBoost multi-seed average (seeds 42, 123, 2024)
    logger.info("=" * 70)
    logger.info(f"Training CatBoost multi-seed average (seeds={CB_SEEDS})...")
    oof_cb_ms, test_cb_ms, r2_cb_ms = train_catboost_multiseed(
        X, y, X_test, kf, n_folds,
        early_stopping_rounds=cb_early_stop,
        seeds=CB_SEEDS,
    )
    logger.info(f"CatBoost (3-seed avg) OOF R²: {r2_cb_ms:.6f}")

    # 10. Evaluate all fixed blends (using single-seed CB)
    logger.info("=" * 70)
    logger.info("Evaluating fixed blend weights...")
    blend_results: dict[str, float] = {}
    blend_test_preds: dict[str, np.ndarray] = {}

    for blend_name, (w_cb, w_lgb, w_xgb) in FIXED_BLENDS.items():
        oof_blend = w_cb * oof_cb + w_lgb * oof_lgb + w_xgb * oof_xgb
        r2_blend = float(r2_score(y, oof_blend))
        blend_results[blend_name] = r2_blend
        blend_test_preds[blend_name] = (
            w_cb * test_cb + w_lgb * test_lgb + w_xgb * test_xgb
        )
        logger.info(
            f"  {blend_name}: CB={w_cb:.2f} LGB={w_lgb:.2f} XGB={w_xgb:.2f} "
            f"→ OOF R²={r2_blend:.6f}"
        )

    # 11. Optuna optimal weights (using single-seed CB)
    logger.info("=" * 70)
    logger.info(f"Running Optuna weight search ({optuna_trials} trials)...")
    w_cb_opt, w_lgb_opt, w_xgb_opt, r2_optuna = optimise_ensemble_weights(
        oof_cb, oof_lgb, oof_xgb, y, n_trials=optuna_trials
    )
    optuna_label = (
        f"Optuna (CB={w_cb_opt:.3f} LGB={w_lgb_opt:.3f} XGB={w_xgb_opt:.3f})"
    )
    blend_results[optuna_label] = r2_optuna
    blend_test_preds[optuna_label] = (
        w_cb_opt * test_cb + w_lgb_opt * test_lgb + w_xgb_opt * test_xgb
    )

    # 12. Seed-avg CB + LGB blend (no XGB — hari-om09 style)
    #     Use Optuna to find best (w_cb_ms, w_lgb) split
    logger.info("=" * 70)
    logger.info("Evaluating seed-avg CB + LGB blends...")

    # Fixed: 0.84 seed-avg CB + 0.16 LGB
    seed_avg_fixed_label = "Seed-avg CB84 + LGB16"
    oof_sa_fixed = 0.84 * oof_cb_ms + 0.16 * oof_lgb
    r2_sa_fixed = float(r2_score(y, oof_sa_fixed))
    blend_results[seed_avg_fixed_label] = r2_sa_fixed
    blend_test_preds[seed_avg_fixed_label] = 0.84 * test_cb_ms + 0.16 * test_lgb
    logger.info(f"  {seed_avg_fixed_label}: OOF R²={r2_sa_fixed:.6f}")

    # Optuna: find best split between seed-avg CB and LGB
    def _sa_objective(trial: optuna.Trial) -> float:
        w = trial.suggest_float("w_cb_ms", 0.0, 1.0)
        blended = w * oof_cb_ms + (1.0 - w) * oof_lgb
        return float(r2_score(y, blended))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sa_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=OPTUNA_SEED),
    )
    sa_study.optimize(_sa_objective, n_trials=optuna_trials, show_progress_bar=False)
    w_cb_ms_opt: float = sa_study.best_params["w_cb_ms"]
    r2_sa_opt: float = sa_study.best_value
    seed_avg_opt_label = f"Seed-avg CB({w_cb_ms_opt:.3f}) + LGB({1.0 - w_cb_ms_opt:.3f})"
    blend_results[seed_avg_opt_label] = r2_sa_opt
    blend_test_preds[seed_avg_opt_label] = (
        w_cb_ms_opt * test_cb_ms + (1.0 - w_cb_ms_opt) * test_lgb
    )
    logger.info(
        f"  Seed-avg Optuna: w_cb_ms={w_cb_ms_opt:.4f} → OOF R²={r2_sa_opt:.6f}"
    )

    # 13. Pick the best blend
    best_blend_label = max(blend_results, key=lambda k: blend_results[k])
    best_r2 = blend_results[best_blend_label]
    best_test_preds = blend_test_preds[best_blend_label]

    logger.info("=" * 70)
    logger.info(f"Best blend: '{best_blend_label}' with OOF R²={best_r2:.6f}")

    # 14. Save submission
    submission_path = save_submission(
        test_df, best_test_preds, config, best_r2, best_blend_label
    )

    # 15. Print full summary
    _print_summary(
        r2_lgb=r2_lgb,
        r2_xgb=r2_xgb,
        r2_cb=r2_cb,
        r2_cb_multiseed=r2_cb_ms,
        blend_results=blend_results,
        best_blend_label=best_blend_label,
        best_r2=best_r2,
        submission_path=submission_path,
    )


if __name__ == "__main__":
    main()
