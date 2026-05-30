"""Multi-model ensemble with log1p target transform — GridSense-AI v3.

Trains LightGBM, XGBoost, and CatBoost on log1p(demand) using the same v3
feature pipeline as train_main.py.  Optuna (50 trials) finds optimal blend
weights on OOF predictions evaluated in raw-demand space (expm1 back-transform).
Final predictions are clipped to [0, 1] before submission.

Key design decisions:
  - Feature engineering runs ONCE (deterministic — shared with train_main.py).
  - All 3 models share the same KFold instance (seed=42) for fair comparison.
  - All 3 models use Day-49 sample weighting (×2.0).
  - Training and OOF predictions stay in log space; Optuna evaluates R² on
    expm1(blend) vs raw demand for an honest competition-metric signal.
  - Per-model OOF R² (raw demand) and final blend R² are both reported.
  - Day-49-only OOF R² for the blend is reported as the honest LB proxy.

Run from the gridlock-2/ directory:
    python src/models/train_ensemble_v3.py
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
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.models.train_main import (
    D49_SAMPLE_WEIGHT,
    EARLY_STOPPING_PATIENCE,
    N_FOLDS,
    SEED,
    build_v3_features,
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
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG: str = "ensemble-v3-log1p"
FEATURE_TAG: str = "lgb-xgb-cb-log1p"
SUBMISSION_FILENAME: str = "submission_ensemble_v3.csv"
MODEL_SAVE_PATH: str = "models/ensemble_v3_models.pkl"

OPTUNA_N_TRIALS: int = 50

# LightGBM — same aggressive params as train_main.py
LGB_PARAMS: dict[str, Any] = {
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

# XGBoost
XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "n_estimators": 5000,
    "learning_rate": 0.02,
    "max_depth": 8,
    "min_child_weight": 15,
    "subsample": 0.75,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.05,
    "reg_lambda": 0.1,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}

# CatBoost
CB_PARAMS: dict[str, Any] = {
    "iterations": 5000,
    "learning_rate": 0.02,
    "depth": 8,
    "l2_leaf_reg": 3.0,
    "random_strength": 0.5,
    "bagging_temperature": 0.8,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "random_seed": 42,
    "verbose": 0,
}


# ---------------------------------------------------------------------------
# Seed helper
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
# LightGBM 5-fold CV (log space)
# ---------------------------------------------------------------------------


def train_lgb(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    y_log: np.ndarray,
    sample_weights: np.ndarray,
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray]:
    """Train LightGBM 5-fold CV on log1p(demand).

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        y_log: log1p-transformed demand target (shape N,).
        sample_weights: Per-row sample weights (Day-49 × 2.0).
        kf: Shared KFold instance.

    Returns:
        Tuple of:
            - oof_log: OOF predictions in log space (shape N,).
            - test_log: Averaged test predictions in log space (shape M,).
    """
    logger.info("[LGB] Starting LightGBM 5-fold CV (log1p target)...")
    X = train[feature_cols]
    X_test = test[feature_cols]

    oof_log = np.zeros(len(train))
    test_log = np.zeros(len(test))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(
            X.iloc[tr_idx],
            y_log[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X.iloc[val_idx], y_log[val_idx])],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_PATIENCE, verbose=False),
                lgb.log_evaluation(500),
            ],
        )
        oof_log[val_idx] = model.predict(X.iloc[val_idx])
        test_log += model.predict(X_test) / N_FOLDS

        elapsed = time.time() - t0
        fold_r2 = r2_score(y_log[val_idx], oof_log[val_idx])
        logger.info(
            f"  [LGB] Fold {fold}/{N_FOLDS} | log-OOF R²: {fold_r2:.6f} | "
            f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
        )

    lgb_r2_log = r2_score(y_log, oof_log)
    logger.info(f"[LGB] Overall log-OOF R²: {lgb_r2_log:.6f}")
    return oof_log, test_log


# ---------------------------------------------------------------------------
# XGBoost 5-fold CV (log space)
# ---------------------------------------------------------------------------


def train_xgb(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    y_log: np.ndarray,
    sample_weights: np.ndarray,
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray]:
    """Train XGBoost 5-fold CV on log1p(demand).

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        y_log: log1p-transformed demand target (shape N,).
        sample_weights: Per-row sample weights (Day-49 × 2.0).
        kf: Shared KFold instance.

    Returns:
        Tuple of:
            - oof_log: OOF predictions in log space (shape N,).
            - test_log: Averaged test predictions in log space (shape M,).
    """
    logger.info("[XGB] Starting XGBoost 5-fold CV (log1p target)...")
    X = train[feature_cols].values
    X_test = test[feature_cols].values

    oof_log = np.zeros(len(train))
    test_log = np.zeros(len(test))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = xgb.XGBRegressor(
            **XGB_PARAMS,
            early_stopping_rounds=100,
        )
        model.fit(
            X[tr_idx],
            y_log[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=[(X[val_idx], y_log[val_idx])],
            verbose=False,
        )
        oof_log[val_idx] = model.predict(X[val_idx])
        test_log += model.predict(X_test) / N_FOLDS

        elapsed = time.time() - t0
        fold_r2 = r2_score(y_log[val_idx], oof_log[val_idx])
        logger.info(
            f"  [XGB] Fold {fold}/{N_FOLDS} | log-OOF R²: {fold_r2:.6f} | "
            f"Trees: {model.best_iteration} | Time: {elapsed:.1f}s"
        )

    xgb_r2_log = r2_score(y_log, oof_log)
    logger.info(f"[XGB] Overall log-OOF R²: {xgb_r2_log:.6f}")
    return oof_log, test_log


# ---------------------------------------------------------------------------
# CatBoost 5-fold CV (log space)
# ---------------------------------------------------------------------------


def train_cb(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    y_log: np.ndarray,
    sample_weights: np.ndarray,
    kf: KFold,
) -> tuple[np.ndarray, np.ndarray]:
    """Train CatBoost 5-fold CV on log1p(demand).

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        y_log: log1p-transformed demand target (shape N,).
        sample_weights: Per-row sample weights (Day-49 × 2.0).
        kf: Shared KFold instance.

    Returns:
        Tuple of:
            - oof_log: OOF predictions in log space (shape N,).
            - test_log: Averaged test predictions in log space (shape M,).
    """
    logger.info("[CB] Starting CatBoost 5-fold CV (log1p target)...")
    X = train[feature_cols].values
    X_test = test[feature_cols].values

    oof_log = np.zeros(len(train))
    test_log = np.zeros(len(test))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = CatBoostRegressor(**CB_PARAMS)
        model.fit(
            X[tr_idx],
            y_log[tr_idx],
            sample_weight=sample_weights[tr_idx],
            eval_set=(X[val_idx], y_log[val_idx]),
            early_stopping_rounds=100,
        )
        oof_log[val_idx] = model.predict(X[val_idx])
        test_log += model.predict(X_test) / N_FOLDS

        elapsed = time.time() - t0
        fold_r2 = r2_score(y_log[val_idx], oof_log[val_idx])
        logger.info(
            f"  [CB] Fold {fold}/{N_FOLDS} | log-OOF R²: {fold_r2:.6f} | "
            f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
        )

    cb_r2_log = r2_score(y_log, oof_log)
    logger.info(f"[CB] Overall log-OOF R²: {cb_r2_log:.6f}")
    return oof_log, test_log


# ---------------------------------------------------------------------------
# Optuna blend weight optimisation
# ---------------------------------------------------------------------------


def optimise_blend_weights(
    lgb_oof_log: np.ndarray,
    xgb_oof_log: np.ndarray,
    cb_oof_log: np.ndarray,
    y_raw: np.ndarray,
    n_trials: int = OPTUNA_N_TRIALS,
) -> tuple[float, float, float]:
    """Find optimal blend weights via Optuna on OOF predictions.

    Weights are constrained to sum to 1.0 (Dirichlet-style simplex search).
    Objective: maximise R² of expm1(blend) vs raw demand.

    Args:
        lgb_oof_log: LightGBM OOF predictions in log space (shape N,).
        xgb_oof_log: XGBoost OOF predictions in log space (shape N,).
        cb_oof_log: CatBoost OOF predictions in log space (shape N,).
        y_raw: Raw (untransformed) demand values (shape N,).
        n_trials: Number of Optuna trials.

    Returns:
        Tuple of (w_lgb, w_xgb, w_cb) normalised to sum to 1.0.
    """
    logger.info(
        f"[Optuna] Optimising blend weights ({n_trials} trials)..."
    )

    def objective(trial: optuna.Trial) -> float:
        w_lgb = trial.suggest_float("w_lgb", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0)
        w_cb = trial.suggest_float("w_cb", 0.0, 1.0)
        total = w_lgb + w_xgb + w_cb
        if total < 1e-9:
            return 0.0
        # Normalise to simplex
        w_lgb /= total
        w_xgb /= total
        w_cb /= total
        blend_log = w_lgb * lgb_oof_log + w_xgb * xgb_oof_log + w_cb * cb_oof_log
        blend_raw = np.expm1(blend_log)
        return float(r2_score(y_raw, blend_raw))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    total = best["w_lgb"] + best["w_xgb"] + best["w_cb"]
    w_lgb = best["w_lgb"] / total
    w_xgb = best["w_xgb"] / total
    w_cb = best["w_cb"] / total

    best_r2 = study.best_value
    logger.info(
        f"[Optuna] Best blend weights — "
        f"LGB: {w_lgb:.4f}, XGB: {w_xgb:.4f}, CB: {w_cb:.4f}"
    )
    logger.info(
        f"[Optuna] Best OOF R² (raw demand): {best_r2:.6f}  "
        f"(score: {max(0.0, 100.0 * best_r2):.4f})"
    )
    return w_lgb, w_xgb, w_cb


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the ensemble submission CSV with artifact metadata.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of final demand predictions (same length as test_df).
        config: Config dict with ``paths.submissions``.
        cv_r2: Blend OOF R² used for version tagging in metadata.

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
        model_name="LightGBM+XGBoost+CatBoost-Ensemble-log1p",
    )

    logger.info(
        f"Submission saved → {submission_path} "
        f"({len(submission)} rows, columns: {list(submission.columns)})"
    )
    logger.info(
        f"Metadata saved  → {metadata_path} "
        f"(model={MODEL_TAG}, feature_tag={FEATURE_TAG}, ts={timestamp_tag})"
    )
    return submission_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """End-to-end ensemble pipeline with log1p transform.

    Pipeline steps:
        1. Load config and raw data.
        2. Run v3 feature engineering ONCE (deterministic).
        3. Transform target: y_log = log1p(demand).
        4. Build shared KFold(n_splits=5, shuffle=True, random_state=42).
        5. Train LightGBM 5-fold CV → OOF + test predictions (log space).
        6. Train XGBoost 5-fold CV → OOF + test predictions (log space).
        7. Train CatBoost 5-fold CV → OOF + test predictions (log space).
        8. Report per-model OOF R² on raw demand (expm1 back-transform).
        9. Optuna (50 trials) → optimal blend weights on OOF R² (raw demand).
        10. Apply weights to test predictions in log space.
        11. Convert: final = expm1(blend_log), clip to [0, 1].
        12. Save models + submission artifact.
    """
    t_start = time.time()

    # 1. Config + seeds
    config = load_config()
    set_all_seeds(SEED)
    logger.info(
        f"Config loaded — seed={config['seed']}, n_folds={config['n_folds']}"
    )

    logger.info("=" * 70)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Ensemble v3 (log1p transform)")
    logger.info("  Models: LightGBM + XGBoost + CatBoost")
    logger.info("  Target: log1p(demand) → expm1 back-transform")
    logger.info("=" * 70)

    # 2. Raw data
    logger.info("Loading raw data...")
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"Train: {train_raw.shape} "
        f"(Day 48: {(train_raw['day'] == 48).sum()} rows, "
        f"Day 49: {(train_raw['day'] == 49).sum()} rows) | "
        f"Test: {test_raw.shape}"
    )

    # 3. v3 feature engineering — runs ONCE
    logger.info("Running GridSense-AI v3 feature engineering pipeline (once)...")
    train, test, feature_cols, _encoders = build_v3_features(train_raw, test_raw)
    logger.info(f"Feature engineering complete — {len(feature_cols)} features")

    target: str = config["target"]
    y_raw: np.ndarray = train[target].values
    y_log: np.ndarray = np.log1p(y_raw)
    d49_mask: np.ndarray = (train["day"] == 49).values

    logger.info(
        f"Target transform: demand → log1p(demand) | "
        f"min={y_log.min():.4f}, max={y_log.max():.4f}, "
        f"mean={y_log.mean():.4f}"
    )

    # 4. Shared KFold + sample weights
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    sample_weights: np.ndarray = np.where(
        train["day"] == 49, D49_SAMPLE_WEIGHT, 1.0
    )

    # 5. LightGBM
    logger.info("=" * 70)
    lgb_oof_log, lgb_test_log = train_lgb(
        train, test, feature_cols, y_log, sample_weights, kf
    )
    lgb_r2_raw = r2_score(y_raw, np.expm1(lgb_oof_log))
    logger.info(
        f"[LGB] OOF R² (raw demand): {lgb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * lgb_r2_raw):.4f})"
    )

    # 6. XGBoost
    logger.info("=" * 70)
    xgb_oof_log, xgb_test_log = train_xgb(
        train, test, feature_cols, y_log, sample_weights, kf
    )
    xgb_r2_raw = r2_score(y_raw, np.expm1(xgb_oof_log))
    logger.info(
        f"[XGB] OOF R² (raw demand): {xgb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * xgb_r2_raw):.4f})"
    )

    # 7. CatBoost
    logger.info("=" * 70)
    cb_oof_log, cb_test_log = train_cb(
        train, test, feature_cols, y_log, sample_weights, kf
    )
    cb_r2_raw = r2_score(y_raw, np.expm1(cb_oof_log))
    logger.info(
        f"[CB] OOF R² (raw demand): {cb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * cb_r2_raw):.4f})"
    )

    # 8. Optuna blend weight search
    logger.info("=" * 70)
    w_lgb, w_xgb, w_cb = optimise_blend_weights(
        lgb_oof_log, xgb_oof_log, cb_oof_log, y_raw, n_trials=OPTUNA_N_TRIALS
    )

    # 9. Final blend OOF metrics
    blend_oof_log: np.ndarray = (
        w_lgb * lgb_oof_log + w_xgb * xgb_oof_log + w_cb * cb_oof_log
    )
    blend_oof_raw: np.ndarray = np.expm1(blend_oof_log)
    blend_r2: float = float(r2_score(y_raw, blend_oof_raw))
    blend_score = max(0.0, 100.0 * blend_r2)

    d49_blend_r2: float | None = None
    if d49_mask.sum() > 0:
        d49_blend_r2 = float(
            r2_score(y_raw[d49_mask], blend_oof_raw[d49_mask])
        )
        d49_blend_score = max(0.0, 100.0 * d49_blend_r2)
        logger.info(
            f"[Blend] Day-49-only OOF R²: {d49_blend_r2:.6f}  "
            f"(score: {d49_blend_score:.4f})  ← best LB proxy"
        )

    # 10. Apply weights to test predictions in log space
    final_log: np.ndarray = (
        w_lgb * lgb_test_log + w_xgb * xgb_test_log + w_cb * cb_test_log
    )

    # 11. Back-transform and clip
    final: np.ndarray = np.expm1(final_log)
    final = np.clip(final, 0.0, 1.0)
    logger.info(
        f"Final predictions — min={final.min():.6f}, "
        f"max={final.max():.6f}, mean={final.mean():.6f}"
    )

    # 12. Save models
    save_path = Path(MODEL_SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(
            {
                "feature_cols": feature_cols,
                "blend_weights": {"lgb": w_lgb, "xgb": w_xgb, "cb": w_cb},
                "blend_r2": blend_r2,
                "d49_blend_r2": d49_blend_r2,
                "per_model_r2_raw": {
                    "lgb": lgb_r2_raw,
                    "xgb": xgb_r2_raw,
                    "cb": cb_r2_raw,
                },
                "model_tag": MODEL_TAG,
                "feature_tag": FEATURE_TAG,
            },
            f,
        )
    logger.info(f"Models saved → {save_path}")

    # 13. Save submission
    submission_path = save_submission(test, final, config, blend_r2)

    # 14. Final summary
    total_time = time.time() - t_start
    sep = "=" * 70
    logger.info(sep)
    logger.info("  ENSEMBLE v3 (log1p) — FINAL SUMMARY")
    logger.info(sep)
    logger.info(
        f"  LGB  OOF R² (raw): {lgb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * lgb_r2_raw):.4f})"
    )
    logger.info(
        f"  XGB  OOF R² (raw): {xgb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * xgb_r2_raw):.4f})"
    )
    logger.info(
        f"  CB   OOF R² (raw): {cb_r2_raw:.6f}  "
        f"(score: {max(0.0, 100.0 * cb_r2_raw):.4f})"
    )
    logger.info(sep)
    logger.info(
        f"  Blend weights      : LGB={w_lgb:.4f}, "
        f"XGB={w_xgb:.4f}, CB={w_cb:.4f}"
    )
    logger.info(
        f"  Blend OOF R² (raw) : {blend_r2:.6f}  "
        f"(score: {blend_score:.4f})"
    )
    if d49_blend_r2 is not None:
        logger.info(
            f"  Blend D49-OOF R²   : {d49_blend_r2:.6f}  "
            f"(score: {max(0.0, 100.0 * d49_blend_r2):.4f})  ← best LB proxy"
        )
    logger.info(sep)
    logger.info(f"  Features used      : {len(feature_cols)}")
    logger.info(f"  Models saved       : {save_path}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info(sep)


if __name__ == "__main__":
    main()
