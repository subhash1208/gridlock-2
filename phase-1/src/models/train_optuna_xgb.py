"""Optuna hyperparameter tuning for XGBoost — optimizes on Day-49 OOF R².

XGBoost currently gets 70% of blend weight but uses GENERIC params.
This tunes XGB specifically, including testing Tweedie vs MSE objective.
The objective signal is the out-of-fold R² on Day-49 rows, which gives a
leakage-free measure of generalisation without any external GT file.

Run from the Gridlock-2/ directory:
    python src/models/train_optuna_xgb.py               # 30 trials (default)
    python src/models/train_optuna_xgb.py --n-trials 50

Best params are saved to src/configs/optimized_xgb_params.json after the study.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
SEED: int = 42
N_FOLDS: int = 5
EARLY_STOPPING_PATIENCE: int = 100
STUDY_NAME: str = "gridlock-xgb-optuna"
CONFIGS_DIR: Path = PROJECT_ROOT / "src" / "configs"
OUTPUT_PATH: Path = CONFIGS_DIR / "optimized_xgb_params.json"

# ---------------------------------------------------------------------------
# Dependency guards
# ---------------------------------------------------------------------------
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
except ImportError as exc:
    raise ImportError("optuna required. Install: pip install optuna") from exc

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError("xgboost required. Install: pip install xgboost") from exc

from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from src.utils.training import load_processed_data


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def build_objective(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "demand",
) -> Any:
    """Build Optuna objective closure for XGBoost tuning.

    The objective is the out-of-fold R² on Day-49 rows, scaled to [0, 100].
    Day-49 is the held-out prediction day, giving a direct generalisation
    signal without requiring any external GT file.

    Args:
        train: Pre-processed training DataFrame.
        test: Pre-processed test DataFrame with ``Index`` column.
        feature_cols: Feature column names.
        target: Target column name.

    Returns:
        Callable objective(trial) -> float (D49-OOF R² score 0-100).
    """
    # Boolean mask for Day-49 rows — used as the OOF evaluation set.
    d49_mask: np.ndarray = train["day"].values == 49

    def objective(trial: optuna.Trial) -> float:
        """Single Optuna trial for XGBoost — returns Day-49 OOF R²."""
        # Choose between MSE and Tweedie objective
        use_tweedie: bool = trial.suggest_categorical("use_tweedie", [True, False])

        if use_tweedie:
            tweedie_power: float = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
            obj = "reg:tweedie"
            eval_metric = f"tweedie-nloglik@{tweedie_power}"
        else:
            tweedie_power = 0.0
            obj = "reg:squarederror"
            eval_metric = "rmse"

        params: dict[str, Any] = {
            "objective": obj,
            "n_estimators": trial.suggest_int("n_estimators", 1000, 5000, step=500),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 5.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            "random_state": SEED,
            "n_jobs": -1,
            "verbosity": 0,
            "tree_method": "hist",
            "eval_metric": eval_metric,
            "early_stopping_rounds": EARLY_STOPPING_PATIENCE,
        }

        if use_tweedie:
            params["tweedie_variance_power"] = tweedie_power

        d49_weight: float = trial.suggest_float("d49_sample_weight", 1.0, 5.0)

        X = train[feature_cols].values
        y = train[target].values

        sample_weights = np.where(train["day"].values == 49, d49_weight, 1.0)

        # Accumulate OOF predictions only for Day-49 rows.
        oof_d49_preds = np.zeros(d49_mask.sum())
        d49_true = y[d49_mask]

        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
            model = xgb.XGBRegressor(**params)
            model.fit(
                X[tr_idx],
                y[tr_idx],
                sample_weight=sample_weights[tr_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                verbose=False,
            )

            # Collect OOF preds for Day-49 validation rows in this fold.
            val_d49_mask = d49_mask[val_idx]
            if val_d49_mask.any():
                val_d49_idx = val_idx[val_d49_mask]
                global_d49_positions = np.where(d49_mask)[0]
                local_positions = np.where(
                    np.isin(global_d49_positions, val_d49_idx)
                )[0]
                oof_d49_preds[local_positions] = model.predict(X[val_d49_idx])

            # Intermediate pruning on partial D49-OOF R² after each fold.
            if d49_true.shape[0] > 0 and oof_d49_preds.any():
                partial_r2 = r2_score(d49_true, np.clip(oof_d49_preds, 0.0, 1.0))
                intermediate_score = max(0.0, 100.0 * partial_r2)
                trial.report(intermediate_score, step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        oof_d49_preds = np.clip(oof_d49_preds, 0.0, 1.0)
        d49_r2 = r2_score(d49_true, oof_d49_preds)
        final_score = max(0.0, 100.0 * d49_r2)

        obj_label = f"tweedie(p={tweedie_power:.2f})" if use_tweedie else "mse"
        logger.info(
            f"  Trial {trial.number:>3} | D49-OOF R²: {final_score:.4f} | "
            f"obj={obj_label} n_est={params['n_estimators']} "
            f"lr={params['learning_rate']:.4f} depth={params['max_depth']} "
            f"d49w={d49_weight:.2f}"
        )
        return final_score

    return objective


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_best_params(study: optuna.Study, n_trials: int) -> Path:
    """Save the best XGBoost params to JSON.

    Args:
        study: Completed Optuna study.
        n_trials: Number of trials run.

    Returns:
        Path to saved JSON file.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    best = study.best_trial
    params = dict(best.params)
    d49_weight = params.pop("d49_sample_weight", 2.0)
    use_tweedie = params.pop("use_tweedie", False)
    tweedie_power = params.pop("tweedie_variance_power", 0.0)

    output: dict[str, Any] = {
        "best_score": best.value,
        "best_params": params,
        "use_tweedie": use_tweedie,
        "tweedie_variance_power": tweedie_power if use_tweedie else None,
        "d49_sample_weight": d49_weight,
        "n_trials": n_trials,
        "study_name": STUDY_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=4), encoding="utf-8")
    logger.info(f"Best XGB params saved → {OUTPUT_PATH}")
    return OUTPUT_PATH


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Optuna XGBoost hyperparameter search."""
    parser = argparse.ArgumentParser(
        description="Optuna XGBoost tuning — optimises on Day-49 OOF R²"
    )
    parser.add_argument(
        "--n-trials", type=int, default=30,
        help="Number of Optuna trials (default: 30)",
    )
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    logger.info("=" * 60)
    logger.info("  GRIDLOCK — Optuna XGBoost Hyperparameter Tuning")
    logger.info(f"  Trials: {args.n_trials} | Seed: {SEED} | Folds: {N_FOLDS}")
    logger.info(f"  Search space includes: MSE vs Tweedie objective")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("Loading pre-processed data...")
    train, test, feature_cols = load_processed_data()
    logger.info(f"  train: {train.shape} | test: {test.shape} | features: {len(feature_cols)}")

    # 2. Run study
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = TPESampler(seed=SEED)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=2)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=STUDY_NAME,
    )

    objective_fn = build_objective(
        train=train,
        test=test,
        feature_cols=feature_cols,
    )

    t_start = time.time()
    study.optimize(objective_fn, n_trials=args.n_trials, show_progress_bar=False)
    elapsed = time.time() - t_start

    # 3. Report
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])

    logger.info("=" * 60)
    logger.info(f"  Study complete in {elapsed / 60:.1f} min")
    logger.info(f"  Completed: {completed} | Pruned: {pruned}")
    logger.info(f"  Best D49-OOF R²: {study.best_value:.4f}")
    logger.info(f"  Best trial #: {study.best_trial.number}")
    logger.info("  Best params:")
    for k, v in study.best_trial.params.items():
        logger.info(f"    {k}: {v}")
    logger.info("=" * 60)

    # 4. Save
    save_best_params(study, n_trials=args.n_trials)
    logger.info("Done.")


if __name__ == "__main__":
    main()
