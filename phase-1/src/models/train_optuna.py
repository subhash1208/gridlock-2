"""Optuna hyperparameter tuning for LightGBM — optimizes on Day-49 OOF R².

Each trial runs 5-fold cross-validation and returns the out-of-fold R² score
on Day-49 rows as the objective.  This avoids any dependency on external GT
files and gives a robust, leakage-free tuning signal.

Run from the Gridlock-2/ directory:
    python src/models/train_optuna.py                  # 50 trials (default)
    python src/models/train_optuna.py --n-trials 100   # custom trial count

Best params are saved to src/configs/optimized_params.json after the study.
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
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
SEED: int = 42
N_FOLDS: int = 5
EARLY_STOPPING_PATIENCE: int = 100  # faster than train_main's 300
STUDY_NAME: str = "gridlock-lgbm-optuna"
CONFIGS_DIR: Path = PROJECT_ROOT / "src" / "configs"
OUTPUT_PATH: Path = CONFIGS_DIR / "optimized_params.json"


# ---------------------------------------------------------------------------
# Dependency guards
# ---------------------------------------------------------------------------
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
except ImportError as exc:
    raise ImportError(
        "optuna is required for this script.\n"
        "Install it with:  pip install optuna"
    ) from exc

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError(
        "lightgbm is required for this script.\n"
        "Install it with:  pip install lightgbm"
    ) from exc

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
    """Build a closure that Optuna calls for each trial.

    The objective is the out-of-fold R² on Day-49 rows, scaled to [0, 100].
    Day-49 is the held-out prediction day, so this gives a direct signal on
    generalisation without requiring any external GT file.

    Args:
        train: Pre-processed training DataFrame.
        test: Pre-processed test DataFrame (must have ``Index`` column).
        feature_cols: Ordered list of feature column names.
        target: Name of the target column in ``train``.

    Returns:
        Callable ``objective(trial) -> float`` suitable for ``study.optimize``.
    """
    # Boolean mask for Day-49 rows — used as the OOF evaluation set.
    d49_mask: np.ndarray = train["day"].values == 49

    def objective(trial: optuna.Trial) -> float:
        """Single Optuna trial: train 5-fold CV, return Day-49 OOF R².

        Args:
            trial: Optuna trial object used to sample hyperparameters.

        Returns:
            Day-49 OOF R² score scaled to [0, 100].  Bad trials return 0.
        """
        params: dict[str, Any] = {
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": trial.suggest_int("n_estimators", 1000, 7000, step=500),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 512),
            "max_depth": trial.suggest_int("max_depth", -1, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.1),
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }

        d49_weight: float = trial.suggest_float("d49_sample_weight", 1.0, 5.0)

        X = train[feature_cols]
        y = train[target]

        sample_weights = np.where(train["day"] == 49, d49_weight, 1.0)

        # Accumulate OOF predictions only for Day-49 rows.
        oof_d49_preds = np.zeros(d49_mask.sum())
        d49_true = y.values[d49_mask]

        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
            model = lgb.LGBMRegressor(**params)
            model.fit(
                X.iloc[tr_idx],
                y.iloc[tr_idx],
                sample_weight=sample_weights[tr_idx],
                eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                callbacks=[
                    lgb.early_stopping(EARLY_STOPPING_PATIENCE, verbose=False),
                    lgb.log_evaluation(-1),  # silence per-iteration output
                ],
            )

            # Collect OOF preds for Day-49 validation rows in this fold.
            val_d49_mask = d49_mask[val_idx]
            if val_d49_mask.any():
                val_d49_idx = val_idx[val_d49_mask]
                oof_d49_preds[
                    np.where(d49_mask)[0][np.isin(np.where(d49_mask)[0], val_d49_idx)]
                    - np.where(d49_mask)[0][0]
                ] = model.predict(X.iloc[val_d49_idx])

            # Intermediate pruning on partial D49-OOF R² after each fold.
            if d49_true.shape[0] > 0 and oof_d49_preds.any():
                partial_r2 = r2_score(d49_true, np.clip(oof_d49_preds, 0.0, 1.0))
                intermediate_score = max(0.0, 100.0 * partial_r2)
                trial.report(intermediate_score, step=fold_idx)
                if trial.should_prune():
                    logger.debug(
                        f"  Trial {trial.number} pruned at fold {fold_idx} "
                        f"(score={intermediate_score:.2f})"
                    )
                    raise optuna.TrialPruned()

        # Final D49-OOF score
        oof_d49_preds = np.clip(oof_d49_preds, 0.0, 1.0)
        d49_r2 = r2_score(d49_true, oof_d49_preds)
        final_score = max(0.0, 100.0 * d49_r2)

        logger.info(
            f"  Trial {trial.number:>3} | D49-OOF R²: {final_score:.4f} | "
            f"n_est={params['n_estimators']} lr={params['learning_rate']:.4f} "
            f"leaves={params['num_leaves']} d49w={d49_weight:.2f}"
        )
        return final_score

    return objective


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------

def save_best_params(
    study: optuna.Study,
    n_trials: int,
) -> Path:
    """Persist the best trial's parameters to ``configs/optimized_params.json``.

    Args:
        study: Completed Optuna study object.
        n_trials: Total number of trials that were run.

    Returns:
        Path to the saved JSON file.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    best = study.best_trial
    d49_weight = best.params.pop("d49_sample_weight", 2.0)

    output: dict[str, Any] = {
        "best_score": best.value,
        "best_params": best.params,
        "d49_sample_weight": d49_weight,
        "n_trials": n_trials,
        "study_name": STUDY_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=4), encoding="utf-8")
    logger.info(f"Best params saved → {OUTPUT_PATH}")
    return OUTPUT_PATH


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Optuna hyperparameter search and save the best params to JSON."""
    parser = argparse.ArgumentParser(
        description="Optuna LightGBM tuning — optimises on Day-49 OOF R²"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Number of Optuna trials to run (default: 50)",
    )
    args = parser.parse_args()

    # Seed everything for reproducibility
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass

    logger.info("=" * 60)
    logger.info("  GRIDLOCK — Optuna LightGBM Hyperparameter Tuning")
    logger.info(f"  Trials: {args.n_trials} | Seed: {SEED} | Folds: {N_FOLDS}")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("Loading pre-processed data...")
    train, test, feature_cols = load_processed_data()

    # 2. Build and run study
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # suppress trial spam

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
    logger.info(f"Starting Optuna study '{STUDY_NAME}' — {args.n_trials} trials...")

    study.optimize(
        objective_fn,
        n_trials=args.n_trials,
        show_progress_bar=False,
    )

    elapsed = time.time() - t_start

    # 3. Report results
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])

    logger.info("=" * 60)
    logger.info(f"  Study complete in {elapsed / 60:.1f} min")
    logger.info(f"  Completed trials : {completed}")
    logger.info(f"  Pruned trials    : {pruned}")
    logger.info(f"  Best D49-OOF R²  : {study.best_value:.4f}")
    logger.info(f"  Best trial #     : {study.best_trial.number}")
    logger.info("  Best params:")
    for k, v in study.best_trial.params.items():
        logger.info(f"    {k}: {v}")
    logger.info("=" * 60)

    # 4. Save best params
    output_path = save_best_params(study, n_trials=args.n_trials)
    logger.info(f"Done. Apply params from: {output_path}")


if __name__ == "__main__":
    main()
