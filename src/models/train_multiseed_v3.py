"""Multi-seed averaging for the GridSense-AI v3 feature pipeline.

Runs the same v3 feature engineering pipeline as train_main.py (deterministic,
executed once), then trains LightGBM 5-fold CV with 5 different seeds
[42, 49, 56, 63, 70].  The 5 test prediction arrays are averaged into a final
submission.  Variance reduction via seed diversity — same technique as the
naksshhh multi-seed approach but applied to the stronger v3 feature set.

Key design decisions:
  - Feature engineering runs ONCE (deterministic — no randomness in pipeline).
  - Only the KFold split and LGBM random_state vary per seed.
  - LGBM_PARAMS, EARLY_STOPPING_PATIENCE, D49_SAMPLE_WEIGHT, N_FOLDS are
    imported from train_main to guarantee exact parity.
  - Per-seed OOF scores and the averaged OOF score are both reported.
  - Day-49-only OOF is reported as the honest leaderboard proxy.

Run from the gridlock-2/ directory:
    python src/models/train_multiseed_v3.py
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
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.models.train_main import (
    D49_SAMPLE_WEIGHT,
    EARLY_STOPPING_PATIENCE,
    LGBM_PARAMS,
    N_FOLDS,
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG: str = "lgbm-v3-multiseed"
FEATURE_TAG: str = "d49-ratio-5seeds"
SUBMISSION_FILENAME: str = "submission_multiseed_v3.csv"
MODEL_SAVE_PATH: str = "models/lgbm_multiseed_models.pkl"

MULTI_SEEDS: list[int] = [42, 49, 56, 63, 70]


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
# Single-seed CV training
# ---------------------------------------------------------------------------


def train_one_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Train LightGBM 5-fold CV for a single seed using v3 hyperparameters.

    Mirrors train_main.train_and_predict exactly, but accepts an explicit
    ``seed`` argument so the KFold split and LGBM random_state both vary
    across the multi-seed loop.

    Day-49 rows receive sample_weight=D49_SAMPLE_WEIGHT (2.0) to align with
    the test-day distribution.  Per-fold Day-49-only OOF is logged as the
    honest leaderboard proxy.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column (``'demand'``).
        seed: Random seed for KFold and LGBM random_state.

    Returns:
        Tuple of:
            - test_preds: Averaged test predictions across all folds (shape N,).
            - oof_preds: OOF predictions on training set (shape M,).
            - cv_r2: Overall out-of-fold R² score.
            - models: List of fitted LGBMRegressor objects (one per fold).
    """
    set_all_seeds(seed)

    # Override random_state in LGBM_PARAMS for this seed
    params: dict[str, Any] = {**LGBM_PARAMS, "random_state": seed}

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

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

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
                f"    Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"D49-OOF: {d49_score:.2f} | "
                f"Trees: {model.best_iteration_} | "
                f"Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"    Fold {fold}/{N_FOLDS} | OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )

    cv_r2 = r2_score(y, oof_preds)
    competition_score = max(0.0, 100.0 * cv_r2)

    logger.info(f"  ── Seed {seed} OOF (all data): {competition_score:.4f} ──")
    if d49_mask.sum() > 0:
        d49_oof_r2 = r2_score(y[d49_mask], oof_preds[d49_mask])
        d49_oof_score = max(0.0, 100.0 * d49_oof_r2)
        logger.info(
            f"  ── Seed {seed} OOF (Day 49):  {d49_oof_score:.4f}"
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
    """Write the multi-seed averaged submission CSV with artifact metadata.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of averaged demand predictions (same length as test_df).
        config: Config dict with ``paths.submissions``.
        cv_r2: Averaged OOF R² across all seeds (used for version tagging).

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
        model_name="LightGBM-MultiSeed-v3",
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
# Summary reporter
# ---------------------------------------------------------------------------


def _print_summary(
    seed_results: list[dict[str, Any]],
    avg_r2: float,
    d49_avg_r2: float | None,
    submission_path: Path,
    save_path: Path,
) -> None:
    """Log a formatted per-seed and final averaged summary.

    Args:
        seed_results: List of dicts with keys ``seed``, ``r2``, and
            ``d49_r2`` for each completed seed run.
        avg_r2: Averaged OOF R² computed from the mean of all seed OOF arrays.
        d49_avg_r2: Averaged Day-49-only OOF R² (None if no Day-49 rows).
        submission_path: Path where the final submission CSV was saved.
        save_path: Path where the model pickle was saved.
    """
    sep = "=" * 70
    logger.info(sep)
    logger.info("  MULTI-SEED v3 TRAINING SUMMARY")
    logger.info(f"  Seeds: {MULTI_SEEDS}")
    logger.info(f"  Feature pipeline: GridSense-AI v3 (d49-ratio)")
    logger.info(sep)
    for result in seed_results:
        s = result["seed"]
        r2 = result["r2"]
        score = max(0.0, 100.0 * r2)
        d49_r2 = result.get("d49_r2")
        if d49_r2 is not None:
            d49_score = max(0.0, 100.0 * d49_r2)
            logger.info(
                f"  Seed {s:>3d}  OOF: {score:.4f}  "
                f"D49-OOF: {d49_score:.4f}"
            )
        else:
            logger.info(f"  Seed {s:>3d}  OOF: {score:.4f}")
    logger.info(sep)
    avg_score = max(0.0, 100.0 * avg_r2)
    logger.info(f"  Averaged OOF R²  : {avg_r2:.6f}  (score: {avg_score:.4f})")
    if d49_avg_r2 is not None:
        d49_avg_score = max(0.0, 100.0 * d49_avg_r2)
        logger.info(
            f"  Averaged D49-OOF : {d49_avg_r2:.6f}  "
            f"(score: {d49_avg_score:.4f})  ← best LB proxy"
        )
    logger.info(sep)
    logger.info(f"  Models saved     : {save_path}")
    logger.info(f"  Submission file  : {submission_path}")
    logger.info(sep)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """End-to-end multi-seed v3 pipeline.

    Pipeline steps:
        1. Load config and raw data.
        2. Run v3 feature engineering ONCE (deterministic — no randomness).
        3. For each seed in MULTI_SEEDS:
           a. Set all random seeds.
           b. Train LightGBM 5-fold CV with that seed.
           c. Record per-seed OOF R² and Day-49-only OOF R².
        4. Average the 5 test prediction arrays → final submission.
        5. Compute averaged OOF R² from the mean of all seed OOF arrays.
        6. Save all models to models/lgbm_multiseed_models.pkl.
        7. Save submission CSV + JSON metadata artifact.
        8. Print per-seed and final summary.
    """
    t_start = time.time()

    # 1. Config
    config = load_config()
    logger.info(
        f"Config loaded — seed={config['seed']}, n_folds={config['n_folds']}"
    )

    logger.info("=" * 60)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Multi-Seed v3 Training")
    logger.info(f"  Seeds: {MULTI_SEEDS}")
    logger.info("=" * 60)

    # 2. Raw data (loaded once — feature engineering is deterministic)
    logger.info("Loading raw data...")
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"Train: {train_raw.shape} "
        f"(Day 48: {(train_raw['day'] == 48).sum()} rows, "
        f"Day 49: {(train_raw['day'] == 49).sum()} rows) | "
        f"Test: {test_raw.shape}"
    )

    # 3. v3 feature engineering — runs ONCE, same features for all seeds
    logger.info("Running GridSense-AI v3 feature engineering pipeline (once)...")
    train, test, feature_cols, _encoders = build_v3_features(train_raw, test_raw)
    logger.info(
        f"Feature engineering complete — {len(feature_cols)} features"
    )

    target: str = config["target"]
    d49_mask = (train["day"] == 49).values
    y = train[target]

    # 4. Multi-seed training loop
    all_oof_preds: list[np.ndarray] = []
    all_test_preds: list[np.ndarray] = []
    all_models: list[dict[str, Any]] = []
    seed_results: list[dict[str, Any]] = []

    for i, seed in enumerate(MULTI_SEEDS, start=1):
        logger.info("=" * 60)
        logger.info(f"  SEED {seed}  ({i}/{len(MULTI_SEEDS)})")
        logger.info("=" * 60)

        test_preds, oof_preds, cv_r2, models = train_one_seed(
            train, test, feature_cols, target, seed
        )

        all_oof_preds.append(oof_preds)
        all_test_preds.append(test_preds)
        all_models.append({"seed": seed, "models": models})

        result: dict[str, Any] = {"seed": seed, "r2": cv_r2}
        if d49_mask.sum() > 0:
            d49_r2 = float(r2_score(y[d49_mask], oof_preds[d49_mask]))
            result["d49_r2"] = d49_r2
        seed_results.append(result)

        logger.info(
            f"Seed {seed} complete — OOF R²: {cv_r2:.6f}  "
            f"(score: {max(0.0, 100.0 * cv_r2):.4f})"
        )

    # 5. Average predictions across all seeds
    logger.info("=" * 60)
    logger.info("Averaging predictions across all seeds...")
    final_test_preds: np.ndarray = np.mean(
        np.stack(all_test_preds, axis=0), axis=0
    )
    final_oof_preds: np.ndarray = np.mean(
        np.stack(all_oof_preds, axis=0), axis=0
    )
    avg_r2: float = float(r2_score(y, final_oof_preds))
    avg_score = max(0.0, 100.0 * avg_r2)
    logger.info(f"Averaged OOF R²: {avg_r2:.6f}  (score: {avg_score:.4f})")

    d49_avg_r2: float | None = None
    if d49_mask.sum() > 0:
        d49_avg_r2 = float(r2_score(y[d49_mask], final_oof_preds[d49_mask]))
        d49_avg_score = max(0.0, 100.0 * d49_avg_r2)
        logger.info(
            f"Averaged D49-OOF R²: {d49_avg_r2:.6f}  "
            f"(score: {d49_avg_score:.4f})  ← best LB proxy"
        )

    # 6. Save all models to disk
    save_path = Path(MODEL_SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(
            {
                "seeds": MULTI_SEEDS,
                "seed_models": all_models,
                "feature_cols": feature_cols,
                "avg_oof_r2": avg_r2,
                "seed_results": seed_results,
                "model_tag": MODEL_TAG,
                "feature_tag": FEATURE_TAG,
            },
            f,
        )
    logger.info(f"Models saved → {save_path}")

    # 7. Save submission
    submission_path = save_submission(test, final_test_preds, config, avg_r2)

    # 8. Final summary
    total_time = time.time() - t_start
    _print_summary(seed_results, avg_r2, d49_avg_r2, submission_path, save_path)
    logger.info(f"  Total time: {total_time / 60:.1f} min")


if __name__ == "__main__":
    main()
