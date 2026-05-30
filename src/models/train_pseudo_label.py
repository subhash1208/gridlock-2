"""Traffic demand prediction — pseudo-labeling pipeline (GridSense-AI v3).

Two-round training strategy that gives the feature pipeline access to Day-49
demand patterns it cannot see during normal training:

  Round 1 — Train on original 77,299 rows → predict all 41,778 test rows.
  Round 2 — Concatenate original train + pseudo-labeled test (119,077 rows),
             re-run the full v3 feature pipeline on the expanded dataset so
             that target encoding, aggregate stats, and D49/D48 ratios all
             absorb Day-49 signal, then retrain and produce the final
             submission.

Key design decisions:
  - ALL test rows are pseudo-labeled (no confidence threshold) — the Round-1
    model is already at R²≈0.91, so predictions are reliable enough.
  - Original rows: weight = 1.0 (ground truth); Day-49 original rows get the
    standard ×D49_SAMPLE_WEIGHT boost on top.
  - Pseudo-labeled rows: weight = PSEUDO_WEIGHT (default 0.5) — less confident
    than ground truth but still informative.
  - Feature pipeline is re-run from scratch in Round 2 with the expanded
    training set so all statistics (target encoding, aggregates, D49 ratios)
    incorporate the pseudo-labeled Day-49 demand values.
  - Hyperparameters are identical between rounds (imported from train_main).
  - Only one pseudo-labeling iteration — diminishing returns and error
    amplification risk make additional rounds counterproductive.

Run from the gridlock-2/ directory:
    python src/models/train_pseudo_label.py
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
from sklearn.preprocessing import LabelEncoder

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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG: str = "lgbm-v3-pseudo"
FEATURE_TAG: str = "pseudo-labeled-119k"
SUBMISSION_FILENAME: str = "submission_pseudo_label.csv"
MODEL_SAVE_PATH: str = "models/lgbm_pseudo_models.pkl"

# Weight applied to pseudo-labeled test rows during Round 2 training.
# Original rows keep weight=1.0 (or ×D49_SAMPLE_WEIGHT for Day-49 originals).
PSEUDO_WEIGHT: float = 0.5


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
# Core CV training (shared by both rounds)
# ---------------------------------------------------------------------------


def _run_cv(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    sample_weights: np.ndarray,
    round_label: str,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]:
    """Run LightGBM 5-fold CV and return predictions + diagnostics.

    Mirrors the training loop in train_main.train_and_predict but accepts
    externally computed sample weights so Round 2 can apply pseudo-label
    weighting without duplicating the fold logic.

    Day-49-only OOF is logged as the honest leaderboard proxy for each fold.

    Args:
        train: Feature-engineered training DataFrame (original or expanded).
        test: Feature-engineered test DataFrame (always the original 41,778 rows).
        feature_cols: Ordered list of feature column names.
        target: Name of the target column (``'demand'``).
        sample_weights: Per-row sample weights aligned with ``train`` index.
        round_label: Human-readable label for log messages (e.g. ``"Round 1"``).

    Returns:
        Tuple of:
            - test_preds: Averaged test predictions across all folds (shape N,).
            - oof_preds: OOF predictions on training set (shape M,).
            - cv_r2: Overall out-of-fold R² score.
            - models: List of fitted LGBMRegressor objects (one per fold).
    """
    logger.info(
        f"[{round_label}] Starting LightGBM {N_FOLDS}-fold CV | "
        f"train rows: {len(train):,} | features: {len(feature_cols)}"
    )

    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]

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

        d49_val = d49_mask[val_idx]
        elapsed = time.time() - t0
        if d49_val.sum() > 0:
            d49_r2 = r2_score(
                y.iloc[val_idx][d49_val], oof_preds[val_idx][d49_val]
            )
            d49_score = max(0.0, 100.0 * d49_r2)
            logger.info(
                f"  [{round_label}] Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | D49-OOF: {d49_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"  [{round_label}] Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )

    cv_r2 = r2_score(y, oof_preds)
    competition_score = max(0.0, 100.0 * cv_r2)

    logger.info(
        f"\n  ── [{round_label}] OOF Score (all data): {competition_score:.4f} ──"
    )
    if d49_mask.sum() > 0:
        d49_oof_r2 = r2_score(y[d49_mask], oof_preds[d49_mask])
        d49_oof_score = max(0.0, 100.0 * d49_oof_r2)
        logger.info(
            f"  ── [{round_label}] OOF Score (Day 49): {d49_oof_score:.4f}"
            f"  ← best proxy for online score ──"
        )
    logger.info(
        f"  ── [{round_label}] Fold Scores: {[f'{s:.2f}' for s in fold_scores]} ──"
    )

    return test_preds, oof_preds, cv_r2, models


# ---------------------------------------------------------------------------
# Round 1 — normal training on original data
# ---------------------------------------------------------------------------


def run_round1(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, pd.DataFrame, pd.DataFrame, list[str]]:
    """Run Round 1: standard v3 pipeline on original training data.

    Builds features from the original 77,299-row training set, trains
    LightGBM 5-fold CV with Day-49 sample weighting, and returns test
    predictions that will become pseudo-labels in Round 2.

    Args:
        train_raw: Original raw training DataFrame (77,299 rows).
        test_raw: Raw test DataFrame (41,778 rows).
        target: Name of the target column (``'demand'``).

    Returns:
        Tuple of:
            - test_preds_r1: Round-1 test predictions (41,778 values).
            - oof_preds_r1: Round-1 OOF predictions (77,299 values).
            - cv_r2_r1: Round-1 overall OOF R².
            - train_r1: Feature-engineered training DataFrame.
            - test_r1: Feature-engineered test DataFrame.
            - feature_cols_r1: Feature column list from Round-1 pipeline.
    """
    logger.info("=" * 60)
    logger.info("  ROUND 1 — Feature engineering on original data")
    logger.info("=" * 60)

    train_r1, test_r1, feature_cols_r1, _encoders = build_v3_features(
        train_raw, test_raw
    )
    logger.info(
        f"[Round 1] Feature engineering complete — "
        f"{len(feature_cols_r1)} features | "
        f"train: {train_r1.shape}, test: {test_r1.shape}"
    )

    # Standard Day-49 sample weighting (same as train_main)
    sample_weights_r1 = np.where(
        train_r1["day"] == 49, D49_SAMPLE_WEIGHT, 1.0
    )

    test_preds_r1, oof_preds_r1, cv_r2_r1, _models_r1 = _run_cv(
        train=train_r1,
        test=test_r1,
        feature_cols=feature_cols_r1,
        target=target,
        sample_weights=sample_weights_r1,
        round_label="Round 1",
    )

    logger.info(
        f"[Round 1] Complete — OOF R²: {cv_r2_r1:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2_r1):.4f})"
    )
    return (
        test_preds_r1,
        oof_preds_r1,
        cv_r2_r1,
        train_r1,
        test_r1,
        feature_cols_r1,
    )


# ---------------------------------------------------------------------------
# Round 2 — pseudo-labeled training on expanded data
# ---------------------------------------------------------------------------


def build_expanded_train_raw(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    test_preds_r1: np.ndarray,
) -> pd.DataFrame:
    """Concatenate original training data with pseudo-labeled test rows.

    The test rows are given a ``demand`` column equal to the Round-1
    predictions so the v3 feature pipeline can treat them as labeled
    training data.  All other columns are preserved as-is from test_raw.

    Args:
        train_raw: Original raw training DataFrame (77,299 rows).
        test_raw: Raw test DataFrame (41,778 rows).
        test_preds_r1: Round-1 test predictions used as pseudo-labels.

    Returns:
        Expanded raw training DataFrame (119,077 rows) with a ``demand``
        column for every row.  Original rows come first; pseudo-labeled
        rows follow.
    """
    pseudo_test = test_raw.copy()
    pseudo_test["demand"] = test_preds_r1

    expanded = pd.concat([train_raw, pseudo_test], ignore_index=True)
    logger.info(
        f"[Round 2] Expanded train_raw: {len(train_raw):,} original + "
        f"{len(pseudo_test):,} pseudo-labeled = {len(expanded):,} rows"
    )
    return expanded


def build_round2_sample_weights(
    expanded_train: pd.DataFrame,
    n_original: int,
) -> np.ndarray:
    """Compute per-row sample weights for Round 2 training.

    Weight rules (applied in priority order):
      - Pseudo-labeled rows (index >= n_original): PSEUDO_WEIGHT (0.5).
      - Original Day-49 rows: D49_SAMPLE_WEIGHT (2.0).
      - All other original rows: 1.0.

    Args:
        expanded_train: Feature-engineered expanded training DataFrame
            (119,077 rows, original rows first).
        n_original: Number of original training rows (77,299).

    Returns:
        NumPy array of sample weights aligned with ``expanded_train`` rows.
    """
    n_total = len(expanded_train)
    is_pseudo = np.zeros(n_total, dtype=np.float64)
    is_pseudo[n_original:] = 1.0

    sample_weights = np.where(
        is_pseudo == 1.0,
        PSEUDO_WEIGHT,
        np.where(expanded_train["day"].values == 49, D49_SAMPLE_WEIGHT, 1.0),
    )

    n_pseudo = n_total - n_original
    n_d49_orig = int(
        ((is_pseudo == 0.0) & (expanded_train["day"].values == 49)).sum()
    )
    logger.info(
        f"[Round 2] Sample weights — "
        f"original D49 (×{D49_SAMPLE_WEIGHT}): {n_d49_orig:,} rows | "
        f"original other (×1.0): {n_original - n_d49_orig:,} rows | "
        f"pseudo (×{PSEUDO_WEIGHT}): {n_pseudo:,} rows"
    )
    return sample_weights


def run_round2(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    test_preds_r1: np.ndarray,
    target: str,
) -> tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor], list[str]]:
    """Run Round 2: pseudo-labeled pipeline on expanded training data.

    Builds the expanded raw dataset (original + pseudo-labeled test rows),
    re-runs the full v3 feature pipeline so all statistics incorporate
    Day-49 demand patterns, then trains LightGBM 5-fold CV with combined
    sample weighting (original D49 ×2.0, pseudo ×0.5, other ×1.0).

    Args:
        train_raw: Original raw training DataFrame (77,299 rows).
        test_raw: Raw test DataFrame (41,778 rows).
        test_preds_r1: Round-1 test predictions used as pseudo-labels.
        target: Name of the target column (``'demand'``).

    Returns:
        Tuple of:
            - test_preds_r2: Round-2 test predictions (41,778 values).
            - oof_preds_r2: Round-2 OOF predictions (119,077 values).
            - cv_r2_r2: Round-2 overall OOF R².
            - models_r2: List of fitted LGBMRegressor objects (one per fold).
            - feature_cols_r2: Feature column list from Round-2 pipeline.
    """
    logger.info("=" * 60)
    logger.info("  ROUND 2 — Feature engineering on pseudo-labeled data")
    logger.info("=" * 60)

    n_original = len(train_raw)

    # Build expanded raw dataset with pseudo-labels
    expanded_train_raw = build_expanded_train_raw(
        train_raw, test_raw, test_preds_r1
    )

    # Re-run the full v3 feature pipeline on the expanded dataset.
    # Passing expanded_train_raw as train_raw means target encoding,
    # aggregate stats, and D49/D48 ratios all see Day-49 demand values.
    train_r2, test_r2, feature_cols_r2, _encoders = build_v3_features(
        expanded_train_raw, test_raw
    )
    logger.info(
        f"[Round 2] Feature engineering complete — "
        f"{len(feature_cols_r2)} features | "
        f"train: {train_r2.shape}, test: {test_r2.shape}"
    )

    # Build sample weights using the feature-engineered expanded train
    # (we need the 'day' column which is added by the pipeline)
    sample_weights_r2 = build_round2_sample_weights(train_r2, n_original)

    test_preds_r2, oof_preds_r2, cv_r2_r2, models_r2 = _run_cv(
        train=train_r2,
        test=test_r2,
        feature_cols=feature_cols_r2,
        target=target,
        sample_weights=sample_weights_r2,
        round_label="Round 2",
    )

    logger.info(
        f"[Round 2] Complete — OOF R²: {cv_r2_r2:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2_r2):.4f})"
    )
    return test_preds_r2, oof_preds_r2, cv_r2_r2, models_r2, feature_cols_r2


# ---------------------------------------------------------------------------
# Prediction drift analysis
# ---------------------------------------------------------------------------


def report_prediction_drift(
    test_preds_r1: np.ndarray,
    test_preds_r2: np.ndarray,
) -> None:
    """Log statistics describing how much predictions changed between rounds.

    Reports mean absolute change, max absolute change, and the Pearson
    correlation between Round-1 and Round-2 predictions so we can assess
    whether pseudo-labeling had a meaningful effect.

    Args:
        test_preds_r1: Round-1 test predictions (41,778 values).
        test_preds_r2: Round-2 test predictions (41,778 values).
    """
    delta = np.abs(test_preds_r2 - test_preds_r1)
    corr = float(np.corrcoef(test_preds_r1, test_preds_r2)[0, 1])
    logger.info("=" * 60)
    logger.info("  PREDICTION DRIFT (Round 1 → Round 2)")
    logger.info(f"  Mean |Δ demand|  : {delta.mean():.4f}")
    logger.info(f"  Median |Δ demand|: {np.median(delta):.4f}")
    logger.info(f"  Max |Δ demand|   : {delta.max():.4f}")
    logger.info(f"  Std |Δ demand|   : {delta.std():.4f}")
    logger.info(f"  Pearson r        : {corr:.6f}")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Submission writer
# ---------------------------------------------------------------------------


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    cv_r2: float,
) -> Path:
    """Write the pseudo-label submission CSV with artifact metadata.

    Output has exactly two columns: ``Index`` and ``demand``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Array of Round-2 demand predictions (same length as test_df).
        config: Config dict with ``paths.submissions``.
        cv_r2: Round-2 OOF R² used for version tagging in metadata.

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
        model_name="LightGBM-PseudoLabel-v3",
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
    """End-to-end pseudo-labeling pipeline.

    Pipeline steps:
        1. Load config and set all random seeds.
        2. Load raw train (77,299 rows) and test (41,778 rows).
        3. Round 1 — run v3 feature pipeline on original data, train
           LightGBM 5-fold CV, collect test predictions as pseudo-labels.
        4. Round 2 — attach pseudo-labels to test rows, concatenate with
           original train (119,077 rows), re-run v3 feature pipeline so
           all statistics absorb Day-49 demand signal, retrain with
           combined sample weights, collect final test predictions.
        5. Report prediction drift between rounds.
        6. Save Round-2 models to disk.
        7. Save final submission CSV + JSON metadata artifact.
        8. Print comparison summary (Round 1 vs Round 2 OOF scores).
    """
    t_start = time.time()

    # 1. Config + seeds
    config = load_config()
    set_all_seeds(SEED)
    logger.info(
        f"Config loaded — seed={config['seed']}, n_folds={config['n_folds']}"
    )

    logger.info("=" * 60)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Pseudo-Label Training v3")
    logger.info(f"  PSEUDO_WEIGHT={PSEUDO_WEIGHT} | D49_WEIGHT={D49_SAMPLE_WEIGHT}")
    logger.info("=" * 60)

    # 2. Raw data
    logger.info("Loading raw data...")
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"Train: {train_raw.shape} "
        f"(Day 48: {(train_raw['day'] == 48).sum():,} rows, "
        f"Day 49: {(train_raw['day'] == 49).sum():,} rows) | "
        f"Test: {test_raw.shape}"
    )

    target: str = config["target"]

    # 3. Round 1 — normal training on original data
    (
        test_preds_r1,
        oof_preds_r1,
        cv_r2_r1,
        _train_r1,
        _test_r1,
        _feature_cols_r1,
    ) = run_round1(train_raw, test_raw, target)

    logger.info(
        f"Round 1 test predictions: "
        f"min={test_preds_r1.min():.2f}, "
        f"max={test_preds_r1.max():.2f}, "
        f"mean={test_preds_r1.mean():.2f}"
    )

    # 4. Round 2 — pseudo-labeled training on expanded data
    (
        test_preds_r2,
        oof_preds_r2,
        cv_r2_r2,
        models_r2,
        feature_cols_r2,
    ) = run_round2(train_raw, test_raw, test_preds_r1, target)

    # 5. Prediction drift analysis
    report_prediction_drift(test_preds_r1, test_preds_r2)

    # 6. Save Round-2 models to disk
    save_path = Path(MODEL_SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(
            {
                "models": models_r2,
                "feature_cols": feature_cols_r2,
                "r1_oof_r2": cv_r2_r1,
                "r2_oof_r2": cv_r2_r2,
                "pseudo_weight": PSEUDO_WEIGHT,
                "model_tag": MODEL_TAG,
                "feature_tag": FEATURE_TAG,
            },
            f,
        )
    logger.info(f"Round-2 models saved → {save_path}")

    # 7. Save submission (Round-2 predictions are the final output).
    # test_raw is used for the Index column — identical ordering to test_r1/test_r2
    # since both are derived from the same test_raw without row reordering.
    submission_path = save_submission(
        test_raw, test_preds_r2, config, cv_r2_r2
    )

    # 8. Final comparison summary
    r1_score = max(0.0, 100.0 * cv_r2_r1)
    r2_score_val = max(0.0, 100.0 * cv_r2_r2)
    delta_score = r2_score_val - r1_score
    total_time = time.time() - t_start

    logger.info("=" * 60)
    logger.info("  PSEUDO-LABEL TRAINING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Model tag          : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Features (Round 2) : {len(feature_cols_r2)}")
    logger.info(f"  PSEUDO_WEIGHT      : {PSEUDO_WEIGHT}")
    logger.info(f"  D49_SAMPLE_WEIGHT  : {D49_SAMPLE_WEIGHT}")
    logger.info("  ─────────────────────────────────────────────────────")
    logger.info(f"  Round 1 OOF R²     : {cv_r2_r1:.6f}  (score: {r1_score:.4f})")
    logger.info(f"  Round 2 OOF R²     : {cv_r2_r2:.6f}  (score: {r2_score_val:.4f})")
    sign = "+" if delta_score >= 0 else ""
    logger.info(f"  Δ score (R2→R1)    : {sign}{delta_score:.4f}")
    logger.info("  ─────────────────────────────────────────────────────")
    logger.info(f"  Models saved       : {save_path}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
