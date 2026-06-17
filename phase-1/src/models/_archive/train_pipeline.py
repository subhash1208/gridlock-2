"""Unified stacked training pipeline — lgbm-v6-stacked.

Executes ALL winning techniques in sequence in a single script:

  Step 1 — Load pre-processed data (data/processed/*.parquet)
  Step 2 — Load optimized params (src/configs/optimized_params.json if present)
  Step 3 — Multi-seed training (SEEDS × N_FOLDS models, averaged predictions)
  Step 3b— Feature-disjoint stacking (optional, --stacking flag)
           Trains 5 LightGBM base models on disjoint feature groups and
           combines them with a Ridge meta-learner.  Replaces multi-seed
           predictions as the Round 1 output fed into pseudo-labeling.
  Step 4 — Pseudo-labeling (expand training with pseudo-labeled test rows,
            re-run full feature pipeline, retrain multi-seed on expanded data)
  Step 5 — Bidirectional smoothing (α=SMOOTH_ALPHA per-geohash EMA)
  Step 6 — Save final submission + register run in model registry

Expected runtime: ~15–20 min (add ~5 min with --stacking)
  - Multi-seed training  : ~5 min
  - Stacking (optional)  : ~5 min
  - Pseudo-label FE      : ~3 min
  - Pseudo-label training: ~5 min
  - Smoothing            : ~5 sec

Run from the gridlock-2/ directory:
    python src/models/train_pipeline.py
    python src/models/train_pipeline.py --stacking
    python src/models/train_pipeline.py --skip-pseudo
    python src/models/train_pipeline.py --skip-pseudo --skip-smooth
    python src/models/train_pipeline.py --seeds 1   # fast single-seed run
"""

from __future__ import annotations

import argparse
import json
import logging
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
from src.data.preprocess import run_feature_pipeline
from src.models.stacking import run_feature_disjoint_stacking
from src.models.train_main import load_processed_data
from src.utils.config import load_config
from src.utils.model_registry import RUNS_DIR, register_run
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
MODEL_TAG: str = "lgbm-v6-stacked"
FEATURE_TAG: str = "v6-stacked-pipeline"
SUBMISSION_FILENAME: str = "submission_pipeline.csv"

SEEDS: list[int] = [42, 49, 56, 63, 70]
PSEUDO_WEIGHT: float = 0.5
SMOOTH_ALPHA: float = 0.55
N_FOLDS: int = 5
EARLY_STOPPING_PATIENCE: int = 300

OPTIMIZED_PARAMS_PATH: Path = PROJECT_ROOT / "src" / "configs" / "optimized_params.json"


DEFAULT_LGBM_PARAMS: dict[str, Any] = {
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


# ---------------------------------------------------------------------------
# Step 0 — Seed helper
# ---------------------------------------------------------------------------

def set_all_seeds(seed: int) -> None:
    """Set seeds for Python, NumPy, and PyTorch (if available).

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
# Step 2 — Load optimized params
# ---------------------------------------------------------------------------

def load_params() -> tuple[dict[str, Any], float]:
    """Load optimized LightGBM params if available, else use defaults.

    Reads ``src/configs/optimized_params.json`` produced by train_optuna.py.
    Falls back to DEFAULT_LGBM_PARAMS when the file is absent.

    Returns:
        Tuple of:
            - params: LightGBM hyperparameter dict ready for LGBMRegressor.
            - d49_weight: Day-49 sample weight multiplier (default 2.0).
    """
    if OPTIMIZED_PARAMS_PATH.exists():
        data: dict[str, Any] = json.loads(
            OPTIMIZED_PARAMS_PATH.read_text(encoding="utf-8")
        )
        params: dict[str, Any] = data["best_params"]
        d49_weight: float = float(data.get("d49_sample_weight", 2.0))

        # Ensure required keys are present
        params.setdefault("objective", "regression")
        params.setdefault("metric", "rmse")
        params.setdefault("random_state", 42)
        params.setdefault("n_jobs", -1)
        params.setdefault("verbose", -1)

        best_score: float = float(data.get("best_score", 0.0))
        logger.info(
            f"[params] Loaded optimized params from {OPTIMIZED_PARAMS_PATH} "
            f"(best_score={best_score:.4f}, d49_weight={d49_weight})"
        )
        return params, d49_weight

    logger.info(
        "[params] optimized_params.json not found — using DEFAULT_LGBM_PARAMS"
    )
    return DEFAULT_LGBM_PARAMS.copy(), 2.0


# ---------------------------------------------------------------------------
# Step 3 — Multi-seed training
# ---------------------------------------------------------------------------

def _train_one_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int,
    params: dict[str, Any],
    d49_weight: float,
    sample_weights: np.ndarray | None = None,
    round_label: str = "",
    return_fold_preds: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor]]
    | tuple[np.ndarray, np.ndarray, float, list[lgb.LGBMRegressor], np.ndarray]
):
    """Train LightGBM N_FOLDS-fold CV for a single seed.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column (``'demand'``).
        seed: Random seed for KFold split and LGBMRegressor random_state.
        params: LightGBM hyperparameter dict (random_state will be overridden).
        d49_weight: Sample weight multiplier for Day-49 rows.
        sample_weights: Optional pre-computed per-row weights. When None,
            Day-49 rows get ``d49_weight`` and all others get 1.0.
        round_label: Human-readable prefix for log messages.
        return_fold_preds: When ``True``, also return the stacked per-fold
            test predictions array of shape ``(N_FOLDS, n_test)`` so callers
            can compute cross-fold variance for confidence gating.

    Returns:
        When ``return_fold_preds=False`` (default):
            Tuple of (test_preds, oof_preds, cv_r2, models).
        When ``return_fold_preds=True``:
            Tuple of (test_preds, oof_preds, cv_r2, models, fold_test_preds)
            where ``fold_test_preds`` has shape ``(N_FOLDS, n_test)``.
    """
    set_all_seeds(seed)
    seed_params: dict[str, Any] = {**params, "random_state": seed}

    prefix = f"[{round_label}] " if round_label else ""

    X = train[feature_cols]
    y = train[target]
    X_test = test[feature_cols]

    if sample_weights is None:
        sample_weights = np.where(
            train["day"].values == 49, d49_weight, 1.0
        )

    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_test_preds_list: list[np.ndarray] = []
    fold_scores: list[float] = []
    models: list[lgb.LGBMRegressor] = []
    d49_mask = (train["day"] == 49).values

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        t0 = time.time()
        model = lgb.LGBMRegressor(**seed_params)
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
        fold_pred = model.predict(X_test)
        fold_test_preds_list.append(fold_pred)
        test_preds += fold_pred / N_FOLDS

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
                f"  {prefix}Seed {seed} Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | D49-OOF: {d49_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"  {prefix}Seed {seed} Fold {fold}/{N_FOLDS} | "
                f"OOF: {fold_score:.2f} | "
                f"Trees: {model.best_iteration_} | Time: {elapsed:.1f}s"
            )

    cv_r2 = r2_score(y, oof_preds)
    competition_score = max(0.0, 100.0 * cv_r2)
    logger.info(
        f"  {prefix}Seed {seed} OOF (all): {competition_score:.4f} | "
        f"Folds: {[f'{s:.2f}' for s in fold_scores]}"
    )
    if d49_mask.sum() > 0:
        d49_oof_r2 = r2_score(y[d49_mask], oof_preds[d49_mask])
        logger.info(
            f"  {prefix}Seed {seed} OOF (D49): "
            f"{max(0.0, 100.0 * d49_oof_r2):.4f}  ← LB proxy"
        )

    if return_fold_preds:
        fold_test_preds = np.stack(fold_test_preds_list, axis=0)  # (N_FOLDS, n_test)
        return test_preds, oof_preds, cv_r2, models, fold_test_preds

    return test_preds, oof_preds, cv_r2, models


def train_multiseed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    params: dict[str, Any],
    d49_weight: float,
    n_seeds: int = 5,
    sample_weights: np.ndarray | None = None,
    round_label: str = "multi-seed",
) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, Any]], np.ndarray]:
    """Train N_FOLDS-fold CV across multiple seeds and average predictions.

    The first seed (seed=42) always collects per-fold test predictions so
    callers can compute cross-fold variance for confidence gating without
    running an extra training loop.

    Args:
        train: Feature-engineered training DataFrame.
        test: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        target: Name of the target column (``'demand'``).
        params: LightGBM hyperparameter dict.
        d49_weight: Sample weight multiplier for Day-49 rows.
        n_seeds: Number of seeds to use from the SEEDS list (1–5).
        sample_weights: Optional pre-computed per-row weights shared across
            all seeds. When None, Day-49 rows get ``d49_weight``, others 1.0.
        round_label: Human-readable prefix for log messages.

    Returns:
        Tuple of:
            - final_test_preds: Clipped averaged test predictions (shape N,).
            - final_oof_preds: Averaged OOF predictions (shape M,).
            - avg_cv_r2: R² computed on the averaged OOF predictions.
            - seed_model_records: List of dicts with keys ``seed`` and
              ``models`` for downstream model saving.
            - seed0_fold_test_preds: Per-fold test predictions from the first
              seed, shape ``(N_FOLDS, n_test)``. Used by ``compute_confidence``
              to derive cross-fold variance without extra training.
    """
    active_seeds = SEEDS[:n_seeds]
    logger.info(
        f"[{round_label}] Starting multi-seed training | "
        f"seeds={active_seeds} | folds={N_FOLDS} | "
        f"total models={len(active_seeds) * N_FOLDS}"
    )

    all_test_preds: list[np.ndarray] = []
    all_oof_preds: list[np.ndarray] = []
    seed_model_records: list[dict[str, Any]] = []
    seed0_fold_test_preds: np.ndarray = np.empty(0)

    y = train[target]
    d49_mask = (train["day"] == 49).values

    for i, seed in enumerate(active_seeds, start=1):
        logger.info(
            f"[{round_label}] ── Seed {seed} ({i}/{len(active_seeds)}) ──"
        )
        # Collect per-fold predictions from the first seed only — used later
        # by compute_confidence() to derive cross-fold variance.
        is_first_seed = i == 1
        result = _train_one_seed(
            train=train,
            test=test,
            feature_cols=feature_cols,
            target=target,
            seed=seed,
            params=params,
            d49_weight=d49_weight,
            sample_weights=sample_weights,
            round_label=round_label,
            return_fold_preds=is_first_seed,
        )
        if is_first_seed:
            test_preds, oof_preds, cv_r2, models, seed0_fold_test_preds = result
        else:
            test_preds, oof_preds, cv_r2, models = result

        all_test_preds.append(test_preds)
        all_oof_preds.append(oof_preds)
        seed_model_records.append({"seed": seed, "models": models})

    # Average across seeds
    final_test_preds = np.clip(
        np.mean(np.stack(all_test_preds, axis=0), axis=0), 0.0, 1.0
    )
    final_oof_preds = np.mean(np.stack(all_oof_preds, axis=0), axis=0)
    avg_cv_r2 = float(r2_score(y, final_oof_preds))
    avg_score = max(0.0, 100.0 * avg_cv_r2)

    logger.info(
        f"[{round_label}] Averaged OOF R²: {avg_cv_r2:.6f} "
        f"(score: {avg_score:.4f})"
    )
    if d49_mask.sum() > 0:
        d49_avg_r2 = float(r2_score(y[d49_mask], final_oof_preds[d49_mask]))
        logger.info(
            f"[{round_label}] Averaged D49-OOF: "
            f"{max(0.0, 100.0 * d49_avg_r2):.4f}  ← best LB proxy"
        )

    return final_test_preds, final_oof_preds, avg_cv_r2, seed_model_records, seed0_fold_test_preds


# ---------------------------------------------------------------------------
# Step 4 — Pseudo-labeling
# ---------------------------------------------------------------------------

def compute_confidence(
    fold_test_preds: np.ndarray,
    scale_factor: float = 10.0,
) -> np.ndarray:
    """Compute per-test-row confidence scores from cross-fold prediction variance.

    Uses the standard deviation of predictions across the N_FOLDS folds from
    a single seed as a proxy for model uncertainty.  Rows where all folds
    agree (low std) receive confidence close to 1.0; rows with high disagreement
    receive confidence close to 0.0.

    Formula::

        fold_std   = std(fold_test_preds, axis=0)          # shape (n_test,)
        confidence = 1 / (1 + fold_std * scale_factor)     # range (0, 1]
        confidence = confidence / confidence.max()          # normalize to [0, 1]

    The ``scale_factor`` spreads the confidence range.  With predictions in
    [0, 1] the raw std is typically 0.01–0.05, so the default of 10 maps that
    to a meaningful [0.67, 0.99] spread before normalization.

    Args:
        fold_test_preds: Per-fold test predictions, shape ``(N_FOLDS, n_test)``.
            Produced by ``_train_one_seed(..., return_fold_preds=True)``.
        scale_factor: Multiplier applied to fold std before the inverse
            transform.  Higher values spread the confidence range wider.
            Default is 10.0.

    Returns:
        Confidence array of shape ``(n_test,)`` with values in ``(0, 1]``,
        normalized so the maximum confidence is exactly 1.0.
    """
    if fold_test_preds.ndim != 2 or fold_test_preds.shape[0] < 2:
        raise ValueError(
            f"fold_test_preds must be 2-D with at least 2 rows (folds), "
            f"got shape {fold_test_preds.shape}"
        )

    fold_std: np.ndarray = np.std(fold_test_preds, axis=0)  # (n_test,)
    confidence: np.ndarray = 1.0 / (1.0 + fold_std * scale_factor)

    max_conf = confidence.max()
    if max_conf > 0.0:
        confidence = confidence / max_conf  # normalize to [0, 1]

    logger.info(
        f"[confidence] fold_std  — mean={fold_std.mean():.5f}  "
        f"std={fold_std.std():.5f}  "
        f"min={fold_std.min():.5f}  max={fold_std.max():.5f}"
    )
    logger.info(
        f"[confidence] confidence — mean={confidence.mean():.4f}  "
        f"std={confidence.std():.4f}  "
        f"min={confidence.min():.4f}  max={confidence.max():.4f}"
    )
    return confidence


def _build_pseudo_sample_weights(
    expanded_train: pd.DataFrame,
    n_original: int,
    d49_weight: float,
    confidence: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-row sample weights for pseudo-label Round 2 training.

    Weight rules (applied in priority order):

    * **Pseudo-labeled rows** (index >= n_original):

      - When ``confidence`` is provided (confidence-gated mode):
        ``weight = PSEUDO_WEIGHT * confidence[i]``.
        High-confidence rows approach ``PSEUDO_WEIGHT`` (0.5);
        low-confidence rows approach ``PSEUDO_WEIGHT * min_confidence``.
      - When ``confidence`` is ``None`` (legacy flat mode):
        ``weight = PSEUDO_WEIGHT`` for all pseudo rows.

    * **Original Day-49 rows**: ``d49_weight`` (default 2.0).
    * **All other original rows**: 1.0.

    Args:
        expanded_train: Feature-engineered expanded training DataFrame
            (original rows first, pseudo-labeled rows appended).
        n_original: Number of original training rows.
        d49_weight: Sample weight multiplier for original Day-49 rows.
        confidence: Optional per-test-row confidence array of shape
            ``(n_pseudo,)`` with values in ``(0, 1]``.  When provided,
            pseudo-label weights are scaled by this array.  Must have the
            same length as the number of pseudo rows
            (``len(expanded_train) - n_original``).

    Returns:
        NumPy float64 array of sample weights aligned with ``expanded_train``.

    Raises:
        ValueError: If ``confidence`` length does not match the number of
            pseudo rows.
    """
    n_total = len(expanded_train)
    n_pseudo = n_total - n_original
    is_pseudo = np.zeros(n_total, dtype=np.float64)
    is_pseudo[n_original:] = 1.0

    if confidence is not None:
        if len(confidence) != n_pseudo:
            raise ValueError(
                f"confidence length ({len(confidence)}) must equal the number "
                f"of pseudo rows ({n_pseudo})"
            )
        pseudo_weights_arr = PSEUDO_WEIGHT * confidence  # shape (n_pseudo,)
        # Build full weight array: original rows first, then pseudo rows
        orig_weights = np.where(
            expanded_train["day"].values[:n_original] == 49, d49_weight, 1.0
        )
        weights = np.concatenate([orig_weights, pseudo_weights_arr])
        pseudo_weight_mean = float(pseudo_weights_arr.mean())
        pseudo_weight_min = float(pseudo_weights_arr.min())
        pseudo_weight_max = float(pseudo_weights_arr.max())
    else:
        weights = np.where(
            is_pseudo == 1.0,
            PSEUDO_WEIGHT,
            np.where(expanded_train["day"].values == 49, d49_weight, 1.0),
        )
        pseudo_weight_mean = PSEUDO_WEIGHT
        pseudo_weight_min = PSEUDO_WEIGHT
        pseudo_weight_max = PSEUDO_WEIGHT

    n_d49_orig = int(
        ((is_pseudo == 0.0) & (expanded_train["day"].values == 49)).sum()
    )
    logger.info(
        f"[pseudo] Sample weights — "
        f"original D49 (×{d49_weight}): {n_d49_orig:,} | "
        f"original other (×1.0): {n_original - n_d49_orig:,} | "
        f"pseudo ({n_pseudo:,} rows) — "
        f"mean×{pseudo_weight_mean:.3f}  "
        f"min×{pseudo_weight_min:.3f}  "
        f"max×{pseudo_weight_max:.3f}"
    )
    return weights.astype(np.float64)


def pseudo_label(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    round1_preds: np.ndarray,
    target: str,
    params: dict[str, Any],
    d49_weight: float,
    n_seeds: int,
    fold_test_preds: np.ndarray | None = None,
    confidence_gate: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Expand training with pseudo-labeled test rows and retrain multi-seed.

    Attaches Round-1 predictions as ``demand`` on test rows, concatenates
    with original training data, re-runs the full feature pipeline on the
    expanded dataset (so target encoding and aggregate stats absorb Day-49
    signal), then trains multi-seed with combined sample weights.

    When ``confidence_gate=True`` (default) and ``fold_test_preds`` is
    provided, per-row confidence scores are derived from cross-fold prediction
    variance and used to scale pseudo-label sample weights.  High-confidence
    rows receive weight up to ``PSEUDO_WEIGHT`` (0.5); low-confidence rows
    receive proportionally lower weights.  This is Option B (soft weighting)
    — no rows are discarded, but uncertain pseudo-labels contribute less.

    Args:
        train_raw: Original raw training DataFrame (~77K rows).
        test_raw: Raw test DataFrame (~42K rows).
        round1_preds: Round-1 test predictions used as pseudo-labels.
        target: Name of the target column (``'demand'``).
        params: LightGBM hyperparameter dict.
        d49_weight: Sample weight multiplier for original Day-49 rows.
        n_seeds: Number of seeds to use in multi-seed training.
        fold_test_preds: Per-fold test predictions from Round 1, shape
            ``(N_FOLDS, n_test)``.  Required for confidence gating.
            When ``None``, confidence gating is skipped regardless of
            ``confidence_gate``.
        confidence_gate: When ``True`` (default) and ``fold_test_preds`` is
            available, scale pseudo-label weights by per-row confidence.
            Set to ``False`` (via ``--no-confidence-gate``) to use flat
            ``PSEUDO_WEIGHT`` for all pseudo rows (legacy behaviour).

    Returns:
        Tuple of:
            - final_preds: Clipped pseudo-label Round-2 test predictions.
            - final_oof_preds: Averaged OOF predictions on expanded train.
            - cv_r2: R² on averaged OOF predictions.
    """
    logger.info("=" * 60)
    logger.info("  STEP 4 — Pseudo-labeling (Round 2)")
    logger.info(
        f"  Expanding {len(train_raw):,} train rows with "
        f"{len(test_raw):,} pseudo-labeled test rows"
    )
    use_confidence = confidence_gate and fold_test_preds is not None
    logger.info(
        f"  Confidence gating: {'ENABLED' if use_confidence else 'DISABLED'}"
        + (
            " (fold_test_preds not provided)"
            if confidence_gate and fold_test_preds is None
            else ""
        )
    )
    logger.info("=" * 60)

    n_original = len(train_raw)

    # Attach pseudo-labels to test rows
    pseudo_test = test_raw.copy()
    pseudo_test[target] = round1_preds
    expanded_raw = pd.concat([train_raw, pseudo_test], ignore_index=True)
    logger.info(
        f"[pseudo] Expanded raw dataset: {len(expanded_raw):,} rows "
        f"({n_original:,} original + {len(pseudo_test):,} pseudo)"
    )

    # Re-run full feature pipeline on expanded data
    logger.info("[pseudo] Re-running feature pipeline on expanded dataset...")
    t_fe = time.time()
    expanded_train, expanded_test, feat_cols = run_feature_pipeline(
        expanded_raw, test_raw, n_folds=N_FOLDS, seed=42
    )
    logger.info(
        f"[pseudo] Feature pipeline complete — {len(feat_cols)} features | "
        f"expanded_train: {expanded_train.shape} | "
        f"expanded_test: {expanded_test.shape} | "
        f"time: {time.time() - t_fe:.1f}s"
    )

    # Compute per-row confidence from cross-fold variance (if enabled)
    confidence: np.ndarray | None = None
    if use_confidence:
        logger.info("[pseudo] Computing confidence scores from fold variance...")
        confidence = compute_confidence(fold_test_preds)  # type: ignore[arg-type]

    # Build combined sample weights (confidence-scaled or flat)
    sample_weights = _build_pseudo_sample_weights(
        expanded_train, n_original, d49_weight, confidence=confidence
    )

    # Multi-seed training on expanded data
    final_preds, final_oof_preds, cv_r2, _, _ = train_multiseed(
        train=expanded_train,
        test=expanded_test,
        feature_cols=feat_cols,
        target=target,
        params=params,
        d49_weight=d49_weight,
        n_seeds=n_seeds,
        sample_weights=sample_weights,
        round_label="pseudo-R2",
    )

    logger.info(
        f"[pseudo] Round 2 complete — OOF R²: {cv_r2:.6f} "
        f"(score: {max(0.0, 100.0 * cv_r2):.4f})"
    )
    return final_preds, final_oof_preds, cv_r2


# ---------------------------------------------------------------------------
# Step 5 — Bidirectional smoothing
# ---------------------------------------------------------------------------

def _exp_smooth_forward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply causal (forward) exponential smoothing to a 1-D array.

    Recurrence:
        smoothed[0] = series[0]
        smoothed[t] = alpha * series[t] + (1 - alpha) * smoothed[t-1]

    Args:
        series: Raw values sorted by ascending time slot.
        alpha: Smoothing factor in ``(0, 1]``. Higher = less smoothing.

    Returns:
        Smoothed array of the same shape as ``series``.
    """
    n = len(series)
    smoothed = np.empty(n, dtype=np.float64)
    smoothed[0] = series[0]
    one_minus_alpha = 1.0 - alpha
    for t in range(1, n):
        smoothed[t] = alpha * series[t] + one_minus_alpha * smoothed[t - 1]
    return smoothed


def _exp_smooth_backward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply anti-causal (backward) exponential smoothing to a 1-D array.

    Reverses the series, applies forward smoothing, then reverses back.

    Args:
        series: Raw values sorted by ascending time slot.
        alpha: Smoothing factor in ``(0, 1]``.

    Returns:
        Backward-smoothed array of the same shape as ``series``.
    """
    return _exp_smooth_forward(series[::-1], alpha)[::-1]


def bidirectional_smooth(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    alpha: float = SMOOTH_ALPHA,
) -> np.ndarray:
    """Apply per-geohash bidirectional exponential smoothing across time slots.

    For each geohash, predictions are sorted by ascending ``time_slot``,
    smoothed forward and backward independently, then averaged. The original
    row order is restored before returning.

    Args:
        test_df: Test DataFrame with ``geohash`` and ``time_slot`` columns.
        predictions: Raw model predictions aligned with ``test_df`` rows.
        alpha: Smoothing factor in ``(0, 1]``. Default is SMOOTH_ALPHA (0.7).

    Returns:
        Clipped smoothed predictions array of shape ``(len(test_df),)``
        in ``[0, 1]``.

    Raises:
        ValueError: If ``geohash`` or ``time_slot`` columns are missing.
    """
    for col in ("geohash", "time_slot"):
        if col not in test_df.columns:
            raise ValueError(
                f"Column '{col}' not found in test_df. "
                "Bidirectional smoothing requires geohash and time_slot."
            )

    working = test_df[["geohash", "time_slot"]].copy()
    working["_pred"] = predictions
    working["_orig_idx"] = np.arange(len(test_df))
    working = working.sort_values(["geohash", "time_slot"])

    result = np.empty(len(working), dtype=np.float64)
    pos = 0

    for _gh, group in working.groupby("geohash", sort=False):
        raw = group["_pred"].values
        fwd = _exp_smooth_forward(raw, alpha)
        bwd = _exp_smooth_backward(raw, alpha)
        smoothed = 0.5 * fwd + 0.5 * bwd
        result[pos : pos + len(smoothed)] = smoothed
        pos += len(smoothed)

    working["_smoothed"] = result
    working = working.sort_values("_orig_idx")

    delta = np.abs(working["_smoothed"].values - predictions)
    logger.info(
        f"[smooth] Bidirectional α={alpha} — "
        f"mean|Δ|={delta.mean():.5f}  "
        f"max|Δ|={delta.max():.5f}  "
        f"std|Δ|={delta.std():.5f}"
    )

    return np.clip(working["_smoothed"].values, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Step 6 — Save submission + register run
# ---------------------------------------------------------------------------

def save_and_register(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    cv_r2: float,
    config: dict[str, Any],
    run_id: str,
    run_dir: Path,
    seed_model_records: list[dict[str, Any]],
    feature_cols: list[str],
    train_rows: int,
    d49_score: float | None,
    notes: str = "",
) -> Path:
    """Save submission CSV, persist fold models, and register the run.

    Models are saved in native LightGBM ``.txt`` format (not pickle) under
    ``models/runs/<run_id>/seed_<seed>_fold_<fold>.txt``.

    Args:
        test_df: Test DataFrame containing the original ``Index`` column.
        predictions: Final clipped prediction array aligned with ``test_df``.
        cv_r2: Local out-of-fold R² for the final predictions.
        config: Loaded config dict (provides ``paths.submissions``).
        run_id: Unique run identifier, e.g. ``"lgbm-v6-stacked__20250601_143022"``.
        run_dir: Directory where model files will be written.
        seed_model_records: List of dicts with keys ``seed`` and ``models``
            from ``train_multiseed``.
        feature_cols: Feature column list to persist alongside models.
        train_rows: Number of training rows used (for registry metadata).
        d49_score: Day-49-only OOF score (best LB proxy). May be None.
        notes: Free-text notes for the registry entry.

    Returns:
        Path to the saved submission CSV file.
    """
    # --- Persist models in native LightGBM .txt format ---
    run_dir.mkdir(parents=True, exist_ok=True)
    model_count = 0
    for record in seed_model_records:
        seed = record["seed"]
        for fold_idx, model in enumerate(record["models"]):
            model_path = run_dir / f"seed_{seed}_fold_{fold_idx}.txt"
            model.booster_.save_model(str(model_path))
            model_count += 1

    (run_dir / "feature_cols.json").write_text(
        json.dumps(feature_cols, indent=2), encoding="utf-8"
    )
    logger.info(
        f"[save] {model_count} models saved → {run_dir} "
        f"(native .txt format)"
    )

    # --- Save submission CSV ---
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
        model_name="LightGBM-v6-Stacked",
    )
    logger.info(
        f"[save] Submission → {submission_path} ({len(submission)} rows)"
    )
    logger.info(f"[save] Metadata   → {metadata_path}")

    # --- Register run in model registry ---
    register_run(
        run_id=run_id,
        model_tag=MODEL_TAG,
        feature_tag=FEATURE_TAG,
        competition_score=max(0.0, 100.0 * cv_r2),
        d49_score=d49_score,
        feature_count=len(feature_cols),
        train_rows=train_rows,
        submission_csv=str(submission_path.name),
        notes=notes,
    )

    return submission_path


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the unified pipeline.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Unified stacked training pipeline — lgbm-v6-stacked",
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
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        choices=range(1, 6),
        metavar="{1..5}",
        help="Number of seeds to use (1=fast debug, 5=best score)",
    )
    parser.add_argument(
        "--stacking",
        action="store_true",
        help=(
            "Enable feature-disjoint stacking (Step 3b). "
            "Trains 5 LightGBM base models on disjoint feature groups and "
            "combines them with a Ridge meta-learner. "
            "Stacked predictions replace multi-seed predictions as the "
            "Round 1 output fed into pseudo-labeling. Adds ~5 min."
        ),
    )
    parser.add_argument(
        "--no-confidence-gate",
        action="store_true",
        help=(
            "Disable confidence-gated pseudo-label weighting. "
            "When set, all pseudo rows receive a flat PSEUDO_WEIGHT (0.5) "
            "regardless of cross-fold prediction variance. "
            "By default (confidence gating ON), pseudo weights are scaled "
            "by per-row confidence derived from fold std, so uncertain "
            "pseudo-labels contribute less to Round 2 training."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the full stacked training pipeline end-to-end.

    Pipeline steps:
        1. Load pre-processed data from data/processed/.
        2. Load optimized params (or fall back to defaults).
        3. Multi-seed training (SEEDS × N_FOLDS models, averaged predictions).
        3b. Feature-disjoint stacking (optional, --stacking flag).
            Trains 5 LightGBM base models on disjoint feature groups and
            combines them with a Ridge meta-learner.  When enabled, stacked
            predictions replace multi-seed predictions as the Round 1 output.
        4. Pseudo-labeling — expand training with pseudo-labeled test rows,
           re-run feature pipeline, retrain multi-seed on expanded data.
           (skipped with --skip-pseudo)
        5. Bidirectional smoothing (α=SMOOTH_ALPHA per-geohash EMA).
           (skipped with --skip-smooth)
        6. Save final submission CSV + register run in model registry.
    """
    t_pipeline_start = time.time()
    args = _build_arg_parser().parse_args()

    # Global seed for reproducibility before any randomness
    set_all_seeds(42)

    logger.info("=" * 70)
    logger.info("  GRIDLOCK HACKATHON 2.0 — Unified Stacked Pipeline v6")
    logger.info(f"  seeds={args.seeds} | skip_pseudo={args.skip_pseudo} | "
                f"skip_smooth={args.skip_smooth} | stacking={args.stacking} | "
                f"confidence_gate={not args.no_confidence_gate}")
    logger.info("=" * 70)

    # ── Step 1: Load pre-processed data ─────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 1 — Load pre-processed data")
    logger.info("─" * 70)
    t0 = time.time()
    config = load_config()
    train, test, feature_cols = load_processed_data()
    target: str = config["target"]
    logger.info(
        f"[step1] train: {train.shape} | test: {test.shape} | "
        f"features: {len(feature_cols)} | elapsed: {time.time() - t0:.1f}s"
    )

    # ── Step 2: Load params ──────────────────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 2 — Load optimized params")
    logger.info("─" * 70)
    params, d49_weight = load_params()
    logger.info(
        f"[step2] d49_weight={d49_weight} | "
        f"n_estimators={params.get('n_estimators')} | "
        f"num_leaves={params.get('num_leaves')} | "
        f"lr={params.get('learning_rate')}"
    )

    # ── Step 3: Multi-seed training ──────────────────────────────────────────
    logger.info("─" * 70)
    logger.info(f"  STEP 3 — Multi-seed training ({args.seeds} seeds × {N_FOLDS} folds)")
    logger.info("─" * 70)
    t0 = time.time()
    r1_test_preds, r1_oof_preds, r1_cv_r2, seed_model_records, r1_fold_test_preds = train_multiseed(
        train=train,
        test=test,
        feature_cols=feature_cols,
        target=target,
        params=params,
        d49_weight=d49_weight,
        n_seeds=args.seeds,
        round_label="R1-multiseed",
    )
    logger.info(
        f"[step3] Multi-seed complete — OOF R²: {r1_cv_r2:.6f} "
        f"(score: {max(0.0, 100.0 * r1_cv_r2):.4f}) | "
        f"elapsed: {(time.time() - t0) / 60:.1f} min"
    )
    logger.info(
        f"[step3] Fold preds captured — shape: {r1_fold_test_preds.shape} "
        f"(used for confidence gating in Step 4)"
    )

    # Track D49 OOF for registry
    d49_mask = (train["day"] == 49).values
    d49_score: float | None = None
    if d49_mask.sum() > 0:
        d49_r2 = float(r2_score(train.loc[d49_mask, target], r1_oof_preds[d49_mask]))
        d49_score = max(0.0, 100.0 * d49_r2)

    # Current best predictions (updated by each subsequent step)
    final_preds = r1_test_preds
    final_cv_r2 = r1_cv_r2
    final_oof_preds = r1_oof_preds
    final_train_rows = len(train)
    final_feature_cols = feature_cols
    notes_parts: list[str] = [f"seeds={args.seeds}"]

    # ── Step 3b: Feature-disjoint stacking (optional) ────────────────────────
    if args.stacking:
        logger.info("─" * 70)
        logger.info("  STEP 3b — Feature-disjoint stacking")
        logger.info("─" * 70)
        t0 = time.time()

        stacked_preds, meta_r2, group_scores = run_feature_disjoint_stacking(
            train=train,
            test=test,
            feature_cols=feature_cols,
            target=target,
            n_folds=N_FOLDS,
            seed=42,
            d49_weight=d49_weight,
            ridge_alpha=1.0,
        )

        # Stacked predictions replace multi-seed as the Round 1 output that
        # feeds into pseudo-labeling (r1_test_preds is used by Step 4).
        # r1_fold_test_preds from Step 3 is still used for confidence gating —
        # stacking does not produce per-fold predictions.
        r1_test_preds = stacked_preds
        final_preds = stacked_preds
        final_cv_r2 = meta_r2
        notes_parts.append("stacking")

        logger.info(
            f"[step3b] Stacking complete — meta R²: {meta_r2:.6f} "
            f"(score: {max(0.0, 100.0 * meta_r2):.4f}) | "
            f"elapsed: {(time.time() - t0) / 60:.1f} min"
        )
        logger.info(f"[step3b] Group scores: {group_scores}")
    else:
        logger.info("[step3b] Skipped (use --stacking to enable)")

    # ── Step 4: Pseudo-labeling ──────────────────────────────────────────────
    if not args.skip_pseudo:
        logger.info("─" * 70)
        logger.info("  STEP 4 — Pseudo-labeling")
        logger.info("─" * 70)
        t0 = time.time()

        # Load raw data for feature pipeline re-run
        train_raw, test_raw = load_raw_data(config)

        pl_preds, pl_oof_preds, pl_cv_r2 = pseudo_label(
            train_raw=train_raw,
            test_raw=test_raw,
            round1_preds=r1_test_preds,
            target=target,
            params=params,
            d49_weight=d49_weight,
            n_seeds=args.seeds,
            fold_test_preds=r1_fold_test_preds,
            confidence_gate=not args.no_confidence_gate,
        )

        # Report drift between Round 1 and Round 2
        delta = np.abs(pl_preds - r1_test_preds)
        logger.info(
            f"[step4] Prediction drift R1→R2 — "
            f"mean|Δ|={delta.mean():.4f}  max|Δ|={delta.max():.4f}"
        )

        # Update D49 score from pseudo-label round (expanded train has more D49 rows)
        if d49_mask.sum() > 0:
            # Use original D49 mask on original-length OOF slice
            orig_oof_slice = pl_oof_preds[:len(train)]
            d49_r2_pl = float(
                r2_score(train.loc[d49_mask, target], orig_oof_slice[d49_mask])
            )
            d49_score = max(0.0, 100.0 * d49_r2_pl)

        final_preds = pl_preds
        final_cv_r2 = pl_cv_r2
        final_oof_preds = pl_oof_preds
        final_train_rows = len(train_raw) + len(test_raw)
        notes_parts.append("pseudo-label")
        logger.info(
            f"[step4] Pseudo-label complete — OOF R²: {pl_cv_r2:.6f} "
            f"(score: {max(0.0, 100.0 * pl_cv_r2):.4f}) | "
            f"elapsed: {(time.time() - t0) / 60:.1f} min"
        )
    else:
        logger.info("[step4] Skipped (--skip-pseudo)")

    # ── Step 5: Bidirectional smoothing ──────────────────────────────────────
    if not args.skip_smooth:
        logger.info("─" * 70)
        logger.info(f"  STEP 5 — Bidirectional smoothing (α={SMOOTH_ALPHA})")
        logger.info("─" * 70)
        t0 = time.time()

        # Use the raw test for geohash/time_slot columns (always available)
        # test (processed) retains geohash and time_slot from the pipeline
        if "geohash" in test.columns and "time_slot" in test.columns:
            smooth_ref_df = test
        else:
            # Fall back to loading raw test for the index columns
            logger.warning(
                "[step5] geohash/time_slot not in processed test — "
                "loading raw test for smoothing reference"
            )
            _cfg = load_config()
            _train_raw, smooth_ref_df = load_raw_data(_cfg)

        final_preds = bidirectional_smooth(
            test_df=smooth_ref_df,
            predictions=final_preds,
            alpha=SMOOTH_ALPHA,
        )
        notes_parts.append(f"bidi-smooth-a{int(SMOOTH_ALPHA * 10)}")
        logger.info(
            f"[step5] Smoothing complete | elapsed: {time.time() - t0:.1f}s"
        )
    else:
        logger.info("[step5] Skipped (--skip-smooth)")

    # ── Step 6: Save + register ───────────────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  STEP 6 — Save submission + register run")
    logger.info("─" * 70)

    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{MODEL_TAG}__{timestamp_tag}"
    run_dir = RUNS_DIR / run_id

    submission_path = save_and_register(
        test_df=test,
        predictions=final_preds,
        cv_r2=final_cv_r2,
        config=config,
        run_id=run_id,
        run_dir=run_dir,
        seed_model_records=seed_model_records,
        feature_cols=final_feature_cols,
        train_rows=final_train_rows,
        d49_score=d49_score,
        notes=" | ".join(notes_parts),
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    total_time = time.time() - t_pipeline_start
    competition_score = max(0.0, 100.0 * final_cv_r2)

    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE — lgbm-v6-stacked")
    logger.info("=" * 70)
    logger.info(f"  Model tag          : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Seeds used         : {SEEDS[:args.seeds]}")
    logger.info(f"  Stacking           : {'yes (feature-disjoint + Ridge)' if args.stacking else 'skipped'}")
    logger.info(f"  Pseudo-labeling    : {'yes' if not args.skip_pseudo else 'skipped'}")
    logger.info(f"  Confidence gating  : {'yes (soft-weighted pseudo labels)' if not args.no_confidence_gate else 'disabled (flat PSEUDO_WEIGHT)'}")
    logger.info(f"  Bidirectional smooth: {'yes (α=' + str(SMOOTH_ALPHA) + ')' if not args.skip_smooth else 'skipped'}")
    logger.info(f"  Features           : {len(final_feature_cols)}")
    logger.info(f"  Train rows         : {final_train_rows:,}")
    logger.info(f"  Final OOF R²       : {final_cv_r2:.6f}")
    logger.info(f"  Competition score  : {competition_score:.4f}")
    if d49_score is not None:
        logger.info(f"  D49 OOF score      : {d49_score:.4f}  ← best LB proxy")
    logger.info(f"  Run ID             : {run_id}")
    logger.info(f"  Models saved       : {run_dir}")
    logger.info(f"  Submission file    : {submission_path}")
    logger.info(f"  Total time         : {total_time / 60:.1f} min")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
