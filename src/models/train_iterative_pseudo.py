"""4-round iterative pseudo-labeling pipeline — lgbm-v7-iterative-pseudo.

Each round trains on an expanded dataset and generates better test predictions
than the previous round, because the model has absorbed more Day-49 signal.
The D49/D48 ratio features and target encodings become progressively more
accurate as pseudo-labels converge toward the true test distribution.

Pipeline:
    Round 1 — Train on original 77K rows  → predictions_r1
    Round 2 — Expand to 119K (pseudo-labels from R1), re-run FE, retrain
    Round 3 — Same 119K rows, but FE re-run with R2 pseudo-labels (better)
    Round 4 — Same 119K rows, but FE re-run with R3 pseudo-labels (best)
    Final   — Apply bidirectional smoothing (α=0.55) to Round 4 predictions

Key difference from lgbm-v6-stacked (2-round):
    v6: R1 (77K) → R2 (119K) → done
    v7: R1 (77K) → R2 (119K) → R3 (119K, better labels) → R4 (119K, best) → done

Pseudo-label weights decay each round because later rounds trust pseudo-labels
less (they are iteratively refined but still approximate):
    Round 1: no pseudo rows
    Round 2: pseudo_weight = 0.50
    Round 3: pseudo_weight = 0.40
    Round 4: pseudo_weight = 0.35

Run from the gridlock-2/ directory:
    python src/models/train_iterative_pseudo.py
    python src/models/train_iterative_pseudo.py --seeds 1   # fast debug run
    python src/models/train_iterative_pseudo.py --skip-smooth

Expected runtime: ~20 min (4 rounds × ~5 min each)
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

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.data.preprocess import run_feature_pipeline
from src.utils.training import (
    bidirectional_smooth,
    load_params,
    load_processed_data,
    set_all_seeds,
)
from src.models._archive.train_pipeline import (
    N_FOLDS,
    train_multiseed,
)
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
MODEL_TAG: str = "lgbm-v7-iterative-pseudo"
FEATURE_TAG: str = "4-round-pseudo"
SUBMISSION_FILENAME: str = "submission_iterative_pseudo.csv"

ROUNDS: int = 4
SMOOTH_ALPHA: float = 0.55

# Pseudo-label sample weight per round (index 0 = Round 1, unused).
# Decaying: later rounds trust pseudo-labels less because they are still
# iteratively refined approximations.
PSEUDO_WEIGHTS: list[float] = [0.5, 0.5, 0.4, 0.35]


# ---------------------------------------------------------------------------
# Per-round weight builder
# ---------------------------------------------------------------------------

def build_weights(
    expanded_train: pd.DataFrame,
    n_original: int,
    d49_weight: float,
    pseudo_weight: float,
) -> np.ndarray:
    """Build per-row sample weights for an expanded (pseudo-labeled) dataset.

    Weight rules:
        - Pseudo-labeled rows (index >= n_original): ``pseudo_weight``
        - Original Day-49 rows: ``d49_weight``
        - All other original rows: 1.0

    Args:
        expanded_train: Feature-engineered expanded training DataFrame
            (original rows first, pseudo-labeled rows appended).
        n_original: Number of original training rows.
        d49_weight: Sample weight multiplier for original Day-49 rows.
        pseudo_weight: Flat sample weight for all pseudo-labeled rows.

    Returns:
        NumPy float64 array of sample weights aligned with ``expanded_train``.
    """
    n_total = len(expanded_train)
    n_pseudo = n_total - n_original

    # Build original-row weights
    orig_day = expanded_train["day"].values[:n_original]
    orig_weights = np.where(orig_day == 49, d49_weight, 1.0)

    # All pseudo rows get the same flat weight for this round
    pseudo_weights_arr = np.full(n_pseudo, pseudo_weight, dtype=np.float64)

    weights = np.concatenate([orig_weights, pseudo_weights_arr]).astype(np.float64)

    n_d49_orig = int((orig_day == 49).sum())
    logger.info(
        f"[weights] original D49 (×{d49_weight}): {n_d49_orig:,} | "
        f"original other (×1.0): {n_original - n_d49_orig:,} | "
        f"pseudo (×{pseudo_weight}): {n_pseudo:,}"
    )
    return weights


# ---------------------------------------------------------------------------
# Submission + registry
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
        run_id: Unique run identifier string.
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
    run_dir.mkdir(parents=True, exist_ok=True)

    # Persist models in native LightGBM .txt format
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
        f"[save] {model_count} models saved → {run_dir} (native .txt format)"
    )

    # Save submission CSV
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
        model_name="LightGBM-v7-IterativePseudo",
    )
    logger.info(f"[save] Submission → {submission_path} ({len(submission)} rows)")
    logger.info(f"[save] Metadata   → {metadata_path}")

    # Register run in model registry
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
    """Build the CLI argument parser for the iterative pseudo-labeling pipeline.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="4-round iterative pseudo-labeling pipeline — lgbm-v7",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        choices=range(1, 6),
        metavar="{1..5}",
        help=(
            "Number of seeds to use per round (1=fast ~20 min, 5=best ~100 min). "
            "Default is 1 for speed — the iterative pseudo-labeling provides "
            "most of the gain."
        ),
    )
    parser.add_argument(
        "--skip-smooth",
        action="store_true",
        help="Skip bidirectional smoothing on the final predictions.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=ROUNDS,
        choices=range(1, 6),
        metavar="{1..5}",
        help="Number of pseudo-labeling rounds to run (default: 4).",
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the 4-round iterative pseudo-labeling pipeline end-to-end.

    Pipeline:
        Round 1 — Train on original processed data (77K rows).
        Rounds 2-N — Expand with pseudo-labels from previous round,
                     re-run full feature pipeline, retrain with decaying
                     pseudo-label weights.
        Final — Apply bidirectional smoothing (α=0.55) to last round's
                predictions, save submission, register run.
    """
    t_pipeline_start = time.time()
    args = _build_arg_parser().parse_args()

    set_all_seeds(42)

    logger.info("=" * 70)
    logger.info("  GRIDLOCK HACKATHON 2.0 — 4-Round Iterative Pseudo-Labeling v7")
    logger.info(f"  rounds={args.rounds} | seeds={args.seeds} | "
                f"skip_smooth={args.skip_smooth}")
    logger.info(f"  pseudo_weights={PSEUDO_WEIGHTS[:args.rounds]}")
    logger.info("=" * 70)

    # ── Load config and params ────────────────────────────────────────────────
    config = load_config()
    target: str = config["target"]
    params, d49_weight = load_params()

    logger.info(
        f"[init] d49_weight={d49_weight} | "
        f"n_estimators={params.get('n_estimators')} | "
        f"num_leaves={params.get('num_leaves')} | "
        f"lr={params.get('learning_rate')}"
    )

    # ── Load processed data (Round 1 starting point) ─────────────────────────
    logger.info("─" * 70)
    logger.info("  Loading pre-processed data (Round 1 starting point)")
    logger.info("─" * 70)
    train, test, feature_cols = load_processed_data()
    logger.info(
        f"[init] train: {train.shape} | test: {test.shape} | "
        f"features: {len(feature_cols)}"
    )

    # ── Load raw data (needed for feature pipeline re-runs in rounds 2+) ─────
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"[init] raw train: {train_raw.shape} | raw test: {test_raw.shape}"
    )
    n_original: int = len(train_raw)

    # ── Iterative rounds ──────────────────────────────────────────────────────
    current_preds: np.ndarray | None = None
    current_cv_r2: float = 0.0
    current_oof_preds: np.ndarray = np.empty(0)
    final_seed_model_records: list[dict[str, Any]] = []
    final_feature_cols: list[str] = feature_cols
    final_train_rows: int = len(train)

    # Track D49 OOF score for registry (updated each round)
    d49_mask_orig = (train["day"] == 49).values
    d49_score: float | None = None

    for round_num in range(1, args.rounds + 1):
        t_round = time.time()
        logger.info("=" * 70)
        logger.info(f"  ROUND {round_num}/{args.rounds}")
        logger.info("=" * 70)

        if round_num == 1:
            # ── Round 1: Train on original processed data ─────────────────────
            logger.info("[R1] Training on original processed data (77K rows)...")
            preds, oof, cv_r2, seed_records, fold_preds = train_multiseed(
                train=train,
                test=test,
                feature_cols=feature_cols,
                target=target,
                params=params,
                d49_weight=d49_weight,
                n_seeds=args.seeds,
                sample_weights=None,
                round_label=f"R{round_num}",
            )
            current_preds = preds
            current_cv_r2 = cv_r2
            current_oof_preds = oof
            final_seed_model_records = seed_records
            final_feature_cols = feature_cols
            final_train_rows = len(train)

            # D49 OOF score on original train
            if d49_mask_orig.sum() > 0:
                d49_r2 = float(r2_score(
                    train.loc[d49_mask_orig, target],
                    oof[d49_mask_orig],
                ))
                d49_score = max(0.0, 100.0 * d49_r2)

        else:
            # ── Rounds 2-N: Expand with pseudo-labels, re-run FE, retrain ─────
            pseudo_weight = PSEUDO_WEIGHTS[round_num - 1]
            logger.info(
                f"[R{round_num}] Expanding dataset with pseudo-labels from R{round_num - 1}..."
            )
            logger.info(
                f"[R{round_num}] pseudo_weight={pseudo_weight} | "
                f"original={n_original:,} | pseudo={len(test_raw):,}"
            )

            # Attach previous round's predictions as demand on test rows
            pseudo_test = test_raw.copy()
            pseudo_test[target] = current_preds
            expanded_raw = pd.concat([train_raw, pseudo_test], ignore_index=True)
            logger.info(
                f"[R{round_num}] Expanded raw: {len(expanded_raw):,} rows "
                f"({n_original:,} original + {len(pseudo_test):,} pseudo)"
            )

            # Re-run full feature pipeline on expanded dataset so target
            # encodings and D49 ratio features absorb the new pseudo-labels
            logger.info(f"[R{round_num}] Re-running feature pipeline...")
            t_fe = time.time()
            expanded_train, expanded_test, feat_cols = run_feature_pipeline(
                raw_train=expanded_raw,
                test_raw=test_raw,
                n_folds=N_FOLDS,
                seed=42,
            )
            logger.info(
                f"[R{round_num}] Feature pipeline complete — "
                f"{len(feat_cols)} features | "
                f"expanded_train: {expanded_train.shape} | "
                f"expanded_test: {expanded_test.shape} | "
                f"time: {time.time() - t_fe:.1f}s"
            )

            # Build per-row sample weights (decaying pseudo weight)
            weights = build_weights(
                expanded_train=expanded_train,
                n_original=n_original,
                d49_weight=d49_weight,
                pseudo_weight=pseudo_weight,
            )

            # Train multi-seed on expanded data
            preds, oof, cv_r2, seed_records, fold_preds = train_multiseed(
                train=expanded_train,
                test=expanded_test,
                feature_cols=feat_cols,
                target=target,
                params=params,
                d49_weight=d49_weight,
                n_seeds=args.seeds,
                sample_weights=weights,
                round_label=f"R{round_num}",
            )

            # Prediction drift vs previous round
            delta = np.abs(preds - current_preds)
            logger.info(
                f"[R{round_num}] Prediction drift R{round_num - 1}→R{round_num} — "
                f"mean|Δ|={delta.mean():.4f}  max|Δ|={delta.max():.4f}"
            )

            current_preds = preds
            current_cv_r2 = cv_r2
            current_oof_preds = oof
            final_seed_model_records = seed_records
            final_feature_cols = feat_cols
            final_train_rows = len(expanded_train)

            # D49 OOF score on original-length slice of expanded OOF
            if d49_mask_orig.sum() > 0:
                orig_oof_slice = oof[:len(train)]
                d49_r2 = float(r2_score(
                    train.loc[d49_mask_orig, target],
                    orig_oof_slice[d49_mask_orig],
                ))
                d49_score = max(0.0, 100.0 * d49_r2)

        # ── Per-round summary ─────────────────────────────────────────────────
        round_elapsed = time.time() - t_round
        competition_score = max(0.0, 100.0 * current_cv_r2)
        logger.info(
            f"[R{round_num}] OOF R²: {current_cv_r2:.6f} "
            f"(score: {competition_score:.4f}) | "
            f"elapsed: {round_elapsed / 60:.1f} min"
        )

    # ── Bidirectional smoothing ───────────────────────────────────────────────
    final_preds: np.ndarray = current_preds  # type: ignore[assignment]

    if not args.skip_smooth:
        logger.info("─" * 70)
        logger.info(f"  Bidirectional smoothing (α={SMOOTH_ALPHA})")
        logger.info("─" * 70)
        t_smooth = time.time()

        # test (processed) retains geohash and time_slot from the pipeline
        if "geohash" in test.columns and "time_slot" in test.columns:
            smooth_ref_df = test
        else:
            logger.warning(
                "[smooth] geohash/time_slot not in processed test — "
                "loading raw test for smoothing reference"
            )
            _cfg = load_config()
            _, smooth_ref_df = load_raw_data(_cfg)

        final_preds = bidirectional_smooth(
            test_df=smooth_ref_df,
            predictions=final_preds,
            alpha=SMOOTH_ALPHA,
        )
        logger.info(f"[smooth] Complete | elapsed: {time.time() - t_smooth:.1f}s")
    else:
        logger.info("[smooth] Skipped (--skip-smooth)")

    # ── Save submission + register run ────────────────────────────────────────
    logger.info("─" * 70)
    logger.info("  Save submission + register run")
    logger.info("─" * 70)

    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{MODEL_TAG}__{timestamp_tag}"
    run_dir = RUNS_DIR / run_id

    notes = (
        f"seeds={args.seeds} | rounds={args.rounds} | "
        f"pseudo_weights={PSEUDO_WEIGHTS[:args.rounds]} | "
        f"iterative-pseudo | "
        f"{'bidi-smooth-a' + str(int(SMOOTH_ALPHA * 10)) if not args.skip_smooth else 'no-smooth'}"
    )

    submission_path = save_and_register(
        test_df=test,
        predictions=final_preds,
        cv_r2=current_cv_r2,
        config=config,
        run_id=run_id,
        run_dir=run_dir,
        seed_model_records=final_seed_model_records,
        feature_cols=final_feature_cols,
        train_rows=final_train_rows,
        d49_score=d49_score,
        notes=notes,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    total_time = time.time() - t_pipeline_start
    competition_score = max(0.0, 100.0 * current_cv_r2)

    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE — lgbm-v7-iterative-pseudo")
    logger.info("=" * 70)
    logger.info(f"  Model tag          : {MODEL_TAG}")
    logger.info(f"  Feature tag        : {FEATURE_TAG}")
    logger.info(f"  Rounds completed   : {args.rounds}")
    logger.info(f"  Seeds per round    : {args.seeds}")
    logger.info(f"  Pseudo weights     : {PSEUDO_WEIGHTS[:args.rounds]}")
    logger.info(f"  Bidirectional smooth: {'yes (α=' + str(SMOOTH_ALPHA) + ')' if not args.skip_smooth else 'skipped'}")
    logger.info(f"  Features           : {len(final_feature_cols)}")
    logger.info(f"  Train rows (final) : {final_train_rows:,}")
    logger.info(f"  Final OOF R²       : {current_cv_r2:.6f}")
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
