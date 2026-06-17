"""Per-geohash Day-49 calibration post-processing for demand predictions.

Takes an existing submission CSV and applies per-geohash correction factors
derived from Day-49 training data.  The model already uses the D49/D48 ratio
as a feature, but residual per-geohash bias can remain.  This script
quantifies that bias by re-running inference on Day-49 training rows (where
we know the actual demand) and computing actual / predicted ratios.

Algorithm
---------
1. Load train.csv and the target submission CSV.
2. Load saved models from ``models/lgbm_models.pkl``.
3. Run the full v3 feature pipeline on train data.
4. Re-run inference on Day-49 training rows to get model predictions.
5. For each geohash in Day-49 training rows:
   - ``actual_mean``    = mean(actual demand for this geohash on Day 49)
   - ``predicted_mean`` = mean(model predictions for this geohash on Day 49)
   - ``correction_ratio`` = actual_mean / (predicted_mean + 1e-6)
   - Clip correction_ratio to [0.5, 2.0]
6. Fallback hierarchy for geohashes NOT in Day-49 training:
   a. geo_p4 level correction (mean ratio for same 4-char prefix)
   b. Global median correction
   c. No correction (ratio = 1.0)
7. Apply: calibrated_prediction = raw_prediction × correction_ratio
8. Clip final predictions to [0, 1].
9. Save three variants:
   - ``_raw``        — original submission unchanged (copy)
   - ``_calibrated`` — per-geohash calibration applied
   - ``_global``     — global-only (median) correction applied

Run from the gridlock-2/ directory::

    python src/models/calibrate_d49.py
    python src/models/calibrate_d49.py --submission submissions/my_sub.csv
    python src/models/calibrate_d49.py --models models/lgbm_models.pkl
"""

from __future__ import annotations

import argparse
import logging
import pickle
import random
import sys
import time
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

from src.data.load_data import load_raw_data
from src.models.train_main import build_v3_features
from src.utils.config import load_config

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
DEFAULT_SUBMISSION: str = (
    "submissions/"
    "submission_main__lgbm-v3__d49-ratio-neighbor-lags-interactions"
    "__cv-98p4524__20260529_201338.csv"
)
DEFAULT_MODELS_PATH: str = "models/lgbm_models.pkl"

CORRECTION_CLIP_LOW: float = 0.5
CORRECTION_CLIP_HIGH: float = 2.0
PREDICTION_CLIP_LOW: float = 0.0
PREDICTION_CLIP_HIGH: float = 1.0

SEED: int = 42


# ---------------------------------------------------------------------------
# Seed helper
# ---------------------------------------------------------------------------


def _set_seeds(seed: int) -> None:
    """Set Python, NumPy, and (optionally) PyTorch seeds for reproducibility.

    Args:
        seed: Integer seed value.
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


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_models(models_path: Path) -> tuple[list[Any], list[str]]:
    """Load saved LightGBM models and feature column list from a pickle file.

    The pickle is expected to contain a dict with keys ``'models'`` (list of
    fitted LGBMRegressor objects) and ``'feature_cols'`` (list of str).

    Args:
        models_path: Path to the ``lgbm_models.pkl`` file.

    Returns:
        Tuple of (models, feature_cols).

    Raises:
        FileNotFoundError: If the pickle file does not exist.
        KeyError: If the pickle dict is missing required keys.
    """
    if not models_path.exists():
        raise FileNotFoundError(f"Models file not found: {models_path}")

    with models_path.open("rb") as f:
        payload: dict[str, Any] = pickle.load(f)

    required_keys = {"models", "feature_cols"}
    missing = required_keys - payload.keys()
    if missing:
        raise KeyError(f"Models pickle missing required keys: {missing}")

    models: list[Any] = payload["models"]
    feature_cols: list[str] = payload["feature_cols"]

    logger.info(
        f"[load_models] Loaded {len(models)} fold models, "
        f"{len(feature_cols)} features from {models_path}"
    )
    return models, feature_cols


# ---------------------------------------------------------------------------
# Inference on Day-49 training rows
# ---------------------------------------------------------------------------


def predict_d49_train_rows(
    train_engineered: pd.DataFrame,
    models: list[Any],
    feature_cols: list[str],
) -> pd.DataFrame:
    """Run ensemble inference on Day-49 training rows.

    Averages predictions across all fold models (same averaging used during
    test-time inference in train_main.py).

    Args:
        train_engineered: Feature-engineered training DataFrame (output of
            ``build_v3_features``).
        models: List of fitted LGBMRegressor objects (one per fold).
        feature_cols: Ordered list of feature column names.

    Returns:
        DataFrame with columns ``['geohash', 'demand', 'predicted_demand']``
        containing only Day-49 rows.
    """
    d49_mask = train_engineered["day"] == 49
    d49_df = train_engineered[d49_mask].copy()

    if d49_df.empty:
        raise ValueError("No Day-49 rows found in the engineered training data.")

    # Verify all feature columns are present
    missing_cols = [c for c in feature_cols if c not in d49_df.columns]
    if missing_cols:
        raise ValueError(
            f"Feature columns missing from engineered train data: {missing_cols}"
        )

    X_d49 = d49_df[feature_cols]

    # Average predictions across all fold models
    preds_stack = np.stack(
        [model.predict(X_d49) for model in models], axis=0
    )
    avg_preds: np.ndarray = preds_stack.mean(axis=0)

    result = pd.DataFrame(
        {
            "geohash": d49_df["geohash"].values,
            "demand": d49_df["demand"].values,
            "predicted_demand": avg_preds,
        }
    )

    logger.info(
        f"[predict_d49] Day-49 inference complete — "
        f"{len(result)} rows, "
        f"actual mean={result['demand'].mean():.4f}, "
        f"predicted mean={result['predicted_demand'].mean():.4f}"
    )
    return result


# ---------------------------------------------------------------------------
# Correction ratio computation
# ---------------------------------------------------------------------------


def compute_correction_ratios(
    d49_predictions: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, float]:
    """Compute per-geohash correction ratios from Day-49 actual vs predicted.

    For each geohash present in Day-49 training rows:
        correction_ratio = actual_mean / (predicted_mean + 1e-6)
    Clipped to [CORRECTION_CLIP_LOW, CORRECTION_CLIP_HIGH].

    Also computes geo_p4 level ratios (mean of geohash ratios within each
    4-char prefix) as a fallback for unseen geohashes.

    Args:
        d49_predictions: DataFrame with columns ``['geohash', 'demand',
            'predicted_demand']`` from ``predict_d49_train_rows``.

    Returns:
        Tuple of:
            - geohash_ratios: Series indexed by geohash with clipped ratios.
            - geo_p4_ratios: Series indexed by 4-char geo prefix with ratios.
            - global_ratio: Global median correction ratio (scalar float).
    """
    # Per-geohash aggregates
    geo_actual = d49_predictions.groupby("geohash")["demand"].mean()
    geo_predicted = d49_predictions.groupby("geohash")["predicted_demand"].mean()

    raw_ratios = geo_actual / (geo_predicted + 1e-6)
    geohash_ratios = raw_ratios.clip(CORRECTION_CLIP_LOW, CORRECTION_CLIP_HIGH)

    # geo_p4 fallback: mean of geohash-level ratios within each prefix
    geo_p4_series = geohash_ratios.copy()
    geo_p4_series.index = geo_p4_series.index.str[:4]
    geo_p4_ratios = geo_p4_series.groupby(level=0).mean()

    global_ratio = float(geohash_ratios.median())

    # Diagnostics
    n_geohashes = len(geohash_ratios)
    n_p4 = len(geo_p4_ratios)
    logger.info(
        f"[ratios] Computed correction ratios for {n_geohashes} geohashes "
        f"({n_p4} geo_p4 prefixes)"
    )
    logger.info(
        f"[ratios] Ratio stats — "
        f"mean={geohash_ratios.mean():.4f}, "
        f"median={geohash_ratios.median():.4f}, "
        f"std={geohash_ratios.std():.4f}, "
        f"min={geohash_ratios.min():.4f}, "
        f"max={geohash_ratios.max():.4f}"
    )
    logger.info(
        f"[ratios] Clipped at [{CORRECTION_CLIP_LOW}, {CORRECTION_CLIP_HIGH}] — "
        f"clipped_low={(raw_ratios < CORRECTION_CLIP_LOW).sum()}, "
        f"clipped_high={(raw_ratios > CORRECTION_CLIP_HIGH).sum()}"
    )
    logger.info(f"[ratios] Global median ratio: {global_ratio:.4f}")

    return geohash_ratios, geo_p4_ratios, global_ratio


# ---------------------------------------------------------------------------
# Ratio lookup with fallback hierarchy
# ---------------------------------------------------------------------------


def build_ratio_lookup(
    submission_geohashes: pd.Series,
    geohash_ratios: pd.Series,
    geo_p4_ratios: pd.Series,
    global_ratio: float,
) -> pd.Series:
    """Build a per-row correction ratio Series for the submission DataFrame.

    Fallback hierarchy:
        1. Exact geohash match in Day-49 training ratios.
        2. geo_p4 prefix match (mean ratio for same 4-char prefix).
        3. Global median ratio.

    Args:
        submission_geohashes: Series of geohash strings from the submission.
        geohash_ratios: Series indexed by geohash with clipped correction ratios.
        geo_p4_ratios: Series indexed by 4-char geo prefix with correction ratios.
        global_ratio: Scalar fallback ratio when no prefix match exists.

    Returns:
        Series of correction ratios aligned with ``submission_geohashes``.
    """
    ratios = submission_geohashes.map(geohash_ratios)

    # Fallback 1: geo_p4 prefix
    p4_series = submission_geohashes.str[:4]
    mask_missing_after_exact = ratios.isna()
    ratios[mask_missing_after_exact] = p4_series[mask_missing_after_exact].map(
        geo_p4_ratios
    )

    # Count before global fill so we can report accurately
    mask_missing_after_p4 = ratios.isna()

    # Fallback 2: global median
    ratios = ratios.fillna(global_ratio)

    n_exact = int((~mask_missing_after_exact).sum())
    n_p4 = int(mask_missing_after_exact.sum() - mask_missing_after_p4.sum())
    n_global = int(mask_missing_after_p4.sum())

    logger.info(
        f"[lookup] Ratio source breakdown — "
        f"exact={n_exact}, geo_p4={n_p4}, global={n_global}"
    )

    return ratios


# ---------------------------------------------------------------------------
# Apply calibration
# ---------------------------------------------------------------------------


def apply_calibration(
    raw_predictions: pd.Series,
    correction_ratios: pd.Series,
) -> pd.Series:
    """Multiply raw predictions by correction ratios and clip to [0, 1].

    Args:
        raw_predictions: Series of raw demand predictions.
        correction_ratios: Series of per-row correction ratios (same index).

    Returns:
        Series of calibrated predictions clipped to [PREDICTION_CLIP_LOW,
        PREDICTION_CLIP_HIGH].
    """
    calibrated = raw_predictions * correction_ratios
    calibrated = calibrated.clip(PREDICTION_CLIP_LOW, PREDICTION_CLIP_HIGH)
    return calibrated


# ---------------------------------------------------------------------------
# Submission saving
# ---------------------------------------------------------------------------


def save_variant(
    submission_df: pd.DataFrame,
    predictions: pd.Series | np.ndarray,
    output_path: Path,
    variant_label: str,
) -> None:
    """Save a submission variant CSV with Index and demand columns.

    Args:
        submission_df: Original submission DataFrame (provides Index column).
        predictions: Demand predictions to write (same length as submission_df).
        output_path: Full path for the output CSV file.
        variant_label: Human-readable label for log messages.
    """
    out = pd.DataFrame(
        {
            "Index": submission_df["Index"].values,
            "demand": np.asarray(predictions),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    logger.info(
        f"[save] {variant_label} → {output_path} "
        f"({len(out)} rows, demand mean={out['demand'].mean():.4f})"
    )


# ---------------------------------------------------------------------------
# Statistics reporter
# ---------------------------------------------------------------------------


def _report_calibration_stats(
    submission_df: pd.DataFrame,
    geohash_ratios: pd.Series,
    geo_p4_ratios: pd.Series,
    global_ratio: float,
    raw_col: str = "demand",
    calibrated_col: str = "calibrated_demand",
) -> None:
    """Log a summary of calibration statistics.

    Args:
        submission_df: Submission DataFrame with raw and calibrated columns.
        geohash_ratios: Per-geohash correction ratios.
        geo_p4_ratios: Per-geo_p4 correction ratios.
        global_ratio: Global median correction ratio.
        raw_col: Column name for raw predictions in submission_df.
        calibrated_col: Column name for calibrated predictions in submission_df.
    """
    n_sub_geohashes = submission_df["geohash"].nunique()
    n_d49_geohashes = len(geohash_ratios)
    n_covered = submission_df["geohash"].isin(geohash_ratios.index).sum()
    pct_covered = 100.0 * n_covered / len(submission_df)

    logger.info("=" * 60)
    logger.info("  CALIBRATION STATISTICS")
    logger.info("=" * 60)
    logger.info(f"  Submission geohashes  : {n_sub_geohashes}")
    logger.info(f"  Day-49 train geohashes: {n_d49_geohashes}")
    logger.info(f"  Exact-match rows      : {n_covered} ({pct_covered:.1f}%)")
    logger.info(f"  geo_p4 prefixes       : {len(geo_p4_ratios)}")
    logger.info(f"  Global median ratio   : {global_ratio:.4f}")
    logger.info(
        f"  Raw demand            : "
        f"mean={submission_df[raw_col].mean():.4f}, "
        f"std={submission_df[raw_col].std():.4f}"
    )
    if calibrated_col in submission_df.columns:
        logger.info(
            f"  Calibrated demand     : "
            f"mean={submission_df[calibrated_col].mean():.4f}, "
            f"std={submission_df[calibrated_col].std():.4f}"
        )
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def calibrate(
    submission_path: Path,
    models_path: Path,
    config: dict[str, Any],
) -> dict[str, Path]:
    """Run the full Day-49 calibration pipeline and save three output variants.

    Steps:
        1. Load raw data and run v3 feature engineering.
        2. Load saved models.
        3. Predict on Day-49 training rows.
        4. Compute per-geohash correction ratios.
        5. Load submission CSV.
        6. Build per-row ratio lookup (geohash → geo_p4 → global).
        7. Apply calibration and clip to [0, 1].
        8. Save three variants: raw copy, per-geohash calibrated, global-only.

    Args:
        submission_path: Path to the input submission CSV.
        models_path: Path to the ``lgbm_models.pkl`` file.
        config: Loaded training config dict.

    Returns:
        Dict mapping variant labels to their output CSV paths:
        ``{'raw': Path, 'calibrated': Path, 'global': Path}``.

    Raises:
        FileNotFoundError: If submission_path or models_path do not exist.
    """
    t_start = time.time()

    if not submission_path.exists():
        raise FileNotFoundError(f"Submission CSV not found: {submission_path}")

    logger.info("=" * 60)
    logger.info("  DAY-49 CALIBRATION POST-PROCESSING")
    logger.info(f"  Input: {submission_path.name}")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Load raw data and run v3 feature engineering
    # ------------------------------------------------------------------
    logger.info("[step 1] Loading raw data...")
    train_raw, test_raw = load_raw_data(config)
    logger.info(
        f"  Train: {train_raw.shape} "
        f"(Day 48: {(train_raw['day'] == 48).sum()}, "
        f"Day 49: {(train_raw['day'] == 49).sum()} rows)"
    )

    logger.info("[step 1] Running v3 feature engineering pipeline...")
    train_engineered, _test_engineered, feature_cols, _encoders = build_v3_features(
        train_raw, test_raw
    )
    logger.info(
        f"  Feature engineering complete — {len(feature_cols)} features"
    )

    # ------------------------------------------------------------------
    # Step 2: Load saved models
    # ------------------------------------------------------------------
    logger.info("[step 2] Loading saved models...")
    models, saved_feature_cols = load_models(models_path)

    # Use feature_cols from the pickle if they differ (e.g. different run)
    if saved_feature_cols != feature_cols:
        logger.warning(
            "[step 2] Feature cols from pickle differ from pipeline output. "
            "Using pickle feature_cols to match the saved models exactly."
        )
        feature_cols = saved_feature_cols

    # ------------------------------------------------------------------
    # Step 3: Predict on Day-49 training rows
    # ------------------------------------------------------------------
    logger.info("[step 3] Running inference on Day-49 training rows...")
    d49_predictions = predict_d49_train_rows(train_engineered, models, feature_cols)

    # Replace label-encoded geohash with raw string geohash for ratio computation
    d49_raw_mask = train_raw["day"] == 49
    d49_predictions["geohash"] = train_raw.loc[d49_raw_mask, "geohash"].values

    # ------------------------------------------------------------------
    # Step 4: Compute per-geohash correction ratios
    # ------------------------------------------------------------------
    logger.info("[step 4] Computing per-geohash correction ratios...")
    geohash_ratios, geo_p4_ratios, global_ratio = compute_correction_ratios(
        d49_predictions
    )

    # ------------------------------------------------------------------
    # Step 5: Load submission CSV
    # ------------------------------------------------------------------
    logger.info("[step 5] Loading submission CSV...")
    submission_df = pd.read_csv(submission_path)
    logger.info(
        f"  Submission: {submission_df.shape}, "
        f"columns: {list(submission_df.columns)}"
    )

    # Attach geohash from test_raw for ratio lookup (matched by Index)
    test_index_to_geohash = test_raw.set_index("Index")["geohash"]
    submission_df["geohash"] = submission_df["Index"].map(test_index_to_geohash)

    n_missing_geo = submission_df["geohash"].isna().sum()
    if n_missing_geo > 0:
        logger.warning(
            f"  {n_missing_geo} submission rows could not be matched to a "
            f"geohash — they will receive the global correction ratio."
        )
        submission_df["geohash"] = submission_df["geohash"].fillna("____")

    # ------------------------------------------------------------------
    # Step 6: Build per-row ratio lookup
    # ------------------------------------------------------------------
    logger.info("[step 6] Building per-row correction ratio lookup...")
    per_geohash_ratios = build_ratio_lookup(
        submission_df["geohash"],
        geohash_ratios,
        geo_p4_ratios,
        global_ratio,
    )
    global_ratios_series = pd.Series(
        global_ratio, index=submission_df.index, dtype=float
    )

    # ------------------------------------------------------------------
    # Step 7: Apply calibration variants
    # ------------------------------------------------------------------
    logger.info("[step 7] Applying calibration...")
    raw_preds = submission_df["demand"].copy()

    calibrated_preds = apply_calibration(raw_preds, per_geohash_ratios)
    global_preds = apply_calibration(raw_preds, global_ratios_series)

    submission_df["calibrated_demand"] = calibrated_preds

    # ------------------------------------------------------------------
    # Statistics report
    # ------------------------------------------------------------------
    _report_calibration_stats(
        submission_df,
        geohash_ratios,
        geo_p4_ratios,
        global_ratio,
        raw_col="demand",
        calibrated_col="calibrated_demand",
    )

    # ------------------------------------------------------------------
    # Step 8: Save three variants
    # ------------------------------------------------------------------
    logger.info("[step 8] Saving output variants...")
    stem = submission_path.stem
    out_dir = submission_path.parent

    raw_path = out_dir / f"{stem}_raw.csv"
    calibrated_path = out_dir / f"{stem}_calibrated.csv"
    global_path = out_dir / f"{stem}_global.csv"

    save_variant(submission_df, raw_preds, raw_path, "raw (unchanged)")
    save_variant(submission_df, calibrated_preds, calibrated_path, "per-geohash calibrated")
    save_variant(submission_df, global_preds, global_path, "global-only calibrated")

    elapsed = time.time() - t_start
    logger.info(f"[done] Calibration complete in {elapsed:.1f}s")
    logger.info(f"  Raw copy   → {raw_path}")
    logger.info(f"  Calibrated → {calibrated_path}")
    logger.info(f"  Global     → {global_path}")

    return {
        "raw": raw_path,
        "calibrated": calibrated_path,
        "global": global_path,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace with ``submission`` and ``models`` attributes.
    """
    parser = argparse.ArgumentParser(
        description="Apply per-geohash Day-49 calibration to a submission CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--submission",
        type=str,
        default=DEFAULT_SUBMISSION,
        help="Path to the input submission CSV (relative to project root or absolute).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=DEFAULT_MODELS_PATH,
        help="Path to lgbm_models.pkl (relative to project root or absolute).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: parse CLI args, load config, run calibration pipeline."""
    _set_seeds(SEED)
    args = _parse_args()

    config = load_config()

    # Resolve paths — support both absolute and project-root-relative
    submission_path = Path(args.submission)
    if not submission_path.is_absolute():
        submission_path = PROJECT_ROOT / submission_path

    models_path = Path(args.models)
    if not models_path.is_absolute():
        models_path = PROJECT_ROOT / models_path

    logger.info(f"Submission : {submission_path}")
    logger.info(f"Models     : {models_path}")

    output_paths = calibrate(submission_path, models_path, config)

    logger.info("=" * 60)
    logger.info("  OUTPUT FILES")
    logger.info("=" * 60)
    for label, path in output_paths.items():
        logger.info(f"  {label:<12} → {path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
