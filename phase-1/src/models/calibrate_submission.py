"""Calibration and post-processing script for Flipkart Gridlock 2.0 submissions.

Takes an existing submission CSV and generates multiple calibrated variants for
leaderboard (LB) testing:

  1. Global-scale variants  — multiply all predictions by k ∈ {0.90 … 1.20}
  2. Per-hour variants      — different k per hour bucket (morning / midday /
                              evening / night)
  3. Blend variants         — alpha * model_pred + (1-alpha) * raw_lookup for
                              alpha ∈ {0.5 … 0.9}
  4. Raw-lookup baseline    — pure Day-48 hierarchical lookup, no model at all

All outputs are clipped to [0, max_train_demand] and saved with descriptive
filenames via the submission_artifacts system.

Usage
-----
    # Use most-recent submission in submissions/
    python src/models/calibrate_submission.py

    # Specify an input file explicitly
    python src/models/calibrate_submission.py \\
        --input submissions/submission_exp004a_hierarchical_lag_only.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project root on sys.path so local imports work regardless of cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.features.lag_features import LAG_DAY, extract_hour, build_lag_day48
from src.utils.config import load_config
from src.utils.submission_artifacts import build_submission_paths, write_submission_metadata

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — all tuneable values live here, not scattered through the code
# ---------------------------------------------------------------------------
GLOBAL_K_VALUES: list[float] = [0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10, 1.15, 1.20]

# Per-hour bucket k values: {hour_bucket_label: k}
# Buckets: night (0-5), morning (6-11), midday (12-16), evening (17-23)
PER_HOUR_K_MAP: dict[str, float] = {
    "night":   0.95,   # 00:00 – 05:59  (low traffic, slight under-prediction)
    "morning": 1.05,   # 06:00 – 11:59  (peak, model tends to under-predict)
    "midday":  1.00,   # 12:00 – 16:59  (stable)
    "evening": 1.08,   # 17:00 – 23:59  (evening peak)
}

BLEND_ALPHA_VALUES: list[float] = [0.5, 0.6, 0.7, 0.8, 0.9]

DEMAND_COL: str = "demand"
INDEX_COL: str = "Index"


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _find_most_recent_submission(submissions_dir: Path) -> Path:
    """Return the most recently modified CSV in submissions_dir.

    Args:
        submissions_dir: Directory to search.

    Returns:
        Path to the most recently modified CSV file.

    Raises:
        FileNotFoundError: If no CSV files exist in the directory.
    """
    csvs = sorted(submissions_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {submissions_dir}")
    latest = csvs[-1]
    logger.info(f"Auto-selected most recent submission: {latest.name}")
    return latest


def _load_submission(path: Path) -> pd.DataFrame:
    """Load a submission CSV and validate its schema.

    Args:
        path: Path to the submission CSV.

    Returns:
        DataFrame with at least ``Index`` and ``demand`` columns.

    Raises:
        ValueError: If required columns are missing.
    """
    df = pd.read_csv(path)
    missing = {INDEX_COL, DEMAND_COL} - set(df.columns)
    if missing:
        raise ValueError(
            f"Submission CSV {path.name} is missing columns: {missing}. "
            f"Found: {list(df.columns)}"
        )
    logger.info(f"Loaded submission: {path.name}  shape={df.shape}")
    return df


def _hour_bucket(hour: int) -> str:
    """Map an integer hour [0, 23] to a named time bucket.

    Args:
        hour: Hour of day as an integer.

    Returns:
        One of 'night', 'morning', 'midday', 'evening'.
    """
    if 0 <= hour <= 5:
        return "night"
    if 6 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "midday"
    return "evening"


def _clip_demand(series: pd.Series, max_demand: float) -> pd.Series:
    """Clip demand predictions to [0, max_demand].

    Args:
        series: Raw prediction series.
        max_demand: Upper bound derived from training data.

    Returns:
        Clipped series.
    """
    return series.clip(lower=0.0, upper=max_demand)


def _save_submission(
    df: pd.DataFrame,
    submissions_dir: Path,
    base_filename: str,
    model_tag: str,
    feature_tag: str,
    config: dict[str, Any],
) -> Path:
    """Save a calibrated submission CSV with a versioned filename.

    Args:
        df: DataFrame with ``Index`` and ``demand`` columns.
        submissions_dir: Output directory.
        base_filename: Stem used to build the versioned name.
        model_tag: Short model identifier for the filename.
        feature_tag: Short feature/calibration identifier for the filename.
        config: Loaded project config (passed to metadata writer).

    Returns:
        Path to the saved CSV.
    """
    csv_path, meta_path, _ = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=base_filename,
        model_tag=model_tag,
        feature_tag=feature_tag,
        cv_r2=None,  # calibration variants have no local CV score
    )
    df[[INDEX_COL, DEMAND_COL]].to_csv(csv_path, index=False)
    write_submission_metadata(
        meta_path,
        csv_path=csv_path,
        model_tag=model_tag,
        feature_tag=feature_tag,
        cv_r2=None,
        config=config,
        row_count=len(df),
    )
    logger.info(f"  Saved → {csv_path.name}  ({len(df)} rows)")
    return csv_path


# ---------------------------------------------------------------------------
# Day-48 raw lookup builder
# ---------------------------------------------------------------------------

def _build_raw_lookup(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.Series:
    """Build the raw Day-48 hierarchical lookup for every test row.

    Reuses ``build_lag_day48`` from lag_features, which already implements
    the full fallback chain:
        exact (geohash, timestamp) → geohash5×ts → geohash4×ts
        → geohash mean → global median

    Args:
        train_df: Full training DataFrame.
        test_df: Test DataFrame (must have ``geohash`` and ``timestamp``).

    Returns:
        Series of raw lookup demand values aligned to test_df's index.
    """
    enriched = build_lag_day48(train_df, test_df)
    return enriched["demand_lag_day48"].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Calibration generators
# ---------------------------------------------------------------------------

def generate_global_scale_variants(
    sub_df: pd.DataFrame,
    max_demand: float,
    submissions_dir: Path,
    base_stem: str,
    config: dict[str, Any],
) -> list[Path]:
    """Generate one submission per global scale factor k.

    Args:
        sub_df: Base submission DataFrame.
        max_demand: Clip upper bound from training data.
        submissions_dir: Output directory.
        base_stem: Base filename stem for versioning.
        config: Loaded project config.

    Returns:
        List of paths to saved CSVs.
    """
    logger.info("--- Global scale variants ---")
    saved: list[Path] = []
    for k in GLOBAL_K_VALUES:
        out = sub_df.copy()
        out[DEMAND_COL] = _clip_demand(out[DEMAND_COL] * k, max_demand)
        k_tag = f"{k:.2f}".replace(".", "p")
        path = _save_submission(
            df=out,
            submissions_dir=submissions_dir,
            base_filename=base_stem,
            model_tag="calibrated",
            feature_tag=f"global-scale-k{k_tag}",
            config=config,
        )
        saved.append(path)
    return saved


def generate_per_hour_variant(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_demand: float,
    submissions_dir: Path,
    base_stem: str,
    config: dict[str, Any],
) -> Path:
    """Generate a single submission with per-hour-bucket scale factors.

    Each row's demand is multiplied by the k value for its hour bucket
    (night / morning / midday / evening) as defined in ``PER_HOUR_K_MAP``.

    Args:
        sub_df: Base submission DataFrame.
        test_df: Raw test DataFrame (provides ``timestamp`` for hour lookup).
        max_demand: Clip upper bound from training data.
        submissions_dir: Output directory.
        base_stem: Base filename stem for versioning.
        config: Loaded project config.

    Returns:
        Path to the saved CSV.
    """
    logger.info("--- Per-hour bucket variant ---")
    out = sub_df.copy()

    # Align test timestamps to submission rows by positional index
    hours = test_df["timestamp"].apply(extract_hour).reset_index(drop=True)
    buckets = hours.apply(_hour_bucket)
    k_per_row = buckets.map(PER_HOUR_K_MAP).astype(float)

    out[DEMAND_COL] = _clip_demand(
        out[DEMAND_COL].reset_index(drop=True) * k_per_row,
        max_demand,
    )

    bucket_summary = ", ".join(
        f"{b}×{PER_HOUR_K_MAP[b]}" for b in ["night", "morning", "midday", "evening"]
    )
    logger.info(f"  Per-hour k map: {bucket_summary}")

    return _save_submission(
        df=out,
        submissions_dir=submissions_dir,
        base_filename=base_stem,
        model_tag="calibrated",
        feature_tag="per-hour-bucket",
        config=config,
    )


def generate_blend_variants(
    sub_df: pd.DataFrame,
    raw_lookup: pd.Series,
    max_demand: float,
    submissions_dir: Path,
    base_stem: str,
    config: dict[str, Any],
) -> list[Path]:
    """Generate blend submissions: alpha*model + (1-alpha)*raw_lookup.

    Args:
        sub_df: Base submission DataFrame (model predictions).
        raw_lookup: Day-48 raw lookup values aligned to test rows.
        max_demand: Clip upper bound from training data.
        submissions_dir: Output directory.
        base_stem: Base filename stem for versioning.
        config: Loaded project config.

    Returns:
        List of paths to saved CSVs.
    """
    logger.info("--- Blend with raw lookup variants ---")
    saved: list[Path] = []
    model_preds = sub_df[DEMAND_COL].reset_index(drop=True)

    for alpha in BLEND_ALPHA_VALUES:
        out = sub_df.copy()
        blended = alpha * model_preds + (1.0 - alpha) * raw_lookup
        out[DEMAND_COL] = _clip_demand(blended, max_demand)

        alpha_tag = f"{alpha:.1f}".replace(".", "p")
        path = _save_submission(
            df=out,
            submissions_dir=submissions_dir,
            base_filename=base_stem,
            model_tag="blend",
            feature_tag=f"alpha{alpha_tag}-model-lookup",
            config=config,
        )
        saved.append(path)
    return saved


def generate_raw_lookup_baseline(
    raw_lookup: pd.Series,
    sub_df: pd.DataFrame,
    max_demand: float,
    submissions_dir: Path,
    base_stem: str,
    config: dict[str, Any],
) -> Path:
    """Generate a pure Day-48 lookup baseline — no model predictions at all.

    This establishes the floor: what score does the raw lookup alone achieve?

    Args:
        raw_lookup: Day-48 hierarchical lookup values aligned to test rows.
        sub_df: Base submission DataFrame (used only for the Index column).
        max_demand: Clip upper bound from training data.
        submissions_dir: Output directory.
        base_stem: Base filename stem for versioning.
        config: Loaded project config.

    Returns:
        Path to the saved CSV.
    """
    logger.info("--- Raw lookup baseline (no model) ---")
    out = sub_df[[INDEX_COL]].copy().reset_index(drop=True)
    out[DEMAND_COL] = _clip_demand(raw_lookup, max_demand)

    return _save_submission(
        df=out,
        submissions_dir=submissions_dir,
        base_filename=base_stem,
        model_tag="baseline",
        feature_tag=f"raw-day{LAG_DAY}-lookup",
        config=config,
    )


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def run_calibration(input_path: Path | None = None) -> None:
    """Run the full calibration pipeline and save all variant submissions.

    Args:
        input_path: Path to the base submission CSV. If None, the most recent
            CSV in the submissions/ directory is used automatically.
    """
    config = load_config()

    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    # --- Resolve input submission -------------------------------------------
    if input_path is None:
        input_path = _find_most_recent_submission(submissions_dir)
    else:
        input_path = Path(input_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input submission not found: {input_path}")

    sub_df = _load_submission(input_path)
    base_stem = input_path.stem  # used as the versioning base

    # --- Load raw data -------------------------------------------------------
    logger.info("Loading train and test data...")
    train_df, test_df = load_raw_data(config)

    # --- Compute clip bound from training data -------------------------------
    max_demand: float = float(train_df[DEMAND_COL].max())
    logger.info(
        f"Training demand stats — "
        f"min={train_df[DEMAND_COL].min():.6f}, "
        f"max={max_demand:.6f}, "
        f"mean={train_df[DEMAND_COL].mean():.6f}, "
        f"median={train_df[DEMAND_COL].median():.6f}"
    )

    # --- Day-48 statistics for context --------------------------------------
    day48_df = train_df[train_df["day"] == LAG_DAY]
    logger.info(
        f"Day-{LAG_DAY} demand stats — "
        f"n={len(day48_df)}, "
        f"mean={day48_df[DEMAND_COL].mean():.6f}, "
        f"median={day48_df[DEMAND_COL].median():.6f}, "
        f"std={day48_df[DEMAND_COL].std():.6f}"
    )

    # --- Build raw Day-48 lookup for blend and baseline ---------------------
    logger.info(f"Building raw Day-{LAG_DAY} hierarchical lookup for test set...")
    raw_lookup = _build_raw_lookup(train_df, test_df)
    logger.info(
        f"Raw lookup stats — "
        f"mean={raw_lookup.mean():.6f}, "
        f"std={raw_lookup.std():.6f}, "
        f"n_zeros={int((raw_lookup == 0).sum())}"
    )

    # --- Generate all calibrated variants -----------------------------------
    all_saved: list[Path] = []

    # 1. Global scale
    all_saved.extend(
        generate_global_scale_variants(sub_df, max_demand, submissions_dir, base_stem, config)
    )

    # 2. Per-hour bucket
    all_saved.append(
        generate_per_hour_variant(sub_df, test_df, max_demand, submissions_dir, base_stem, config)
    )

    # 3. Blend with raw lookup
    all_saved.extend(
        generate_blend_variants(sub_df, raw_lookup, max_demand, submissions_dir, base_stem, config)
    )

    # 4. Raw lookup baseline (pure Day-48, no model)
    all_saved.append(
        generate_raw_lookup_baseline(raw_lookup, sub_df, max_demand, submissions_dir, base_stem, config)
    )

    # --- Summary ------------------------------------------------------------
    logger.info(
        f"\n{'='*60}\n"
        f"Calibration complete — {len(all_saved)} submissions generated\n"
        f"Output directory: {submissions_dir}\n"
        f"{'='*60}"
    )
    for p in all_saved:
        logger.info(f"  {p.name}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace with an optional ``input`` path.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate calibrated submission variants from an existing submission CSV. "
            "Produces global-scale, per-hour, blend, and raw-lookup variants."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Path to the base submission CSV. "
            "Defaults to the most recently modified CSV in submissions/."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_calibration(input_path=args.input)
