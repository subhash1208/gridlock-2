"""One-time preprocessing pipeline for Flipkart Gridlock 2.0.

Runs the full GridSense-AI v3 feature engineering pipeline once and saves
processed data to ``data/processed/`` so training scripts can skip the
expensive feature-engineering step on every run.

Pipeline:
    1. Load raw train (77K rows) and test (42K rows)
    2. Temporal features
    3. Geo features
    4. Fill missing values
    5. Lag + neighbour features (raw_train as Day-48 source)
    6. Day-49 ratio features (raw_train as ratio source)
    7. Target encoding (OOF on train, full-mean on test)
    8. Aggregate statistics
    9. Interaction features
    10. Encode categoricals
    11. Save train_processed.parquet, test_processed.parquet, feature_cols.json

Usage::

    python src/data/preprocess.py

Expected runtime: ~1–2 minutes.
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.aggregates import add_aggregate_stats
from src.features.categoricals import encode_categoricals
from src.features.d49_ratio import add_d49_features
from src.features.geo import add_geo_features
from src.features.interactions import add_interaction_features
from src.features.lag import add_lag_features
from src.features.missing import fill_missing
from src.features.target_encoding import add_target_encoding
from src.features.temporal import add_temporal_features
from src.utils.config import load_config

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

# Columns excluded from the feature list (identifiers, target, intermediates)
DROP_COLS: frozenset[str] = frozenset(
    {"Index", "demand", "timestamp", "hour", "minute", "_key", "_gh5", "_gh4", "_geo_p4_str"}
)

# Extended features lookup file path
EXT_LOOKUP_PATH: Path = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "ext_features_lookup.parquet"

# Extended feature column names (from historical data, pre-computed)
EXT_FEATURE_COLS: list[str] = [
    "demand_d45_ext",
    "demand_d46_ext",
    "demand_d47_ext",
    "demand_d48_ext",
    "demand_d47_d48_diff",
    "demand_7d_mean",
    "demand_7d_std",
    "demand_7d_median",
    "demand_14d_mean",
    "demand_7d_trend",
    "dow",
    "demand_dow_mean",
    "demand_dow_std",
    "dow_ratio",
    "demand_trend_slope",
    "demand_trend_r2",
    "demand_volatility",
]


def _merge_extended_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge pre-computed extended temporal features from a lookup file.

    These features were derived from 61-day historical demand data and
    stored as a static (geohash, time_slot) lookup. If the lookup file
    does not exist, returns DataFrames unchanged (graceful degradation).

    Args:
        train: Working training DataFrame (must have geohash + time_slot cols).
        test: Working test DataFrame (must have geohash + time_slot cols).

    Returns:
        Tuple of (train, test) with extended features merged in.
    """
    if not EXT_LOOKUP_PATH.exists():
        logger.info("[ext-feat] Lookup file not found — skipping extended features")
        return train, test

    lookup = pd.read_parquet(EXT_LOOKUP_PATH)
    logger.info(f"[ext-feat] Loaded lookup: {lookup.shape} rows, {len(EXT_FEATURE_COLS)} features")

    # Drop any extended columns already present (avoid duplicates on re-runs)
    existing_ext = [c for c in EXT_FEATURE_COLS if c in train.columns]
    if existing_ext:
        train = train.drop(columns=existing_ext)
        test = test.drop(columns=existing_ext)

    # Merge on (geohash, time_slot)
    merge_cols = ["geohash", "time_slot"] + EXT_FEATURE_COLS
    lookup_subset = lookup[merge_cols].copy()

    train = train.merge(lookup_subset, on=["geohash", "time_slot"], how="left")
    test = test.merge(lookup_subset, on=["geohash", "time_slot"], how="left")

    # Report coverage
    train_coverage = train[EXT_FEATURE_COLS[0]].notna().sum() / len(train) * 100
    test_coverage = test[EXT_FEATURE_COLS[0]].notna().sum() / len(test) * 100
    logger.info(
        f"[ext-feat] Coverage — train: {train_coverage:.1f}% | test: {test_coverage:.1f}%"
    )

    return train, test


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_raw_train(raw_dir: Path) -> pd.DataFrame:
    """Load raw training CSV.

    Args:
        raw_dir: Directory containing ``train.csv``.

    Returns:
        Raw training DataFrame (~77K rows).

    Raises:
        FileNotFoundError: If ``train.csv`` is not found.
    """
    path = raw_dir / "train.csv"
    if not path.exists():
        raise FileNotFoundError(f"train.csv not found at {path}")
    df = pd.read_csv(path)
    logger.info(f"[load] raw train: {df.shape}")
    return df


def _load_raw_test(raw_dir: Path) -> pd.DataFrame:
    """Load raw test CSV.

    Args:
        raw_dir: Directory containing ``test.csv``.

    Returns:
        Raw test DataFrame (~42K rows).

    Raises:
        FileNotFoundError: If ``test.csv`` is not found.
    """
    path = raw_dir / "test.csv"
    if not path.exists():
        raise FileNotFoundError(f"test.csv not found at {path}")
    df = pd.read_csv(path)
    logger.info(f"[load] raw test:  {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------

def run_feature_pipeline(
    raw_train: pd.DataFrame,
    test_raw: pd.DataFrame,
    n_folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Run the full GridSense-AI v3 feature engineering pipeline.

    Pipeline order:
        1. Temporal features (string-split parsing)
        2. Geo features (prefix strings + lat/lon)
        3. Fill missing (RoadType, Weather, Temperature)
        4. Lag + neighbour features (demand_d48, ±1/±4 slots, roll3, prev)
        4b. Extended temporal features (from pre-computed lookup if available)
        5. Day-49 ratio features (drift factor, corrected predictor)
        6. Target encoding (14 keys, OOF simple mean)
        7. Aggregate statistics (7 grouping keys + derived ratios)
        8. Interaction features (road/weather/recency interactions)
        9. Encode categoricals (label-encode with combined vocab)

    The lag, d49_ratio, and target encoding steps all use ``raw_train`` as
    the statistics source so all lookup values come from real observations.

    Args:
        raw_train: Original training DataFrame (77K rows) — statistics source.
        test_raw: Raw test DataFrame.
        n_folds: Number of KFold splits for OOF target encoding.
        seed: Random seed for KFold shuffle.

    Returns:
        Tuple of:
            - train_processed: Feature-engineered training DataFrame.
            - test_processed: Feature-engineered test DataFrame.
            - feature_cols: Ordered list of feature column names.
    """
    train = raw_train.copy().reset_index(drop=True)
    test = test_raw.copy().reset_index(drop=True)

    # Step 1: Temporal features — applied to raw_train too (needed for lag)
    logger.info("[pipeline] Step 1: Temporal features...")
    for df in [raw_train, train, test]:
        add_temporal_features(df)

    # Step 2: Geo features — applied to raw_train too (needed for fill_missing)
    logger.info("[pipeline] Step 2: Geo features...")
    for df in [raw_train, train, test]:
        add_geo_features(df)

    # Step 3: Fill missing values — raw_train is the statistics source
    logger.info("[pipeline] Step 3: Fill missing values...")
    train, test = fill_missing(train, test, train_raw=raw_train)

    # Step 4: Lag + neighbour features — raw_train is the Day-48 lookup source
    logger.info("[pipeline] Step 4: Lag + neighbour features...")
    train, test = add_lag_features(raw_train, train, test)

    # Step 4b: Extended temporal features (from pre-computed lookup if available)
    logger.info("[pipeline] Step 4b: Extended temporal features (lookup)...")
    train, test = _merge_extended_features(train, test)

    # Step 5: Day-49 ratio features — raw_train is the ratio source
    logger.info("[pipeline] Step 5: Day-49 ratio features...")
    train, test = add_d49_features(raw_train, train, test)

    # Step 6: Target encoding (OOF on train, full-mean on test)
    logger.info("[pipeline] Step 6: Target encoding (OOF)...")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train, test = add_target_encoding(train, test, kf, train_raw=raw_train)

    # Step 7: Aggregate statistics
    logger.info("[pipeline] Step 7: Aggregate statistics...")
    train, test = add_aggregate_stats(train, test)

    # Step 8: Interaction features
    logger.info("[pipeline] Step 8: Interaction features...")
    train, test = add_interaction_features(train, test)

    # Step 9: Encode categoricals — combined vocab from train + test
    logger.info("[pipeline] Step 9: Encode categoricals...")
    train, test, _encoders = encode_categoricals(train, test)

    # Build feature column list — drop non-feature columns
    feature_cols = [
        c for c in train.columns
        if c not in DROP_COLS and not c.startswith("_")
    ]

    # Verify test has all feature columns
    missing_in_test = [c for c in feature_cols if c not in test.columns]
    if missing_in_test:
        logger.warning(
            f"[pipeline] Feature columns missing in test, dropping: {missing_in_test}"
        )
        feature_cols = [c for c in feature_cols if c in test.columns]

    logger.info(
        f"[pipeline] Complete — {len(feature_cols)} features | "
        f"train: {train.shape}, test: {test.shape}"
    )
    return train, test, feature_cols


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _save_outputs(
    train_processed: pd.DataFrame,
    test_processed: pd.DataFrame,
    feature_cols: list[str],
    processed_dir: Path,
) -> None:
    """Save processed DataFrames and feature column list to disk.

    Args:
        train_processed: Feature-engineered training DataFrame.
        test_processed: Feature-engineered test DataFrame.
        feature_cols: Ordered list of feature column names.
        processed_dir: Output directory (created if it does not exist).
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train_processed.parquet"
    test_path = processed_dir / "test_processed.parquet"
    feat_path = processed_dir / "feature_cols.json"

    train_processed.to_parquet(train_path, index=False)
    logger.info(f"[save] train_processed → {train_path} ({train_processed.shape})")

    test_processed.to_parquet(test_path, index=False)
    logger.info(f"[save] test_processed  → {test_path} ({test_processed.shape})")

    with feat_path.open("w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    logger.info(f"[save] feature_cols    → {feat_path} ({len(feature_cols)} features)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full one-time preprocessing pipeline end-to-end."""
    t_start = time.time()

    # ── Seeds ──────────────────────────────────────────────────────────────
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass  # PyTorch not required for tabular preprocessing
    logger.info(f"Seeds set to {SEED}")

    # ── Config ─────────────────────────────────────────────────────────────
    config = load_config()
    raw_dir = PROJECT_ROOT / config["paths"]["data_raw"]
    processed_dir = PROJECT_ROOT / config["paths"]["data_processed"]
    n_folds: int = config.get("n_folds", N_FOLDS)
    seed: int = config.get("seed", SEED)

    logger.info("=" * 60)
    logger.info("  GRIDLOCK 2.0 — One-time Preprocessing Pipeline")
    logger.info("=" * 60)
    logger.info(f"  raw_dir       : {raw_dir}")
    logger.info(f"  processed_dir : {processed_dir}")
    logger.info(f"  n_folds       : {n_folds}")
    logger.info(f"  seed          : {seed}")
    logger.info("=" * 60)

    # ── Step 1: Load raw data ───────────────────────────────────────────────
    logger.info("[step 1/3] Loading raw train and test...")
    raw_train = _load_raw_train(raw_dir)
    test_raw = _load_raw_test(raw_dir)
    logger.info(
        f"  raw_train: {raw_train.shape} | "
        f"Day 48: {(raw_train['day'] == 48).sum():,} rows, "
        f"Day 49: {(raw_train['day'] == 49).sum():,} rows"
    )

    # ── Step 2: Feature engineering pipeline ────────────────────────────────
    logger.info("[step 2/3] Running feature engineering pipeline...")
    t_feat = time.time()
    train_processed, test_processed, feature_cols = run_feature_pipeline(
        raw_train=raw_train,
        test_raw=test_raw,
        n_folds=n_folds,
        seed=seed,
    )
    logger.info(f"  Feature engineering took {time.time() - t_feat:.1f}s")

    # ── Step 3: Save outputs ─────────────────────────────────────────────────
    logger.info("[step 3/3] Saving processed data...")
    _save_outputs(train_processed, test_processed, feature_cols, processed_dir)

    # ── Summary ──────────────────────────────────────────────────────────────
    total_time = time.time() - t_start
    logger.info("=" * 60)
    logger.info("  Preprocessing complete")
    logger.info(f"  train_processed : {train_processed.shape}")
    logger.info(f"  test_processed  : {test_processed.shape}")
    logger.info(f"  feature_cols    : {len(feature_cols)}")
    logger.info(f"  Total time      : {total_time / 60:.1f} min")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
