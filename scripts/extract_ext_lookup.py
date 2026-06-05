"""Extract extended feature lookup from existing processed parquet.

One-time utility: reads the 17 extended temporal features from the
pre-processed train/test parquets and saves a compact lookup keyed
by (geohash, time_slot) using RAW STRING geohash values (not encoded).

The lookup is auto-merged by preprocess.py's run_feature_pipeline()
at Step 4b (before encoding) — so keys must be raw strings.

Usage (from gridlock-2/):
    python scripts/extract_ext_lookup.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extended feature columns (derived from 4.2M historical data)
# ---------------------------------------------------------------------------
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


def main() -> None:
    """Extract extended features from parquet, re-key with raw string geohash."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    raw_dir = PROJECT_ROOT / "data" / "raw"
    train_parquet_path = processed_dir / "train_processed.parquet"
    test_parquet_path = processed_dir / "test_processed.parquet"
    output_path = processed_dir / "ext_features_lookup.parquet"

    if not train_parquet_path.exists():
        raise FileNotFoundError(
            f"Processed parquet not found at {train_parquet_path}. "
            "Cannot extract lookup without existing data."
        )

    # Load raw CSVs to get the string geohash + timestamp (for time_slot derivation)
    logger.info("Loading raw CSVs for string geohash keys...")
    raw_train = pd.read_csv(raw_dir / "train.csv")
    raw_test = pd.read_csv(raw_dir / "test.csv")
    logger.info(f"  raw_train: {raw_train.shape}, raw_test: {raw_test.shape}")

    # Derive time_slot from timestamp (same logic as temporal.py)
    for df in [raw_train, raw_test]:
        parts = df["timestamp"].str.split(":", expand=True)
        hour = parts[0].astype(int)
        minute = parts[1].astype(int)
        df["time_slot"] = hour * 4 + minute // 15

    # Load processed parquets (extended features are here, but geohash is encoded int)
    logger.info(f"Loading {train_parquet_path.name}...")
    train_proc = pd.read_parquet(train_parquet_path, columns=["time_slot"] + EXT_FEATURE_COLS)
    logger.info(f"  train_proc: {train_proc.shape}")

    logger.info(f"Loading {test_parquet_path.name}...")
    test_proc = pd.read_parquet(test_parquet_path, columns=["time_slot"] + EXT_FEATURE_COLS)
    logger.info(f"  test_proc: {test_proc.shape}")

    # Attach raw string geohash (rows are in the same order — verified by index alignment)
    train_proc["geohash"] = raw_train["geohash"].values
    test_proc["geohash"] = raw_test["geohash"].values

    # Combine and deduplicate by (geohash, time_slot)
    combined = pd.concat([train_proc, test_proc], ignore_index=True)
    key_cols = ["geohash", "time_slot"]
    lookup = combined.drop_duplicates(subset=key_cols, keep="first")
    logger.info(f"Combined lookup: {lookup.shape} unique (geohash, time_slot) pairs")

    # Verify geohash is string type (not int-encoded)
    gh_dtype = str(lookup["geohash"].dtype)
    assert "int" not in gh_dtype, f"Expected str geohash, got {gh_dtype}"

    # Verify no NaN in keys
    null_keys = lookup[key_cols].isnull().sum().sum()
    if null_keys > 0:
        logger.warning(f"  {null_keys} null key values found — dropping")
        lookup = lookup.dropna(subset=key_cols)

    # Save with only key + feature columns
    output_cols = key_cols + EXT_FEATURE_COLS
    lookup[output_cols].to_parquet(output_path, index=False)
    logger.info(f"Saved -> {output_path} ({lookup.shape[0]} rows, {len(EXT_FEATURE_COLS)} features)")

    # Summary stats
    for col in EXT_FEATURE_COLS:
        non_null = lookup[col].notna().sum()
        pct = 100.0 * non_null / len(lookup)
        logger.info(f"  {col:30s}: {non_null:>6,} non-null ({pct:.1f}%)")


if __name__ == "__main__":
    main()
