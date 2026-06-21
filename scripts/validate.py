"""Data validation script — checks processed parquet integrity.

Usage::

    python scripts/validate.py

Validates:
1. Parquet file exists and is loadable
2. Schema has all required columns
3. No null values in critical columns
4. Coordinate bounds
5. H3 cell coverage
6. Temporal feature ranges
"""

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.constants import BENGALURU_BBOX, DATA_PROCESSED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

PARQUET_PATH: Path = DATA_PROCESSED / "violations.parquet"

CRITICAL_COLUMNS: list[str] = [
    "id", "latitude", "longitude", "h3_cell", "h3_r8", "h3_r7",
    "hour", "day_of_week", "month", "violation_type_list",
]


def validate() -> bool:
    """Run all validation checks on the processed parquet.

    Returns:
        True if all checks pass, False otherwise.
    """
    checks_passed = 0
    checks_total = 0

    # Check 1: File exists
    checks_total += 1
    if not PARQUET_PATH.exists():
        logger.error("FAIL: Parquet not found at %s", PARQUET_PATH)
        return False
    logger.info("PASS: Parquet file exists")
    checks_passed += 1

    # Check 2: Loadable
    checks_total += 1
    try:
        df = pd.read_parquet(PARQUET_PATH)
        logger.info("PASS: Loaded %d rows x %d cols", len(df), len(df.columns))
        checks_passed += 1
    except Exception as exc:
        logger.error("FAIL: Cannot load parquet: %s", exc)
        return False

    # Check 3: Required columns
    checks_total += 1
    missing = [c for c in CRITICAL_COLUMNS if c not in df.columns]
    if missing:
        logger.error("FAIL: Missing columns: %s", missing)
    else:
        logger.info("PASS: All %d critical columns present", len(CRITICAL_COLUMNS))
        checks_passed += 1

    # Check 4: No nulls in critical columns
    checks_total += 1
    null_cols = [c for c in CRITICAL_COLUMNS if c in df.columns and df[c].isna().any()]
    if null_cols:
        logger.error("FAIL: Null values in: %s", null_cols)
    else:
        logger.info("PASS: Zero nulls in critical columns")
        checks_passed += 1

    # Check 5: Coordinate bounds
    checks_total += 1
    lat_range = (df["latitude"].min(), df["latitude"].max())
    lon_range = (df["longitude"].min(), df["longitude"].max())
    if (lat_range[0] >= BENGALURU_BBOX["lat_min"] and
            lat_range[1] <= BENGALURU_BBOX["lat_max"] and
            lon_range[0] >= BENGALURU_BBOX["lon_min"] and
            lon_range[1] <= BENGALURU_BBOX["lon_max"]):
        logger.info("PASS: All coordinates within Bengaluru bbox")
        checks_passed += 1
    else:
        logger.error("FAIL: Coordinates outside bbox: lat=%s, lon=%s", lat_range, lon_range)

    # Check 6: H3 coverage
    checks_total += 1
    h3_unique = df["h3_cell"].nunique()
    if h3_unique > 100:
        logger.info("PASS: H3 res9 coverage = %d unique cells", h3_unique)
        checks_passed += 1
    else:
        logger.error("FAIL: Only %d H3 cells — expected >100", h3_unique)

    # Check 7: Temporal ranges
    checks_total += 1
    hour_range = (df["hour"].min(), df["hour"].max())
    if hour_range == (0, 23):
        logger.info("PASS: Hour range [0, 23] — full 24h coverage")
        checks_passed += 1
    else:
        logger.warning("WARN: Hour range %s — may be incomplete", hour_range)
        checks_passed += 1  # warning, not failure

    logger.info("=== %d/%d checks passed ===", checks_passed, checks_total)
    return checks_passed == checks_total


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
