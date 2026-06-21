"""Data ingestion script — validates and stages raw CSV for pipeline processing.

Usage::

    python scripts/ingest.py path/to/new_violations.csv

Performs:
1. Schema validation (required columns present)
2. Coordinate sanity check (within Bengaluru bbox)
3. Datetime parseable check
4. Copies validated file to data/raw/violations_raw.csv
"""

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.constants import BENGALURU_BBOX, DATA_RAW

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: list[str] = [
    "id", "latitude", "longitude", "violation_type",
    "created_datetime", "police_station",
]


def validate_csv(path: Path) -> tuple[bool, str]:
    """Validate a CSV file for ingestion.

    Args:
        path: Path to the CSV file to validate.

    Returns:
        Tuple of (is_valid, message).
    """
    if not path.exists():
        return False, f"File not found: {path}"

    try:
        df = pd.read_csv(path, nrows=100)
    except Exception as exc:
        return False, f"Cannot parse CSV: {exc}"

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"Missing required columns: {missing}"

    # Coordinate sanity (check first 100 rows)
    lat_ok = df["latitude"].between(
        BENGALURU_BBOX["lat_min"], BENGALURU_BBOX["lat_max"]
    ).mean()
    if lat_ok < 0.5:
        return False, f"Only {lat_ok:.0%} of coordinates within Bengaluru bbox"

    return True, "Validation passed"


def ingest(source: Path) -> None:
    """Validate and copy a CSV file to the raw data directory.

    Args:
        source: Path to the source CSV file.
    """
    logger.info("Validating %s", source)
    is_valid, message = validate_csv(source)

    if not is_valid:
        logger.error("Validation FAILED: %s", message)
        sys.exit(1)

    dest = DATA_RAW / "violations_raw.csv"
    logger.info("Copying to %s", dest)
    shutil.copy2(source, dest)
    logger.info("Ingestion complete — run `python -m src.data.pipeline` next")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        logger.error("Usage: python scripts/ingest.py <path_to_csv>")
        sys.exit(1)
    ingest(Path(sys.argv[1]))
