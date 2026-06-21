"""ETL pipeline: raw parking-violation CSV → cleaned, feature-enriched Parquet.

Run directly::

    python -m src.data.pipeline

The pipeline performs these steps in order:

1. Load raw CSV with UTC datetime parsing.
2. Convert timestamps to IST (Asia/Kolkata, UTC+05:30).
3. Drop rows with zero/null coordinates or null datetimes.
4. Filter coordinate outliers outside the Bengaluru bounding box.
5. Deduplicate: same vehicle + same H3 res-10 cell + within 30 min.
6. Parse ``violation_type`` JSON arrays (ast.literal_eval) → Python lists.
7. Extract temporal features: hour, day_of_week, month, is_weekend, time_slot.
8. Assign H3 hexagon cells at resolutions 7, 8, and 9.
9. Save to ``data/processed/violations.parquet``.
"""

import ast
import logging
import logging.config
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.constants import (
    BENGALURU_BBOX,
    CONFIG_DIR,
    DATA_PROCESSED,
    DATA_RAW,
    H3_RESOLUTION,
)
from src.utils.geo import assign_h3_cells, geo_to_h3

# ---------------------------------------------------------------------------
# Logging bootstrap (module-level so it works when run directly)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"

_REQUIRED_RAW_COLUMNS: list[str] = [
    "id",
    "latitude",
    "longitude",
    "vehicle_number",
    "vehicle_type",
    "violation_type",
    "created_datetime",
    "police_station",
    "junction_name",
]

_TIME_SLOT_MAP: dict[str, range] = {
    "morning":   range(6, 12),
    "afternoon": range(12, 17),
    "evening":   range(17, 21),
    "night":     range(21, 24),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_settings() -> dict[str, Any]:
    """Load pipeline configuration from ``config/settings.yaml``.

    Returns:
        Parsed settings dictionary.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    logger.warning("settings.yaml not found at %s; using defaults", _SETTINGS_PATH)
    return {}


def _validate_raw_columns(df: pd.DataFrame) -> None:
    """Assert that all required columns are present in the raw DataFrame.

    Args:
        df: Raw DataFrame loaded from CSV.

    Raises:
        ValueError: If any required column is missing.
    """
    missing = [c for c in _REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")


def _parse_violation_type(raw: object) -> list[str]:
    """Parse a violation_type cell into a Python list of strings.

    Handles JSON arrays (``["WRONG PARKING", "NO PARKING"]``) and
    gracefully falls back to an empty list on any parse error.

    Args:
        raw: Raw cell value from the CSV (str, float, or None).

    Returns:
        List of violation type strings (may be empty).
    """
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(v).strip().upper() for v in parsed]
        return [str(parsed).strip().upper()]
    except (ValueError, SyntaxError):
        return []


def _assign_time_slot(hour: int) -> str:
    """Map an hour-of-day integer to a named time slot.

    Slots: morning (06–11), afternoon (12–16), evening (17–20), night (21–05).

    Args:
        hour: Integer hour in [0, 23].

    Returns:
        One of ``"morning"``, ``"afternoon"``, ``"evening"``, ``"night"``.
    """
    for slot, hour_range in _TIME_SLOT_MAP.items():
        if hour in hour_range:
            return slot
    return "night"


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def load_raw(raw_path: Path) -> pd.DataFrame:
    """Load the raw violations CSV with UTC datetime parsing.

    Args:
        raw_path: Absolute path to the raw CSV file.

    Returns:
        DataFrame with ``created_datetime`` parsed as UTC-aware timestamps.

    Raises:
        FileNotFoundError: If *raw_path* does not exist.
    """
    logger.info("Loading raw CSV from %s", raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_path}")

    df = pd.read_csv(
        raw_path,
        dtype={
            "id": str,
            "vehicle_number": str,
            "vehicle_type": str,
            "violation_type": str,
            "police_station": str,
            "junction_name": str,
            "description": str,
        },
        low_memory=False,
    )

    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))
    _validate_raw_columns(df)

    # Parse datetimes — coerce errors to NaT rather than crashing
    df["created_datetime"] = pd.to_datetime(
        df["created_datetime"], utc=True, errors="coerce"
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and convert timestamps to IST.

    Drops:
    - Rows where latitude or longitude equals 0.0 or is NaN.
    - Rows outside the Bengaluru bounding box.
    - Rows where ``created_datetime`` is NaT.

    Converts ``created_datetime`` from UTC to Asia/Kolkata (IST, UTC+05:30).

    Args:
        df: Raw DataFrame returned by :func:`load_raw`.

    Returns:
        Cleaned DataFrame.
    """
    before = len(df)

    # Drop null datetimes first
    df = df.dropna(subset=["created_datetime"])
    logger.info("Dropped %d rows with NaT created_datetime", before - len(df))

    # Drop zero coordinates
    before = len(df)
    df = df[(df["latitude"] != 0.0) & (df["longitude"] != 0.0)]
    df = df.dropna(subset=["latitude", "longitude"])
    logger.info("Dropped %d rows with zero/null coordinates", before - len(df))

    # Bounding-box filter
    before = len(df)
    df = df[
        (df["latitude"] >= BENGALURU_BBOX["lat_min"])
        & (df["latitude"] <= BENGALURU_BBOX["lat_max"])
        & (df["longitude"] >= BENGALURU_BBOX["lon_min"])
        & (df["longitude"] <= BENGALURU_BBOX["lon_max"])
    ]
    logger.info("Dropped %d rows outside Bengaluru bbox", before - len(df))

    # Convert to IST
    df = df.copy()
    df["created_datetime"] = df["created_datetime"].dt.tz_convert("Asia/Kolkata")

    logger.info("Clean stage complete — %d rows remaining", len(df))
    return df


def deduplicate(df: pd.DataFrame, time_window_minutes: int = 30) -> pd.DataFrame:
    """Remove probable duplicate violations from multi-camera enforcement.

    A duplicate is defined as the same vehicle at the same location (H3 res 10
    cell, ~66m) within a configurable time window.  Keeps the first occurrence.

    Args:
        df: Cleaned DataFrame with ``created_datetime``, ``vehicle_number``,
            ``latitude``, ``longitude`` columns.
        time_window_minutes: Maximum gap between records for them to be
            considered duplicates. Defaults to 30 minutes.

    Returns:
        De-duplicated DataFrame (original is not modified).
    """
    before = len(df)
    result = df.copy()

    # Assign fine-grained H3 res 10 (~66m) for dedup matching only
    result["_h3_dedup"] = [
        geo_to_h3(lat, lon, 10)
        for lat, lon in zip(result["latitude"], result["longitude"])
    ]

    # Sort by vehicle + time for sequential diff
    result = result.sort_values(["vehicle_number", "created_datetime"])
    result["_time_diff_min"] = (
        result.groupby(["vehicle_number", "_h3_dedup"])["created_datetime"]
        .diff()
        .dt.total_seconds()
        / 60
    )

    # Flag duplicates: same vehicle, same ~66m cell, within time_window_minutes
    is_dup = result["_time_diff_min"] < time_window_minutes
    result = result[~is_dup]

    # Clean up temporary columns
    result = result.drop(columns=["_h3_dedup", "_time_diff_min"])

    n_removed = before - len(result)
    pct_removed = (n_removed / before * 100) if before > 0 else 0.0
    logger.info(
        "Deduplication: removed %d records (%.1f%%) — %d remain",
        n_removed, pct_removed, len(result),
    )
    return result


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse violation types and extract temporal features.

    Adds columns:
    - ``violation_type_list`` (list[str]): parsed violation types.
    - ``hour`` (int): hour of day in IST.
    - ``day_of_week`` (str): day name (Monday … Sunday).
    - ``month`` (int): month number 1–12.
    - ``is_weekend`` (bool): True on Saturday/Sunday.
    - ``time_slot`` (str): one of morning / afternoon / evening / night.

    Args:
        df: Cleaned DataFrame from :func:`clean`.

    Returns:
        DataFrame enriched with temporal and violation-type features.

    Schema added:
        violation_type_list (object/list[str]): parsed violation type array.
        hour (int8): hour of day [0, 23].
        day_of_week (str): full day name.
        month (int8): month number [1, 12].
        is_weekend (bool): True if Saturday or Sunday.
        time_slot (str): named time-of-day band.
    """
    logger.info("Enriching features on %d rows", len(df))
    result = df.copy()

    # Parse violation_type JSON arrays
    result["violation_type_list"] = result["violation_type"].apply(
        _parse_violation_type
    )

    # Temporal features from IST timestamps
    dt = result["created_datetime"].dt
    result["hour"] = dt.hour.astype("int8")
    result["day_of_week"] = dt.day_name()
    result["month"] = dt.month.astype("int8")
    result["is_weekend"] = dt.dayofweek >= 5

    # time_slot: vectorised with np.select — avoids per-row Python call overhead
    _ts_conditions = [
        result["hour"].between(6, 11),
        result["hour"].between(12, 16),
        result["hour"].between(17, 20),
    ]
    result["time_slot"] = np.select(
        _ts_conditions, ["morning", "afternoon", "evening"], default="night"
    )

    # Cyclical encoding — preserves proximity (23:00 is near 00:00)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["dow_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7)
    result["dow_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7)

    return result


def assign_h3(df: pd.DataFrame) -> pd.DataFrame:
    """Assign H3 hexagon cells at resolutions 7, 8, and 9.

    Resolution 9 (~100m) is the primary analysis grid.
    Resolution 8 (~460m) supports suburban hotspot analysis.
    Resolution 7 (~1.2km) enables policy-level zone rollup.

    Args:
        df: Enriched DataFrame from :func:`enrich_features`.

    Returns:
        DataFrame with columns ``h3_cell`` (res 9), ``h3_r8``, ``h3_r7``.
    """
    logger.info("Assigning H3 cells (resolutions 7, 8, 9)")
    df = assign_h3_cells(df, "latitude", "longitude", H3_RESOLUTION)

    # Multi-resolution: add res 7 and 8 for dashboard zoom + suburban analysis
    df["h3_r8"] = [
        geo_to_h3(lat, lon, 8)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    df["h3_r7"] = [
        geo_to_h3(lat, lon, 7)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    logger.info(
        "H3 assignment complete — res9: %d unique, res8: %d unique, res7: %d unique",
        df["h3_cell"].nunique(), df["h3_r8"].nunique(), df["h3_r7"].nunique(),
    )
    return df


def save(df: pd.DataFrame, output_path: Path) -> None:
    """Persist the processed DataFrame to Parquet.

    Creates parent directories if they do not exist.

    Args:
        df: Processed DataFrame.
        output_path: Destination Parquet file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Parquet cannot serialise timezone-aware datetimes directly with some
    # engines; convert to string representation to guarantee portability.
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Saved %d rows to %s (%.1f MB)", len(df), output_path,
                output_path.stat().st_size / 1_048_576)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Execute the full ETL pipeline and return the processed DataFrame.

    Args:
        raw_path: Override for the raw CSV path.  Defaults to
            ``data/raw/violations_raw.csv``.
        output_path: Override for the output Parquet path.  Defaults to
            ``data/processed/violations.parquet``.

    Returns:
        Processed DataFrame saved to *output_path*.
    """
    settings = _load_settings()
    pipeline_cfg = settings.get("pipeline", {})

    if raw_path is None:
        raw_filename = pipeline_cfg.get("raw_filename", "violations_raw.csv")
        raw_path = DATA_RAW / raw_filename

    if output_path is None:
        output_filename = pipeline_cfg.get("output_filename", "violations.parquet")
        output_path = DATA_PROCESSED / output_filename

    t0 = time.perf_counter()
    logger.info("=== Pipeline start ===")

    df = load_raw(raw_path)
    df = clean(df)
    df = deduplicate(df)
    df = enrich_features(df)
    df = assign_h3(df)
    save(df, output_path)

    elapsed = time.perf_counter() - t0
    logger.info("=== Pipeline complete in %.1f s — %d records written ===",
                elapsed, len(df))
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
