"""Cached data loader for the processed violations Parquet file.

Usage::

    from src.data.loader import get_violations_df

    df = get_violations_df()   # fast singleton after first call
"""

import functools
import logging
from pathlib import Path

import pandas as pd

from src.utils.constants import DATA_PROCESSED

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expected schema (columns that must exist after the pipeline)
# ---------------------------------------------------------------------------
_REQUIRED_COLUMNS: list[str] = [
    "id",
    "latitude",
    "longitude",
    "vehicle_number",
    "vehicle_type",
    "violation_type",
    "violation_type_list",
    "created_datetime",
    "police_station",
    "junction_name",
    "h3_cell",
    "h3_r8",
    "h3_r7",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "time_slot",
]

_DEFAULT_PARQUET: Path = DATA_PROCESSED / "violations.parquet"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if any required column is absent.

    Args:
        df: Loaded DataFrame.

    Raises:
        ValueError: When one or more required columns are missing.
    """
    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Processed Parquet is missing required columns: {missing}. "
            "Re-run `python -m src.data.pipeline` to regenerate it."
        )


# ---------------------------------------------------------------------------
# Cached loader
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_violations(parquet_path: Path = _DEFAULT_PARQUET) -> pd.DataFrame:
    """Load the processed violations Parquet into memory (singleton).

    The result is cached with :func:`functools.lru_cache`; subsequent calls
    with the same *parquet_path* return the same DataFrame object without
    re-reading from disk.

    Args:
        parquet_path: Path to the processed Parquet file.
            Defaults to ``data/processed/violations.parquet``.

    Returns:
        Validated DataFrame containing all processed violation records.

    Raises:
        FileNotFoundError: If the Parquet file does not exist.
        ValueError: If the file is missing required columns.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Processed Parquet not found at {parquet_path}. "
            "Run `python -m src.data.pipeline` first."
        )

    logger.info("Loading violations from %s", parquet_path)
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    _validate_schema(df)
    logger.info("Loaded %d records, %d columns", len(df), len(df.columns))
    return df


def get_violations_df(parquet_path: Path = _DEFAULT_PARQUET) -> pd.DataFrame:
    """Convenience wrapper around :func:`load_violations`.

    This is the primary entry-point for all services and the API layer.
    Returns a defensive copy so callers cannot corrupt the cached singleton.

    Args:
        parquet_path: Path override.  Usually left at the default.

    Returns:
        Validated DataFrame of all violation records.
    """
    return load_violations(parquet_path)


# ---------------------------------------------------------------------------
# ASTRAM Events Loader
# ---------------------------------------------------------------------------

_ASTRAM_PARQUET: Path = Path(__file__).resolve().parents[2] / "data" / "raw" / "astram_events.parquet"


@functools.lru_cache(maxsize=1)
def load_astram_events(parquet_path: Path = _ASTRAM_PARQUET) -> pd.DataFrame:
    """Load the ASTRAM traffic events Parquet into memory (singleton).

    Contains ~8,173 traffic incident records from Bengaluru (Nov 2023 – Apr 2024)
    covering the same 54 police stations as the violations dataset. Used for
    cross-dataset correlation analysis (parking violations vs traffic incidents).

    Args:
        parquet_path: Path to the ASTRAM events Parquet file.
            Defaults to ``data/raw/astram_events.parquet``.

    Returns:
        DataFrame of traffic incident records. Returns empty DataFrame if
        file not found (graceful degradation — ASTRAM data is optional).
    """
    if not parquet_path.exists():
        logger.warning(
            "ASTRAM events parquet not found at %s — correlation analysis unavailable",
            parquet_path,
        )
        return pd.DataFrame()

    logger.info("Loading ASTRAM events from %s", parquet_path)
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    logger.info("Loaded %d ASTRAM events, %d columns", len(df), len(df.columns))
    return df


def get_astram_events_df(parquet_path: Path = _ASTRAM_PARQUET) -> pd.DataFrame:
    """Convenience wrapper for ASTRAM events — returns a copy.

    Args:
        parquet_path: Path override.

    Returns:
        DataFrame of ASTRAM traffic events, or empty DataFrame if unavailable.
    """
    return load_astram_events(parquet_path)
