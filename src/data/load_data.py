"""Data loading utilities for Flipkart Gridlock 2.0.

Loads raw train and test CSVs and logs basic diagnostics.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _log_dataframe_info(df: pd.DataFrame, name: str) -> None:
    """Log shape, dtypes, and missing-value counts for a DataFrame.

    Args:
        df: DataFrame to inspect.
        name: Human-readable label used in log messages.
    """
    logger.info(f"[{name}] shape: {df.shape}")
    logger.info(f"[{name}] dtypes:\n{df.dtypes.to_string()}")

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        logger.info(f"[{name}] no missing values")
    else:
        logger.info(f"[{name}] missing values:\n{missing.to_string()}")


def load_train(config: dict[str, Any]) -> pd.DataFrame:
    """Load the raw training CSV.

    Args:
        config: Config dict containing paths.data_raw (relative to project root).

    Returns:
        DataFrame with all training rows. Index column is kept as a regular
        column so row identity is preserved.

    Raises:
        FileNotFoundError: If train.csv does not exist at the resolved path.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    raw_dir = project_root / config["paths"]["data_raw"]
    train_path = raw_dir / "train.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"train.csv not found at {train_path}")

    df = pd.read_csv(train_path)
    _log_dataframe_info(df, "train")
    return df


def load_test(config: dict[str, Any]) -> pd.DataFrame:
    """Load the raw test CSV.

    Args:
        config: Config dict containing paths.data_raw (relative to project root).

    Returns:
        DataFrame with all test rows.

    Raises:
        FileNotFoundError: If test.csv does not exist at the resolved path.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    raw_dir = project_root / config["paths"]["data_raw"]
    test_path = raw_dir / "test.csv"

    if not test_path.exists():
        raise FileNotFoundError(f"test.csv not found at {test_path}")

    df = pd.read_csv(test_path)
    _log_dataframe_info(df, "test")
    return df


def load_raw_data(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper — load both train and test in one call.

    Args:
        config: Config dict containing paths.data_raw.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df = load_train(config)
    test_df = load_test(config)
    return train_df, test_df
