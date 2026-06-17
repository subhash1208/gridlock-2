"""Shared training utility functions for Flipkart Gridlock 2.0.

Provides reusable helpers that are consumed by both ``src/models/train_main.py``
and ``src/models/train_pipeline.py``.  Keeping them here avoids duplication and
prevents circular imports — neither models module imports the other.

Functions
---------
load_processed_data
    Load pre-processed train/test parquet files and feature column list from
    ``data/processed/``.
set_all_seeds
    Set Python, NumPy, and PyTorch (optional) seeds for full reproducibility.
load_params
    Load optimized LightGBM hyperparameters from
    ``src/configs/optimized_params.json``, falling back to sensible defaults.
bidirectional_smooth
    Apply per-geohash bidirectional EMA smoothing to model predictions.
"""

from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project root — resolves to  gridlock-2/  regardless of CWD
# src/utils/training.py  →  src/utils  →  src  →  gridlock-2/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Path to the optimized LightGBM parameter file produced by train_optuna.py.
OPTIMIZED_PARAMS_PATH: Path = (
    PROJECT_ROOT / "src" / "configs" / "optimized_params.json"
)

#: Default smoothing factor for bidirectional EMA (matches train_pipeline.py).
DEFAULT_SMOOTH_ALPHA: float = 0.55

#: Conservative LightGBM defaults used when optimized params are absent.
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 5000,
    "learning_rate": 0.02,
    "num_leaves": 255,
    "max_depth": -1,
    "min_child_samples": 15,
    "subsample": 0.75,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.05,
    "reg_lambda": 0.1,
    "min_split_gain": 0.01,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load pre-processed train and test data from data/processed/.

    Expects files created by ``src/data/preprocess.py``:

    * ``data/processed/train_processed.parquet``
    * ``data/processed/test_processed.parquet``
    * ``data/processed/feature_cols.json``

    Returns:
        Tuple of ``(train_df, test_df, feature_cols)``.

    Raises:
        FileNotFoundError: If processed files don't exist. Run
            ``python src/data/preprocess.py`` first.
    """
    processed_dir = PROJECT_ROOT / "data" / "processed"
    train_path = processed_dir / "train_processed.parquet"
    test_path = processed_dir / "test_processed.parquet"
    cols_path = processed_dir / "feature_cols.json"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {train_path}. "
            "Run `python src/data/preprocess.py` first."
        )

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    with cols_path.open("r", encoding="utf-8") as f:
        feature_cols: list[str] = json.load(f)

    logger.info(
        f"Loaded processed data — train: {train.shape}, test: {test.shape}, "
        f"features: {len(feature_cols)}"
    )
    return train, test, feature_cols


def set_all_seeds(seed: int) -> None:
    """Set seeds for Python, NumPy, and PyTorch (if available).

    Covers all sources of randomness used during tabular and deep-learning
    training.  PyTorch is imported lazily so this function works in
    environments where only scikit-learn / LightGBM are installed.

    Args:
        seed: Integer seed value for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # PyTorch not required for tabular training
    logger.debug(f"All seeds set to {seed}")


def load_params() -> tuple[dict[str, Any], float]:
    """Load optimized LightGBM params if available, else use defaults.

    Reads ``src/configs/optimized_params.json`` produced by
    ``train_optuna.py``.  Falls back to ``DEFAULT_LGBM_PARAMS`` when the
    file is absent.

    Returns:
        Tuple of:
            - params: LightGBM hyperparameter dict ready for
              ``LGBMRegressor(**params)``.
            - d49_weight: Day-49 sample weight multiplier (default ``2.0``).
    """
    if OPTIMIZED_PARAMS_PATH.exists():
        data: dict[str, Any] = json.loads(
            OPTIMIZED_PARAMS_PATH.read_text(encoding="utf-8")
        )
        params: dict[str, Any] = data["best_params"]
        d49_weight: float = float(data.get("d49_sample_weight", 2.0))

        # Ensure required keys are always present regardless of file contents
        params.setdefault("objective", "regression")
        params.setdefault("metric", "rmse")
        params.setdefault("random_state", 42)
        params.setdefault("n_jobs", -1)
        params.setdefault("verbose", -1)

        best_score: float = float(data.get("best_score", 0.0))
        logger.info(
            f"[params] Loaded optimized params from {OPTIMIZED_PARAMS_PATH} "
            f"(best_score={best_score:.4f}, d49_weight={d49_weight})"
        )
        return params, d49_weight

    logger.info(
        "[params] optimized_params.json not found — using DEFAULT_LGBM_PARAMS"
    )
    return DEFAULT_LGBM_PARAMS.copy(), 2.0


def _exp_smooth_forward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply causal (forward) exponential smoothing to a 1-D array.

    Recurrence::

        smoothed[0] = series[0]
        smoothed[t] = alpha * series[t] + (1 - alpha) * smoothed[t-1]

    Args:
        series: Raw values sorted by ascending time slot.
        alpha: Smoothing factor in ``(0, 1]``. Higher = less smoothing.

    Returns:
        Smoothed array of the same shape as ``series``.
    """
    n = len(series)
    smoothed = np.empty(n, dtype=np.float64)
    smoothed[0] = series[0]
    one_minus_alpha = 1.0 - alpha
    for t in range(1, n):
        smoothed[t] = alpha * series[t] + one_minus_alpha * smoothed[t - 1]
    return smoothed


def _exp_smooth_backward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply anti-causal (backward) exponential smoothing to a 1-D array.

    Reverses the series, applies forward smoothing, then reverses back.

    Args:
        series: Raw values sorted by ascending time slot.
        alpha: Smoothing factor in ``(0, 1]``.

    Returns:
        Backward-smoothed array of the same shape as ``series``.
    """
    return _exp_smooth_forward(series[::-1], alpha)[::-1]


def bidirectional_smooth(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    alpha: float = DEFAULT_SMOOTH_ALPHA,
) -> np.ndarray:
    """Apply per-geohash bidirectional exponential smoothing across time slots.

    For each geohash, predictions are sorted by ascending ``time_slot``,
    smoothed forward and backward independently, then averaged.  The original
    row order is restored before returning.

    Args:
        test_df: Test DataFrame with ``geohash`` and ``time_slot`` columns.
        predictions: Raw model predictions aligned with ``test_df`` rows.
        alpha: Smoothing factor in ``(0, 1]``.  Default is
            ``DEFAULT_SMOOTH_ALPHA`` (0.55).

    Returns:
        Clipped smoothed predictions array of shape ``(len(test_df),)``
        with values in ``[0, 1]``.

    Raises:
        ValueError: If ``geohash`` or ``time_slot`` columns are missing from
            ``test_df``.
    """
    for col in ("geohash", "time_slot"):
        if col not in test_df.columns:
            raise ValueError(
                f"Column '{col}' not found in test_df. "
                "Bidirectional smoothing requires geohash and time_slot."
            )

    working = test_df[["geohash", "time_slot"]].copy()
    working["_pred"] = predictions
    working["_orig_idx"] = np.arange(len(test_df))
    working = working.sort_values(["geohash", "time_slot"])

    result = np.empty(len(working), dtype=np.float64)
    pos = 0

    for _gh, group in working.groupby("geohash", sort=False):
        raw = group["_pred"].values
        fwd = _exp_smooth_forward(raw, alpha)
        bwd = _exp_smooth_backward(raw, alpha)
        smoothed = 0.5 * fwd + 0.5 * bwd
        result[pos : pos + len(smoothed)] = smoothed
        pos += len(smoothed)

    working["_smoothed"] = result
    working = working.sort_values("_orig_idx")

    delta = np.abs(working["_smoothed"].values - predictions)
    logger.info(
        f"[smooth] Bidirectional α={alpha} — "
        f"mean|Δ|={delta.mean():.5f}  "
        f"max|Δ|={delta.max():.5f}  "
        f"std|Δ|={delta.std():.5f}"
    )

    return np.clip(working["_smoothed"].values, 0.0, 1.0)
