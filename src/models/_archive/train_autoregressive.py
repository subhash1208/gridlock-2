"""Autoregressive slot-by-slot inference with temporal smoothing.

ARCHIVED — bidirectional smoothing is now integrated into
src/models/train_pipeline.py (lgbm-v6-stacked, Step 5).

Loads the best trained model from the model registry, generates standard
predictions on the test set, then applies per-geohash exponential smoothing
across time slots to capture Day-49 intra-day temporal continuity.

Run from the gridlock-2/ directory:
    python src/models/train_autoregressive.py
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_main import load_processed_data
from src.utils.config import load_config
from src.utils.model_registry import get_best_model_dir
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_TAG: str = "lgbm-v5-autoregressive"
SUBMISSION_FILENAME: str = "submission_autoregressive.csv"
ALPHA_VALUES: list[float] = [0.5, 0.6, 0.7, 0.8, 0.9]
TEST_SLOT_MIN: int = 9
TEST_SLOT_MAX: int = 55


def load_fold_boosters(model_dir: Path) -> tuple[list[lgb.Booster], list[str]]:
    """Load all fold boosters and feature columns from a run directory.

    Args:
        model_dir: Path to the run directory produced by train_main.py.

    Returns:
        Tuple of (boosters, feature_cols).

    Raises:
        FileNotFoundError: If no fold files or feature_cols.json are found.
    """
    cols_path = model_dir / "feature_cols.json"
    if not cols_path.exists():
        raise FileNotFoundError(f"feature_cols.json not found in {model_dir}.")
    feature_cols: list[str] = json.loads(cols_path.read_text(encoding="utf-8"))
    fold_files = sorted(model_dir.glob("fold_*.txt"))
    if not fold_files:
        raise FileNotFoundError(f"No fold_*.txt model files found in {model_dir}.")
    boosters: list[lgb.Booster] = [lgb.Booster(model_file=str(f)) for f in fold_files]
    logger.info(f"Loaded {len(boosters)} fold boosters from {model_dir}")
    return boosters, feature_cols


def predict_standard(
    boosters: list[lgb.Booster],
    test: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Average predictions across all fold boosters.

    Args:
        boosters: List of lgb.Booster objects from CV folds.
        test: Test DataFrame containing all feature columns.
        feature_cols: Ordered list of feature column names.

    Returns:
        Clipped predictions array of shape (len(test),) in [0, 1].
    """
    X_test = test[feature_cols].values
    preds = np.zeros(len(test), dtype=np.float64)
    for booster in boosters:
        preds += booster.predict(X_test)
    preds /= len(boosters)
    return np.clip(preds, 0.0, 1.0)


def exp_smooth_forward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply causal (forward) exponential smoothing to a 1-D array.

    Args:
        series: Raw prediction values sorted by ascending time slot.
        alpha: Smoothing factor in (0, 1]. Higher = less smoothing.

    Returns:
        Smoothed array of the same shape as series.
    """
    n = len(series)
    smoothed = np.empty(n, dtype=np.float64)
    smoothed[0] = series[0]
    one_minus_alpha = 1.0 - alpha
    for t in range(1, n):
        smoothed[t] = alpha * series[t] + one_minus_alpha * smoothed[t - 1]
    return smoothed


def exp_smooth_backward(series: np.ndarray, alpha: float) -> np.ndarray:
    """Apply anti-causal (backward) exponential smoothing to a 1-D array.

    Args:
        series: Raw prediction values sorted by ascending time slot.
        alpha: Smoothing factor in (0, 1].

    Returns:
        Backward-smoothed array of the same shape as series.
    """
    return exp_smooth_forward(series[::-1], alpha)[::-1]


def autoregressive_smooth(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    alpha: float,
    direction: str = "forward",
) -> np.ndarray:
    """Apply per-geohash exponential smoothing across time slots.

    Args:
        test_df: Test DataFrame with geohash and time_slot columns.
        predictions: Raw model predictions aligned with test_df rows.
        alpha: Smoothing factor in (0, 1].
        direction: "forward", "backward", or "bidirectional".

    Returns:
        Smoothed predictions array of shape (len(test_df),) in [0, 1].

    Raises:
        ValueError: If direction is not one of the accepted values.
    """
    valid_directions = {"forward", "backward", "bidirectional"}
    if direction not in valid_directions:
        raise ValueError(f"direction must be one of {valid_directions}, got {direction!r}")
    working = test_df[["geohash", "time_slot"]].copy()
    working["_pred"] = predictions
    working["_orig_idx"] = np.arange(len(test_df))
    working = working.sort_values(["geohash", "time_slot"])
    result_col = np.empty(len(working), dtype=np.float64)
    for _gh, group in working.groupby("geohash", sort=False):
        idx = group.index
        raw = group["_pred"].values
        if direction == "forward":
            smoothed = exp_smooth_forward(raw, alpha)
        elif direction == "backward":
            smoothed = exp_smooth_backward(raw, alpha)
        else:
            smoothed = 0.5 * exp_smooth_forward(raw, alpha) + 0.5 * exp_smooth_backward(raw, alpha)
        result_col[working.index.get_indexer(idx)] = smoothed
    working["_smoothed"] = result_col
    working = working.sort_values("_orig_idx")
    return np.clip(working["_smoothed"].values, 0.0, 1.0)


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    config: dict[str, Any],
    feature_tag: str,
) -> Path:
    """Write a submission CSV and JSON metadata sidecar.

    Args:
        test_df: Test DataFrame containing the original Index column.
        predictions: Clipped prediction array aligned with test_df.
        config: Loaded config dict (provides paths.submissions).
        feature_tag: Feature-pipeline label used in the filename.

    Returns:
        Path to the saved submission CSV.
    """
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)
    submission_path, metadata_path, _ = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag=MODEL_TAG,
        feature_tag=feature_tag,
        cv_r2=None,
    )
    submission = pd.DataFrame({"Index": test_df["Index"].values, "demand": predictions})
    submission.to_csv(submission_path, index=False)
    write_submission_metadata(
        metadata_path,
        csv_path=submission_path,
        model_tag=MODEL_TAG,
        feature_tag=feature_tag,
        cv_r2=None,
        config=config,
        row_count=len(submission),
        model_name="LightGBM (autoregressive smoothing)",
    )
    logger.info(f"  Saved → {submission_path.name} ({len(submission)} rows)")
    return submission_path


def main() -> None:
    """Load best model, generate standard predictions, apply smoothing variants."""
    t_start = time.time()
    config = load_config()
    model_dir = get_best_model_dir()
    boosters, feature_cols = load_fold_boosters(model_dir)
    _, test, _ = load_processed_data()
    standard_preds = predict_standard(boosters, test, feature_cols)
    saved_paths: list[Path] = []
    for alpha in ALPHA_VALUES:
        feature_tag = f"v5-83feat-smooth-fwd-a{int(alpha * 10)}"
        smoothed = autoregressive_smooth(test, standard_preds, alpha, direction="forward")
        saved_paths.append(save_submission(test, smoothed, config, feature_tag))
    bidi_alpha = 0.7
    bidi_tag = f"v5-83feat-smooth-bidi-a{int(bidi_alpha * 10)}"
    bidi_smoothed = autoregressive_smooth(test, standard_preds, bidi_alpha, direction="bidirectional")
    saved_paths.append(save_submission(test, bidi_smoothed, config, bidi_tag))
    logger.info(
        f"Done — {len(saved_paths)} variants | time: {time.time() - t_start:.1f}s"
    )


if __name__ == "__main__":
    main()
