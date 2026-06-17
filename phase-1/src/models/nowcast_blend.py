"""Nowcast blend — extrapolate Day-49 morning trend and blend with model predictions.

POST-PROCESSING script: no retraining. Loads the best existing submission,
computes a simple linear extrapolation from Day-49 morning data (slots 0-8,
i.e. 0:00–2:00 AM which are in the training set), then blends with the model
predictions at a configurable alpha.

Concept
-------
Day-49 slots 0-8 are in training data. For each geohash we fit a linear
trend over those 9 observations and extrapolate forward to test slots 9-55.

    nowcast[slot] = last_known_demand + slope * (slot - 8)

Final prediction:
    final = α * model_pred + (1-α) * nowcast   (α swept 0.80 → 1.00)

The blended submission is saved for the alpha that is specified (or the
best alpha found over the sweep range).

Run from the gridlock-2/ directory:
    python src/models/nowcast_blend.py
    python src/models/nowcast_blend.py --sub path/to/submission.csv
    python src/models/nowcast_blend.py --alpha-min 0.90 --alpha-max 1.00 --alpha-step 0.01
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_raw_data
from src.utils.config import load_config

# ---------------------------------------------------------------------------
# Logging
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

# Day-49 morning slots present in training data (0:00 → 2:00 AM inclusive)
# Slot index = hour * 4 + minute // 15  →  0:00=0, 0:15=1, …, 2:00=8
D49_MORNING_SLOTS: tuple[int, int] = (0, 8)  # inclusive range

# Alpha sweep defaults
DEFAULT_ALPHA_MIN: float = 0.80
DEFAULT_ALPHA_MAX: float = 1.00
DEFAULT_ALPHA_STEP: float = 0.01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_time_slot(timestamp_series: pd.Series) -> pd.Series:
    """Convert a ``"H:M"`` timestamp column to 15-minute slot indices.

    Slot index = hour * 4 + minute // 15.
    Examples: ``"0:0"`` → 0, ``"0:15"`` → 1, ``"2:0"`` → 8, ``"2:15"`` → 9.

    Args:
        timestamp_series: String Series in ``"H:M"`` or ``"HH:MM"`` format.

    Returns:
        Integer Series of slot indices (0–95 for a full day).
    """
    split = timestamp_series.astype(str).str.split(":", expand=True)
    hours = split[0].astype(int)
    minutes = split[1].astype(int)
    return hours * 4 + minutes // 15


def find_best_submission(submissions_dir: Path, explicit_path: Path | None) -> Path:
    """Locate the best existing submission to use as the model base.

    Search order:
    1. ``explicit_path`` if provided via CLI.
    2. Most-recently-modified ``submission_ensemble_blend*.csv``.
    3. Most-recently-modified ``submission_pipeline*.csv`` as fallback.

    Args:
        submissions_dir: Directory containing submission CSV files.
        explicit_path: Optional explicit path supplied by the caller.

    Returns:
        Path to the chosen submission CSV.

    Raises:
        FileNotFoundError: If no matching submission is found.
    """
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"Explicit submission not found: {explicit_path}")
        logger.info(f"[sub] Using explicit submission: {explicit_path.name}")
        return explicit_path

    # Try ensemble_blend first (our 91.64 target)
    candidates = sorted(
        submissions_dir.glob("submission_ensemble_blend*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        # Fall back to pipeline submissions
        candidates = sorted(
            submissions_dir.glob("submission_pipeline*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    if not candidates:
        raise FileNotFoundError(
            f"No ensemble_blend or pipeline submission found in {submissions_dir}. "
            "Run ensemble_blend.py first."
        )

    chosen = candidates[0]
    logger.info(f"[sub] Auto-selected submission: {chosen.name}")
    return chosen


# ---------------------------------------------------------------------------
# Core nowcast computation
# ---------------------------------------------------------------------------

def compute_nowcast(
    train_raw: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Compute per-geohash nowcast from Day-49 morning data (slots 0-8).

    For each geohash:
    1. Extract Day-49 demand at slots 0-8 (0:00–2:00 AM, present in training).
    2. Fit a linear trend: ``demand = slope * slot + intercept``.
    3. For each test slot s, extrapolate:
       ``nowcast[s] = last_known_demand + slope * (s - last_morning_slot)``

    Geohashes absent from Day-49 morning data fall back to the global
    Day-49 morning mean. All values are clipped to ``[0, 1]``.

    Args:
        train_raw: Raw training DataFrame with columns
            ``['geohash', 'day', 'timestamp', 'demand']``.
        test_df: Raw test DataFrame with columns
            ``['Index', 'geohash', 'day', 'timestamp']``.

    Returns:
        Float array of nowcast predictions aligned with ``test_df`` rows,
        clipped to ``[0.0, 1.0]``.
    """
    slot_lo, slot_hi = D49_MORNING_SLOTS

    # ---- Extract Day-49 morning rows from training -------------------------
    d49 = train_raw[train_raw["day"] == 49].copy()
    d49["time_slot"] = _parse_time_slot(d49["timestamp"])
    d49_morning = d49[
        (d49["time_slot"] >= slot_lo) & (d49["time_slot"] <= slot_hi)
    ].copy()

    logger.info(
        f"[nowcast] Day-49 morning rows: {len(d49_morning):,} "
        f"(slots {slot_lo}–{slot_hi}, "
        f"{d49_morning['geohash'].nunique():,} unique geohashes)"
    )

    global_mean: float = float(d49_morning["demand"].mean()) if len(d49_morning) > 0 else 0.0

    # ---- Fit per-geohash linear trend -------------------------------------
    nowcast_params: dict[str, dict[str, float]] = {}

    for gh, grp in d49_morning.groupby("geohash"):
        slots = grp["time_slot"].values.astype(float)
        demands = grp["demand"].values.astype(float)

        last_slot = float(slots[-1]) if len(slots) > 0 else float(slot_hi)
        last_demand = float(demands[-1]) if len(demands) > 0 else global_mean

        if len(slots) >= 2:
            slope = float(np.polyfit(slots, demands, 1)[0])
        else:
            slope = 0.0

        nowcast_params[gh] = {
            "slope": slope,
            "last_demand": last_demand,
            "last_slot": last_slot,
        }

    logger.info(
        f"[nowcast] Fitted linear trends for {len(nowcast_params):,} geohashes"
    )

    # ---- Extrapolate to test slots ----------------------------------------
    test_slots = _parse_time_slot(test_df["timestamp"]).values
    geohashes = test_df["geohash"].values
    nowcast_preds = np.empty(len(test_df), dtype=np.float64)

    missing_gh: set[str] = set()
    for i, (gh, slot) in enumerate(zip(geohashes, test_slots)):
        if gh in nowcast_params:
            p = nowcast_params[gh]
            # Linear extrapolation from last known morning value
            nowcast_preds[i] = p["last_demand"] + p["slope"] * (slot - p["last_slot"])
        else:
            nowcast_preds[i] = global_mean
            missing_gh.add(gh)

    if missing_gh:
        logger.warning(
            f"[nowcast] {len(missing_gh):,} geohashes had no Day-49 morning data "
            f"— filled with global mean ({global_mean:.5f})"
        )

    # Clip to valid demand range
    nowcast_preds = np.clip(nowcast_preds, 0.0, 1.0)

    logger.info(
        f"[nowcast] Extrapolation complete — "
        f"mean={nowcast_preds.mean():.5f}, std={nowcast_preds.std():.5f}, "
        f"min={nowcast_preds.min():.5f}, max={nowcast_preds.max():.5f}"
    )
    return nowcast_preds


# ---------------------------------------------------------------------------
# Alpha sweep
# ---------------------------------------------------------------------------

def sweep_alpha(
    model_preds: np.ndarray,
    nowcast_preds: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    alpha_step: float,
) -> tuple[float, np.ndarray]:
    """Sweep blend alpha values and return the midpoint alpha with blended predictions.

    Evaluates ``final = α * model + (1-α) * nowcast`` for each alpha in
    ``[alpha_min, alpha_max]`` (inclusive) at ``alpha_step`` increments and
    logs each blended prediction's mean/std. Returns the alpha at the midpoint
    of the sweep range as the default blend (no GT available for scoring).

    Args:
        model_preds: Model prediction array.
        nowcast_preds: Nowcast prediction array.
        alpha_min: Minimum alpha value to sweep (inclusive).
        alpha_max: Maximum alpha value to sweep (inclusive).
        alpha_step: Step size between alpha values.

    Returns:
        Tuple of ``(selected_alpha, blended_predictions)`` clipped to ``[0, 1]``.
    """
    alphas = np.arange(alpha_min, alpha_max + alpha_step / 2.0, alpha_step)

    for alpha in alphas:
        alpha_f = round(float(alpha), 6)
        blended = np.clip(alpha_f * model_preds + (1.0 - alpha_f) * nowcast_preds, 0.0, 1.0)
        logger.info(
            f"  [sweep] alpha={alpha_f:.3f} → "
            f"mean={blended.mean():.5f}, std={blended.std():.5f}"
        )

    # Default to midpoint alpha when no GT is available for scoring
    mid_alpha = round(float(alphas[len(alphas) // 2]), 6)
    final_blended = np.clip(
        mid_alpha * model_preds + (1.0 - mid_alpha) * nowcast_preds, 0.0, 1.0
    )
    logger.info(f"  [sweep] Selected alpha={mid_alpha:.3f} (midpoint of sweep range)")
    return mid_alpha, final_blended


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(
    explicit_sub: Path | None = None,
    alpha_min: float = DEFAULT_ALPHA_MIN,
    alpha_max: float = DEFAULT_ALPHA_MAX,
    alpha_step: float = DEFAULT_ALPHA_STEP,
) -> None:
    """Run the nowcast blend post-processing pipeline.

    Steps:
    1. Load config and raw data.
    2. Load the best existing submission (model predictions).
    3. Compute per-geohash nowcast from Day-49 morning data.
    4. Sweep alpha values and apply the selected blend.
    5. Save the blended submission.

    Args:
        explicit_sub: Optional explicit path to the base submission CSV.
            If ``None``, the most recent ensemble_blend submission is used.
        alpha_min: Minimum alpha for the blend sweep (model weight).
        alpha_max: Maximum alpha for the blend sweep (model weight).
        alpha_step: Step size for the alpha sweep.
    """
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("  NOWCAST BLEND — Day-49 morning trend extrapolation")
    logger.info("=" * 60)

    # ---- Load config and raw data -----------------------------------------
    config: dict[str, Any] = load_config()
    train_raw, test_raw = load_raw_data(config)

    # ---- Locate and load best submission ----------------------------------
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    best_sub_path = find_best_submission(submissions_dir, explicit_sub)
    best_sub = pd.read_csv(best_sub_path)

    # Align model predictions to test_raw row order via Index
    model_pred_series = best_sub.set_index("Index")["demand"]
    model_preds = model_pred_series.loc[test_raw["Index"].values].values.astype(np.float64)

    logger.info(
        f"[main] Model preds — mean={model_preds.mean():.5f}, "
        f"std={model_preds.std():.5f}"
    )

    # ---- Compute nowcast --------------------------------------------------
    nowcast_preds = compute_nowcast(train_raw, test_raw)

    # ---- Sweep alpha and apply blend -------------------------------------
    logger.info(
        f"[main] Sweeping alpha [{alpha_min:.2f} → {alpha_max:.2f}, "
        f"step={alpha_step:.3f}] ..."
    )
    best_alpha, final_preds = sweep_alpha(
        model_preds=model_preds,
        nowcast_preds=nowcast_preds,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        alpha_step=alpha_step,
    )

    # ---- Save blended submission -----------------------------------------
    alpha_tag = f"a{int(round(best_alpha * 100)):03d}"
    out_path = submissions_dir / f"submission_nowcast_blend_{alpha_tag}.csv"

    pd.DataFrame(
        {"Index": test_raw["Index"].values, "demand": final_preds}
    ).to_csv(out_path, index=False)

    logger.info(f"[main] ✓ Saved blended submission → {out_path}")
    logger.info(
        f"[main] Rows: {len(final_preds):,} | "
        f"mean={final_preds.mean():.5f}, std={final_preds.std():.5f}"
    )

    elapsed = time.time() - t_start
    logger.info(f"[main] Done in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the nowcast blend script.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Nowcast blend: extrapolate Day-49 morning trend and blend with model predictions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sub",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to the base submission CSV. Defaults to most recent ensemble_blend submission.",
    )
    parser.add_argument(
        "--alpha-min",
        type=float,
        default=DEFAULT_ALPHA_MIN,
        metavar="FLOAT",
        help="Minimum alpha (model weight) for the blend sweep.",
    )
    parser.add_argument(
        "--alpha-max",
        type=float,
        default=DEFAULT_ALPHA_MAX,
        metavar="FLOAT",
        help="Maximum alpha (model weight) for the blend sweep.",
    )
    parser.add_argument(
        "--alpha-step",
        type=float,
        default=DEFAULT_ALPHA_STEP,
        metavar="FLOAT",
        help="Step size for the alpha sweep.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        explicit_sub=args.sub,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        alpha_step=args.alpha_step,
    )
