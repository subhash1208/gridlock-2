"""Submission comparison tool — go/no-go decision for LB uploads.

Compares a candidate submission against the current best submission to
determine if it's different enough to warrant using a precious submission
slot (24 remaining as of May 29, 2026).

Decision criteria:
    - Pearson correlation > 0.999 AND mean_abs_diff < 0.001 → SKIP (too similar)
    - Pearson correlation < 0.995 OR mean_abs_diff > 0.005 → SUBMIT (different enough)
    - In between → BORDERLINE (use judgment)

Usage:
    python src/utils/compare_submissions.py <candidate.csv> [--best <best.csv>]

If --best is not specified, uses the most recent submission with "multiseed"
in the filename (our 90.66 best).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"


def find_best_submission() -> Path | None:
    """Find the most recent multiseed submission (our 90.66 best).

    Returns:
        Path to the best submission CSV, or None if not found.
    """
    candidates = sorted(
        SUBMISSIONS_DIR.glob("*multiseed*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    # Fallback: most recent submission
    all_subs = sorted(
        SUBMISSIONS_DIR.glob("submission_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return all_subs[0] if all_subs else None


def compare_submissions(
    candidate_path: Path,
    best_path: Path,
) -> dict[str, float]:
    """Compare two submission CSVs and compute similarity metrics.

    Args:
        candidate_path: Path to the new candidate submission.
        best_path: Path to the current best submission.

    Returns:
        Dict with comparison metrics.
    """
    candidate = pd.read_csv(candidate_path)
    best = pd.read_csv(best_path)

    assert len(candidate) == len(best) == 41778, (
        f"Row count mismatch: candidate={len(candidate)}, best={len(best)}"
    )
    assert (candidate["Index"].values == best["Index"].values).all(), (
        "Index column mismatch — submissions are not aligned"
    )

    c_demand = candidate["demand"].values
    b_demand = best["demand"].values

    # Core metrics
    pearson_corr = float(np.corrcoef(c_demand, b_demand)[0, 1])
    mean_abs_diff = float(np.abs(c_demand - b_demand).mean())
    max_abs_diff = float(np.abs(c_demand - b_demand).max())
    mean_diff = float((c_demand - b_demand).mean())  # signed — shows direction
    rmse = float(np.sqrt(np.mean((c_demand - b_demand) ** 2)))

    # Distribution comparison
    c_mean = float(c_demand.mean())
    b_mean = float(b_demand.mean())
    c_std = float(c_demand.std())
    b_std = float(b_demand.std())

    # How many rows changed direction (above/below best)
    pct_higher = float((c_demand > b_demand).mean() * 100)
    pct_lower = float((c_demand < b_demand).mean() * 100)
    pct_same = float((c_demand == b_demand).mean() * 100)

    # Rank correlation (Spearman) — captures ordering changes
    from scipy.stats import spearmanr
    spearman_corr, _ = spearmanr(c_demand, b_demand)

    return {
        "pearson_corr": pearson_corr,
        "spearman_corr": float(spearman_corr),
        "mean_abs_diff": mean_abs_diff,
        "max_abs_diff": max_abs_diff,
        "mean_diff_signed": mean_diff,
        "rmse": rmse,
        "candidate_mean": c_mean,
        "best_mean": b_mean,
        "candidate_std": c_std,
        "best_std": b_std,
        "pct_higher": pct_higher,
        "pct_lower": pct_lower,
        "pct_same": pct_same,
    }


def make_decision(metrics: dict[str, float]) -> str:
    """Return GO / NO-GO / BORDERLINE based on comparison metrics.

    Args:
        metrics: Dict from compare_submissions().

    Returns:
        Decision string: "SUBMIT", "SKIP", or "BORDERLINE".
    """
    corr = metrics["pearson_corr"]
    mad = metrics["mean_abs_diff"]

    if corr > 0.999 and mad < 0.001:
        return "SKIP"
    elif corr < 0.995 or mad > 0.005:
        return "SUBMIT"
    else:
        return "BORDERLINE"


def main() -> None:
    """CLI entry point for submission comparison."""
    parser = argparse.ArgumentParser(
        description="Compare candidate submission against current best"
    )
    parser.add_argument(
        "candidate",
        type=str,
        help="Path to candidate submission CSV",
    )
    parser.add_argument(
        "--best",
        type=str,
        default=None,
        help="Path to best submission CSV (auto-detected if not specified)",
    )
    args = parser.parse_args()

    candidate_path = Path(args.candidate)
    if not candidate_path.exists():
        # Try relative to submissions dir
        candidate_path = SUBMISSIONS_DIR / args.candidate
    if not candidate_path.exists():
        logger.error(f"Candidate file not found: {args.candidate}")
        sys.exit(1)

    if args.best:
        best_path = Path(args.best)
    else:
        best_path = find_best_submission()
    if best_path is None or not best_path.exists():
        logger.error("Best submission not found. Specify with --best.")
        sys.exit(1)

    logger.info(f"Candidate: {candidate_path.name}")
    logger.info(f"Best:      {best_path.name}")
    logger.info("=" * 60)

    metrics = compare_submissions(candidate_path, best_path)
    decision = make_decision(metrics)

    # Print results
    logger.info(f"  Pearson correlation:  {metrics['pearson_corr']:.6f}")
    logger.info(f"  Spearman correlation: {metrics['spearman_corr']:.6f}")
    logger.info(f"  Mean absolute diff:   {metrics['mean_abs_diff']:.6f}")
    logger.info(f"  Max absolute diff:    {metrics['max_abs_diff']:.6f}")
    logger.info(f"  Mean diff (signed):   {metrics['mean_diff_signed']:+.6f}")
    logger.info(f"  RMSE between subs:    {metrics['rmse']:.6f}")
    logger.info("")
    logger.info(f"  Candidate mean: {metrics['candidate_mean']:.6f}  "
                f"(best: {metrics['best_mean']:.6f})")
    logger.info(f"  Candidate std:  {metrics['candidate_std']:.6f}  "
                f"(best: {metrics['best_std']:.6f})")
    logger.info(f"  Rows higher: {metrics['pct_higher']:.1f}%  "
                f"lower: {metrics['pct_lower']:.1f}%  "
                f"same: {metrics['pct_same']:.1f}%")
    logger.info("")
    logger.info("=" * 60)

    if decision == "SUBMIT":
        logger.info("  ✅ DECISION: SUBMIT — predictions are different enough")
    elif decision == "SKIP":
        logger.info("  ❌ DECISION: SKIP — too similar to best, save your submission")
    else:
        logger.info("  ⚠️  DECISION: BORDERLINE — use judgment")
        logger.info("     (corr 0.995-0.999 or MAD 0.001-0.005)")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
