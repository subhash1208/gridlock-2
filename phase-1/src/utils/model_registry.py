"""Local model registry — read/write helpers for models/registry.json.

Provides a simple JSON-based model registry for tracking training runs,
identifying the best model, and linking models to submissions.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.json"
RUNS_DIR = PROJECT_ROOT / "models" / "runs"


def load_registry() -> dict[str, Any]:
    """Load the registry JSON, returning empty structure if not found.

    Returns:
        Registry dict with ``best_model`` key and ``runs`` list.
    """
    if not REGISTRY_PATH.exists():
        return {"best_model": None, "runs": []}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, Any]) -> None:
    """Write registry to disk, creating parent directories as needed.

    Args:
        registry: Registry dict to serialise.
    """
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    logger.info(f"Registry updated → {REGISTRY_PATH} ({len(registry['runs'])} runs)")


def register_run(
    run_id: str,
    model_tag: str,
    feature_tag: str,
    competition_score: float,
    d49_score: float | None = None,
    fold_scores: list[float] | None = None,
    feature_count: int = 0,
    train_rows: int = 0,
    submission_csv: str | None = None,
    notes: str = "",
) -> None:
    """Add a new run to the registry and update best_model if it's the new best.

    Uses ``d49_score`` as the primary ranking metric (most honest LB proxy).
    Falls back to ``competition_score`` if ``d49_score`` is not available.

    Args:
        run_id: Unique run identifier, e.g. ``"lgbm-v5__20250601_143022"``.
        model_tag: Short model label, e.g. ``"lgbm-v5"``.
        feature_tag: Feature-pipeline label, e.g. ``"v5-83feat"``.
        competition_score: Overall OOF competition score (0–100 scale).
        d49_score: Day-49-only OOF score (0–100 scale). Best LB proxy.
        fold_scores: Per-fold competition scores for variance analysis.
        feature_count: Number of features used in this run.
        train_rows: Number of training rows used.
        submission_csv: Filename of the associated submission CSV, if any.
        notes: Free-text notes about this run.
    """
    registry = load_registry()

    entry: dict[str, Any] = {
        "run_id": run_id,
        "model_tag": model_tag,
        "feature_tag": feature_tag,
        "competition_score": round(competition_score, 4),
        "d49_score": round(d49_score, 4) if d49_score is not None else None,
        "fold_scores": fold_scores,
        "feature_count": feature_count,
        "train_rows": train_rows,
        "online_score": None,
        "submission_csv": submission_csv,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "is_best": False,
        "notes": notes,
    }

    registry["runs"].append(entry)

    # Determine best model by d49_score (most honest LB proxy)
    score_key = "d49_score"
    valid_runs = [r for r in registry["runs"] if r.get(score_key) is not None]
    if not valid_runs:
        score_key = "competition_score"
        valid_runs = [r for r in registry["runs"] if r.get(score_key) is not None]

    if valid_runs:
        best_run = max(valid_runs, key=lambda r: r[score_key])
        for r in registry["runs"]:
            r["is_best"] = r["run_id"] == best_run["run_id"]
        registry["best_model"] = best_run["run_id"]

    save_registry(registry)
    logger.info(
        f"Registered run: {run_id} "
        f"(score={competition_score:.4f}, best={entry['is_best']})"
    )


def get_best_model_dir() -> Path:
    """Return the directory of the current best model.

    Returns:
        Path to the run directory for the best registered model.

    Raises:
        RuntimeError: If no models have been registered yet.
    """
    registry = load_registry()
    best_id = registry.get("best_model")
    if not best_id:
        raise RuntimeError("No models registered yet. Run training first.")
    return RUNS_DIR / best_id


def update_online_score(run_id: str, online_score: float) -> None:
    """Update the online leaderboard score for a run after submission.

    Args:
        run_id: The run identifier to update.
        online_score: Score returned by the online leaderboard.
    """
    registry = load_registry()
    for run in registry["runs"]:
        if run["run_id"] == run_id:
            run["online_score"] = online_score
            logger.info(f"Updated online score for {run_id}: {online_score}")
            break
    save_registry(registry)
