"""Helpers for writing traceable submission artifacts.

Creates versioned submission filenames and a matching JSON metadata sidecar so
leaderboard regressions can be mapped back to the exact local experiment.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any


def _slugify(value: str) -> str:
    """Convert a label into a filename-safe lowercase token.

    Args:
        value: Human-readable label.

    Returns:
        Lowercase filename-safe token.
    """
    safe_chars = []
    for char in value.lower():
        if char.isalnum():
            safe_chars.append(char)
        elif char in {"-", "_"}:
            safe_chars.append(char)
        else:
            safe_chars.append("-")

    slug = "".join(safe_chars).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "unknown"


def _score_tag(cv_r2: float | None) -> str:
    """Format the local CV score into a compact filename token."""
    if cv_r2 is None:
        return "cv-na"
    competition_score = max(0.0, 100.0 * cv_r2)
    return f"cv-{competition_score:.4f}".replace(".", "p")


def build_submission_paths(
    submissions_dir: Path,
    base_filename: str,
    model_tag: str,
    feature_tag: str,
    cv_r2: float | None,
) -> tuple[Path, Path, str]:
    """Build versioned CSV and JSON artifact paths.

    Args:
        submissions_dir: Directory where artifacts should be written.
        base_filename: Base CSV filename used by the script.
        model_tag: Model identifier such as ``ensemble`` or ``lightgbm``.
        feature_tag: Feature-pipeline identifier.
        cv_r2: Local validation R² if available.

    Returns:
        Tuple of ``(csv_path, metadata_path, timestamp_tag)``.
    """
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_stem = Path(base_filename).stem
    stem = "__".join(
        [
            _slugify(base_stem),
            _slugify(model_tag),
            _slugify(feature_tag),
            _score_tag(cv_r2),
            timestamp_tag,
        ]
    )
    csv_path = submissions_dir / f"{stem}.csv"
    metadata_path = submissions_dir / f"{stem}.json"
    return csv_path, metadata_path, timestamp_tag


def write_submission_metadata(
    metadata_path: Path,
    *,
    csv_path: Path,
    model_tag: str,
    feature_tag: str,
    cv_r2: float | None,
    config: dict[str, Any],
    row_count: int,
    model_name: str = "LightGBM",
) -> None:
    """Write a small JSON sidecar describing the submission artifact.

    Args:
        metadata_path: JSON path to write.
        csv_path: CSV artifact path.
        model_tag: Model identifier.
        feature_tag: Feature-pipeline identifier.
        cv_r2: Local validation R² if available.
        config: Loaded training config.
        row_count: Number of rows in the submission CSV.
        model_name: Human-readable model name (e.g. ``"LightGBM"``).
    """
    payload = {
        "csv_path": str(csv_path),
        "model": model_tag,
        "model_name": model_name,
        "feature_tag": feature_tag,
        "cv_r2": cv_r2,
        "competition_score_hint": None if cv_r2 is None else max(0.0, 100.0 * cv_r2),
        "seed": config.get("seed"),
        "n_folds": config.get("n_folds"),
        "target": config.get("target"),
        "metric": config.get("metric"),
        "row_count": row_count,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")