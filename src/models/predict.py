"""Load saved LightGBM models and generate predictions on new test data.

Loads the model bundle saved by train_main.py and runs inference through
the full GridSense-AI v3 feature pipeline before predicting.

Run from the gridlock-2/ directory:
    python src/models/predict.py
"""

import logging
import pickle
import sys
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
from src.models.train_main import build_v3_features
from src.utils.config import load_config
from src.utils.submission_artifacts import (
    build_submission_paths,
    write_submission_metadata,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_PATH: Path = Path("models") / "lgbm_models.pkl"
SUBMISSION_FILENAME: str = "submission_predict.csv"


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load the pickled model bundle from disk.

    Args:
        model_path: Path to the ``lgbm_models.pkl`` file.

    Returns:
        Dict with keys: ``models``, ``feature_cols``, ``oof_score``,
        ``model_tag``, ``feature_tag``.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {model_path}. "
            "Run src/models/train_main.py first."
        )
    with open(model_path, "rb") as f:
        bundle: dict[str, Any] = pickle.load(f)
    logger.info(
        f"Loaded model bundle — tag={bundle['model_tag']}, "
        f"oof_score={bundle['oof_score']:.6f}, "
        f"folds={len(bundle['models'])}, "
        f"features={len(bundle['feature_cols'])}"
    )
    return bundle


def predict(bundle: dict[str, Any], test: pd.DataFrame) -> np.ndarray:
    """Average predictions from all fold models.

    Args:
        bundle: Model bundle loaded by ``load_model_bundle``.
        test: Feature-engineered test DataFrame.

    Returns:
        Averaged prediction array (shape: n_test_rows,).
    """
    models = bundle["models"]
    feature_cols: list[str] = bundle["feature_cols"]

    # Verify all expected features are present
    missing = [c for c in feature_cols if c not in test.columns]
    if missing:
        raise ValueError(
            f"Test DataFrame is missing {len(missing)} expected feature(s): "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    X_test = test[feature_cols]
    preds = np.zeros(len(test))
    for model in models:
        preds += model.predict(X_test) / len(models)

    logger.info(
        f"Predictions — mean={preds.mean():.4f}, "
        f"std={preds.std():.4f}, "
        f"min={preds.min():.4f}, "
        f"max={preds.max():.4f}"
    )
    return preds


def main() -> None:
    """Load models, run feature engineering, predict, and save submission."""
    config = load_config()

    logger.info("Loading raw data...")
    train_raw, test_raw = load_raw_data(config)

    logger.info("Running GridSense-AI v3 feature engineering pipeline...")
    _train, test, _feature_cols, _encoders = build_v3_features(train_raw, test_raw)

    logger.info(f"Loading model bundle from {MODEL_PATH}...")
    bundle = load_model_bundle(MODEL_PATH)

    logger.info("Generating predictions...")
    preds = predict(bundle, test)

    # Save submission
    submissions_dir = PROJECT_ROOT / config["paths"]["submissions"]
    submissions_dir.mkdir(parents=True, exist_ok=True)

    submission_path, metadata_path, timestamp_tag = build_submission_paths(
        submissions_dir=submissions_dir,
        base_filename=SUBMISSION_FILENAME,
        model_tag=bundle["model_tag"],
        feature_tag=bundle["feature_tag"],
        cv_r2=bundle["oof_score"],
    )

    submission = pd.DataFrame(
        {"Index": test_raw["Index"].values, "demand": preds}
    )
    submission.to_csv(submission_path, index=False)
    write_submission_metadata(
        metadata_path,
        csv_path=submission_path,
        model_tag=bundle["model_tag"],
        feature_tag=bundle["feature_tag"],
        cv_r2=bundle["oof_score"],
        config=config,
        row_count=len(submission),
        model_name="LightGBM",
    )

    logger.info(f"Submission saved → {submission_path} ({len(submission)} rows)")
    logger.info(f"Metadata saved   → {metadata_path}")


if __name__ == "__main__":
    main()
