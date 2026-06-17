"""Load saved models and print/save feature importance rankings.

Averages ``feature_importances_`` across all fold models and writes a ranked
CSV to ``outputs/feature_importance.csv``.

Run from the gridlock-2/ directory:
    python src/models/feature_importance.py
"""

import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
OUTPUT_PATH: Path = Path("outputs") / "feature_importance.csv"
TOP_N: int = 30


def main() -> None:
    """Load saved models and print/save feature importance rankings."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {MODEL_PATH}. "
            "Run src/models/train_main.py first."
        )

    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)

    models = data["models"]
    feature_cols: list[str] = data["feature_cols"]

    logger.info(
        f"Loaded {len(models)} fold models | "
        f"OOF score: {data['oof_score']:.4f} | "
        f"tag: {data['model_tag']}"
    )

    # Average feature importances across folds
    importances = np.zeros(len(feature_cols))
    for model in models:
        importances += model.feature_importances_
    importances /= len(models)

    df = pd.DataFrame({"feature": feature_cols, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)

    logger.info(f"OOF Score: {data['oof_score']:.4f}")
    logger.info(f"\nTop {TOP_N} features:")
    logger.info(f"\n{df.head(TOP_N).to_string()}")

    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Feature importance saved → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
