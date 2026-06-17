"""Configuration loader for Flipkart Gridlock 2.0.

Loads YAML config and sets global random seeds for reproducibility.
"""

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    """Set random seeds for numpy and random modules.

    Args:
        seed: Integer seed value for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed}")


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration file and set random seeds.

    Looks for the config at the provided path. If not provided, defaults to
    configs/train_config.yaml relative to the project root (two levels up
    from this file: src/utils/ → src/ → project root).

    Args:
        config_path: Path to the YAML config file. If None, uses the default
            location at <project_root>/configs/train_config.yaml.

    Returns:
        Dictionary containing all configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist at the resolved path.
    """
    if config_path is None:
        # src/utils/config.py → src/utils → src → project root
        project_root = Path(__file__).resolve().parent.parent.parent
        config_path = project_root / "configs" / "train_config.yaml"

    config_path = Path(config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")

    seed: int = config.get("seed", 42)
    set_seeds(seed)

    return config
