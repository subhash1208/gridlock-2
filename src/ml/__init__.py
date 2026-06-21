"""Pure ML functions for Namma Traffic Lens.

This package contains stateless, side-effect-free algorithm implementations.
Functions accept numpy arrays or DataFrames and return arrays or DataFrames.
They perform no file I/O, no logging of business events, and hold no
references to config or service objects.

Services in ``src.services`` import from here and are responsible for data
loading, parameter resolution from config, and formatting API responses.

Typical usage::

    from src.ml.clustering import run_hdbscan
    from src.ml.scoring import compute_cis_scores
    from src.ml.spatial_stats import getis_ord_gi_star
    from src.ml.forecasting import exponential_smoothing_forecast
    from src.ml.temporal import compute_hourly_heatmap, detect_change_points
"""

from src.ml.clustering import run_hdbscan
from src.ml.forecasting import exponential_smoothing_forecast
from src.ml.scoring import compute_cis_scores
from src.ml.spatial_stats import getis_ord_gi_star
from src.ml.temporal import compute_hourly_heatmap, detect_change_points

__all__ = [
    "run_hdbscan",
    "compute_cis_scores",
    "getis_ord_gi_star",
    "exponential_smoothing_forecast",
    "compute_hourly_heatmap",
    "detect_change_points",
]
