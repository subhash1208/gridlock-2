"""Callbacks package — registers all Dash callbacks.

Call :func:`register_all_callbacks` once after app and layout are created.
All registration functions are imported lazily here so callbacks are only
bound once the full app object exists.
"""

import logging
from typing import Any

import pandas as pd

from src.dashboard.callbacks.alerts import register_alert_callbacks
from src.dashboard.callbacks.chart_callbacks import register_chart_callbacks
from src.dashboard.callbacks.filters import register_filter_callbacks
from src.dashboard.callbacks.forecast_callbacks import register_forecast_callbacks
from src.dashboard.callbacks.map_callbacks import register_map_callbacks
from src.dashboard.callbacks.simulation import register_simulation_callbacks

logger = logging.getLogger(__name__)

__all__ = ["register_all_callbacks"]


def register_all_callbacks(
    df: pd.DataFrame,
    hotspot_summary: list[dict[str, Any]],
    top_zones_df: pd.DataFrame,
    deployment_recs: list[dict[str, Any]],
) -> None:
    """Register every callback module in the correct dependency order.

    Args:
        df: Full violations DataFrame.
        hotspot_summary: Pre-computed HDBSCAN cluster summary list.
        top_zones_df: Pre-computed top-zones scoring DataFrame.
        deployment_recs: Pre-computed deployment recommendation list.

    Returns:
        None
    """
    logger.info("Registering all Dash callbacks")

    # Order matters only for readability; Dash resolves the DAG at runtime
    register_filter_callbacks(df)
    register_map_callbacks(df, hotspot_summary)
    register_chart_callbacks(df, top_zones_df)
    register_simulation_callbacks(df)
    register_alert_callbacks(df)
    register_forecast_callbacks(df, deployment_recs)

    logger.info("All callbacks registered")
