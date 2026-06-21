"""Map interaction callbacks.

Registers callbacks that update the Plotly map figures (executive summary
hotspot map and hotspot-analysis cluster map) when the filter store changes.

All map renders are pre-aggregated — raw 298 K rows are never passed to
Plotly.  Maximum 500 points per call.
"""

import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, no_update

from src.dashboard.callbacks.filters import apply_filters
from src.dashboard.components.map_view import build_cluster_map, build_hotspot_map

logger = logging.getLogger(__name__)


def register_map_callbacks(
    df: pd.DataFrame,
    hotspot_summary: list[dict[str, Any]],
) -> None:
    """Register map-related callbacks.

    Args:
        df: Full violations DataFrame.
        hotspot_summary: Pre-computed cluster summary from
            :meth:`~src.services.hotspot_service.HotspotService.get_hotspot_summary`.
            Computed once at startup to avoid re-running HDBSCAN per request.

    Returns:
        None
    """

    @callback(
        Output("hotspot-map", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_hotspot_map(filter_json: str | None) -> go.Figure:
        """Rebuild the zone-level violations map when filters change.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure` for the hotspot map.
        """
        filtered = apply_filters(df, filter_json)
        logger.debug("Hotspot map update: %d rows after filter", len(filtered))
        return build_hotspot_map(filtered)

    @callback(
        Output("cluster-map", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_cluster_map(filter_json: str | None) -> go.Figure:
        """Render the HDBSCAN cluster map.

        The cluster summary was computed once at startup from the full dataset.
        Filtering here restricts to clusters whose zone appears in the filtered
        data, so the map still reflects the sidebar selection.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure` for the cluster map.
        """
        filtered = apply_filters(df, filter_json)
        if filtered.empty:
            return build_cluster_map([])

        # If zone filter is active, restrict summary to clusters in that zone
        import json
        try:
            fdata = json.loads(filter_json) if filter_json else {}
        except Exception:
            fdata = {}

        selected_zone: str | None = fdata.get("zone")
        if selected_zone:
            visible = [s for s in hotspot_summary if s.get("zone") == selected_zone]
        else:
            visible = hotspot_summary

        logger.debug("Cluster map: %d clusters (zone filter=%s)", len(visible), selected_zone)
        return build_cluster_map(visible)
