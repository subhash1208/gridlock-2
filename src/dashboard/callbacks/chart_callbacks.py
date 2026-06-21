"""Chart update callbacks.

Each callback reads from ``filter-store`` (never from individual sidebar
inputs directly) and rebuilds the relevant chart.  Temporal and scoring
service instances are created lazily per filtered DataFrame since those
computations are lightweight compared to HDBSCAN.
"""

import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, html, no_update
import dash_bootstrap_components as dbc

from src.dashboard.callbacks.filters import apply_filters
from src.dashboard.components.charts import (
    build_heatmap,
    build_peak_hours_chart,
    build_trend_chart,
    build_type_breakdown,
    build_vehicle_chart,
    build_zone_comparison,
)
from src.dashboard.components.kpi_cards import build_kpi_cards

logger = logging.getLogger(__name__)


def register_chart_callbacks(
    df: pd.DataFrame,
    top_zones_df: pd.DataFrame,
) -> None:
    """Register all chart-update and KPI callbacks.

    Args:
        df: Full violations DataFrame.
        top_zones_df: Pre-computed top-zones DataFrame from
            :meth:`~src.services.scoring_service.ScoringService.get_top_zones`.
            Used for KPI cards and zone comparison.

    Returns:
        None
    """

    # ------------------------------------------------------------------
    # KPI cards
    # ------------------------------------------------------------------

    @callback(
        Output("kpi-cards-row", "children"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_kpi_cards(filter_json: str | None) -> list:
        """Rebuild the four KPI cards when filters change.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            List of :class:`dbc.Card` components.
        """
        filtered = apply_filters(df, filter_json)
        cards = build_kpi_cards(filtered, top_zones_df)
        return dbc.Row([dbc.Col(card, md=3, sm=6) for card in cards], className="g-3")

    # ------------------------------------------------------------------
    # Temporal heatmap
    # ------------------------------------------------------------------

    @callback(
        Output("temporal-heatmap", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_heatmap(filter_json: str | None) -> go.Figure:
        """Rebuild the hour × day-of-week heatmap.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        from src.services.temporal_service import TemporalService
        filtered = apply_filters(df, filter_json)
        if filtered.empty:
            return build_heatmap(pd.DataFrame())
        svc = TemporalService(filtered)
        heatmap_df = svc.compute_heatmap()
        return build_heatmap(heatmap_df)

    # ------------------------------------------------------------------
    # Daily trend
    # ------------------------------------------------------------------

    @callback(
        Output("daily-trend-chart", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_daily_trend(filter_json: str | None) -> go.Figure:
        """Rebuild the daily violation count trend chart.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        from src.services.temporal_service import TemporalService
        filtered = apply_filters(df, filter_json)
        if filtered.empty:
            return build_trend_chart(pd.Series(dtype=int))
        svc = TemporalService(filtered)
        trend = svc.compute_daily_trend()
        return build_trend_chart(trend)

    # ------------------------------------------------------------------
    # Peak hours
    # ------------------------------------------------------------------

    @callback(
        Output("peak-hours-chart", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_peak_hours(filter_json: str | None) -> go.Figure:
        """Rebuild the top-5 peak hours bar chart.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        from src.services.temporal_service import TemporalService
        filtered = apply_filters(df, filter_json)
        if filtered.empty:
            return build_peak_hours_chart(pd.DataFrame())
        svc = TemporalService(filtered)
        peak_df = svc.get_peak_hours()
        return build_peak_hours_chart(peak_df)

    # ------------------------------------------------------------------
    # Violation type breakdown
    # ------------------------------------------------------------------

    @callback(
        Output("type-breakdown-chart", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_type_breakdown(filter_json: str | None) -> go.Figure:
        """Rebuild the top-10 violation types horizontal bar chart.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        filtered = apply_filters(df, filter_json)
        return build_type_breakdown(filtered)

    # ------------------------------------------------------------------
    # Vehicle type distribution
    # ------------------------------------------------------------------

    @callback(
        Output("vehicle-chart", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_vehicle_chart(filter_json: str | None) -> go.Figure:
        """Rebuild the vehicle type donut chart.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        filtered = apply_filters(df, filter_json)
        return build_vehicle_chart(filtered)

    # ------------------------------------------------------------------
    # Zone comparison (CIS scores)
    # ------------------------------------------------------------------

    @callback(
        Output("zone-comparison-chart", "figure"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_zone_comparison(filter_json: str | None) -> go.Figure:
        """Rebuild the zone CIS comparison bar chart.

        When a zone filter is active, shows all zones for context (not just
        the selected one) so the user can see relative ranking.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Plotly :class:`go.Figure`.
        """
        from src.services.scoring_service import ScoringService
        filtered = apply_filters(df, filter_json)
        if filtered.empty:
            return build_zone_comparison(pd.DataFrame())

        try:
            svc = ScoringService(filtered)
            zones_df = svc.get_top_zones(n=10)
        except Exception:
            logger.exception("Zone scoring failed — falling back to pre-computed")
            zones_df = top_zones_df

        return build_zone_comparison(zones_df)

    # ------------------------------------------------------------------
    # Cluster details table (hotspot tab)
    # ------------------------------------------------------------------

    @callback(
        Output("cluster-table", "children"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_cluster_table(filter_json: str | None) -> Any:
        """Build the cluster summary table for the hotspot analysis tab.

        Args:
            filter_json: Serialised filter state from ``dcc.Store``.

        Returns:
            Dash table component or a 'no data' message.
        """
        import json as _json
        try:
            fdata = _json.loads(filter_json) if filter_json else {}
        except Exception:
            fdata = {}

        selected_zone: str | None = fdata.get("zone")

        # top_zones_df always has the pre-computed ranking
        display_df = top_zones_df.copy()
        if selected_zone:
            display_df = display_df[display_df["police_station"] == selected_zone]

        if display_df.empty:
            return html.P("No zone data available", className="text-muted small mt-2")

        cols = ["police_station", "violation_count", "cis", "economic_impact_label"]
        display_df = display_df[cols].copy()
        display_df.columns = ["Zone", "Violations", "CIS Score", "Est. Impact"]

        table_header = html.Thead(
            html.Tr([html.Th(c, className="table-header-cell") for c in display_df.columns]),
        )
        table_rows = [
            html.Tr([html.Td(str(v)) for v in row])
            for _, row in display_df.iterrows()
        ]
        table_body = html.Tbody(table_rows)

        return dbc.Table(
            [table_header, table_body],
            bordered=False,
            hover=True,
            responsive=True,
            striped=False,
            size="sm",
            className="cluster-table",
        )
