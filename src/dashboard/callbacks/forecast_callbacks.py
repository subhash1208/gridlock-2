"""Forecast & deployment tab callbacks.

Handles:
1. Populating the zone dropdown from the available police stations.
2. Building the weekly forecast chart for the selected zone.
3. Rendering the deployment recommendations table.
"""

import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, html, no_update

from src.dashboard.components.charts import build_forecast_chart
from src.dashboard.theme.constants import BTI_ACCENT

logger = logging.getLogger(__name__)


def register_forecast_callbacks(
    df: pd.DataFrame,
    deployment_recs: list[dict[str, Any]],
) -> None:
    """Register forecast and deployment callbacks.

    Args:
        df: Full violations DataFrame.
        deployment_recs: Pre-computed deployment recommendation dicts from
            :meth:`~src.services.deployment_service.DeploymentService.compute_recommendations`.

    Returns:
        None
    """

    # Sorted zone list for the dropdown
    zones: list[str] = sorted(df["police_station"].dropna().unique().tolist())
    zone_options: list[dict] = [{"label": z, "value": z} for z in zones]
    default_zone: str = zones[0] if zones else ""

    # ------------------------------------------------------------------
    # 1. Populate zone dropdown options
    # ------------------------------------------------------------------

    @callback(
        Output("forecast-zone-dropdown", "options"),
        Output("forecast-zone-dropdown", "value"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def populate_zone_dropdown(filter_json: str | None) -> tuple[list[dict], str]:
        """Populate forecast zone dropdown and set a sensible default.

        When a zone filter is active in the sidebar, pre-select that zone.

        Args:
            filter_json: Serialised filter state.

        Returns:
            Tuple of (options list, selected value).
        """
        import json
        try:
            fdata = json.loads(filter_json) if filter_json else {}
        except Exception:
            fdata = {}

        sidebar_zone: str | None = fdata.get("zone")
        selected = sidebar_zone if (sidebar_zone and sidebar_zone in zones) else default_zone
        return zone_options, selected

    # ------------------------------------------------------------------
    # 2. Zone selection → forecast chart
    # ------------------------------------------------------------------

    @callback(
        Output("forecast-chart", "figure"),
        Input("forecast-zone-dropdown", "value"),
        prevent_initial_call=False,
    )
    def update_forecast_chart(zone: str | None) -> go.Figure:
        """Build the weekly forecast chart for the selected zone.

        Args:
            zone: Selected police station name.

        Returns:
            Plotly :class:`go.Figure`.
        """
        from src.services.forecast_service import ForecastService
        from src.services.temporal_service import TemporalService

        if not zone:
            return build_forecast_chart(pd.DataFrame(), pd.Series(dtype=float), "")

        try:
            svc = ForecastService(df)
            forecast_df = svc.forecast_zone(zone)
        except ValueError as exc:
            logger.warning("Forecast skipped for zone '%s': %s", zone, exc)
            forecast_df = pd.DataFrame()
        except Exception:
            logger.exception("Forecast failed for zone '%s'", zone)
            forecast_df = pd.DataFrame()

        # Historical daily series for context
        try:
            temp_svc = TemporalService(df[df["police_station"] == zone])
            history_series = temp_svc.compute_daily_trend()
        except Exception:
            logger.warning("Could not compute history for zone '%s'", zone)
            history_series = pd.Series(dtype=float)

        return build_forecast_chart(forecast_df, history_series, zone)

    # ------------------------------------------------------------------
    # 3. Deployment recommendations table (static, pre-computed)
    # ------------------------------------------------------------------

    @callback(
        Output("deployment-table", "children"),
        Input("forecast-zone-dropdown", "value"),
        prevent_initial_call=False,
    )
    def update_deployment_table(zone: str | None) -> Any:
        """Render the deployment recommendations table.

        Always shows the full pre-computed top-N list regardless of which
        forecast zone is selected, highlighted row = selected zone.

        Args:
            zone: Currently selected forecast zone (used to highlight a row).

        Returns:
            Dash table component.
        """
        if not deployment_recs:
            return html.P("No deployment recommendations available.", className="text-muted small")

        header_cells = [
            html.Th("Zone"), html.Th("Deploy Time"), html.Th("Expected"),
            html.Th("Reduction"), html.Th("Officers"), html.Th("Priority"),
        ]
        rows: list[html.Tr] = []
        for rec in deployment_recs:
            highlight = rec["zone_name"] == zone if zone else False
            rows.append(html.Tr(
                [
                    html.Td(rec["zone_name"]),
                    html.Td(rec["deploy_time"]),
                    html.Td(f"{rec['expected_violations']:,}"),
                    html.Td(f"{rec['expected_reduction']:,}", style={"color": "#10B981"}),
                    html.Td(str(rec["officer_count"])),
                    html.Td(f"{rec['priority_score']:.3f}"),
                ],
                style={"backgroundColor": "rgba(79,110,247,0.15)"} if highlight else {},
            ))

        return dbc.Table(
            [html.Thead(html.Tr(header_cells)), html.Tbody(rows)],
            bordered=False,
            hover=True,
            responsive=True,
            striped=False,
            size="sm",
            className="deployment-table",
        )
