"""Main dashboard layout factory.

Assembles the full application shell: navbar, sidebar, and five-tab main
panel.  All static structure lives here; dynamic content is injected by
callbacks.

The layout is constructed once at startup via :func:`build_layout` and
assigned to ``app.layout``.
"""

import logging

import pandas as pd
import dash_bootstrap_components as dbc
from dash import dcc, html

from src.dashboard.components.sidebar import build_sidebar
from src.dashboard.theme.constants import BTI_ACCENT, BTI_BG, BTI_PAPER, BTI_TEXT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Navbar
# ---------------------------------------------------------------------------

def _build_navbar() -> dbc.Navbar:
    """Build the top application navbar.

    Returns:
        :class:`dbc.Navbar` with title and brand.
    """
    return dbc.Navbar(
        dbc.Container(
            [
                dbc.NavbarBrand(
                    [
                        html.Span("📍 ", style={"color": BTI_ACCENT}),
                        html.Span("Namma Traffic Lens", style={"fontWeight": 600}),
                    ],
                    className="ms-2",
                ),
                dbc.Nav(
                    [
                        dbc.NavItem(
                            dbc.NavLink(
                                [html.Span("● ", style={"color": "#10B981", "fontSize": "8px"}),
                                 "Live"],
                                id="live-indicator",
                                className="nav-live-indicator",
                            )
                        ),
                    ],
                    className="ms-auto",
                    navbar=True,
                ),
            ],
            fluid=True,
        ),
        className="main-navbar",
        dark=True,
        sticky="top",
    )


# ---------------------------------------------------------------------------
# Tab contents
# ---------------------------------------------------------------------------

def _tab_executive() -> html.Div:
    """Build Tab 1 — Executive Summary content placeholder.

    Returns:
        :class:`html.Div` with IDs for callbacks to populate.
    """
    return html.Div([
        # KPI cards row
        html.Div(id="kpi-cards-row", className="kpi-row"),

        html.Br(),

        # Map + top zones side by side
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="hotspot-map", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=7),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="zone-comparison-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=5),
        ], className="g-3"),
    ], className="tab-content-pad")


def _tab_hotspot() -> html.Div:
    """Build Tab 2 — Hotspot Analysis content placeholder.

    Returns:
        :class:`html.Div` with IDs for callbacks to populate.
    """
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="cluster-map", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=7),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Cluster Details"),
                    dbc.CardBody([
                        dcc.Loading(
                            html.Div(id="cluster-table"),
                            type="dot",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=5),
        ], className="g-3"),
    ], className="tab-content-pad")


def _tab_temporal() -> html.Div:
    """Build Tab 3 — Temporal Patterns content placeholder.

    Returns:
        :class:`html.Div` with IDs for callbacks to populate.
    """
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="temporal-heatmap", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=8),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="peak-hours-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=4),
        ], className="g-3"),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="daily-trend-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=12),
        ], className="g-3 mt-1"),
    ], className="tab-content-pad")


def _tab_violation() -> html.Div:
    """Build Tab 4 — Violation Analysis content placeholder.

    Returns:
        :class:`html.Div` with IDs for callbacks to populate.
    """
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="type-breakdown-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=7),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="vehicle-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=5),
        ], className="g-3"),
    ], className="tab-content-pad")


def _tab_forecast() -> html.Div:
    """Build Tab 5 — Forecast & Deployment content placeholder.

    Returns:
        :class:`html.Div` with IDs for callbacks to populate.
    """
    return html.Div([
        # Zone selector for forecast
        dbc.Row([
            dbc.Col([
                html.Label("Select Zone for Forecast", className="filter-label"),
                dcc.Dropdown(
                    id="forecast-zone-dropdown",
                    placeholder="Select a zone…",
                    className="dropdown-dark",
                    style={"backgroundColor": BTI_PAPER, "color": BTI_TEXT},
                ),
            ], md=4),
        ], className="mb-3"),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Loading(
                            dcc.Graph(id="forecast-chart", config={"displayModeBar": False}),
                            type="circle",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card"),
            ], md=12),
        ], className="g-3"),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Deployment Recommendations"),
                    dbc.CardBody([
                        dcc.Loading(
                            html.Div(id="deployment-table"),
                            type="dot",
                            color=BTI_ACCENT,
                        ),
                    ]),
                ], className="chart-card mt-3"),
            ], md=12),
        ]),
    ], className="tab-content-pad")


# ---------------------------------------------------------------------------
# Simulation bar
# ---------------------------------------------------------------------------

def _build_simulation_bar() -> dbc.Card:
    """Build the time simulation control bar shown at the bottom of all tabs.

    Returns:
        :class:`dbc.Card` with play/pause controls and hour display.
    """
    return dbc.Card(
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.ButtonGroup([
                        dbc.Button(
                            "▶",
                            id="sim-play-btn",
                            color="success",
                            size="sm",
                            title="Play simulation",
                        ),
                        dbc.Button(
                            "⏸",
                            id="sim-pause-btn",
                            color="warning",
                            size="sm",
                            title="Pause simulation",
                        ),
                        dbc.Button(
                            "⏹",
                            id="sim-stop-btn",
                            color="secondary",
                            size="sm",
                            title="Reset simulation",
                        ),
                    ]),
                ], md=2, className="d-flex align-items-center"),

                dbc.Col([
                    html.Span("Simulated Hour: ", className="sim-label"),
                    html.Span(id="sim-hour-display", children="—", className="sim-hour-value"),
                    dbc.Progress(
                        id="sim-progress-bar",
                        value=0,
                        color="info",
                        className="sim-progress mt-1",
                        style={"height": "4px"},
                    ),
                ], md=4, className="d-flex flex-column justify-content-center"),

                dbc.Col([
                    html.Small("Replay shows estimated 15-min window counts for the selected hour.",
                               className="text-muted"),
                ], md=6, className="d-flex align-items-center"),
            ]),
        ]),
        className="simulation-bar",
        style={"position": "sticky", "bottom": 0, "zIndex": 100},
    )


# ---------------------------------------------------------------------------
# Alert container
# ---------------------------------------------------------------------------

def _build_alert_container() -> html.Div:
    """Build the floating alert toast container.

    Returns:
        :class:`html.Div` acting as the mount point for alert toasts.
    """
    return html.Div(id="alert-container", className="alert-container")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_layout(df: pd.DataFrame) -> html.Div:
    """Assemble the complete application layout.

    Args:
        df: Full violations DataFrame; used to build dynamic sidebar options.

    Returns:
        Root :class:`html.Div` assigned to ``app.layout``.
    """
    logger.info("Building dashboard layout")

    return html.Div([
        # --- Client-side state stores ---
        dcc.Store(id="filter-store", storage_type="memory"),
        dcc.Store(id="sim-hour-store", data={"hour": 0, "active": False}),

        # --- Intervals ---
        dcc.Interval(
            id="simulation-interval",
            interval=800,         # ms between ticks
            disabled=True,        # starts disabled; play button enables it
            n_intervals=0,
        ),
        dcc.Interval(
            id="alert-interval",
            interval=30_000,      # 30 s
            disabled=False,
            n_intervals=0,
        ),

        # --- Navbar ---
        _build_navbar(),

        # --- Alert overlay ---
        _build_alert_container(),

        # --- Body: sidebar + main ---
        dbc.Container(
            dbc.Row([
                # Sidebar column
                dbc.Col(
                    build_sidebar(df),
                    id="sidebar-col",
                    md=2,
                    className="sidebar-col",
                ),

                # Main content column
                dbc.Col([
                    dbc.Tabs(
                        id="main-tabs",
                        active_tab="tab-exec",
                        className="main-tabs",
                        children=[
                            dbc.Tab(
                                label="Executive Summary",
                                tab_id="tab-exec",
                                children=_tab_executive(),
                            ),
                            dbc.Tab(
                                label="Hotspot Analysis",
                                tab_id="tab-hotspot",
                                children=_tab_hotspot(),
                            ),
                            dbc.Tab(
                                label="Temporal Patterns",
                                tab_id="tab-temporal",
                                children=_tab_temporal(),
                            ),
                            dbc.Tab(
                                label="Violation Analysis",
                                tab_id="tab-violation",
                                children=_tab_violation(),
                            ),
                            dbc.Tab(
                                label="Forecast & Deployment",
                                tab_id="tab-forecast",
                                children=_tab_forecast(),
                            ),
                        ],
                    ),

                    html.Br(),
                    _build_simulation_bar(),
                ], md=10, className="main-content-col"),
            ], className="g-0"),
            fluid=True,
            className="main-container",
        ),
    ], id="app-root", className="app-root")
