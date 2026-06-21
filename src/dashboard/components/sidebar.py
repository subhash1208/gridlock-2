"""Sidebar filter panel builder.

Constructs the left-hand filter sidebar containing all interactive controls.
The sidebar is stateless — it only builds the layout; filter state is managed
by the callbacks in :mod:`src.dashboard.callbacks.filters`.
"""

import logging

import pandas as pd
import dash_bootstrap_components as dbc
from dash import dcc, html

from src.dashboard.theme.constants import BTI_ACCENT, BTI_BG, BTI_PAPER, BTI_TEXT

logger = logging.getLogger(__name__)

# Pre-defined violation type options (full list from dataset knowledge)
_VIOLATION_TYPE_OPTIONS: list[dict[str, str]] = [
    {"label": "Wrong Parking", "value": "WRONG PARKING"},
    {"label": "No Parking", "value": "NO PARKING"},
    {"label": "Parking on Footpath", "value": "PARKING ON FOOTPATH"},
    {"label": "Near Road Crossing", "value": "PARKING NEAR ROAD CROSSING"},
    {"label": "Near School", "value": "PARKING NEAR SCHOOL"},
    {"label": "Near Hospital", "value": "PARKING NEAR HOSPITAL"},
    {"label": "Near Bus Stop", "value": "PARKING NEAR BUS STOP"},
    {"label": "Near Junction", "value": "PARKING NEAR JUNCTION"},
    {"label": "Blocking Driveway", "value": "PARKING BLOCKING DRIVEWAY"},
    {"label": "Double Parking", "value": "DOUBLE PARKING"},
]

# Dropdown style override to match dark theme
_DD_STYLE: dict = {
    "backgroundColor": BTI_PAPER,
    "color": BTI_TEXT,
    "border": "1px solid #2D3748",
}


def build_sidebar(df: pd.DataFrame) -> html.Div:
    """Build the sidebar filter panel with controls populated from data.

    Args:
        df: Full violations DataFrame used to derive filter option ranges
            (date bounds, zone list).

    Returns:
        :class:`dash.html.Div` containing all sidebar controls.
    """
    # --- Date bounds ---
    if "created_datetime" in df.columns and not df.empty:
        min_dt = df["created_datetime"].min()
        max_dt = df["created_datetime"].max()
        min_date = min_dt.date() if hasattr(min_dt, "date") else None
        max_date = max_dt.date() if hasattr(max_dt, "date") else None
    else:
        min_date = None
        max_date = None

    # --- Zone options ---
    if "police_station" in df.columns:
        zones = sorted(df["police_station"].dropna().unique().tolist())
    else:
        zones = []
    zone_options = [{"label": z, "value": z} for z in zones]

    logger.debug("Sidebar: %d zones, date range %s–%s", len(zones), min_date, max_date)

    return html.Div(
        id="sidebar",
        className="sidebar",
        children=[
            # Title
            html.H6("Filters", className="sidebar-title"),
            html.Hr(className="sidebar-divider"),

            # --- Date range ---
            html.Label("Date Range", className="filter-label"),
            dcc.DatePickerRange(
                id="date-range-picker",
                min_date_allowed=min_date,
                max_date_allowed=max_date,
                start_date=min_date,
                end_date=max_date,
                display_format="DD MMM YYYY",
                className="date-picker-dark",
                style={"width": "100%"},
            ),
            html.Br(),
            html.Br(),

            # --- Violation type ---
            html.Label("Violation Type", className="filter-label"),
            dcc.Dropdown(
                id="violation-type-dropdown",
                options=_VIOLATION_TYPE_OPTIONS,
                multi=True,
                placeholder="All types…",
                style=_DD_STYLE,
                className="dropdown-dark",
            ),
            html.Br(),

            # --- Zone ---
            html.Label("Zone (Police Station)", className="filter-label"),
            dcc.Dropdown(
                id="zone-dropdown",
                options=zone_options,
                multi=False,
                placeholder="All zones…",
                style=_DD_STYLE,
                className="dropdown-dark",
            ),
            html.Br(),

            # --- Hour range slider ---
            html.Label("Hour Range", className="filter-label"),
            dcc.RangeSlider(
                id="hour-range-slider",
                min=0,
                max=23,
                step=1,
                value=[0, 23],
                marks={
                    0: {"label": "12 AM", "style": {"color": "#94A3B8", "fontSize": "10px"}},
                    6: {"label": "6 AM", "style": {"color": "#94A3B8", "fontSize": "10px"}},
                    12: {"label": "12 PM", "style": {"color": "#94A3B8", "fontSize": "10px"}},
                    18: {"label": "6 PM", "style": {"color": "#94A3B8", "fontSize": "10px"}},
                    23: {"label": "11 PM", "style": {"color": "#94A3B8", "fontSize": "10px"}},
                },
                tooltip={"placement": "bottom", "always_visible": False},
            ),
            html.Br(),

            # --- Reset ---
            html.Div([
                dbc.Button(
                    ["✕ ", "Reset Filters"],
                    id="reset-filters-btn",
                    color="secondary",
                    outline=True,
                    size="sm",
                    className="w-100 mt-2",
                ),
            ]),

            html.Hr(className="sidebar-divider"),

            # --- Summary stats ---
            html.Div(id="sidebar-stats", className="sidebar-stats"),
        ],
    )
