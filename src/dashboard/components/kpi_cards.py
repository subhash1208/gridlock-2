"""KPI card builder for the executive summary panel.

Produces four :class:`dash_bootstrap_components.Card` components that surface
the most important headline metrics from the filtered violations DataFrame.
"""

import logging
from collections import Counter

import pandas as pd
import dash_bootstrap_components as dbc
from dash import html

from src.dashboard.theme.constants import (
    BTI_ACCENT,
    BTI_DANGER,
    BTI_SUCCESS,
    BTI_WARNING,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_count(n: int) -> str:
    """Format a violation count with thousands separators.

    Args:
        n: Raw count value.

    Returns:
        Formatted string, e.g. ``"298,742"``.
    """
    return f"{n:,}"


def _format_hour(h: int) -> str:
    """Convert a 0-23 hour integer to a human-readable AM/PM string.

    Args:
        h: Hour of day [0, 23].

    Returns:
        String like ``"10 AM"`` or ``"3 PM"``.
    """
    if h == 0:
        return "12 AM"
    if h < 12:
        return f"{h} AM"
    if h == 12:
        return "12 PM"
    return f"{h - 12} PM"


def _single_card(
    title: str,
    value: str,
    icon: str,
    accent_color: str,
) -> dbc.Card:
    """Build a single KPI card.

    Args:
        title: Card label shown below the value.
        value: Main display value string.
        icon: Unicode character or emoji displayed as the card icon.
        accent_color: Hex colour for the icon and bottom border.

    Returns:
        Styled :class:`dbc.Card` component.
    """
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Span(icon, style={"color": accent_color, "fontSize": "1.5rem"}),
            ], className="kpi-icon-wrap"),
            html.P(value, className="kpi-value", style={"color": accent_color}),
            html.P(title, className="kpi-label"),
        ], className="kpi-card-body"),
        className="kpi-card",
        style={"borderBottom": f"3px solid {accent_color}"},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_kpi_cards(df: pd.DataFrame, top_zones_df: pd.DataFrame | None = None) -> list[dbc.Card]:
    """Build four KPI cards from the filtered violations DataFrame.

    The four cards are:
    1. Total Violations — row count.
    2. Peak Hour — most frequent hour in the filtered data.
    3. Worst Zone — police station with highest violation count.
    4. Economic Impact — estimated ₹ cost using simple formula.

    Args:
        df: Filtered violations DataFrame (may be empty).
        top_zones_df: Optional pre-computed top-zones DataFrame from
            :meth:`~src.services.scoring_service.ScoringService.get_top_zones`.
            When supplied, the worst zone and economic impact are read from
            it rather than re-computed.

    Returns:
        List of four :class:`dbc.Card` components.
    """
    if df.empty:
        return [
            _single_card("Total Violations", "0", "⚠", BTI_DANGER),
            _single_card("Peak Hour", "N/A", "🕐", BTI_WARNING),
            _single_card("Worst Zone", "N/A", "📍", BTI_ACCENT),
            _single_card("Economic Impact", "₹0", "₹", BTI_SUCCESS),
        ]

    # --- Total violations ---
    total = len(df)

    # --- Peak hour ---
    if "hour" in df.columns and not df["hour"].empty:
        peak_hour_val = int(df["hour"].mode().iat[0])
    else:
        peak_hour_val = 0
    peak_hour_str = _format_hour(peak_hour_val)

    # --- Worst zone ---
    if top_zones_df is not None and not top_zones_df.empty:
        worst_zone = str(top_zones_df["police_station"].iat[0])
        econ_inr = float(top_zones_df["economic_impact_inr"].sum())
    else:
        if "police_station" in df.columns:
            worst_zone = str(df["police_station"].value_counts().index[0])
        else:
            worst_zone = "N/A"
        # Simple economic estimate: violations × 45min × 5× multiplier × ₹2.5/min
        econ_inr = total * 45.0 * 5.0 * 2.5

    # --- Economic impact label ---
    if econ_inr >= 1_00_00_000:
        econ_label = f"₹{econ_inr / 1_00_00_000:.1f} Cr"
    elif econ_inr >= 1_00_000:
        econ_label = f"₹{econ_inr / 1_00_000:.1f} L"
    else:
        econ_label = f"₹{econ_inr:,.0f}"

    logger.debug(
        "KPI cards: total=%d, peak_hour=%s, worst_zone=%s, econ=%s",
        total, peak_hour_str, worst_zone, econ_label,
    )

    return [
        _single_card("Total Violations", _format_count(total), "⚠", BTI_DANGER),
        _single_card("Peak Hour", peak_hour_str, "🕐", BTI_WARNING),
        _single_card("Worst Zone", worst_zone, "📍", BTI_ACCENT),
        _single_card("Economic Impact", econ_label, "₹", BTI_SUCCESS),
    ]
