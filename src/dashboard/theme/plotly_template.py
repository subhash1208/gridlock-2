"""Custom Plotly template for Bengaluru Traffic Intelligence dashboard.

Registers the ``"bti_dark"`` template, which extends ``plotly_dark`` with
brand-specific colours and typography.  Import this module once at startup
(it is imported by app.py) to make the template globally available.

Usage::

    import plotly.io as pio
    pio.templates.default = "bti_dark"

    # Or per-chart:
    fig = px.bar(..., template="bti_dark")
"""

import logging

import plotly.graph_objects as go
import plotly.io as pio

from src.dashboard.theme.constants import (
    BTI_ACCENT,
    BTI_BG,
    BTI_DANGER,
    BTI_PALETTE,
    BTI_PAPER,
    BTI_SEVERITY_SCALE,
    BTI_SUCCESS,
    BTI_TEXT,
    BTI_TEXT_MUTED,
    BTI_WARNING,
)

logger = logging.getLogger(__name__)

_TEMPLATE_NAME: str = "bti_dark"


def register_template() -> None:
    """Build and register the ``bti_dark`` Plotly template.

    Creates a layout-override template that overrides background colours,
    fonts, and grid styling.  Use as ``"plotly_dark+bti_dark"`` to combine
    with Plotly's dark trace-colour defaults.

    Idempotent — safe to call multiple times; only registers once.

    Returns:
        None
    """
    if _TEMPLATE_NAME in pio.templates:
        logger.debug("Plotly template '%s' already registered — skipping", _TEMPLATE_NAME)
        return

    layout_overrides = go.Layout(
        # Canvas colours
        paper_bgcolor=BTI_PAPER,
        plot_bgcolor=BTI_BG,

        # Font
        font={
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": BTI_TEXT,
            "size": 12,
        },

        # Title styling
        title={"font": {"size": 14, "color": BTI_TEXT}, "x": 0.0, "xanchor": "left"},

        # Legend
        legend={
            "bgcolor": BTI_PAPER,
            "bordercolor": "#2D3748",
            "borderwidth": 1,
            "font": {"color": BTI_TEXT_MUTED, "size": 11},
        },

        # Grid / axes
        xaxis={
            "gridcolor": "#2D3748",
            "linecolor": "#2D3748",
            "tickcolor": BTI_TEXT_MUTED,
            "tickfont": {"color": BTI_TEXT_MUTED, "size": 11},
            "zerolinecolor": "#2D3748",
        },
        yaxis={
            "gridcolor": "#2D3748",
            "linecolor": "#2D3748",
            "tickcolor": BTI_TEXT_MUTED,
            "tickfont": {"color": BTI_TEXT_MUTED, "size": 11},
            "zerolinecolor": "#2D3748",
        },

        # Margins
        margin={"l": 10, "r": 10, "t": 36, "b": 10},

        # Colourway
        colorway=BTI_PALETTE,

        # Hover label
        hoverlabel={
            "bgcolor": BTI_PAPER,
            "bordercolor": BTI_ACCENT,
            "font": {"color": BTI_TEXT, "size": 12},
        },
    )

    # Create template with layout overrides only (no data section needed)
    bti_template = go.layout.Template(layout=layout_overrides)
    pio.templates[_TEMPLATE_NAME] = bti_template
    logger.info("Plotly template '%s' registered", _TEMPLATE_NAME)


# Register immediately on import
register_template()
