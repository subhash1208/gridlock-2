"""Map component builders for the Bengaluru Traffic Intelligence dashboard.

All maps use :func:`plotly.express.scatter_map` with ``map_style="white-bg"``
so they render correctly without any internet connection or tile server.

Points are ALWAYS pre-aggregated to at most 500 zone-level centroids before
being passed to Plotly — never the raw 298 K records.
"""

import logging
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.dashboard.theme.constants import (
    BTI_ACCENT,
    BTI_BG,
    BTI_DANGER,
    BTI_PALETTE,
    BTI_PAPER,
    BTI_SEVERITY_SCALE,
    BTI_SUCCESS,
    BTI_WARNING,
)
from src.utils.constants import BENGALURU_CENTER

logger = logging.getLogger(__name__)

# Combine plotly_dark trace defaults with our layout overrides
_TEMPLATE: str = "plotly_dark+bti_dark"
_OFFLINE_MAP_STYLE: str = "white-bg"

# Severity colour mapping (matches constants.py gradient)
_SEVERITY_COLOR: dict[str, str] = {
    "High": BTI_DANGER,
    "Medium": BTI_WARNING,
    "Low": BTI_SUCCESS,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _severity_label(score: float) -> str:
    """Map a 0-1 severity score to a text label.

    Thresholds calibrated to actual data distribution: SEVERITY_MAP weights
    range 0.5-0.9, so cluster means typically fall in 0.55-0.80.
    Uses percentile-based splits within that compressed range.

    Args:
        score: Severity score in [0.0, 1.0].

    Returns:
        One of ``"High"``, ``"Medium"``, or ``"Low"``.
    """
    if score >= 0.75:
        return "High"
    if score >= 0.65:
        return "Medium"
    return "Low"


def _empty_map(message: str = "No data to display") -> go.Figure:
    """Return an empty map figure with a centred annotation.

    Args:
        message: Text to display in the centre of the map.

    Returns:
        Plotly :class:`go.Figure`.
    """
    fig = go.Figure()
    fig.update_layout(
        template=_TEMPLATE,
        map={"style": _OFFLINE_MAP_STYLE, "center": {"lat": BENGALURU_CENTER[0], "lon": BENGALURU_CENTER[1]}, "zoom": 10},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        annotations=[{
            "text": message,
            "x": 0.5, "y": 0.5,
            "xref": "paper", "yref": "paper",
            "showarrow": False,
            "font": {"size": 16, "color": "#94A3B8"},
        }],
        height=420,
    )
    return fig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_hotspot_map(df: pd.DataFrame) -> go.Figure:
    """Build the executive-summary zone-level violations map.

    Pre-aggregates violations to ``police_station`` centroids (max ~50 points)
    and renders a bubble map where size and colour encode violation count.

    Args:
        df: Filtered violations DataFrame with columns ``police_station``,
            ``latitude``, ``longitude``, ``id``.

    Returns:
        Plotly :class:`go.Figure` suitable for a :class:`dcc.Graph`.
    """
    if df.empty:
        return _empty_map("No violations match the current filters")

    # Pre-aggregate to zone centroids
    zone_agg = (
        df.groupby("police_station")
        .agg(
            count=("id", "count"),
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
        )
        .reset_index()
    )
    zone_agg = zone_agg[zone_agg["lat"] != 0.0]

    if zone_agg.empty:
        return _empty_map("No valid coordinates in filtered data")

    logger.debug("Hotspot map: %d zone centroids", len(zone_agg))

    fig = px.scatter_map(
        zone_agg,
        lat="lat",
        lon="lon",
        size="count",
        color="count",
        color_continuous_scale=[
            [0.0, BTI_SUCCESS],
            [0.5, BTI_WARNING],
            [1.0, BTI_DANGER],
        ],
        hover_name="police_station",
        hover_data={"count": True, "lat": False, "lon": False},
        labels={"count": "Violations"},
        size_max=40,
        zoom=10,
        center={"lat": BENGALURU_CENTER[0], "lon": BENGALURU_CENTER[1]},
        map_style=_OFFLINE_MAP_STYLE,
        template=_TEMPLATE,
        title="Violation Density by Zone",
    )
    fig.update_layout(
        height=420,
        margin={"l": 0, "r": 0, "t": 36, "b": 0},
        coloraxis_colorbar={
            "title": "Violations",
            "len": 0.6,
            "tickfont": {"color": "#E2E8F0"},
            "titlefont": {"color": "#E2E8F0"},
        },
    )
    return fig


def build_cluster_map(hotspot_summary: list[dict[str, Any]]) -> go.Figure:
    """Build the hotspot-analysis cluster marker map.

    Renders HDBSCAN cluster centroids coloured by severity.  Cluster markers
    are sized by violation_count.

    Args:
        hotspot_summary: List of dicts returned by
            :meth:`~src.services.hotspot_service.HotspotService.get_hotspot_summary`.
            Expected keys: ``centroid_lat``, ``centroid_lon``,
            ``violation_count``, ``severity``, ``dominant_violation``,
            ``zone``, ``cluster_id``.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if not hotspot_summary:
        return _empty_map("No hotspot clusters found in this dataset")

    cluster_df = pd.DataFrame(hotspot_summary)
    cluster_df["severity_label"] = cluster_df["severity"].apply(_severity_label)
    cluster_df["color"] = cluster_df["severity_label"].map(_SEVERITY_COLOR)

    logger.debug("Cluster map: %d clusters", len(cluster_df))

    fig = px.scatter_map(
        cluster_df,
        lat="centroid_lat",
        lon="centroid_lon",
        size="violation_count",
        color="severity_label",
        color_discrete_map=_SEVERITY_COLOR,
        hover_name="zone",
        hover_data={
            "cluster_id": True,
            "violation_count": True,
            "dominant_violation": True,
            "severity": ":.2f",
            "centroid_lat": False,
            "centroid_lon": False,
        },
        labels={
            "violation_count": "Violations",
            "severity_label": "Severity",
            "dominant_violation": "Top Violation",
        },
        size_max=35,
        zoom=10,
        center={"lat": BENGALURU_CENTER[0], "lon": BENGALURU_CENTER[1]},
        map_style=_OFFLINE_MAP_STYLE,
        template=_TEMPLATE,
        category_orders={"severity_label": ["High", "Medium", "Low"]},
        title="HDBSCAN Hotspot Clusters",
    )
    fig.update_layout(
        height=400,
        margin={"l": 0, "r": 0, "t": 36, "b": 0},
        legend={
            "orientation": "v",
            "x": 0.01,
            "y": 0.98,
            "bgcolor": "rgba(26,29,39,0.85)",
        },
    )
    return fig
