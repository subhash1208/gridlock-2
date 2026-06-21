"""Reusable Plotly chart builders for the dashboard.

Every function accepts pre-processed data (aggregated DataFrames or Series)
and returns a :class:`plotly.graph_objects.Figure`.  All charts use the
``"bti_dark"`` template registered in :mod:`src.dashboard.theme.plotly_template`.

No raw 298 K rows are ever passed directly to these functions.
"""

import logging
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.dashboard.theme.constants import (
    BTI_ACCENT,
    BTI_BG,
    BTI_DANGER,
    BTI_PALETTE,
    BTI_SUCCESS,
    BTI_WARNING,
)
from src.utils.constants import DAYS_OF_WEEK

logger = logging.getLogger(__name__)

# Combine plotly_dark trace defaults with our layout overrides
_TEMPLATE: str = "plotly_dark+bti_dark"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _empty_fig(message: str = "No data to display") -> go.Figure:
    """Return a blank figure with a centred 'no data' annotation.

    Args:
        message: Annotation text.

    Returns:
        Plotly :class:`go.Figure`.
    """
    fig = go.Figure()
    fig.update_layout(
        template=_TEMPLATE,
        height=300,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[{
            "text": message,
            "x": 0.5, "y": 0.5,
            "xref": "paper", "yref": "paper",
            "showarrow": False,
            "font": {"size": 14, "color": "#94A3B8"},
        }],
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
    )
    return fig


# ---------------------------------------------------------------------------
# Temporal charts
# ---------------------------------------------------------------------------

def build_heatmap(heatmap_df: pd.DataFrame) -> go.Figure:
    """Build a 24 × 7 hour-of-day × day-of-week violation heatmap.

    Args:
        heatmap_df: Pivot DataFrame from
            :meth:`~src.services.temporal_service.TemporalService.compute_heatmap`.
            Shape: (24, 7), index = hour 0-23, columns = day names Mon-Sun.

    Returns:
        Plotly :class:`go.Figure` using :func:`px.imshow`.
    """
    if heatmap_df.empty:
        return _empty_fig("No temporal data available")

    # Re-order columns Mon → Sun, keeping whatever columns exist
    ordered_cols = [d for d in DAYS_OF_WEEK if d in heatmap_df.columns]
    plot_df = heatmap_df[ordered_cols]

    # Short column names for display
    col_labels = [c[:3] for c in ordered_cols]

    fig = px.imshow(
        plot_df.values,
        x=col_labels,
        y=[str(h) for h in plot_df.index],
        color_continuous_scale=[
            [0.0, BTI_BG],
            [0.3, BTI_ACCENT],
            [0.7, BTI_WARNING],
            [1.0, BTI_DANGER],
        ],
        aspect="auto",
        template=_TEMPLATE,
        title="Violations by Hour × Day of Week",
        labels={"x": "Day", "y": "Hour", "color": "Count"},
    )
    fig.update_layout(
        height=340,
        margin={"l": 50, "r": 10, "t": 40, "b": 30},
        coloraxis_colorbar={"title": "Count", "len": 0.8},
        xaxis={"side": "bottom", "tickfont": {"size": 11}},
        yaxis={"autorange": "reversed", "tickfont": {"size": 10}},
    )
    return fig


def build_trend_chart(trend_series: pd.Series) -> go.Figure:
    """Build a daily violation count line chart.

    Args:
        trend_series: :class:`pd.Series` returned by
            :meth:`~src.services.temporal_service.TemporalService.compute_daily_trend`.
            Index: datetime, values: int.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if trend_series.empty:
        return _empty_fig("No trend data available")

    trend_df = trend_series.reset_index()
    trend_df.columns = ["date", "violations"]

    fig = px.line(
        trend_df,
        x="date",
        y="violations",
        template=_TEMPLATE,
        title="Daily Violation Trend",
        labels={"date": "Date", "violations": "Violations"},
        color_discrete_sequence=[BTI_ACCENT],
    )
    fig.update_traces(line={"width": 2}, hovertemplate="%{x|%d %b %Y}<br>Violations: %{y:,}<extra></extra>")
    fig.update_layout(
        height=280,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        hovermode="x unified",
    )
    return fig


def build_peak_hours_chart(peak_hours_df: pd.DataFrame) -> go.Figure:
    """Build a top-5 peak hours bar chart.

    Args:
        peak_hours_df: DataFrame with columns ``hour`` and ``violation_count``
            from :meth:`~src.services.temporal_service.TemporalService.get_peak_hours`.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if peak_hours_df.empty:
        return _empty_fig("No peak hour data available")

    df = peak_hours_df.copy()
    df["hour_label"] = df["hour"].apply(_fmt_hour)
    df = df.sort_values("violation_count", ascending=True)

    fig = px.bar(
        df,
        x="violation_count",
        y="hour_label",
        orientation="h",
        template=_TEMPLATE,
        title="Top Peak Hours",
        labels={"violation_count": "Violations", "hour_label": "Hour"},
        color="violation_count",
        color_continuous_scale=[[0.0, BTI_ACCENT], [1.0, BTI_DANGER]],
    )
    fig.update_layout(
        height=240,
        margin={"l": 60, "r": 10, "t": 40, "b": 10},
        coloraxis_showscale=False,
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Violation analysis charts
# ---------------------------------------------------------------------------

def build_type_breakdown(df: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of the top-10 violation types.

    Args:
        df: Filtered violations DataFrame with a ``violation_type_list``
            column containing ``list[str]`` values.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if df.empty or "violation_type_list" not in df.columns:
        return _empty_fig("No violation type data available")

    all_vtypes: list[str] = []
    for vlist in df["violation_type_list"]:
        if isinstance(vlist, list):
            all_vtypes.extend(v for v in vlist if v)

    if not all_vtypes:
        return _empty_fig("No violation type data available")

    counts = Counter(all_vtypes)
    top10 = pd.DataFrame(counts.most_common(10), columns=["violation_type", "count"])
    top10 = top10.sort_values("count", ascending=True)

    fig = px.bar(
        top10,
        x="count",
        y="violation_type",
        orientation="h",
        template=_TEMPLATE,
        title="Top 10 Violation Types",
        labels={"count": "Violations", "violation_type": "Type"},
        color="count",
        color_continuous_scale=[[0.0, BTI_ACCENT], [1.0, BTI_DANGER]],
    )
    fig.update_layout(
        height=360,
        margin={"l": 160, "r": 10, "t": 40, "b": 10},
        coloraxis_showscale=False,
        showlegend=False,
    )
    return fig


def build_vehicle_chart(df: pd.DataFrame) -> go.Figure:
    """Build a donut chart of vehicle type distribution.

    Args:
        df: Filtered violations DataFrame with a ``vehicle_type`` column.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if df.empty or "vehicle_type" not in df.columns:
        return _empty_fig("No vehicle type data available")

    counts = df["vehicle_type"].value_counts().head(8)
    if counts.empty:
        return _empty_fig("No vehicle type data available")

    fig = px.pie(
        values=counts.values,
        names=counts.index.tolist(),
        hole=0.5,
        template=_TEMPLATE,
        title="Violations by Vehicle Type",
        color_discrete_sequence=BTI_PALETTE,
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent+label",
        hovertemplate="%{label}<br>Count: %{value:,}<br>%{percent}<extra></extra>",
    )
    fig.update_layout(
        height=320,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        showlegend=False,
    )
    return fig


def build_zone_comparison(zone_scores_df: pd.DataFrame) -> go.Figure:
    """Build a CIS-ranked zone comparison bar chart.

    Args:
        zone_scores_df: DataFrame from
            :meth:`~src.services.scoring_service.ScoringService.get_top_zones`
            with columns ``police_station`` and ``cis``.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if zone_scores_df.empty:
        return _empty_fig("No zone scoring data available")

    df = zone_scores_df.copy().head(10)
    df = df.sort_values("cis", ascending=True)

    fig = px.bar(
        df,
        x="cis",
        y="police_station",
        orientation="h",
        template=_TEMPLATE,
        title="Congestion Impact Score by Zone",
        labels={"cis": "CIS Score", "police_station": "Zone"},
        color="cis",
        color_continuous_scale=[[0.0, BTI_ACCENT], [1.0, BTI_DANGER]],
        hover_data={"violation_count": True, "cis": ":.3f"},
    )
    fig.update_layout(
        height=360,
        margin={"l": 120, "r": 10, "t": 40, "b": 10},
        coloraxis_showscale=False,
        showlegend=False,
    )
    return fig


def build_forecast_chart(
    forecast_df: pd.DataFrame,
    history_series: pd.Series,
    zone: str,
) -> go.Figure:
    """Build a forecast chart with historical trend and confidence band.

    Args:
        forecast_df: DataFrame from
            :meth:`~src.services.forecast_service.ForecastService.forecast_zone`
            with columns ``week_start``, ``forecast``, ``lower_95``,
            ``upper_95``.
        history_series: Daily or weekly historical counts to display behind
            the forecast (any pd.Series with a DatetimeIndex).
        zone: Zone name for the chart title.

    Returns:
        Plotly :class:`go.Figure`.
    """
    if forecast_df.empty:
        return _empty_fig(f"No forecast data for zone: {zone}")

    fig = go.Figure()

    # Historical weekly counts
    if not history_series.empty:
        weekly_hist = history_series.resample("W-MON").sum()
        fig.add_trace(go.Scatter(
            x=weekly_hist.index,
            y=weekly_hist.values,
            mode="lines",
            name="Historical",
            line={"color": BTI_ACCENT, "width": 2},
            hovertemplate="%{x|%d %b %Y}<br>Violations: %{y:,}<extra></extra>",
        ))

    # Confidence band (filled area)
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["week_start"], forecast_df["week_start"].iloc[::-1]]),
        y=pd.concat([forecast_df["upper_95"], forecast_df["lower_95"].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(79,110,247,0.15)",
        line={"color": "rgba(0,0,0,0)"},
        showlegend=True,
        name="95% CI",
        hoverinfo="skip",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df["week_start"],
        y=forecast_df["forecast"],
        mode="lines+markers",
        name="Forecast",
        line={"color": BTI_WARNING, "width": 2, "dash": "dash"},
        marker={"size": 6, "color": BTI_WARNING},
        hovertemplate="%{x|%d %b %Y}<br>Forecast: %{y:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        template=_TEMPLATE,
        title=f"Weekly Violation Forecast — {zone}",
        height=320,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
        xaxis={"title": "Week"},
        yaxis={"title": "Violations"},
    )
    return fig


# ---------------------------------------------------------------------------
# Private utilities
# ---------------------------------------------------------------------------

def _fmt_hour(h: int) -> str:
    """Convert 0-23 integer to ``"10 AM"`` style label.

    Args:
        h: Hour of day [0, 23].

    Returns:
        Formatted hour string.
    """
    if h == 0:
        return "12 AM"
    if h < 12:
        return f"{h} AM"
    if h == 12:
        return "12 PM"
    return f"{h - 12} PM"
