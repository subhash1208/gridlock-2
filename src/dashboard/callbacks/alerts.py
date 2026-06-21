"""Alert polling callbacks.

Polls the :class:`~src.services.alert_service.AlertService` on each tick of
``dcc.Interval(id="alert-interval")``.  Displays up to 5 most recent alerts
as dismissible :class:`dbc.Toast` notifications stacked in the
``#alert-container`` div.
"""

import logging
from typing import Any

import pandas as pd
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, html, no_update

from src.services.alert_service import AlertService

logger = logging.getLogger(__name__)

# Maximum number of toasts to show simultaneously
_MAX_ALERTS: int = 5

# Severity thresholds for colour coding
_SEVERITY_COLORS: dict[str, str] = {
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "info": "#4F6EF7",
}


def _alert_color(severity: float) -> str:
    """Map a 0–1 severity score to a Bootstrap colour name.

    Args:
        severity: Severity score in [0.0, 1.0].

    Returns:
        Bootstrap colour name string.
    """
    if severity >= 0.75:
        return "danger"
    if severity >= 0.5:
        return "warning"
    return "info"


def _build_toast(alert: dict[str, Any], index: int) -> dbc.Toast:
    """Build a single dismissible alert toast.

    Args:
        alert: Alert dict from :meth:`AlertService.get_alerts`.
        index: Position in the stack (0 = newest, top).

    Returns:
        :class:`dbc.Toast` component.
    """
    color = _alert_color(alert["severity"])
    zone = alert.get("zone", "Unknown Zone")
    count = alert.get("count", 0)
    hour = alert.get("hour", 0)
    minute = alert.get("minute", 0)
    ts = alert.get("timestamp", "")[:16]  # trim seconds

    header_text = f"{zone} — {count} violations"
    body_text = f"Simulated window: {hour:02d}:{minute:02d}  •  Severity: {alert.get('severity', 0):.2f}"

    return dbc.Toast(
        children=[html.P(body_text, className="mb-0 small")],
        id={"type": "alert-toast", "index": index},
        header=header_text,
        icon=color,
        is_open=True,
        dismissable=True,
        duration=15_000,  # auto-dismiss after 15 s
        style={
            "position": "relative",
            "width": "320px",
            "marginBottom": "8px",
            "backgroundColor": "#1A1D27",
            "color": "#E2E8F0",
            "border": f"1px solid {_SEVERITY_COLORS.get(color, '#4F6EF7')}",
        },
    )


def register_alert_callbacks(df: pd.DataFrame) -> None:
    """Register the alert-polling callback.

    Args:
        df: Full violations DataFrame passed to :class:`AlertService`.

    Returns:
        None
    """
    alert_svc = AlertService(df)

    @callback(
        Output("alert-container", "children"),
        Input("alert-interval", "n_intervals"),
        State("sim-hour-store", "data"),
        prevent_initial_call=False,
    )
    def poll_alerts(n_intervals: int, sim_store: dict | None) -> list:
        """Fetch and render current threshold-breaching alerts.

        Uses the simulated hour when the replay is active, otherwise the
        system clock hour.

        Args:
            n_intervals: Interval tick counter.
            sim_store: Current simulation store dict from ``sim-hour-store``.

        Returns:
            List of :class:`dbc.Toast` components (up to
            :data:`_MAX_ALERTS`).
        """
        sim_data = sim_store or {"hour": 0, "active": False}
        if sim_data.get("active", False):
            hour: int | None = int(sim_data.get("hour", 0))
        else:
            hour = None  # AlertService will use datetime.now()

        try:
            alerts = alert_svc.get_alerts(hour=hour)
        except Exception:
            logger.exception("Alert polling failed at interval %d", n_intervals)
            return []

        if not alerts:
            return []

        toasts = [
            _build_toast(alert, i)
            for i, alert in enumerate(alerts[:_MAX_ALERTS])
        ]

        logger.debug("Alert poll: %d alerts displayed (tick=%d)", len(toasts), n_intervals)
        return toasts
