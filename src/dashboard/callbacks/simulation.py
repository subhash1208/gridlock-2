"""Time simulation replay callbacks.

Manages the hourly replay simulation:
- Play/pause/stop buttons toggle the simulation interval.
- Each interval tick increments the simulated hour (wraps 0–23).
- The current hour is displayed as a text counter with a progress bar.
- The simulated hour is stored in ``dcc.Store(id="sim-hour-store")``.
"""

import logging

import pandas as pd
from dash import Input, Output, State, callback, ctx, no_update

logger = logging.getLogger(__name__)


def register_simulation_callbacks(df: pd.DataFrame) -> None:
    """Register play/pause/stop and interval-tick callbacks.

    Args:
        df: Full violations DataFrame (currently unused; reserved for
            future per-hour filtering hooks).

    Returns:
        None
    """

    # ------------------------------------------------------------------
    # 1. Play → enable interval; Pause → disable; Stop → disable + reset
    # ------------------------------------------------------------------

    @callback(
        Output("simulation-interval", "disabled"),
        Output("sim-hour-store", "data"),
        Input("sim-play-btn", "n_clicks"),
        Input("sim-pause-btn", "n_clicks"),
        Input("sim-stop-btn", "n_clicks"),
        State("sim-hour-store", "data"),
        prevent_initial_call=True,
    )
    def control_simulation(
        play: int | None,
        pause: int | None,
        stop: int | None,
        store_data: dict,
    ) -> tuple[bool, dict]:
        """Enable/disable the simulation interval and reset hour on stop.

        Args:
            play: Play button click count.
            pause: Pause button click count.
            stop: Stop button click count.
            store_data: Current ``sim-hour-store`` dict with ``hour`` and
                ``active`` keys.

        Returns:
            Tuple of (interval_disabled, updated_store_dict).
        """
        trigger_id = ctx.triggered_id if ctx.triggered_id else ""

        current_data = store_data or {"hour": 0, "active": False}

        if "sim-play-btn" in trigger_id:
            logger.debug("Simulation: play pressed")
            return False, {**current_data, "active": True}
        if "sim-pause-btn" in trigger_id:
            logger.debug("Simulation: pause pressed")
            return True, {**current_data, "active": False}
        if "sim-stop-btn" in trigger_id:
            logger.debug("Simulation: stop pressed")
            return True, {"hour": 0, "active": False}

        return no_update, no_update

    # ------------------------------------------------------------------
    # 2. Interval tick → increment hour (wraps at 23)
    # ------------------------------------------------------------------

    @callback(
        Output("sim-hour-store", "data", allow_duplicate=True),
        Input("simulation-interval", "n_intervals"),
        State("sim-hour-store", "data"),
        prevent_initial_call=True,
    )
    def tick_simulation_hour(
        n_intervals: int,
        store_data: dict,
    ) -> dict:
        """Advance the simulated hour by one on each interval tick.

        Args:
            n_intervals: Current interval tick count from Dash.
            store_data: Current store dict.

        Returns:
            Updated store dict with incremented hour.
        """
        data = store_data or {"hour": 0, "active": True}
        if not data.get("active", True):
            return no_update

        new_hour = (data.get("hour", 0) + 1) % 24
        logger.debug("Simulation tick: hour → %d", new_hour)
        return {"hour": new_hour, "active": True}

    # ------------------------------------------------------------------
    # 3. Hour store → update display and progress bar
    # ------------------------------------------------------------------

    @callback(
        Output("sim-hour-display", "children"),
        Output("sim-progress-bar", "value"),
        Input("sim-hour-store", "data"),
        prevent_initial_call=False,
    )
    def update_sim_display(store_data: dict) -> tuple[str, int]:
        """Render the current simulated hour and progress bar fill.

        Args:
            store_data: Current ``sim-hour-store`` dict.

        Returns:
            Tuple of (hour_label_str, progress_percent_int).
        """
        data = store_data or {"hour": 0, "active": False}
        hour: int = data.get("hour", 0)

        # AM/PM label
        if hour == 0:
            label = "12 AM"
        elif hour < 12:
            label = f"{hour} AM"
        elif hour == 12:
            label = "12 PM"
        else:
            label = f"{hour - 12} PM"

        progress = int((hour / 23) * 100)
        return label, progress
