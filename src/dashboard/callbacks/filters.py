"""Cross-filter management callbacks.

Sidebar inputs write to ``dcc.Store(id="filter-store")``.  Every chart/map
callback reads exclusively from that store — never from individual sidebar
inputs directly.  This single-source-of-truth pattern keeps callbacks
decoupled and prevents circular dependency chains.
"""

import json
import logging
from typing import Any

import pandas as pd
from dash import Input, Output, State, callback, no_update

logger = logging.getLogger(__name__)


def register_filter_callbacks(df: pd.DataFrame) -> None:
    """Register sidebar → filter-store callbacks against the global Dash app.

    Called once from :mod:`src.dashboard.callbacks.__init__` at startup.

    Args:
        df: Full violations DataFrame (used for sidebar stats computation).

    Returns:
        None
    """

    # ------------------------------------------------------------------
    # 1. Build filter-store from sidebar inputs
    # ------------------------------------------------------------------

    @callback(
        Output("filter-store", "data"),
        Input("date-range-picker", "start_date"),
        Input("date-range-picker", "end_date"),
        Input("violation-type-dropdown", "value"),
        Input("zone-dropdown", "value"),
        Input("hour-range-slider", "value"),
        prevent_initial_call=False,
    )
    def update_filter_store(
        start_date: str | None,
        end_date: str | None,
        violation_types: list[str] | None,
        zone: str | None,
        hour_range: list[int] | None,
    ) -> str:
        """Merge sidebar control values into the filter-store JSON blob.

        Args:
            start_date: ISO date string from the date picker start.
            end_date: ISO date string from the date picker end.
            violation_types: List of selected violation type strings, or None.
            zone: Selected police station name, or None.
            hour_range: Two-element list [min_hour, max_hour] from slider.

        Returns:
            JSON string stored in ``dcc.Store``.
        """
        payload: dict[str, Any] = {
            "start_date": start_date,
            "end_date": end_date,
            "violation_types": violation_types or [],
            "zone": zone,
            "hour_range": hour_range if hour_range else [0, 23],
        }
        logger.debug("Filter store updated: %s", payload)
        return json.dumps(payload)

    # ------------------------------------------------------------------
    # 2. Reset all filters on button click
    # ------------------------------------------------------------------

    @callback(
        Output("date-range-picker", "start_date"),
        Output("date-range-picker", "end_date"),
        Output("violation-type-dropdown", "value"),
        Output("zone-dropdown", "value"),
        Output("hour-range-slider", "value"),
        Input("reset-filters-btn", "n_clicks"),
        State("date-range-picker", "min_date_allowed"),
        State("date-range-picker", "max_date_allowed"),
        prevent_initial_call=True,
    )
    def reset_filters(
        n_clicks: int | None,
        min_date: str | None,
        max_date: str | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Reset all filter controls to their default (all-data) state.

        Args:
            n_clicks: Button click count (triggers the callback).
            min_date: Earliest allowed date from the picker.
            max_date: Latest allowed date from the picker.

        Returns:
            Tuple of reset values for each filter control.
        """
        if not n_clicks:
            return no_update, no_update, no_update, no_update, no_update
        logger.info("Filters reset triggered (n_clicks=%s)", n_clicks)
        return min_date, max_date, None, None, [0, 23]

    # ------------------------------------------------------------------
    # 3. Sidebar stats summary (record count after filter)
    # ------------------------------------------------------------------

    @callback(
        Output("sidebar-stats", "children"),
        Input("filter-store", "data"),
        prevent_initial_call=False,
    )
    def update_sidebar_stats(filter_json: str | None) -> list:
        """Show how many records match the current filters.

        Args:
            filter_json: JSON string from the filter store.

        Returns:
            List of Dash components displaying the record count.
        """
        from dash import html

        filtered = apply_filters(df, filter_json)
        n = len(filtered)
        total = len(df)
        pct = (n / total * 100) if total > 0 else 0.0

        return [
            html.P(
                f"{n:,} of {total:,} violations",
                className="stats-count",
                style={"fontSize": "0.75rem", "color": "#94A3B8", "marginBottom": "2px"},
            ),
            html.P(
                f"({pct:.1f}% of dataset)",
                style={"fontSize": "0.7rem", "color": "#64748B", "margin": 0},
            ),
        ]


# ---------------------------------------------------------------------------
# Shared filter-application helper (imported by all other callbacks)
# ---------------------------------------------------------------------------

def apply_filters(df: pd.DataFrame, filter_json: str | None) -> pd.DataFrame:
    """Apply the filter-store state to a violations DataFrame.

    This function is the single canonical implementation used by ALL
    chart/map callbacks.  Import it instead of duplicating filter logic.

    Args:
        df: Full violations DataFrame.
        filter_json: JSON string from ``dcc.Store(id="filter-store")``.
            May be ``None`` on initial load — returns full DataFrame in that
            case.

    Returns:
        Filtered DataFrame (never modifies the original).
    """
    if not filter_json:
        return df

    try:
        filters: dict[str, Any] = json.loads(filter_json)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Could not parse filter JSON — returning full dataset")
        return df

    result = df

    # --- Date range ---
    start_date: str | None = filters.get("start_date")
    end_date: str | None = filters.get("end_date")
    if start_date and "created_datetime" in result.columns:
        try:
            result = result[result["created_datetime"].dt.date >= pd.Timestamp(start_date).date()]
        except Exception:
            logger.warning("Date filter (start) failed — skipping")
    if end_date and "created_datetime" in result.columns:
        try:
            result = result[result["created_datetime"].dt.date <= pd.Timestamp(end_date).date()]
        except Exception:
            logger.warning("Date filter (end) failed — skipping")

    # --- Zone ---
    zone: str | None = filters.get("zone")
    if zone and "police_station" in result.columns:
        result = result[result["police_station"] == zone]

    # --- Hour range ---
    hour_range: list[int] | None = filters.get("hour_range")
    if hour_range and len(hour_range) == 2 and "hour" in result.columns:
        h_min, h_max = int(hour_range[0]), int(hour_range[1])
        if not (h_min == 0 and h_max == 23):
            result = result[result["hour"].between(h_min, h_max)]

    # --- Violation types ---
    violation_types: list[str] = filters.get("violation_types") or []
    if violation_types and "violation_type_list" in result.columns:
        # Keep rows where at least one selected type is in the violation_type_list.
        # This O(n) Python-level loop is intentional: by this point `result` is
        # already filtered by date/zone/hour (typically <50K rows), so the cost is
        # acceptable for an interactive dashboard.  A fully vectorised path would
        # require exploding the list column first (also O(n) and adds memory
        # overhead), so the lambda approach is the pragmatic choice here.
        mask = result["violation_type_list"].apply(
            lambda vlist: bool(isinstance(vlist, list) and set(vlist) & set(violation_types))
        )
        result = result[mask]

    logger.debug("apply_filters → %d rows (from %d)", len(result), len(df))
    return result
