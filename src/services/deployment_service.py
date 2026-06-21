"""Officer deployment recommendations and patrol scheduling.

Ranks zones by a composite priority score derived from the Congestion Impact
Score (CIS), peak violation times, and expected violation reduction on
deploying traffic officers.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.constants import CONFIG_DIR, DAYS_OF_WEEK, RUSH_HOURS
from src.services.scoring_service import ScoringService

logger = logging.getLogger(__name__)

_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"

_SHIFTS: list[dict[str, str]] = [
    {"name": "Morning",   "start": "06:00", "end": "14:00"},
    {"name": "Afternoon", "start": "14:00", "end": "22:00"},
    {"name": "Night",     "start": "22:00", "end": "06:00"},
]


def _load_deployment_cfg() -> dict[str, Any]:
    """Load deployment configuration from ``config/settings.yaml``.

    Returns:
        Dictionary with deployment parameters.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
        return settings.get("deployment", {})
    return {}


class DeploymentService:
    """Officer deployment recommender for parking congestion mitigation.

    Uses CIS scores from :class:`~src.services.scoring_service.ScoringService`
    combined with peak-hour and day-of-week analysis to produce prioritised
    deployment recommendations and a 7-day patrol schedule.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._cfg = _load_deployment_cfg()
        self._scorer = ScoringService(df)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def compute_recommendations(self, top_n: int | None = None) -> list[dict[str, Any]]:
        """Rank the top-N zones by deployment priority.

        Priority score::

            priority = 0.60 × cis
                     + 0.25 × (recency / 2)   (last-month count / monthly mean, [0, 2] → [0, 1])
                     + 0.15 × weekend_frac

        ``peak_hour_frac`` is intentionally excluded — it is already
        incorporated into the CIS score (0.30 × peak_hour_fraction weight),
        so including it again would double-count its contribution.

        ``recency`` is the ratio of last month's violation count to the
        historical monthly mean for that zone.  Values > 1 indicate a
        worsening zone; < 1 an improving one.  Clipped to ``[0, 2]`` before
        normalisation (÷ 2) so the contribution stays within ``[0, 1]``.

        Expected violation reduction is estimated at 30 % with officer
        deployment (empirical parking enforcement literature).

        Args:
            top_n: Number of zones to include.  Defaults to
                ``deployment.top_n_zones`` in settings (default 5).

        Returns:
            List of recommendation dicts, sorted by priority_score descending.

        Schema (per dict):
            zone_name (str): Police station name.
            deploy_time (str): Recommended deployment time window (HH:MM–HH:MM).
            expected_violations (int): Projected count without intervention.
            expected_reduction (int): Estimated violations avoided.
            priority_score (float): Composite priority [0, 1].
            officer_count (int): Recommended number of officers.
            cis (float): Congestion Impact Score.
        """
        n = top_n if top_n is not None else self._cfg.get("top_n_zones", 5)
        officers_base: int = self._cfg.get("officers_per_zone_base", 2)

        scored = self._scorer.compute_cis()

        # Weekend fraction per zone
        weekend_frac = (
            self._df[self._df["is_weekend"]]
            .groupby("police_station")["id"].count()
            / self._df.groupby("police_station")["id"].count()
        ).rename("weekend_frac").reset_index()

        scored = scored.merge(weekend_frac, on="police_station", how="left")
        scored["weekend_frac"] = scored["weekend_frac"].fillna(0.0)

        # Recency: last month's violation count / historical monthly mean.
        # Ratio > 1 → zone trending worse; < 1 → improving.
        # Clipped to [0, 2] to prevent extreme outliers.
        last_month = self._df["created_datetime"].dt.to_period("M").max()
        last_month_df = self._df[
            self._df["created_datetime"].dt.to_period("M") == last_month
        ]
        recent_counts = (
            last_month_df.groupby("police_station")["id"].count().rename("recent_count")
        )
        total_months = self._df["created_datetime"].dt.to_period("M").nunique()
        monthly_mean = (
            self._df.groupby("police_station")["id"].count() / total_months
        ).rename("monthly_mean")

        recency_df = pd.DataFrame({
            "recent_count": recent_counts,
            "monthly_mean": monthly_mean,
        })
        recency_df["recency"] = (
            recency_df["recent_count"] / recency_df["monthly_mean"].clip(lower=1)
        ).clip(0, 2)

        scored = scored.merge(
            recency_df[["recency"]],
            left_on="police_station",
            right_index=True,
            how="left",
        )
        scored["recency"] = scored["recency"].fillna(1.0)

        scored["priority_score"] = (
            0.6 * scored["cis"]
            + 0.25 * scored["recency"] / 2.0  # normalize [0, 2] → [0, 1]
            + 0.15 * scored["weekend_frac"]
        ).clip(0.0, 1.0).round(4)

        top = scored.nlargest(n, "priority_score")

        results: list[dict[str, Any]] = []
        for _, row in top.iterrows():
            deploy_time = _recommend_deploy_window(
                self._df, str(row["police_station"])
            )
            expected = int(row["violation_count"])
            reduction = int(expected * 0.30)

            # Scale officers: base + 1 extra per 0.2 CIS above 0.4
            cis_val = float(row["cis"])
            extra = max(0, int((cis_val - 0.4) / 0.2))
            officer_count = officers_base + extra

            results.append({
                "zone_name": str(row["police_station"]),
                "deploy_time": deploy_time,
                "expected_violations": expected,
                "expected_reduction": reduction,
                "priority_score": round(float(row["priority_score"]), 4),
                "officer_count": officer_count,
                "cis": round(cis_val, 4),
            })

        logger.info("Deployment recommendations built for %d zones", len(results))
        return results

    def get_patrol_schedule(self, top_n: int | None = None) -> pd.DataFrame:
        """Generate a 7-day × 3-shift patrol schedule for the top zones.

        Each cell in the schedule contains the recommended number of officers
        for that zone/day/shift combination.  Zones are selected by the same
        ranking used in :meth:`compute_recommendations`.

        Args:
            top_n: Number of top zones to schedule.

        Returns:
            DataFrame with a MultiIndex (zone, shift) and day-of-week columns.

        Schema:
            index level 0 — zone_name (str): Police station.
            index level 1 — shift (str): Morning / Afternoon / Night.
            columns (str): Day of week (Monday … Sunday).
            values (int): Recommended officer count for that cell.
        """
        recs = self.compute_recommendations(top_n=top_n)
        if not recs:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for rec in recs:
            zone = rec["zone_name"]
            zone_df = self._df[self._df["police_station"] == zone]

            for shift in _SHIFTS:
                shift_start_h = int(shift["start"].split(":")[0])
                shift_end_h = int(shift["end"].split(":")[0])

                # Handle night shift wrap-around
                if shift_end_h < shift_start_h:
                    shift_hours = set(range(shift_start_h, 24)) | set(range(0, shift_end_h))
                else:
                    shift_hours = set(range(shift_start_h, shift_end_h))

                for day in DAYS_OF_WEEK:
                    day_shift_df = zone_df[
                        (zone_df["day_of_week"] == day)
                        & (zone_df["hour"].isin(shift_hours))
                    ]
                    count = len(day_shift_df)

                    # Scale officers: 1 per 50 violations, minimum 1
                    officers = max(1, min(rec["officer_count"], count // 50 + 1))

                    rows.append({
                        "zone_name": zone,
                        "shift": shift["name"],
                        "day": day,
                        "officers": officers,
                    })

        schedule = (
            pd.DataFrame(rows)
            .pivot_table(
                index=["zone_name", "shift"],
                columns="day",
                values="officers",
                aggfunc="first",
                fill_value=0,
            )
        )
        # Reorder columns to Monday–Sunday
        ordered = [d for d in DAYS_OF_WEEK if d in schedule.columns]
        schedule = schedule[ordered]
        return schedule


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _recommend_deploy_window(df: pd.DataFrame, zone: str) -> str:
    """Return the peak 2-hour deployment window for *zone*.

    Args:
        df: Full violations DataFrame.
        zone: Police station name.

    Returns:
        Time window string, e.g. ``"07:00–09:00"``.
    """
    zone_df = df[df["police_station"] == zone]
    if zone_df.empty:
        return "07:00–09:00"

    peak_hour = int(zone_df.groupby("hour")["id"].count().idxmax())
    end_hour = (peak_hour + 2) % 24
    return f"{peak_hour:02d}:00–{end_hour:02d}:00"
