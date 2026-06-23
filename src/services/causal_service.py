"""Causal enforcement effectiveness service.

Delegates to pure functions in :mod:`src.ml.causal`.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.core.types import CausalAnalysisResult, CausalEffect
from src.ml.causal import (
    detect_enforcement_events,
    difference_in_differences,
    find_control_zone,
)

logger = logging.getLogger(__name__)


class CausalService:
    """Causal enforcement effectiveness analyzer via Difference-in-Differences.

    Pre-computes weekly violation counts at initialization for fast queries.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        try:
            self._weekly_counts = self._build_weekly_counts(df)
            logger.info("CausalService initialized — %d zone-week rows", len(self._weekly_counts))
            # Precompute results at startup — this is static historical data
            self._cached_result = self._compute_effectiveness()
            logger.info("CausalService precomputed — %d events cached", len(self._cached_result.enforcement_events))
        except Exception:
            logger.exception("CausalService init failed")
            self._weekly_counts = pd.DataFrame()
            self._cached_result = CausalAnalysisResult(enforcement_events=[])

    def _build_weekly_counts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate violations into weekly counts per zone.

        Args:
            df: Violations DataFrame with created_datetime and police_station.

        Returns:
            DataFrame [zone, week_number, violation_count].
        """
        df_work = df.copy()
        df_work["week"] = pd.to_datetime(df_work["created_datetime"]).dt.isocalendar().week.astype(int)

        weekly = (
            df_work.groupby(["police_station", "week"])["id"]
            .count()
            .reset_index(name="violation_count")
            .rename(columns={"police_station": "zone", "week": "week_number"})
        )
        return weekly

    def get_effectiveness(self) -> CausalAnalysisResult:
        """Return precomputed enforcement effectiveness analysis.

        Results are computed once at initialization from static historical data.

        Returns:
            Dict with enforcement_events list.
        """
        return self._cached_result

    def _compute_effectiveness(self) -> CausalAnalysisResult:
        """Detect enforcement events and compute causal effects via DiD.

        Returns:
            Dict with enforcement_events list, each containing zone,
            intervention_week, effect_pct, p_value, confidence, control_zone,
            and interpretation.
        """
        if self._weekly_counts.empty:
            return CausalAnalysisResult(enforcement_events=[])

        events = detect_enforcement_events(self._weekly_counts)

        results: list[dict[str, Any]] = []
        for event in events[:10]:  # Limit to top 10 events
            zone = event.zone
            week = event.intervention_week

            control = find_control_zone(zone, week, self._weekly_counts)
            if control is None:
                results.append({
                    "zone": zone,
                    "intervention_week": week,
                    "effect_pct": round(-event.drop_pct * 100, 1),
                    "p_value": None,
                    "confidence": "LOW",
                    "control_zone": None,
                    "interpretation": f"Violations in {zone} dropped {event.drop_pct*100:.0f}% "
                                     f"in week {week} but no suitable control zone found for causal validation.",
                })
                continue

            # Run DiD
            treat_series = (
                self._weekly_counts[self._weekly_counts["zone"] == zone]
                .sort_values("week_number")["violation_count"]
                .reset_index(drop=True)
            )
            ctrl_series = (
                self._weekly_counts[self._weekly_counts["zone"] == control]
                .sort_values("week_number")["violation_count"]
                .reset_index(drop=True)
            )

            # Find intervention index within the series
            zone_weeks = (
                self._weekly_counts[self._weekly_counts["zone"] == zone]
                .sort_values("week_number")["week_number"]
                .reset_index(drop=True)
            )
            intervention_idx = int((zone_weeks == week).idxmax()) if week in zone_weeks.values else len(zone_weeks) // 2

            try:
                did_result = difference_in_differences(treat_series, ctrl_series, intervention_idx)
                interpretation = (
                    f"Enforcement in {zone} (week {week}) caused a "
                    f"{abs(did_result.effect_pct):.1f}% {'reduction' if did_result.effect_pct < 0 else 'increase'} "
                    f"in violations (confidence: {did_result.confidence}, control: {control})."
                )
                results.append({
                    "zone": zone,
                    "intervention_week": week,
                    "effect_pct": did_result.effect_pct,
                    "p_value": did_result.p_value,
                    "confidence": did_result.confidence,
                    "control_zone": control,
                    "interpretation": interpretation,
                })
            except (ValueError, Exception) as exc:
                logger.warning("DiD failed for %s week %d: %s", zone, week, exc)
                results.append({
                    "zone": zone,
                    "intervention_week": week,
                    "effect_pct": round(-event["drop_pct"] * 100, 1),
                    "p_value": None,
                    "confidence": "LOW",
                    "control_zone": control,
                    "interpretation": f"DiD analysis failed for {zone} — observational drop only.",
                })

        logger.info("Causal analysis complete — %d events analyzed", len(results))
        return CausalAnalysisResult(enforcement_events=[CausalEffect(**r) for r in results])
