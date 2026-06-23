"""Repeat offender analysis service.

Delegates to pure functions in :mod:`src.ml.offenders`.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.core.types import OffenderProfile, OffenderReport
from src.ml.offenders import (
    DEFAULT_MIN_VIOLATIONS,
    classify_pattern,
    compute_offender_stats,
    identify_repeat_offenders,
)

logger = logging.getLogger(__name__)


class OffenderService:
    """Repeat offender detection and classification for Bengaluru violations.

    Pre-computes repeat offender list at initialization.

    Args:
        df: Processed violations DataFrame from
            :func:`src.data.loader.get_violations_df`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._total_violations = len(df)
        # Precompute at startup — static historical data
        self._cached_result = self._compute_top_offenders(
            min_violations=DEFAULT_MIN_VIOLATIONS, top_n=20,
        )
        logger.info(
            "OffenderService precomputed — %d offenders cached",
            len(self._cached_result.top_offenders),
        )

    def get_top_offenders(
        self,
        min_violations: int = DEFAULT_MIN_VIOLATIONS,
        top_n: int = 20,
    ) -> OffenderReport:
        """Return precomputed top repeat offenders.

        Results are computed once at initialization from static historical data.
        Serves from cache for default min_violations (slices to requested top_n).

        Args:
            min_violations: Minimum violations to qualify.
            top_n: Number of top offenders to return.

        Returns:
            Dict with summary stats and top_offenders list.
        """
        # Serve from cache for default params — just slice if top_n differs
        if min_violations == DEFAULT_MIN_VIOLATIONS:
            if top_n >= 20:
                return self._cached_result
            # Slice the cached list to requested top_n
            return OffenderReport(
                summary=self._cached_result.summary,
                top_offenders=self._cached_result.top_offenders[:top_n],
            )
        return self._compute_top_offenders(min_violations, top_n)

    def _compute_top_offenders(
        self,
        min_violations: int = DEFAULT_MIN_VIOLATIONS,
        top_n: int = 20,
    ) -> OffenderReport:
        """Identify and return top repeat offenders.

        Args:
            min_violations: Minimum violations to qualify.
            top_n: Number of top offenders to return.

        Returns:
            Dict with summary stats and top_offenders list.
        """
        offenders = identify_repeat_offenders(self._df, min_violations=min_violations)

        # Classify patterns
        offender_list: list[dict[str, Any]] = []
        for _, row in offenders.head(top_n).iterrows():
            pattern = classify_pattern(row["zones"], row["coords"])
            offender_list.append({
                "vehicle_id": str(row["vehicle_id"]),
                "violation_count": int(row["violation_count"]),
                "zones": row["zones"],
                "pattern": pattern,
                "primary_zone": str(row["primary_zone"]),
            })

        summary = compute_offender_stats(offenders, self._total_violations)

        logger.info(
            "Offender analysis — %d repeat offenders, returning top %d",
            len(offenders), min(top_n, len(offenders)),
        )

        return OffenderReport(
            summary=summary,
            top_offenders=[OffenderProfile(**o) for o in offender_list],
        )
