"""Causal enforcement effectiveness analysis via Difference-in-Differences.

Pure functions — no I/O, no side effects.  All parameters are explicit
arguments; no config reads happen here.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants (overridable at call-site)
# ---------------------------------------------------------------------------
DROP_THRESHOLD: float = 0.30  # 30% weekly drop = candidate enforcement event
MIN_PRE_WEEKS: int = 4  # Minimum weeks before intervention for DiD
CONTROL_DROP_THRESHOLD: float = 0.20  # Control zone must not drop >20% at intervention week


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def detect_enforcement_events(
    weekly_counts: pd.DataFrame,
    drop_threshold: float = DROP_THRESHOLD,
) -> list[dict]:
    """Find weeks where a zone dropped >drop_threshold vs rolling 4-week mean.

    For each zone, iterates over all weeks (starting from index MIN_PRE_WEEKS)
    and flags any week where the count drops more than ``drop_threshold``
    relative to the rolling mean of the preceding 4 weeks.

    Args:
        weekly_counts: DataFrame with columns
            [zone (str), week_number (int), violation_count (int)].
            ``week_number`` should be a monotonically increasing integer
            (e.g. 1, 2, … N across the dataset window).
        drop_threshold: Minimum fractional drop to flag as an enforcement
            event.  Default is 0.30 (30 % drop).

    Returns:
        List of dicts, one per detected event::

            {
                "zone": str,
                "intervention_week": int,   # week_number of the drop
                "pre_mean": float,          # mean of 4 prior weeks
                "post_count": int,          # actual count in drop week
                "drop_pct": float,          # fractional drop (0–1)
            }
    """
    events: list[dict] = []

    for zone, grp in weekly_counts.groupby("zone"):
        grp_sorted = grp.sort_values("week_number").reset_index(drop=True)
        counts = grp_sorted["violation_count"].values.astype(float)
        weeks = grp_sorted["week_number"].values

        for i in range(MIN_PRE_WEEKS, len(counts)):
            pre_window = counts[max(0, i - 4) : i]
            pre_mean = float(np.mean(pre_window))
            if pre_mean <= 0:
                continue

            current = float(counts[i])
            drop_pct = (pre_mean - current) / pre_mean
            if drop_pct >= drop_threshold:
                events.append(
                    {
                        "zone": str(zone),
                        "intervention_week": int(weeks[i]),
                        "pre_mean": round(pre_mean, 2),
                        "post_count": int(current),
                        "drop_pct": round(drop_pct, 4),
                    }
                )

    logger.info(
        "Detected %d enforcement event candidates (threshold=%.0f%%)",
        len(events),
        drop_threshold * 100,
    )
    return events


def find_control_zone(
    treatment_zone: str,
    intervention_week: int,
    weekly_counts: pd.DataFrame,
    exclude_zones: list[str] | None = None,
) -> str | None:
    """Find the best control zone for a given treatment zone and intervention.

    The best control zone is the one whose weekly violation counts in the
    4 weeks before the intervention are most correlated (Pearson) with the
    treatment zone's counts.  A candidate is rejected if its own count drops
    by more than 20 % in the intervention week (suggesting it was also
    affected by the enforcement action).

    Args:
        treatment_zone: Zone that received the enforcement intervention.
        intervention_week: ``week_number`` value of the intervention week.
        weekly_counts: DataFrame with columns
            [zone, week_number, violation_count].
        exclude_zones: Additional zone names to exclude from consideration.
            The ``treatment_zone`` is always excluded automatically.

    Returns:
        Name of the best control zone, or ``None`` if no suitable control
        is found (insufficient data or all candidates rejected).
    """
    excluded: set[str] = set(exclude_zones or []) | {treatment_zone}

    # Treatment zone pre-period: 4 weeks immediately before intervention
    treat_df = (
        weekly_counts[weekly_counts["zone"] == treatment_zone]
        .sort_values("week_number")
    )
    treat_pre = treat_df[treat_df["week_number"] < intervention_week].tail(MIN_PRE_WEEKS)

    if len(treat_pre) < MIN_PRE_WEEKS:
        logger.warning(
            "Treatment zone '%s' has only %d pre-intervention weeks (need %d)",
            treatment_zone,
            len(treat_pre),
            MIN_PRE_WEEKS,
        )
        return None

    treat_counts = treat_pre["violation_count"].values.astype(float)

    best_zone: str | None = None
    best_corr: float = -2.0  # below any valid Pearson value

    for zone, grp in weekly_counts.groupby("zone"):
        if zone in excluded:
            continue

        grp_sorted = grp.sort_values("week_number")

        # Reject controls that themselves had a large drop at the intervention week
        ctrl_pre = grp_sorted[grp_sorted["week_number"] < intervention_week].tail(MIN_PRE_WEEKS)
        ctrl_int_rows = grp_sorted[grp_sorted["week_number"] == intervention_week]

        if ctrl_int_rows.empty or len(ctrl_pre) < 1:
            continue

        ctrl_pre_mean = float(ctrl_pre["violation_count"].mean())
        ctrl_int_count = float(ctrl_int_rows["violation_count"].iloc[0])

        if ctrl_pre_mean > 0:
            ctrl_drop = (ctrl_pre_mean - ctrl_int_count) / ctrl_pre_mean
            if ctrl_drop > CONTROL_DROP_THRESHOLD:
                continue  # this zone was also affected — skip

        if len(ctrl_pre) < MIN_PRE_WEEKS:
            continue

        ctrl_counts = ctrl_pre["violation_count"].values.astype(float)

        # Require non-zero variance to compute a meaningful correlation
        if np.std(treat_counts) == 0 or np.std(ctrl_counts) == 0:
            continue

        corr = float(np.corrcoef(treat_counts, ctrl_counts)[0, 1])
        if np.isnan(corr):
            continue

        if corr > best_corr:
            best_corr = corr
            best_zone = str(zone)

    if best_zone:
        logger.info(
            "Control zone for '%s' (week %d): '%s' (pearson_r=%.3f)",
            treatment_zone,
            intervention_week,
            best_zone,
            best_corr,
        )
    else:
        logger.warning(
            "No suitable control zone found for '%s' (week %d)",
            treatment_zone,
            intervention_week,
        )

    return best_zone


def difference_in_differences(
    treatment_series: pd.Series,
    control_series: pd.Series,
    intervention_idx: int,
) -> dict:
    """Classic 2×2 DiD via OLS: violations ~ time_post + treated + time_post×treated.

    Builds a two-period panel from the treatment and control series, adds
    dummy variables, and fits OLS.  The interaction coefficient
    (time_post × treated) captures the Average Treatment Effect on the
    Treated (ATT).

    ``effect_pct`` is that coefficient expressed as a percentage of the
    treatment zone's pre-intervention mean, so a value of ``-40.0`` means
    enforcement reduced violations by ~40 %.

    Args:
        treatment_series: Weekly violation counts for the treatment zone,
            ordered chronologically (index 0 = first week).
        control_series: Weekly violation counts for the control zone,
            same length and ordering.
        intervention_idx: Position in both series where the intervention
            starts (inclusive).  Weeks 0…intervention_idx-1 are pre-period;
            weeks intervention_idx…N-1 are post-period.

    Returns:
        Dictionary with keys::

            effect_pct    (float): ATT as % of pre-treatment mean.
            p_value       (float): p-value for the interaction term.
            confidence    (str):   "HIGH" (p<0.01) / "MEDIUM" (p<0.05) /
                                   "LOW"  (p<0.10 or not significant).
            coefficient   (float): Raw OLS interaction coefficient.
            std_error     (float): Standard error of the interaction term.
            pre_periods   (int):   Number of pre-intervention periods.
            post_periods  (int):   Number of post-intervention periods.

    Raises:
        ValueError: If OLS fitting fails (e.g. perfectly collinear data).
    """
    n = min(len(treatment_series), len(control_series))
    treatment_vals = treatment_series.values[:n].astype(float)
    control_vals = control_series.values[:n].astype(float)
    weeks = np.arange(n, dtype=float)

    # Build balanced panel: treatment + control stacked row-wise
    time_post = (weeks >= intervention_idx).astype(int)

    treat_rows = pd.DataFrame(
        {
            "count": treatment_vals,
            "time_post": time_post,
            "treated": np.ones(n, dtype=int),
        }
    )
    ctrl_rows = pd.DataFrame(
        {
            "count": control_vals,
            "time_post": time_post,
            "treated": np.zeros(n, dtype=int),
        }
    )
    panel = pd.concat([treat_rows, ctrl_rows], ignore_index=True)
    panel["interaction"] = panel["time_post"] * panel["treated"]

    # OLS: count ~ const + time_post + treated + interaction
    X = sm.add_constant(panel[["time_post", "treated", "interaction"]])
    y = panel["count"]

    try:
        ols_result = sm.OLS(y, X).fit()
    except Exception as exc:
        logger.exception("OLS fit failed in DiD analysis")
        raise ValueError(f"DiD OLS failed: {exc}") from exc

    coef = float(ols_result.params.get("interaction", 0.0))
    pval = float(ols_result.pvalues.get("interaction", 1.0))
    std_err = float(ols_result.bse.get("interaction", 0.0))

    pre_mean = (
        float(np.mean(treatment_vals[:intervention_idx]))
        if intervention_idx > 0
        else float(np.mean(treatment_vals)) or 1.0
    )
    effect_pct = (coef / pre_mean * 100.0) if pre_mean != 0.0 else 0.0

    # Confidence level derived from p-value
    if pval < 0.01:
        confidence = "HIGH"
    elif pval < 0.05:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    logger.info(
        "DiD — effect_pct=%.1f%%, p=%.4f, confidence=%s, pre_mean=%.1f",
        effect_pct,
        pval,
        confidence,
        pre_mean,
    )

    return {
        "effect_pct": round(effect_pct, 2),
        "p_value": round(pval, 4),
        "confidence": confidence,
        "coefficient": round(coef, 4),
        "std_error": round(std_err, 4),
        "pre_periods": int(intervention_idx),
        "post_periods": int(n - intervention_idx),
    }
