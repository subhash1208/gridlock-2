"""Enforcement audit endpoints — integrity, workload, and fairness."""

from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status

from src.core.context import get_context
from src.core.types import EnforcementGap, FairnessResult, IntegrityScore, WorkloadPlan
from src.services.audit_service import AuditService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["audit"])

def _get_service():
    return get_context().audit_service


@router.get(
    "/audit/integrity",
    response_model=IntegrityScore,
    summary="Dataset integrity score",
)
async def get_integrity_score(
    service: AuditService | None = Depends(_get_service),
) -> IntegrityScore:
    """Compute and return the data integrity score (0-100).

    Args:
        service: Injected audit service.

    Returns:
        IntegrityScore with score, penalties, and label.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Audit service initializing — please retry.",
        )
    try:
        return service.compute_integrity_score()
    except Exception:
        logger.exception("Integrity score computation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Integrity score unavailable.",
        )


@router.get(
    "/audit/workload",
    response_model=WorkloadPlan,
    summary="Officer workload rebalancing plan",
)
async def get_workload_rebalancing(
    service: AuditService | None = Depends(_get_service),
) -> WorkloadPlan:
    """Identify overloaded/underloaded stations and recommend transfers.

    Args:
        service: Injected audit service.

    Returns:
        WorkloadPlan with imbalance severity and recommended transfers.
    """
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Audit service initializing — please retry.",
        )
    try:
        return service.compute_workload_rebalancing()
    except Exception:
        logger.exception("Workload rebalancing failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Workload rebalancing unavailable.",
        )


@router.get(
    "/audit/fairness",
    response_model=FairnessResult,
    summary="Enforcement fairness simulation (feedback loop bias check)",
)
async def get_fairness(
    n_rounds: int = 10,
    use_bias_correction: bool = True,
    service: AuditService | None = Depends(_get_service),
) -> FairnessResult:
    """Simulate enforcement feedback loop to detect geographic concentration bias.

    Args:
        n_rounds: Number of simulation rounds.
        use_bias_correction: Whether to apply exposure correction.
        service: Injected audit service.

    Returns:
        FairnessResult with Gini trajectory, fairness verdict, and current equity metrics.
    """
    violations_df = get_context().df
    if violations_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not loaded — please retry.",
        )
    try:
        from src.ml.bias_correction import simulate_feedback_loop

        zone_violations = (
            violations_df.groupby("police_station")["id"]
            .count()
            .values.astype(float)
        )
        result = simulate_feedback_loop(
            zone_scores=zone_violations,
            n_rounds=n_rounds,
        )

        gini_coefficient = 0.0
        equity_rating = "Equitable"
        most_underserved = []
        most_overserved = []
        if service is not None:
            equity = service.compute_equity_index()
            gini_coefficient = equity.gini_coefficient
            most_underserved = equity.under_patrolled
            most_overserved = equity.over_patrolled
            if gini_coefficient < 0.2:
                equity_rating = "Equitable"
            elif gini_coefficient <= 0.4:
                equity_rating = "Moderate"
            else:
                equity_rating = "Skewed"

        return FairnessResult(
            gini_per_round=result["gini_per_round"],
            converges_to=result["converges_to"],
            is_stable=result["is_stable"],
            corrected_gini_per_round=result.get("corrected_gini_per_round", []),
            corrected_converges_to=result.get("corrected_converges_to", 0.0),
            corrected_is_stable=result.get("corrected_is_stable", True),
            gini_coefficient=gini_coefficient,
            equity_rating=equity_rating,
            most_underserved=most_underserved,
            most_overserved=most_overserved,
        )
    except Exception:
        logger.exception("Fairness simulation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Fairness simulation unavailable.",
        )



@router.get(
    "/audit/blind-spots",
    summary="Temporal enforcement blind-spots per zone",
)
async def get_blind_spots(
    service: AuditService | None = Depends(_get_service),
) -> list[dict]:
    if service is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Audit service initializing.")
    try:
        gaps = service.detect_enforcement_gaps()
        return [g.model_dump() for g in gaps]
    except Exception:
        logger.exception("Blind-spot detection failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Blind-spot detection unavailable.")
