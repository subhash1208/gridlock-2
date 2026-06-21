"""Near-real-time alert endpoints — 15-minute congestion window."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.schemas.alert import AlertItem, AlertResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["alerts"])

try:
    from src.services.alert_service import AlertService  # type: ignore[import]
    from src.data.loader import get_violations_df  # type: ignore[import]

    _alert_service: AlertService | None = AlertService(get_violations_df())
except Exception as _exc:
    logger.warning("AlertService not available — alert endpoints will return stubs: %s", _exc)
    _alert_service = None  # type: ignore[assignment]


def _get_service() -> AlertService | None:
    """Return the alert service instance.

    Returns:
        AlertService if available, else None.
    """
    return _alert_service


def _severity_to_priority(severity: float) -> str:
    """Map a numeric severity score to a priority tier label.

    Thresholds mirror the ``SEVERITY_MAP`` weights used by the alert service:
    - HIGH:   severity ≥ 0.80  (NO PARKING, DOUBLE PARKING, …)
    - MEDIUM: severity ≥ 0.60  (WRONG PARKING, PARKING NEAR JUNCTION, …)
    - LOW:    severity < 0.60

    Args:
        severity: Float in [0.0, 1.0] from ``AlertService.get_alerts()``.

    Returns:
        One of ``"HIGH"``, ``"MEDIUM"``, or ``"LOW"``.
    """
    if severity >= 0.80:
        return "HIGH"
    if severity >= 0.60:
        return "MEDIUM"
    return "LOW"


@router.get(
    "/alerts/15min",
    response_model=AlertResponse,
    summary="15-minute sliding window congestion alerts",
    description=(
        "Returns zones that exceeded the violation threshold in the last 15 minutes. "
        "Matches the ASTraM alert format used by Bengaluru traffic police."
    ),
)
async def get_15min_alerts(
    threshold: int = Query(
        default=50,
        ge=1,
        description="Minimum violation count to trigger an alert",
    ),
    service: AlertService | None = Depends(_get_service),
) -> AlertResponse:
    """Return active congestion alerts for the current 15-minute window.

    Calls ``AlertService.get_alerts(threshold=threshold)``, which simulates
    the current hour/minute against historical violation patterns.  The
    returned raw dicts are transformed into typed ``AlertItem`` models before
    being wrapped in ``AlertResponse``.

    Args:
        threshold: Minimum violation count to include a zone in the response.
        service: Injected alert service.

    Returns:
        AlertResponse with active alerts and the monitoring window bounds.
    """
    now = datetime.now(tz=timezone.utc)
    window_start = now - timedelta(minutes=15)

    if service is None:
        logger.info("Alert service not ready — returning empty alert response")
        return AlertResponse(alerts=[], window_start=window_start, window_end=now)

    try:
        alert_dicts = service.get_alerts(threshold=threshold)
    except Exception:
        logger.exception("Alert generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Alert service unavailable.",
        )

    alert_items: list[AlertItem] = []
    for d in alert_dicts:
        try:
            # Service returns IST-aware timestamps — convert to UTC for API consumers
            ts_aware = datetime.fromisoformat(d["timestamp"])
            ts_utc = ts_aware.astimezone(timezone.utc)
            severity = float(d["severity"])
            alert_items.append(
                AlertItem(
                    zone=d["zone"],
                    count=int(d["count"]),
                    severity=severity,
                    timestamp=ts_utc,
                    priority=_severity_to_priority(severity),
                )
            )
        except (KeyError, ValueError):
            logger.warning("Skipping malformed alert dict: %s", d)
            continue

    return AlertResponse(
        alerts=alert_items,
        window_start=window_start,
        window_end=now,
    )
