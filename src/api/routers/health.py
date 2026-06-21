"""Health check router — no authentication required."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter

from src.api.schemas.common import HealthResponse
from src.core.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description="Returns service status and version. No authentication required.",
)
async def health_check() -> HealthResponse:
    """Return current health status and application version.

    Returns:
        HealthResponse: Status 'ok' with version and UTC timestamp.
    """
    settings = get_settings()
    logger.debug("Health check requested")
    return HealthResponse(
        status="ok",
        version=settings.VERSION,
        timestamp=datetime.now(tz=timezone.utc),
    )
