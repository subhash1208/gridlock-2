"""Request-scoped structured logging context using structlog.contextvars.

Middleware binds request_id, method, path to structlog's context so ALL log
messages within a request automatically include these fields — no manual
`extra={}` needed.

Output example:
    {"event": "Request started", "level": "info", "logger": "src.core.request_context",
     "timestamp": "2026-06-23T10:33:04+00:00", "request_id": "a3f8c2d1-...",
     "method": "GET", "path": "/api/v1/hotspots"}
"""

from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = structlog.get_logger(__name__)

# ── Context variable for request_id access outside structlog ───────────────────

_request_id_var: ContextVar[str] = ContextVar("request_id", default="")


def get_request_id() -> str:
    """Return the current request's unique ID."""
    return _request_id_var.get()


# ── Legacy filter for any stdlib loggers that bypass structlog ──────────────────

class RequestContextFilter(logging.Filter):
    """Fallback filter for stdlib loggers — injects request context fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id_var.get()  # type: ignore[attr-defined]
        return True


# ── Middleware ─────────────────────────────────────────────────────────────────

class RequestContextMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware that binds request context to structlog.contextvars.

    For every incoming request:
    1. Generates a unique request_id (UUID4)
    2. Binds request_id, method, path to structlog context
    3. Logs request start + completion with duration
    4. Adds X-Request-ID response header
    5. Clears context after response
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = str(uuid.uuid4())
        method = request.method
        path = request.url.path

        # Set contextvars for structlog (auto-injected into all logs)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=method,
            path=path,
        )

        # Also set the stdlib ContextVar for legacy access
        _request_id_var.set(request_id)

        start_time = time.perf_counter()
        logger.info("Request started")

        response = await call_next(request)

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info(
            "Request completed",
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        response.headers["X-Request-ID"] = request_id
        structlog.contextvars.clear_contextvars()
        return response
