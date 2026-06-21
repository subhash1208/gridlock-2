"""Request-scoped structured logging context.

Adds per-request context (request_id, execution_time, user_id) to ALL log
messages emitted during that request's lifecycle. Uses Python's
contextvars for thread-safe async request isolation.

Usage:
    Add ``RequestContextMiddleware`` to your FastAPI app. All subsequent
    log calls within that request will automatically include request_id,
    method, path, and timing in the JSON output.

Example log output::

    {
        "timestamp": "2026-06-20T12:15:03Z",
        "level": "INFO",
        "name": "src.services.hotspot_service",
        "message": "Hotspot summary built — 138 clusters",
        "request_id": "a3f8c2d1-...",
        "method": "GET",
        "path": "/api/v1/hotspots"
    }
"""

from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)

# ── Context variables (per-request, async-safe) ────────────────────────────────

_request_id_var: ContextVar[str] = ContextVar("request_id", default="")
_request_method_var: ContextVar[str] = ContextVar("request_method", default="")
_request_path_var: ContextVar[str] = ContextVar("request_path", default="")


def get_request_id() -> str:
    """Return the current request's unique ID.

    Returns:
        UUID string for the active request, or empty string outside request context.
    """
    return _request_id_var.get()


# ── Log filter that injects context into every record ──────────────────────────


class RequestContextFilter(logging.Filter):
    """Logging filter that adds request context fields to every LogRecord.

    Fields added:
        request_id (str): Unique UUID per request.
        method (str): HTTP method (GET, POST, etc.).
        path (str): Request URL path.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Inject request context into the log record.

        Args:
            record: The LogRecord being processed.

        Returns:
            Always True (never filters out records).
        """
        record.request_id = _request_id_var.get()  # type: ignore[attr-defined]
        record.method = _request_method_var.get()  # type: ignore[attr-defined]
        record.path = _request_path_var.get()  # type: ignore[attr-defined]
        return True


# ── Middleware ─────────────────────────────────────────────────────────────────


class RequestContextMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware that sets request context for structured logging.

    For every incoming request:
    1. Generates a unique request_id (UUID4)
    2. Sets context variables accessible by all code in the request chain
    3. Logs request start + completion with execution time
    4. Adds X-Request-ID response header
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint,
    ) -> Response:
        """Process the request with context injection.

        Args:
            request: The incoming HTTP request.
            call_next: The next middleware or route handler.

        Returns:
            The HTTP response with X-Request-ID header added.
        """
        request_id = str(uuid.uuid4())
        method = request.method
        path = request.url.path

        # Set context vars for this request
        _request_id_var.set(request_id)
        _request_method_var.set(method)
        _request_path_var.set(path)

        start_time = time.perf_counter()

        logger.info(
            "Request started",
            extra={"request_id": request_id, "method": method, "path": path},
        )

        response = await call_next(request)

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        logger.info(
            "Request completed",
            extra={
                "request_id": request_id,
                "method": method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )

        # Add request ID to response header (useful for client-side debugging)
        response.headers["X-Request-ID"] = request_id
        return response
