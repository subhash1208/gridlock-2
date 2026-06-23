"""Structured JSON logging configuration using structlog + contextvars.

Logging Stack:
    Library: structlog (structured JSON logging)
    Context: structlog.contextvars — binds request_id, method, path per-request
    Output: JSON to stdout (one JSON object per line)
    Integration: stdlib logging is bridged to structlog processors

Output format:
    {"event": "message", "level": "info", "logger": "src.module",
     "timestamp": "2026-06-23T10:33:04Z", "request_id": "...",
     "method": "GET", "path": "/api/v1/..."}
"""

from __future__ import annotations

import logging
import sys

import structlog


def setup_logging(level: str = "INFO") -> None:
    """Configure structlog with JSON rendering and stdlib integration.

    Sets up:
    1. structlog processors (timestamps, log level, JSON rendering)
    2. contextvars integration (request_id, method, path auto-injected)
    3. stdlib logging bridge (third-party libs route through structlog)

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    numeric_level: int = getattr(logging, level.upper(), logging.INFO)

    # Shared processors for both structlog and stdlib
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    # Configure structlog
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Formatter that renders structlog events as JSON
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
        foreign_pre_chain=shared_processors,
    )

    # Single handler: JSON to stdout
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.setLevel(numeric_level)

    # Configure root logger
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(numeric_level)

    # Silence noisy third-party loggers
    for noisy in ("uvicorn.access", "httpx", "httpcore", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    structlog.get_logger("src.core.logging").info(
        "Logging configured", log_level=level
    )
