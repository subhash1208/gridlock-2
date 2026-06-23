"""FastAPI application factory for Namma Traffic Lens."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse

from src.core.config import get_settings
from src.core.db import DuckDBManager
from src.core.logging import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown.

    Startup:
        - Configures structured JSON logging
        - Initialises DuckDB connection with spatial extension

    Shutdown:
        - Closes DuckDB connection cleanly

    Args:
        app: The FastAPI application instance.

    Yields:
        None during application runtime.
    """
    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)

    logger.info(
        "Starting application",
        extra={"app_name": settings.APP_NAME, "version": settings.VERSION},
    )

    # Initialise DuckDB + spatial extension
    db = DuckDBManager()
    db.connect()
    logger.info("DuckDB initialised at startup")

    # Warm up singleton — loads DataFrame and all services at startup
    from src.core.context import get_context  # noqa: PLC0415
    get_context()
    logger.info("AppContext initialised at startup")

    yield

    # Graceful shutdown
    db.close()
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Registers all middleware, routers, rate limiting, and metrics.

    Returns:
        Configured FastAPI instance ready for serving.
    """
    settings = get_settings()

    app = FastAPI(
        default_response_class=ORJSONResponse,
        title="Namma Traffic Lens",
        description=(
            "Real-time parking violation analytics and congestion intelligence for Bengaluru. "
            "Built on 298K ASTraM violation records with HDBSCAN spatial clustering, "
            "Getis-Ord Gi* hotspot validation, and weekly MSTL forecasting."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "health", "description": "Service health and readiness"},
            {"name": "auth", "description": "JWT authentication"},
            {"name": "hotspots", "description": "Spatial violation hotspot clusters"},
            {"name": "temporal", "description": "Temporal pattern analysis (heatmap, trends)"},
            {"name": "alerts", "description": "Near-real-time 15-minute congestion alerts"},
            {"name": "forecast", "description": "Weekly violation count forecasting"},
            {"name": "deployment", "description": "Officer deployment recommendations"},
            {"name": "zones", "description": "Police station zone summaries"},
            {"name": "h3", "description": "H3 hexagonal cell aggregation and zone boundaries"},
            {"name": "upload", "description": "CSV data ingestion (authenticated)"},
        ],
    )

    # ------------------------------------------------------------------
    # Request-context middleware (request_id + timing in all logs)
    # ------------------------------------------------------------------
    from src.core.request_context import RequestContextMiddleware
    app.add_middleware(RequestContextMiddleware)

    # ------------------------------------------------------------------
    # CORS — permissive for prototype/demo; tighten for production
    # ------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # GZip compression for responses >= 1 KB
    # ------------------------------------------------------------------
    from starlette.middleware.gzip import GZipMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # ------------------------------------------------------------------
    # Rate limiting via slowapi
    # ------------------------------------------------------------------
    try:
        from slowapi import Limiter, _rate_limit_exceeded_handler  # type: ignore[import]
        from slowapi.errors import RateLimitExceeded  # type: ignore[import]
        from slowapi.middleware import SlowAPIMiddleware  # type: ignore[import]
        from slowapi.util import get_remote_address  # type: ignore[import]

        limiter = Limiter(
            key_func=get_remote_address,
            default_limits=[f"{settings.RATE_LIMIT}/minute"],
        )
        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
        # SlowAPIMiddleware makes default_limits apply to ALL endpoints by
        # intercepting every request — no per-endpoint @limiter.limit() needed.
        app.add_middleware(SlowAPIMiddleware)
        logger.info("Rate limiting enabled: %d req/min", settings.RATE_LIMIT)
    except ImportError:
        logger.warning("slowapi not installed — rate limiting disabled")

    # ------------------------------------------------------------------
    # Prometheus metrics
    # ------------------------------------------------------------------
    try:
        from prometheus_fastapi_instrumentator import Instrumentator  # type: ignore[import]

        Instrumentator(
            should_group_status_codes=True,
            should_ignore_untemplated=True,
        ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
        logger.info("Prometheus metrics exposed at /metrics")
    except ImportError:
        logger.warning("prometheus-fastapi-instrumentator not installed — /metrics disabled")

    # ------------------------------------------------------------------
    # Register all API routers
    # ------------------------------------------------------------------
    from src.api.routers import router_registry  # noqa: PLC0415

    for router, prefix, tags in router_registry:
        app.include_router(router, prefix=prefix, tags=tags)

    logger.info("FastAPI app created: %d route(s) registered", len(app.routes))
    return app


# ---------------------------------------------------------------------------
# Module-level app instance — used by uvicorn / gunicorn workers:
#   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# ---------------------------------------------------------------------------
app = create_app()
