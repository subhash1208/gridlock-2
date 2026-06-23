"""Router registry — maps each APIRouter to its URL prefix and OpenAPI tags.

Usage in main.py::

    from src.api.routers import router_registry

    for router, prefix, tags in router_registry:
        app.include_router(router, prefix=prefix, tags=tags)
"""

from __future__ import annotations

from fastapi import APIRouter

from src.api.routers.alerts import router as alerts_router
from src.api.routers.anomaly import router as anomaly_router
from src.api.routers.audit import router as audit_router
from src.api.routers.auth import router as auth_router
from src.api.routers.causal import router as causal_router
from src.api.routers.congestion import router as congestion_router
from src.api.routers.corridors import router as corridors_router
from src.api.routers.deployment import router as deployment_router
from src.api.routers.diffusion import router as diffusion_router
from src.api.routers.forecast import router as forecast_router
from src.api.routers.h3 import router as h3_router
from src.api.routers.health import router as health_router
from src.api.routers.hotspots import router as hotspots_router
from src.api.routers.offenders import router as offenders_router
from src.api.routers.prediction import router as prediction_router
from src.api.routers.routing import router as routing_router
from src.api.routers.chat import router as chat_router
from src.api.routers.scoring import router as scoring_router
from src.api.routers.temporal import router as temporal_router
from src.api.routers.upload import router as upload_router
from src.api.routers.zones import router as zones_router

# Each entry: (router, url_prefix, openapi_tags)
#   - health lives at /health (no /api/v1 prefix per prototype standards)
#   - all other routers mount under /api/v1
router_registry: list[tuple[APIRouter, str, list[str]]] = [
    (health_router, "", ["health"]),
    (auth_router, "/api/v1", ["auth"]),
    (hotspots_router, "/api/v1", ["hotspots"]),
    (temporal_router, "/api/v1", ["temporal"]),
    (alerts_router, "/api/v1", ["alerts"]),
    (forecast_router, "/api/v1", ["forecast"]),
    (deployment_router, "/api/v1", ["deployment"]),
    (congestion_router, "/api/v1", ["congestion"]),
    (zones_router, "/api/v1", ["zones"]),
    (h3_router, "/api/v1", ["h3"]),
    (upload_router, "/api/v1", ["upload"]),
    (routing_router, "/api/v1", ["routing"]),
    (corridors_router, "/api/v1", ["corridors"]),
    (causal_router, "/api/v1", ["causal"]),
    (offenders_router, "/api/v1", ["offenders"]),
    (prediction_router, "/api/v1", ["prediction"]),
    (diffusion_router, "/api/v1", ["diffusion"]),
    (anomaly_router, "/api/v1", ["anomaly"]),
    (audit_router, "/api/v1", ["audit"]),
    (scoring_router, "/api/v1", ["scoring"]),
    (chat_router, "/api/v1", ["chat"]),
]

__all__ = ["router_registry"]
