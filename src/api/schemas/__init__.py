"""API Pydantic schema re-exports."""

from src.api.schemas.alert import AlertItem, AlertResponse
from src.api.schemas.common import ErrorResponse, HealthResponse, PaginationParams
from src.api.schemas.deployment import DeploymentRecommendation, DeploymentResponse
from src.api.schemas.forecast import EmergingHotspot, ForecastPoint, ForecastResponse
from src.api.schemas.hotspot import HotspotListResponse, HotspotQueryParams, HotspotResponse
from src.api.schemas.temporal import HeatmapCell, HeatmapResponse, TemporalResponse, TrendPoint

__all__ = [
    # common
    "HealthResponse",
    "ErrorResponse",
    "PaginationParams",
    # hotspot
    "HotspotResponse",
    "HotspotListResponse",
    "HotspotQueryParams",
    # temporal
    "HeatmapCell",
    "HeatmapResponse",
    "TrendPoint",
    "TemporalResponse",
    # alert
    "AlertItem",
    "AlertResponse",
    # forecast
    "ForecastPoint",
    "ForecastResponse",
    "EmergingHotspot",
    # deployment
    "DeploymentRecommendation",
    "DeploymentResponse",
]
