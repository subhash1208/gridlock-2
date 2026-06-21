"""ML service layer for Namma Traffic Lens.

All services accept a processed violations DataFrame and return typed
DataFrames or lists of dicts that the API layer (builder agent) consumes
directly.

Typical usage::

    from src.data.loader import get_violations_df
    from src.services import HotspotService, ScoringService

    df = get_violations_df()
    hotspots = HotspotService(df).get_hotspot_summary()
    top_zones = ScoringService(df).get_top_zones()
"""

from src.services.alert_service import AlertService
from src.services.deployment_service import DeploymentService
from src.services.forecast_service import ForecastService
from src.services.hotspot_service import HotspotService
from src.services.scoring_service import ScoringService
from src.services.temporal_service import TemporalService

__all__ = [
    "AlertService",
    "DeploymentService",
    "ForecastService",
    "HotspotService",
    "ScoringService",
    "TemporalService",
]
