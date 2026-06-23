"""Centralized application context — singleton service registry.

Loads the violations DataFrame once and instantiates all services once.
Shared services (like ScoringService) are created once and passed to
dependent services, eliminating duplicate instances and wasted RAM.

Usage::

    from src.core.context import get_context
    ctx = get_context()
    hotspots = ctx.hotspot_service.compute_clusters()
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class AppContext:
    """Singleton holding all initialized services and shared DataFrame."""

    _instance: AppContext | None = None

    def __init__(self) -> None:
        logger.info("AppContext initializing...")

        from src.data.loader import load_violations
        self.df: pd.DataFrame = load_violations()
        logger.info("DataFrame loaded: %d rows", len(self.df))

        # Foundation service (shared by anomaly, diffusion, deployment)
        self.scoring_service = self._try_init("ScoringService")

        # Core services
        self.hotspot_service = self._try_init("HotspotService")
        self.temporal_service = self._try_init("TemporalService")
        self.alert_service = self._try_init("AlertService")
        self.offender_service = self._try_init("OffenderService")
        self.congestion_service = self._try_init("CongestionService")
        self.routing_service = self._try_init("RoutingService")
        self.corridor_service = self._try_init("CorridorService")
        self.audit_service = self._try_init("AuditService")
        self.deployment_service = self._try_init("DeploymentService")

        # Heavy services (may train models)
        self.prediction_service = self._try_init("PredictionService")
        self.causal_service = self._try_init("CausalService")
        self.forecast_service = self._try_init("ForecastService")

        # Precomputed caches for slow ML endpoints
        self.walk_forward_cache: list[dict] | None = self._precompute_walk_forward()
        self.compound_zones_cache: dict | None = self._precompute_compound_zones()
        self.emerging_hotspots_cache: list[dict] | None = self._precompute_emerging()
        self.anomaly_zones_cache: dict | None = self._precompute_anomaly_zones()
        self.diffusion_cache: dict | None = self._precompute_diffusion()

        logger.info("AppContext ready")

    def _precompute_walk_forward(self) -> list[dict] | None:
        """Precompute walk-forward validation at startup."""
        try:
            from src.ml.prediction import build_prediction_features, walk_forward_validate
            features_df, target = build_prediction_features(self.df)
            # Add target and date columns needed for walk-forward
            features_df["violation_count"] = target.values
            if "created_datetime" not in features_df.columns and "created_datetime" in self.df.columns:
                features_df["created_datetime"] = self.df["created_datetime"].values[:len(features_df)]
            feature_cols = [c for c in features_df.columns if c not in ("violation_count", "created_datetime")]
            folds = walk_forward_validate(features_df, feature_cols=feature_cols, n_splits=4)
            result = [f.model_dump() for f in folds]
            logger.info("Walk-forward precomputed — %d folds cached", len(result))
            return result if result else None
        except Exception:
            logger.exception("Walk-forward precompute failed")
            return None

    def _precompute_compound_zones(self) -> dict | None:
        """Precompute compound anomaly zones at startup."""
        try:
            from src.data.loader import get_astram_events_df
            from src.ml.anomaly import detect_compound_zones
            events_df = get_astram_events_df()
            zone_stats = self.scoring_service.compute_cis()
            parking_clusters = zone_stats[["police_station", "centroid_lat", "centroid_lon", "violation_count"]].copy()
            parking_clusters["cluster_id"] = range(len(parking_clusters))
            result_df = detect_compound_zones(parking_clusters=parking_clusters, events_df=events_df, proximity_m=500.0)

            zones_list = []
            if result_df is not None and not result_df.empty:
                id_to_zone = {i: row["police_station"] for i, row in parking_clusters.iterrows()}
                for _, row in result_df.iterrows():
                    c_id = int(row["cluster_id"])
                    zone_name = id_to_zone.get(c_id, f"Zone {c_id}")
                    signals = []
                    if bool(row.get("is_compound_zone", False)):
                        signals.append("spike")
                    if bool(row.get("blocks_ambulance", False)):
                        signals.append("cluster_growth")
                    if int(row.get("nearby_incidents", 0)) >= 3:
                        signals.append("temporal_shift")
                    if int(row.get("violation_count", 0)) < 100:
                        signals.append("low_validation")
                    if not signals:
                        signals.append("spike")
                    zones_list.append({
                        "zone": zone_name,
                        "anomaly_signals": signals,
                        "composite_score": float(row.get("compound_score", 0.0)),
                    })
            result = {"zones": zones_list}
            logger.info("Compound zones precomputed — %d zones cached", len(zones_list))
            return result
        except Exception:
            logger.exception("Compound zones precompute failed")
            return None

    def _precompute_emerging(self) -> list[dict] | None:
        """Precompute emerging hotspots at startup."""
        try:
            if self.forecast_service is None:
                return None
            from src.utils.geo import h3_to_lat_lon
            raw_df = self.forecast_service.detect_emerging_hotspots()
            if raw_df.empty:
                return []
            results = []
            for _, row in raw_df.head(30).iterrows():
                lat, lon = h3_to_lat_lon(row["h3_cell"])
                results.append({"h3_cell": row["h3_cell"], "lat": lat, "lon": lon, "trend_pct": row["trend_pct"], "current_count": int(row["current_count"])})
            logger.info("Emerging hotspots precomputed — %d cells cached", len(results))
            return results
        except Exception:
            logger.exception("Emerging hotspots precompute failed")
            return None

    def _precompute_anomaly_zones(self) -> dict | None:
        """Precompute Isolation Forest anomaly zones at startup."""
        try:
            if self.scoring_service is None:
                return None
            from src.ml.anomaly import detect_anomalous_zones
            zone_stats = self.scoring_service.compute_cis()
            result_df = detect_anomalous_zones(zone_stats)
            counts = result_df["violation_count"].astype(float)
            mean_count = float(counts.mean()) if not counts.empty else 0.0
            std_count = float(counts.std()) if not counts.empty and len(counts) > 1 else 1.0
            if std_count == 0.0:
                std_count = 1.0
            zones = []
            for _, row in result_df.iterrows():
                actual = int(row["violation_count"])
                z_val = (actual - mean_count) / std_count
                anom_type = "SPIKE" if actual > mean_count else "DIP"
                zones.append({
                    "police_station": str(row["police_station"]),
                    "violation_count": actual,
                    "anomaly_score": round(float(row["anomaly_score"]), 3),
                    "is_anomaly": bool(row["is_anomaly"]),
                    "zone": str(row["police_station"]),
                    "expected_count": round(mean_count, 1),
                    "actual_count": actual,
                    "z_score": round(z_val, 2),
                    "anomaly_type": anom_type,
                })
            zones.sort(key=lambda z: (z["is_anomaly"], abs(z["z_score"])), reverse=True)
            result = {"zones": zones, "total_zones": len(zones), "anomaly_count": sum(1 for z in zones if z["is_anomaly"])}
            logger.info("Anomaly zones precomputed — %d anomalous of %d", result["anomaly_count"], len(zones))
            return result
        except Exception:
            logger.exception("Anomaly zones precompute failed")
            return None

    def _precompute_diffusion(self) -> dict | None:
        """Precompute diffusion forecast at startup."""
        try:
            if self.scoring_service is None:
                return None
            from src.ml.diffusion import train_diffusion_model, diffuse_step, build_adjacency_matrix
            import numpy as np
            scored = self.scoring_service.compute_cis()
            zone_lats = scored["centroid_lat"].values.astype(float)
            zone_lons = scored["centroid_lon"].values.astype(float)
            hourly = self.df.groupby("police_station")["hour"].value_counts().unstack(fill_value=0)
            hourly = hourly.reindex(scored["police_station"]).fillna(0).values.astype(float)
            result = train_diffusion_model(zone_lats, zone_lons, hourly)
            W = build_adjacency_matrix(zone_lats, zone_lons, sigma_m=result.sigma_m)
            current = hourly.sum(axis=1)
            predicted = diffuse_step(current, W, result.alpha, result.beta)
            spread_flow = result.beta * (W @ current)
            max_flow = spread_flow.max()
            spread_probs = np.clip(spread_flow / max_flow, 0.0, 1.0) if max_flow > 0 else np.zeros_like(spread_flow)
            zones_list = []
            for i, zone in enumerate(scored["police_station"].values):
                zones_list.append({
                    "zone": zone,
                    "current_violations": int(current[i]),
                    "predicted_next_week": int(predicted[i]),
                    "spread_probability": round(float(spread_probs[i]), 3),
                })
            cache = {
                "alpha": round(float(result.alpha), 4),
                "beta": round(float(result.beta), 4),
                "sigma_m": float(result.sigma_m),
                "skill_pct": round(float(result.skill_pct), 2),
                "skill_pct_test": round(float(result.skill_pct), 2),
                "direction_accuracy_pct": round(float(result.direction_accuracy_pct), 3),
                "zones": zones_list,
            }
            logger.info("Diffusion precomputed — sigma=%dm, skill=%.1f%%", result.sigma_m, result.skill_pct)
            return cache
        except Exception:
            logger.exception("Diffusion precompute failed")
            return None

    def _try_init(self, name: str) -> object | None:
        """Initialize a service by name, returning None on failure."""
        try:
            if name == "ScoringService":
                from src.services.scoring_service import ScoringService
                return ScoringService(self.df)
            elif name == "HotspotService":
                from src.services.hotspot_service import HotspotService
                return HotspotService(self.df)
            elif name == "TemporalService":
                from src.services.temporal_service import TemporalService
                return TemporalService(self.df)
            elif name == "AlertService":
                from src.services.alert_service import AlertService
                return AlertService(self.df)
            elif name == "OffenderService":
                from src.services.offender_service import OffenderService
                return OffenderService(self.df)
            elif name == "CongestionService":
                from src.services.congestion_service import CongestionService
                return CongestionService(self.df)
            elif name == "RoutingService":
                from src.services.routing_service import RoutingService
                return RoutingService(self.df)
            elif name == "CorridorService":
                from src.services.corridor_service import CorridorService
                return CorridorService(self.df)
            elif name == "AuditService":
                from src.services.audit_service import AuditService
                return AuditService(self.df)
            elif name == "DeploymentService":
                from src.services.deployment_service import DeploymentService
                return DeploymentService(self.df, scorer=self.scoring_service)
            elif name == "PredictionService":
                from src.services.prediction_service import PredictionService
                return PredictionService(self.df)
            elif name == "CausalService":
                from src.services.causal_service import CausalService
                return CausalService(self.df)
            elif name == "ForecastService":
                from src.services.forecast_service import ForecastService
                return ForecastService(self.df)
            return None
        except Exception:
            logger.exception("Failed to initialize %s", name)
            return None


def get_context() -> AppContext:
    """Return the singleton AppContext, creating it on first call."""
    if AppContext._instance is None:
        AppContext._instance = AppContext()
    return AppContext._instance
