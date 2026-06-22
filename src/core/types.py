"""Domain types for Namma Traffic Lens.

Pydantic models for internal type safety between ML modules, services,
and API layers.  These are INTERNAL domain models — NOT API response schemas
(those live in ``src/api/schemas/``).

Design:
    - Base classes capture common patterns (geo, scoring, temporal).
    - Derived classes extend only when they add fields.
    - All fields use strict types with validation.
    - Immutable by default (frozen=True) for safety in cached services.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RiskTier(str, Enum):
    """Enforcement priority tier."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    ELEVATED = "ELEVATED"
    MODERATE = "MODERATE"
    LOW = "LOW"


class HotspotType(str, Enum):
    """Temporal persistence classification."""

    STRUCTURAL = "Structural"
    RECURRING = "Recurring"
    SPORADIC = "Sporadic"


class VehicleCategory(str, Enum):
    """Broad vehicle classification."""

    HEAVY = "heavy"
    MEDIUM = "medium"
    LIGHT = "light"


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class GeoPoint(BaseModel, frozen=True):
    """A geographic coordinate."""

    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class ZoneBase(BaseModel, frozen=True):
    """Base for any zone-level entity."""

    zone: str = Field(..., min_length=1)
    lat: float = Field(..., ge=12.0, le=14.0, description="Centroid latitude")
    lon: float = Field(..., ge=76.0, le=79.0, description="Centroid longitude")


class ScoredEntity(BaseModel, frozen=True):
    """Base for anything with a numeric score and risk tier."""

    score: float = Field(..., ge=0.0, le=1.0)
    tier: RiskTier = RiskTier.LOW

    @field_validator("tier", mode="before")
    @classmethod
    def _coerce_tier(cls, v: str | RiskTier) -> RiskTier:
        if isinstance(v, str):
            return RiskTier(v.upper())
        return v


# ---------------------------------------------------------------------------
# Domain models — Zone & Scoring
# ---------------------------------------------------------------------------


class ZoneStats(ZoneBase):
    """Aggregated statistics for a single enforcement zone."""

    violation_count: int = Field(..., ge=0)
    avg_severity: float = Field(0.5, ge=0.0, le=1.0)
    peak_hour_fraction: float = Field(0.0, ge=0.0, le=1.0)
    persistence: float = Field(0.5, ge=0.0, le=1.0)
    evidence_confidence: float = Field(1.0, ge=0.0, le=1.0)
    peak_concentration: float = Field(0.0, ge=0.0, le=1.0)
    active_days: int = Field(1, ge=0)


class ScoredZone(ZoneBase, ScoredEntity):
    """Zone with CIS score and derived metrics."""

    violation_count: int = Field(..., ge=0)
    freq_score: float = Field(0.0, ge=0.0, le=1.0)
    severity_score: float = Field(0.0, ge=0.0, le=1.0)
    peak_hour_frac: float = Field(0.0, ge=0.0, le=1.0)
    centrality_score: float = Field(0.0, ge=0.0, le=1.0)
    persistence_score: float = Field(0.5, ge=0.0, le=1.0)
    contrastive_explanation: str = ""
    structural_intervention: bool = False


# ---------------------------------------------------------------------------
# Domain models — Hotspots
# ---------------------------------------------------------------------------


class HotspotCluster(BaseModel, frozen=True):
    """A detected spatial hotspot cluster."""

    cluster_id: int
    centroid: GeoPoint
    violation_count: int = Field(..., ge=0)
    radius_m: float = Field(0.0, ge=0.0)
    severity: float = Field(0.0, ge=0.0, le=1.0)
    cis: float = Field(0.0, ge=0.0, le=1.0)
    tier: RiskTier = RiskTier.LOW
    fdr_certified: bool = False
    validated_pct: float = Field(0.0, ge=0.0, le=100.0)
    repeat_ratio: float = Field(1.0, ge=0.0)
    nearest_junction: Optional[str] = None
    police_station: Optional[str] = None
    dominant_violation: Optional[str] = None


# ---------------------------------------------------------------------------
# Domain models — Displacement
# ---------------------------------------------------------------------------


class SpilloverTarget(BaseModel, frozen=True):
    """A zone receiving displaced violations."""

    zone: str
    additional_violations: int = Field(0, ge=0)
    increase_pct: float = 0.0
    distance_km: float = Field(0.0, ge=0.0)
    share: float = Field(0.0, ge=0.0, description="Fraction of displaced violations (diffusion model)")


class DisplacementResult(BaseModel, frozen=True):
    """Result of enforcement displacement prediction."""

    target_zone: str
    reduction_pct: float = Field(..., ge=0, le=100)
    target_violations_reduced: int = Field(0, ge=0)
    deterred_count: int = Field(0, ge=0)
    displaced_to: list[SpilloverTarget] = []
    net_city_reduction_pct: float = 0.0
    model: str = "inverse_distance"
    recommendation: str = ""


# ---------------------------------------------------------------------------
# Domain models — Forecast
# ---------------------------------------------------------------------------


class ForecastPoint(BaseModel, frozen=True):
    """A single forecast data point."""

    week_start: str
    forecast: float = Field(..., ge=0)
    lower_95: float = Field(0.0, ge=0)
    upper_95: float = Field(0.0, ge=0)
    conformal_lower: Optional[float] = None
    conformal_upper: Optional[float] = None


class ZoneForecast(BaseModel, frozen=True):
    """Complete forecast for a zone."""

    zone: str
    points: list[ForecastPoint]
    coverage_level: float = 0.95


# ---------------------------------------------------------------------------
# Domain models — Patrol & Deployment
# ---------------------------------------------------------------------------


class PatrolStop(BaseModel, frozen=True):
    """A single stop in an optimized patrol route."""

    zone: str
    lat: float
    lon: float
    time_window: str = ""
    priority_score: float = Field(0.0, ge=0.0, le=1.0)
    expected_violations: int = Field(0, ge=0)
    distance_from_prev_km: float = Field(0.0, ge=0.0)


class PatrolRoute(BaseModel, frozen=True):
    """An optimized patrol route with stops and metrics."""

    stops: list[PatrolStop]
    total_distance_km: float = Field(0.0, ge=0.0)
    estimated_drive_minutes: float = Field(0.0, ge=0.0)
    coverage_pct: float = Field(0.0, ge=0.0, le=100.0)


class DeploymentPlan(BaseModel, frozen=True):
    """Complete deployment recommendation."""

    zones: list[ScoredZone] = []
    routes: list[PatrolRoute] = []
    recommended_officers: int = Field(1, ge=1)
    total_coverage_pct: float = Field(0.0, ge=0.0, le=100.0)


# ---------------------------------------------------------------------------
# Domain models — Alerts & Anomalies
# ---------------------------------------------------------------------------


class AnomalyAlert(BaseModel, frozen=True):
    """An anomalous zone×hour spike detected by Isolation Forest."""

    zone: str
    hour: int = Field(..., ge=0, le=23)
    day_of_week: str = ""
    violation_count: int = Field(0, ge=0)
    multiplier: float = Field(1.0, ge=0.0, description="× above zone average")
    is_anomaly: bool = True


class EnforcementBlindSpot(BaseModel, frozen=True):
    """A temporal gap in enforcement coverage."""

    zone: str
    gap_start_hour: int = Field(..., ge=0, le=23)
    gap_end_hour: int = Field(..., ge=0, le=23)
    gap_length_hours: int = Field(..., ge=0, le=24)
    blind_spot_risk: float = Field(0.0, ge=0.0, le=1.0)



# ---------------------------------------------------------------------------
# Domain models — Congestion Propagation
# ---------------------------------------------------------------------------


class PropagationMetrics(BaseModel, frozen=True):
    """Upstream delay propagation metrics from estimate_propagation()."""

    queue_length_vehicles: int = Field(..., ge=0)
    total_vehicle_hours_lost: float = Field(..., ge=0.0)
    avg_delay_per_vehicle_min: float = Field(..., ge=0.0)
    propagation_distance_m: float = Field(..., ge=0.0)
    economic_cost_inr: float = Field(..., ge=0.0)


class ZoneCongestion(BaseModel, frozen=True):
    """Full congestion analysis for one zone from compute_zone_congestion()."""

    road_type: str
    lanes: int = Field(..., ge=1, le=10)
    road_capacity_vph: int = Field(..., ge=0)
    congestion_ratio: float = Field(..., ge=0.0, le=1.0)
    lane_blockage_pct: float = Field(..., ge=0.0, le=100.0)
    vehicles_delayed_per_hour: int = Field(..., ge=0)
    avg_delay_minutes: float = Field(..., ge=0.0)
    economic_cost_daily_inr: float = Field(..., ge=0.0)


class ZoneCongestionRanked(ZoneCongestion):
    """Zone congestion with rank and metadata from compute_all_zones()."""

    zone: str
    violation_count: int = Field(..., ge=0)
    congestion_rank: int = Field(..., ge=1)
    risk_tier: str  # CRITICAL / HIGH / ELEVATED / CLEAR


class EnforcementSimulation(BaseModel, frozen=True):
    """What-if enforcement simulation from simulate_enforcement()."""

    zone: str
    reduction_pct: float = Field(..., ge=0.0, le=100.0)
    before: ZoneCongestion
    after: ZoneCongestion
    vehicles_saved_daily: int = Field(..., ge=0)
    hours_saved_daily: float = Field(..., ge=0.0)
    cost_saved_daily_inr: float = Field(..., ge=0.0)
    recovery: dict[str, Any] = Field(default_factory=dict)


class CitySummary(BaseModel, frozen=True):
    """City-wide congestion summary from get_city_summary()."""

    total_vehicle_hours_lost: float = Field(..., ge=0.0)
    total_economic_cost_daily_inr: float = Field(..., ge=0.0)
    zones_analyzed: int = Field(..., ge=0)
    vehicle_hours_saved_potential: float = Field(..., ge=0.0)
    co2_idle_daily_kg: float = Field(..., ge=0.0)
    co2_saved_potential_kg: float = Field(..., ge=0.0)
    unnamed_blind_spot_pct: float = Field(..., ge=0.0, le=100.0)
    critical_zones: int = Field(..., ge=0)
    high_zones: int = Field(..., ge=0)
    worst_zones: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Domain models — Deployment
# ---------------------------------------------------------------------------


class DeploymentRecommendation(BaseModel, frozen=True):
    """Single zone deployment recommendation from compute_recommendations()."""

    zone_name: str
    deploy_time: str
    expected_violations: int = Field(..., ge=0)
    expected_reduction: int = Field(..., ge=0)
    priority_score: float = Field(..., ge=0.0, le=1.0)
    officer_count: int = Field(..., ge=1)
    cis: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Domain models — Audit & Equity
# ---------------------------------------------------------------------------


class EquityMetrics(BaseModel, frozen=True):
    """Enforcement equity metrics from compute_equity_index()."""

    gini_coefficient: float = Field(..., ge=0.0, le=1.0)
    cv_validation_rate: float = Field(..., ge=0.0)
    over_patrolled: list[str] = []
    under_patrolled: list[str] = []


class IntegrityScore(BaseModel, frozen=True):
    """Dataset integrity score from compute_integrity_score()."""

    integrity_score: float = Field(..., ge=0.0, le=100.0)
    rejection_penalty: float = Field(..., ge=0.0)
    night_spike_penalty: float = Field(..., ge=0.0)
    ghost_zone_penalty: float = Field(..., ge=0.0)
    total_records: int = Field(..., ge=0)
    label: str  # Excellent / Good / Needs Review / Critical


class WorkloadTransfer(BaseModel, frozen=True):
    """A recommended officer transfer between stations."""

    from_station: str
    to_station: str
    officers: int = Field(..., ge=1)
    reason: str


class WorkloadPlan(BaseModel, frozen=True):
    """Workload rebalancing plan from compute_workload_rebalancing()."""

    mean_violations_per_station: float = Field(..., ge=0.0)
    balanced: int = Field(..., ge=0)
    imbalance_severity: str  # CRITICAL / HIGH / MODERATE / LOW
    transfers: list[WorkloadTransfer] = []


# ---------------------------------------------------------------------------
# Domain models — Causal Analysis
# ---------------------------------------------------------------------------


class CausalEffect(BaseModel, frozen=True):
    """Causal enforcement event from get_effectiveness() enforcement_events."""

    zone: str
    intervention_week: int = Field(..., ge=1)
    effect_pct: float
    p_value: Optional[float] = Field(None, ge=0.0, le=1.0)
    confidence: str  # HIGH / MEDIUM / LOW
    control_zone: Optional[str] = None
    interpretation: str


# ---------------------------------------------------------------------------
# Domain models — Corridors
# ---------------------------------------------------------------------------


class CorridorResult(BaseModel, frozen=True):
    """Congestion corridor from detect_corridors()."""

    corridor_id: int = Field(..., ge=1)
    name: str
    zones: list[str]
    total_violations: int = Field(..., ge=0)
    length_km: float = Field(..., ge=0.0)
    vehicles_affected_daily: int = Field(..., ge=0)
    congestion_cost_daily_inr: int = Field(..., ge=0)


# ---------------------------------------------------------------------------
# Domain models — Offenders
# ---------------------------------------------------------------------------


class OffenderProfile(BaseModel, frozen=True):
    """Repeat offender profile from top_offenders list in OffenderService."""

    vehicle_id: str
    violation_count: int = Field(..., ge=1)
    zones: list[str]
    pattern: str  # fixed_location / commuter / city_wide
    primary_zone: str


# ---------------------------------------------------------------------------
# Domain models — Temporal
# ---------------------------------------------------------------------------


class PeakWindow(BaseModel, frozen=True):
    """Peak patrol window from get_peak_patrol_window()."""

    zone: str
    peak_window_start: str  # "HH:00"
    peak_window_end: str    # "HH:00"
    peak_count: int = Field(..., ge=0)
    pct_of_total: float = Field(..., ge=0.0, le=100.0)
    dispatch_by: str = ""
    dispatch_note: str = ""


# ---------------------------------------------------------------------------
# Domain models — Prediction
# ---------------------------------------------------------------------------


class ZoneHourPrediction(BaseModel, frozen=True):
    """Single zone×hour prediction from predict_tomorrow()."""

    zone: str
    hour: int = Field(..., ge=0, le=23)
    predicted_violations: int = Field(..., ge=0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictionResult(BaseModel, frozen=True):
    """Full prediction output from predict_tomorrow()."""

    date: str
    day_of_week: str
    predictions: list[ZoneHourPrediction]
    model_metrics: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Domain models — Diffusion
# ---------------------------------------------------------------------------


class DiffusionForecast(BaseModel, frozen=True):
    """Graph-diffusion model parameters from train_diffusion_model()."""

    alpha: float
    beta: float
    sigma_m: float = Field(..., ge=0.0)
    skill_pct: float
    skill_pct_test: float
    direction_accuracy_pct: float = Field(..., ge=0.0, le=100.0)


# ---------------------------------------------------------------------------
# Domain models — Alerts
# ---------------------------------------------------------------------------


class AlertEvent(BaseModel, frozen=True):
    """A zone violation alert from get_alerts()."""

    zone: str
    count: int = Field(..., ge=0)
    severity: float = Field(..., ge=0.0, le=1.0)
    centroid_lat: float = Field(..., ge=12.0, le=14.0)
    centroid_lon: float = Field(..., ge=76.0, le=79.0)
    hour: int = Field(..., ge=0, le=23)
    minute: int = Field(..., ge=0, le=59)
    timestamp: str


# ---------------------------------------------------------------------------
# Domain models — Routing
# ---------------------------------------------------------------------------


class RoutingResult(BaseModel, frozen=True):
    """Optimised patrol route from compute_patrol_route()."""

    total_distance_km: float = Field(..., ge=0.0)
    estimated_drive_time_minutes: float = Field(..., ge=0.0)
    improvement_over_greedy_pct: float = Field(..., ge=0.0)


# ---------------------------------------------------------------------------
# Domain models — Audit Gap
# ---------------------------------------------------------------------------


class EnforcementGap(BaseModel, frozen=True):
    """Coverage gap zone from detect_enforcement_gaps()."""

    zone: str
    violation_count: int = Field(..., ge=0)
    validation_rate: float = Field(..., ge=0.0, le=1.0)
    density: float = Field(..., ge=0.0)
    gap_severity: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Domain models — Causal Analysis Result
# ---------------------------------------------------------------------------


class CausalAnalysisResult(BaseModel, frozen=True):
    """Wrapper for get_effectiveness() output."""

    enforcement_events: list[CausalEffect] = []


# ---------------------------------------------------------------------------
# Domain models — Offenders (aggregate stats)
# ---------------------------------------------------------------------------


class OffenderStats(BaseModel, frozen=True):
    """Aggregate repeat offender statistics from compute_offender_stats()."""

    total_repeat_offenders: int = Field(..., ge=0)
    violations_by_repeaters: int = Field(..., ge=0)
    violations_by_repeaters_pct: float = Field(..., ge=0.0, le=100.0)
    avg_violations_per_offender: float = Field(..., ge=0.0)
    insight: str


# ---------------------------------------------------------------------------
# Domain models — Offender Report
# ---------------------------------------------------------------------------


class OffenderReport(BaseModel, frozen=True):
    """Full offender analysis from get_top_offenders()."""

    summary: OffenderStats
    top_offenders: list[OffenderProfile] = []


class PatrolScheduleResult(BaseModel, frozen=True):
    """Full patrol schedule from get_schedule()."""

    officers: list[OfficerSchedule] = []
    coverage_pct: float = Field(..., ge=0.0, le=100.0)
    total_savings_inr: int = Field(..., ge=0)


# ---------------------------------------------------------------------------
# Domain models — Causal (raw detection & DiD output)
# ---------------------------------------------------------------------------


class EnforcementEvent(BaseModel, frozen=True):
    """Detected enforcement event from detect_enforcement_events()."""

    zone: str
    intervention_week: int = Field(..., ge=1)
    pre_mean: float = Field(..., ge=0.0)
    post_count: int = Field(..., ge=0)
    drop_pct: float = Field(..., ge=0.0, le=1.0)


class DiDResult(BaseModel, frozen=True):
    """Difference-in-Differences OLS result from difference_in_differences()."""

    effect_pct: float
    p_value: float = Field(..., ge=0.0, le=1.0)
    confidence: str  # HIGH / MEDIUM / LOW
    coefficient: float
    std_error: float = Field(..., ge=0.0)
    pre_periods: int = Field(..., ge=0)
    post_periods: int = Field(..., ge=0)


# ---------------------------------------------------------------------------
# Domain models — Explainability
# ---------------------------------------------------------------------------


class ZoneExplanation(BaseModel, frozen=True):
    """Human-readable SHAP explanation for a single zone from explain_zone_prediction()."""

    zone: str
    predicted_value: float
    explanation_text: str
    drivers: list[dict] = []


# ---------------------------------------------------------------------------
# Domain models — Anomaly / Correlation
# ---------------------------------------------------------------------------


class AstramCorrelation(BaseModel, frozen=True):
    """ASTRAM traffic event correlation from compute_astram_correlation()."""

    pearson_r: float = Field(..., ge=-1.0, le=1.0)
    p_value: float = Field(..., ge=0.0, le=1.0)
    n_zones: int = Field(..., ge=0)
    interpretation: str
    zone_comparison: list[dict] = []


# ---------------------------------------------------------------------------
# Domain models — Patterns (co-occurrence)
# ---------------------------------------------------------------------------


class CooccurrencePair(BaseModel, frozen=True):
    """A co-occurring violation type pair from get_top_cooccurrence_pairs()."""

    type_a: str
    type_b: str
    count: int = Field(..., ge=0)
    pct_of_total: float = Field(..., ge=0.0, le=100.0)


# ---------------------------------------------------------------------------
# Domain models — Patrol Schedule
# ---------------------------------------------------------------------------


class PatrolSlot(BaseModel, frozen=True):
    """A single officer patrol slot from compute_patrol_schedule()."""

    zone: str
    start_hour: int = Field(..., ge=0, le=23)
    end_hour: int = Field(..., ge=0, le=24)
    expected_savings_inr: int = Field(..., ge=0)


class OfficerSchedule(BaseModel, frozen=True):
    """Full schedule for one officer from compute_patrol_schedule()."""

    officer_id: int = Field(..., ge=1)
    schedule: list[PatrolSlot] = []


# ---------------------------------------------------------------------------
# Domain models — Walk-forward validation
# ---------------------------------------------------------------------------


class FoldResult(BaseModel, frozen=True):
    """Single fold result from walk_forward_validate()."""

    fold: int = Field(..., ge=1)
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_size: int = Field(..., ge=0)
    val_size: int = Field(..., ge=0)
    rmse: float = Field(..., ge=0.0)
    mae: float = Field(..., ge=0.0)
    r2: float


class FairnessResult(BaseModel, frozen=True):
    """Fairness feedback-loop simulation result."""

    gini_per_round: list[float]
    converges_to: float = Field(..., ge=0.0, le=1.0)
    is_stable: bool
    corrected_gini_per_round: list[float] = []
    corrected_converges_to: float = Field(0.0, ge=0.0, le=1.0)
    corrected_is_stable: bool = True

    # Frontend-compatible fields
    gini_coefficient: float = 0.0
    equity_rating: str = "Equitable"
    most_underserved: list[str] = []
    most_overserved: list[str] = []


class BiasExposure(BaseModel, frozen=True):
    """Patrol exposure metrics per zone."""

    zone: str
    device_days: int = Field(..., ge=0)
    hourly_coverage: dict[str, float] = Field(default_factory=dict)
    time_weight: float = Field(1.0, ge=0.3, le=3.0)


class PAIResult(BaseModel, frozen=True):
    """Predictive Accuracy Index result."""

    pai: float = Field(..., ge=0.0)
    pei: float = Field(..., ge=0.0, le=1.0)
    area_pct: float = Field(0.05, ge=0.0, le=1.0)
    interpretation: str = ""


class CPSATDispatch(BaseModel, frozen=True):
    """Single zone assignment from CP-SAT solver."""

    zone_name: str
    officers_assigned: int = Field(..., ge=0)
    cis: float = Field(..., ge=0.0, le=1.0)
    expected_reduction: int = Field(0, ge=0)
    equity_pct: float = Field(0.0, ge=0.0, le=100.0)



