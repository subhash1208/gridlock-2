"""Pure congestion modeling functions.

Models how illegal parking reduces road capacity based on road
characteristics. Zero I/O, zero side effects, zero config reads.
"""

import logging
from typing import Any

from src.core.types import PropagationMetrics, ZoneCongestion

logger = logging.getLogger(__name__)

# Road capacity constants (vehicles per hour per lane)
ROAD_CAPACITY_VPH: dict[str, int] = {
    "arterial": 1800,
    "secondary": 1200,
    "residential": 600,
    "service": 200,
}

# Keywords for road classification from location strings
_ARTERIAL_KEYWORDS: list[str] = [
    "main road", "highway", "ring road", "outer ring",
    "national highway", "state highway", "arterial",
]
_RESIDENTIAL_KEYWORDS: list[str] = [
    "cross", "layout", "stage", "colony", "nagar",
    "extension", "block", "phase",
]
_SERVICE_KEYWORDS: list[str] = [
    "market", "complex", "mall", "commercial", "bazaar",
]


def classify_road_type(location: str) -> str:
    """Classify road type from a location string using keyword matching.

    Args:
        location: Address or location description string.

    Returns:
        One of "arterial", "secondary", "residential", "service".
    """
    loc_lower = location.lower() if location else ""

    for kw in _ARTERIAL_KEYWORDS:
        if kw in loc_lower:
            return "arterial"
    for kw in _SERVICE_KEYWORDS:
        if kw in loc_lower:
            return "service"
    for kw in _RESIDENTIAL_KEYWORDS:
        if kw in loc_lower:
            return "residential"
    return "secondary"


def get_road_capacity(road_type: str, lanes: int = 2) -> int:
    """Return total vehicles/hour capacity for a road.

    Args:
        road_type: One of "arterial", "secondary", "residential", "service".
        lanes: Number of lanes (default 2).

    Returns:
        Total hourly vehicle capacity (capacity_per_lane × lanes).
    """
    per_lane = ROAD_CAPACITY_VPH.get(road_type, 1200)
    return per_lane * lanes


def compute_congestion_ratio(
    violation_count: int,
    road_capacity_vph: int,
    hours: float = 12.0,
) -> float:
    """Compute the congestion ratio: violations / (capacity × hours).

    Higher values indicate worse congestion impact. Capped at 1.0.

    Args:
        violation_count: Total violations in the zone.
        road_capacity_vph: Road capacity in vehicles per hour.
        hours: Active hours per day (default 12).

    Returns:
        Congestion ratio in [0.0, 1.0].
    """
    if road_capacity_vph <= 0 or hours <= 0:
        return 0.0
    ratio = violation_count / (road_capacity_vph * hours)
    return min(ratio, 1.0)


def estimate_lane_blockage(
    violation_count: int,
    lanes: int,
    avg_duration_hours: float = 0.75,
) -> float:
    """Estimate fraction of road capacity blocked by parked vehicles.

    Each illegally parked vehicle blocks 1/lanes of the road for the
    average violation duration.

    Args:
        violation_count: Number of violations (simultaneous estimate).
        lanes: Number of road lanes.
        avg_duration_hours: Average time a vehicle remains parked (default 45 min).

    Returns:
        Lane blockage fraction in [0.0, 1.0].
    """
    if lanes <= 0:
        return 0.0
    # Estimate concurrent violations (violations spread over 12 active hours)
    concurrent = violation_count * avg_duration_hours / 12.0
    blockage = concurrent / lanes
    return min(blockage, 1.0)


def estimate_propagation(
    lane_blockage_fraction: float,
    road_capacity_vph: int,
    duration_hours: float = 0.75,
) -> PropagationMetrics:
    """Estimate upstream delay propagation using simplified shockwave theory.

    When a lane is blocked, vehicles queue behind the obstruction. Queue
    builds at a rate proportional to capacity × blockage fraction.

    Args:
        lane_blockage_fraction: Fraction of road blocked [0.0, 1.0].
        road_capacity_vph: Road capacity in vehicles per hour.
        duration_hours: Average blockage duration (default 45 min).

    Returns:
        PropagationMetrics with queue length, delay, and economic cost.
    """
    if lane_blockage_fraction <= 0 or road_capacity_vph <= 0:
        return PropagationMetrics(
            queue_length_vehicles=0,
            total_vehicle_hours_lost=0.0,
            avg_delay_per_vehicle_min=0.0,
            propagation_distance_m=0.0,
            economic_cost_inr=0.0,
        )

    # Queue buildup rate = vehicles arriving that can't pass
    buildup_rate = road_capacity_vph * lane_blockage_fraction
    queue_length = int(buildup_rate * duration_hours)

    # Average delay per vehicle in the queue
    remaining_capacity = road_capacity_vph * (1 - lane_blockage_fraction)
    if remaining_capacity > 0:
        avg_delay_hours = (queue_length / 2) / remaining_capacity
    else:
        avg_delay_hours = duration_hours
    avg_delay_min = avg_delay_hours * 60

    # Total vehicle-hours lost
    total_vh_lost = queue_length * avg_delay_hours

    # Physical queue distance (7m per vehicle average)
    propagation_m = queue_length * 7.0

    # Economic cost: ₹2.5 per minute per vehicle delayed
    cost_inr = queue_length * avg_delay_min * 2.5

    return PropagationMetrics(
        queue_length_vehicles=queue_length,
        total_vehicle_hours_lost=round(total_vh_lost, 2),
        avg_delay_per_vehicle_min=round(avg_delay_min, 2),
        propagation_distance_m=round(propagation_m, 1),
        economic_cost_inr=round(cost_inr, 2),
    )


def compute_zone_congestion(
    violation_count: int,
    location: str,
    peak_hour_fraction: float = 0.3,
    lanes: int = 2,
) -> ZoneCongestion:
    """Full congestion analysis for one zone.

    Combines road classification, capacity estimation, congestion ratio,
    lane blockage, and propagation into a single output.

    Args:
        violation_count: Total violations in the zone.
        location: Representative location string for road classification.
        peak_hour_fraction: Fraction of violations during rush hours.
        lanes: Assumed lane count (default 2).

    Returns:
        ZoneCongestion with complete congestion metrics.
    """
    road_type = classify_road_type(location)
    capacity = get_road_capacity(road_type, lanes)
    congestion_ratio = compute_congestion_ratio(violation_count, capacity)
    blockage = estimate_lane_blockage(violation_count, lanes)
    propagation = estimate_propagation(blockage, capacity)

    # Vehicles delayed per hour during peak
    vehicles_delayed_per_hour = int(capacity * blockage * peak_hour_fraction)

    # Daily economic cost (12 active hours)
    daily_cost = propagation.economic_cost_inr * 12.0

    return ZoneCongestion(
        road_type=road_type,
        lanes=lanes,
        road_capacity_vph=capacity,
        congestion_ratio=round(congestion_ratio, 4),
        lane_blockage_pct=round(blockage * 100, 2),
        vehicles_delayed_per_hour=vehicles_delayed_per_hour,
        avg_delay_minutes=propagation.avg_delay_per_vehicle_min,
        economic_cost_daily_inr=round(daily_cost, 2),
    )


# ---------------------------------------------------------------------------
# Greenshields Traffic Flow Model + LWR Shockwave Theory
# ---------------------------------------------------------------------------
# Provides physically-grounded capacity loss estimation using established
# traffic flow theory (Greenshields 1935, Lighthill-Whitham-Richards 1955).
# ---------------------------------------------------------------------------

# Bengaluru urban arterial defaults (IRC:106-1990 compatible)
DEFAULT_FREE_FLOW_SPEED_KMH: float = 45.0   # v_f for urban arterials
DEFAULT_JAM_DENSITY_VPH_LANE: float = 150.0  # k_j vehicles/km/lane
DEFAULT_ROAD_LANES: int = 2


def greenshields_flow(
    density: float,
    v_free: float = DEFAULT_FREE_FLOW_SPEED_KMH,
    k_jam: float = DEFAULT_JAM_DENSITY_VPH_LANE,
) -> tuple[float, float]:
    """Compute speed and flow using Greenshields' linear speed-density model.

    The fundamental diagram of traffic flow:
        v(k) = v_f × (1 - k / k_j)
        q(k) = k × v(k)

    Maximum capacity q_max = v_f × k_j / 4 at critical density k_c = k_j / 2.

    Args:
        density: Current traffic density (vehicles per km per lane).
        v_free: Free-flow speed in km/h. Default 45 for Bengaluru arterials.
        k_jam: Jam density in vehicles/km/lane. Default 150.

    Returns:
        Tuple of (speed_kmh, flow_vph_lane):
            speed_kmh: Vehicle speed at given density.
            flow_vph_lane: Traffic flow rate (vehicles/hour/lane).

    References:
        Greenshields, B.D. (1935). "A study of traffic capacity."
    """
    import numpy as np
    density = np.clip(density, 0.0, k_jam)
    speed = v_free * (1.0 - density / k_jam)
    flow = density * speed
    return float(speed), float(flow)


def lwr_shockwave_velocity(
    q_upstream: float,
    k_upstream: float,
    q_downstream: float,
    k_downstream: float,
) -> float:
    """Compute shockwave propagation velocity using LWR theory.

    The shockwave velocity describes how fast a queue propagates upstream
    from a bottleneck (e.g., illegally parked vehicles reducing capacity).
    Negative values indicate upstream propagation.

    Args:
        q_upstream: Flow rate upstream (free-flow region), veh/hr/lane.
        k_upstream: Density upstream, veh/km/lane.
        q_downstream: Flow rate in congested region, veh/hr/lane.
        k_downstream: Density in congested region, veh/km/lane.

    Returns:
        Shockwave velocity in km/h. Negative = propagates upstream.

    References:
        Lighthill & Whitham (1955); Richards (1956).
    """
    dk = k_downstream - k_upstream
    if abs(dk) < 1e-9:
        return 0.0
    return (q_downstream - q_upstream) / dk


def compute_physics_congestion(
    violation_count: int,
    v_free: float = DEFAULT_FREE_FLOW_SPEED_KMH,
    k_jam: float = DEFAULT_JAM_DENSITY_VPH_LANE,
    road_lanes: int = DEFAULT_ROAD_LANES,
    observation_hours: float = 1.0,
    severity_weight: float = 1.0,
) -> dict[str, float]:
    """Full physics-informed congestion analysis for one zone.

    Uses Greenshields fundamental diagram to compute capacity loss and
    LWR shockwave theory to estimate upstream queue length in km.

    This replaces heuristic scoring with physically-grounded metrics:
    - capacity_loss_pct: % of road capacity lost (vs our previous ratio)
    - queue_length_km: how far the queue propagates upstream
    - shockwave_velocity_kmh: queue growth speed

    Args:
        violation_count: Total violations in the zone.
        v_free: Free-flow speed km/h.
        k_jam: Jam density vehicles/km/lane.
        road_lanes: Number of lanes.
        observation_hours: Time window for queue calculation.
        severity_weight: Multiplier for violation severity (1.0 = neutral).

    Returns:
        Dictionary with physics-based congestion metrics.

    Schema:
        capacity_free_vph (float): Maximum capacity under free-flow.
        capacity_bottleneck_vph (float): Reduced capacity due to parking.
        capacity_loss_pct (float): Percentage of capacity lost [0, 100].
        shockwave_velocity_kmh (float): Queue propagation speed.
        queue_length_km (float): Estimated upstream queue length.
        physics_score (float): Composite physics-informed impact score.
    """
    import numpy as np

    # Maximum capacity under Greenshields: q_max at critical density k_c = k_j/2
    k_critical = k_jam / 2.0
    _, q_max = greenshields_flow(k_critical, v_free, k_jam)

    # Effective lane reduction (logistic saturation model)
    lane_eq_blocked = violation_count * 0.4 / road_lanes
    blockage_fraction = float(1.0 - np.exp(-0.05 * lane_eq_blocked))
    blockage_fraction = min(blockage_fraction, 0.95)

    # Bottleneck capacity
    effective_lanes = road_lanes * (1.0 - blockage_fraction)
    capacity_free = q_max * road_lanes
    capacity_bottleneck = q_max * effective_lanes

    # Capacity loss
    capacity_loss_pct = (
        (capacity_free - capacity_bottleneck) / capacity_free * 100.0
        if capacity_free > 0 else 0.0
    )

    # Shockwave analysis
    # Upstream: 70% of critical density (typical peak-hour demand)
    k_upstream = k_critical * 0.7
    _, q_upstream = greenshields_flow(k_upstream, v_free, k_jam)

    # Downstream: solve for k from the bottleneck capacity
    # Quadratic: (v_f/k_j)k² - v_f*k + q_bottleneck/effective_lanes = 0
    a_coeff = v_free / k_jam
    b_coeff = -v_free
    q_per_lane = capacity_bottleneck / max(effective_lanes, 0.01)
    c_coeff = q_per_lane

    discriminant = b_coeff**2 - 4 * a_coeff * c_coeff
    if discriminant >= 0:
        k_downstream = (-b_coeff + np.sqrt(discriminant)) / (2 * a_coeff)
    else:
        k_downstream = k_jam

    # Compute shockwave velocity
    _, q_up = greenshields_flow(k_upstream, v_free, k_jam)
    _, q_dn = greenshields_flow(k_downstream, v_free, k_jam)
    w = lwr_shockwave_velocity(q_up, k_upstream, q_dn, k_downstream)

    # Queue length = |shockwave_velocity| × observation time
    queue_length_km = abs(w) * observation_hours

    # Composite physics score (capacity loss × queue severity × severity weight)
    physics_score = (capacity_free - capacity_bottleneck) * (
        1.0 + queue_length_km / 5.0
    ) * severity_weight

    return {
        "capacity_free_vph": round(capacity_free, 1),
        "capacity_bottleneck_vph": round(capacity_bottleneck, 1),
        "capacity_loss_pct": round(capacity_loss_pct, 2),
        "shockwave_velocity_kmh": round(w, 3),
        "queue_length_km": round(queue_length_km, 3),
        "physics_score": round(physics_score, 1),
    }


# ---------------------------------------------------------------------------
# BPR Delay Model (Bureau of Public Roads, 1964 — still used in HCM 2010)
# ---------------------------------------------------------------------------

def bpr_delay_multiplier(
    lane_capacity_reduction_pct: float,
    alpha: float = 0.15,
    beta: float = 2.0,
) -> float:
    """Compute the BPR travel time delay multiplier.

    The Bureau of Public Roads (1964) equation models how travel time
    increases as demand approaches and exceeds capacity. Standard parameters
    α=0.15, β=4 for freeways; α=0.15, β=2 for urban arterials.

    Formula:
        delay_multiplier = 1 + α × (1 / (1 - LCR/100))^β

    A multiplier of 2.0 means travel time doubles vs free-flow.

    Args:
        lane_capacity_reduction_pct: % of lane capacity lost [0, 100).
            Must be < 100 (total blockage → infinite delay).
        alpha: BPR calibration parameter (default 0.15).
        beta: BPR exponent (default 2.0 for urban arterials).

    Returns:
        Travel time multiplier (≥ 1.0). Higher = worse congestion.

    References:
        Bureau of Public Roads (1964). Traffic Assignment Manual.
        HCM 2010, Chapter 11.
    """
    # Prevent division by zero (cap at 95% reduction)
    lcr_frac = min(lane_capacity_reduction_pct / 100.0, 0.95)
    volume_capacity_ratio = 1.0 / (1.0 - lcr_frac)
    return 1.0 + alpha * (volume_capacity_ratio ** beta)


def log_scaled_density_score(
    violation_count: float,
    max_count: float,
) -> float:
    """Compute log-scaled density score to handle extreme skew.

    Raw normalization (count/max) gives 0.001 for everything except the
    top 1-2 zones when the distribution is heavily skewed (e.g., Upparpet
    33K vs median zone 2K). Log scaling compresses the range so that
    differences between mid-tier zones are visible.

    Args:
        violation_count: This zone's violation count.
        max_count: Maximum violation count across all zones.

    Returns:
        Score in [0, 1]. Log-compressed relative density.
    """
    import numpy as np
    if max_count <= 0:
        return 0.0
    return float(np.log1p(violation_count) / np.log1p(max_count))


def compute_daily_pcu_blockage(
    total_violations: int,
    avg_pcu_weight: float,
    active_days: int,
    peak_hour_fraction: float,
) -> float:
    """Compute daily PCU blockage load for a zone.

    Estimates the aggregate daily road-space consumed by illegally parked
    vehicles, weighted by vehicle size (PCU) and peak-hour concentration.

    Formula:
        daily_pcu = (total_violations × avg_pcu / active_days) × (0.5 + 1.5 × peak_frac)

    Higher peak_frac means violations concentrate during busy hours,
    amplifying the effective blockage.

    Args:
        total_violations: Total violation count in the zone.
        avg_pcu_weight: Mean PCU weight of vehicles in the zone.
        active_days: Number of distinct days with violations.
        peak_hour_fraction: Fraction of violations during rush hours.

    Returns:
        Daily PCU blockage load (higher = more road blocked per day).
    """
    if active_days <= 0:
        return 0.0
    base_pcu_per_day = (total_violations * avg_pcu_weight) / active_days
    # Peak amplification: zones that concentrate during rush hours block more
    amplification = 0.5 + 1.5 * peak_hour_fraction
    return round(base_pcu_per_day * amplification, 1)
