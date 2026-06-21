"""Pure congestion modeling functions.

Models how illegal parking reduces road capacity based on road
characteristics. Zero I/O, zero side effects, zero config reads.
"""

import logging
from typing import Any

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
) -> dict[str, float]:
    """Estimate upstream delay propagation using simplified shockwave theory.

    When a lane is blocked, vehicles queue behind the obstruction. Queue
    builds at a rate proportional to capacity × blockage fraction.

    Args:
        lane_blockage_fraction: Fraction of road blocked [0.0, 1.0].
        road_capacity_vph: Road capacity in vehicles per hour.
        duration_hours: Average blockage duration (default 45 min).

    Returns:
        Dictionary with propagation metrics:
            queue_length_vehicles (int): Estimated vehicle queue.
            total_vehicle_hours_lost (float): Aggregate delay.
            avg_delay_per_vehicle_min (float): Per-vehicle delay.
            propagation_distance_m (float): Queue length in metres.
            economic_cost_inr (float): ₹ cost at ₹2.5/min/vehicle.
    """
    if lane_blockage_fraction <= 0 or road_capacity_vph <= 0:
        return {
            "queue_length_vehicles": 0,
            "total_vehicle_hours_lost": 0.0,
            "avg_delay_per_vehicle_min": 0.0,
            "propagation_distance_m": 0.0,
            "economic_cost_inr": 0.0,
        }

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

    return {
        "queue_length_vehicles": queue_length,
        "total_vehicle_hours_lost": round(total_vh_lost, 2),
        "avg_delay_per_vehicle_min": round(avg_delay_min, 2),
        "propagation_distance_m": round(propagation_m, 1),
        "economic_cost_inr": round(cost_inr, 2),
    }


def compute_zone_congestion(
    violation_count: int,
    location: str,
    peak_hour_fraction: float = 0.3,
    lanes: int = 2,
) -> dict[str, Any]:
    """Full congestion analysis for one zone.

    Combines road classification, capacity estimation, congestion ratio,
    lane blockage, and propagation into a single output.

    Args:
        violation_count: Total violations in the zone.
        location: Representative location string for road classification.
        peak_hour_fraction: Fraction of violations during rush hours.
        lanes: Assumed lane count (default 2).

    Returns:
        Dictionary with complete congestion metrics.
    """
    road_type = classify_road_type(location)
    capacity = get_road_capacity(road_type, lanes)
    congestion_ratio = compute_congestion_ratio(violation_count, capacity)
    blockage = estimate_lane_blockage(violation_count, lanes)
    propagation = estimate_propagation(blockage, capacity)

    # Vehicles delayed per hour during peak
    vehicles_delayed_per_hour = int(capacity * blockage * peak_hour_fraction)

    # Daily economic cost (12 active hours)
    daily_cost = propagation["economic_cost_inr"] * 12.0

    return {
        "road_type": road_type,
        "lanes": lanes,
        "road_capacity_vph": capacity,
        "congestion_ratio": round(congestion_ratio, 4),
        "lane_blockage_pct": round(blockage * 100, 2),
        "vehicles_delayed_per_hour": vehicles_delayed_per_hour,
        "avg_delay_minutes": propagation["avg_delay_per_vehicle_min"],
        "economic_cost_daily_inr": round(daily_cost, 2),
    }
