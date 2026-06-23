"""Project-wide constants for Namma Traffic Lens."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR: Path = PROJECT_ROOT / "config"

# ---------------------------------------------------------------------------
# Geospatial
# ---------------------------------------------------------------------------
BENGALURU_CENTER: tuple[float, float] = (12.9716, 77.5946)

BENGALURU_BBOX: dict[str, float] = {
 "lat_min": 12.8,
 "lat_max": 13.2,
 "lon_min": 77.4,
 "lon_max": 77.8,
}

H3_RESOLUTION: int = 9

# ---------------------------------------------------------------------------
# Violation severity weights (0.0 = least severe, 1.0 = most severe)
# ---------------------------------------------------------------------------
_DEFAULT_SEVERITY: dict[str, float] = {
 "WRONG PARKING": 0.7,
 "NO PARKING": 0.9,
 "PARKING ON FOOTPATH": 0.8,
 "PARKING NEAR ROAD CROSSING": 0.75,
 "PARKING NEAR SCHOOL": 0.85,
 "PARKING NEAR HOSPITAL": 0.85,
 "PARKING NEAR BUS STOP": 0.8,
 "PARKING NEAR JUNCTION": 0.8,
 "PARKING BLOCKING DRIVEWAY": 0.75,
 "DOUBLE PARKING": 0.9,
 "DEFAULT": 0.5,
}


def _load_severity_from_yaml() -> dict[str, float]:
    """Load severity_weights from config/settings.yaml at runtime."""
    import yaml
    settings_path = CONFIG_DIR / "settings.yaml"
    if settings_path.exists():
        try:
            with settings_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            weights = cfg.get("severity_weights")
            if isinstance(weights, dict) and weights:
                return {str(k).upper(): float(v) for k, v in weights.items()}
        except Exception:
            pass
    return _DEFAULT_SEVERITY.copy()


SEVERITY_MAP: dict[str, float] = _load_severity_from_yaml()

# ---------------------------------------------------------------------------
# Temporal
# ---------------------------------------------------------------------------
# Morning peak: 07:00–09:59 Evening peak: 17:00–19:59
RUSH_HOURS: set[int] = set(range(7, 10)) | set(range(17, 20))

DAYS_OF_WEEK: tuple[str, ...] = (
 "Monday",
 "Tuesday",
 "Wednesday",
 "Thursday",
 "Friday",
 "Saturday",
 "Sunday",
)

# ---------------------------------------------------------------------------
# Clustering defaults (overridable via config/settings.yaml)
# ---------------------------------------------------------------------------
HDBSCAN_MIN_CLUSTER_SIZE: int = 5
HDBSCAN_MIN_SAMPLES: int = 3

EARTH_RADIUS_METERS: float = 6_371_000.0

# ---------------------------------------------------------------------------
# Passenger Car Units (PCU) — IRC:106-1990 standard vehicle equivalents
# ---------------------------------------------------------------------------
# PCU converts mixed traffic into equivalent car units for capacity analysis.
# Higher PCU = larger physical footprint = more road capacity consumed.
PCU_WEIGHTS: dict[str, float] = {
    "BUS": 3.0,
    "TANKER": 3.0,
    "TRUCK": 3.0,
    "LORRY": 3.0,
    "TIPPER": 2.5,
    "MAXI-CAB": 2.0,
    "VAN": 1.8,
    "LMV": 1.5,
    "LMV-NT": 1.5,
    "PASSENGER AUTO": 1.2,
    "CAR": 1.2,
    "JEEP": 1.2,
    "TAXI": 1.2,
    "AUTO-RICKSHAW": 1.0,
    "AUTO": 1.0,
    "MOTOR CYCLE": 0.6,
    "SCOOTER": 0.6,
    "MOPED": 0.6,
    "BICYCLE": 0.3,
    "DEFAULT": 1.0,
}
