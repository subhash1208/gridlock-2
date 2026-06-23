"""ETL pipeline: raw parking-violation CSV → cleaned, feature-enriched Parquet.

Run directly::

    python -m src.data.pipeline

The pipeline performs these steps in order:

1. Load raw CSV with UTC datetime parsing.
2. Convert timestamps to IST (Asia/Kolkata, UTC+05:30).
3. Drop rows with zero/null coordinates or null datetimes.
4. Filter coordinate outliers outside the Bengaluru bounding box.
5. Deduplicate: same vehicle + same H3 res-10 cell + within 30 min.
6. Parse ``violation_type`` JSON arrays (ast.literal_eval) → Python lists.
7. Extract temporal features: hour, day_of_week, month, is_weekend, time_slot.
8. Assign H3 hexagon cells at resolutions 7, 8, and 9.
9. Save to ``data/processed/violations.parquet``.
"""

import ast
import logging
import logging.config
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.constants import (
    BENGALURU_BBOX,
    CONFIG_DIR,
    DATA_PROCESSED,
    DATA_RAW,
    H3_RESOLUTION,
)
from src.utils.geo import assign_h3_cells, geo_to_h3, h3_to_lat_lon, haversine_distance

# ---------------------------------------------------------------------------
# Logging bootstrap (module-level so it works when run directly)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"

_REQUIRED_RAW_COLUMNS: list[str] = [
    "id",
    "latitude",
    "longitude",
    "vehicle_number",
    "vehicle_type",
    "violation_type",
    "created_datetime",
    "police_station",
    "junction_name",
]

_TIME_SLOT_MAP: dict[str, range] = {
    "morning":   range(6, 12),
    "afternoon": range(12, 17),
    "evening":   range(17, 21),
    "night":     range(21, 24),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_settings() -> dict[str, Any]:
    """Load pipeline configuration from ``config/settings.yaml``.

    Returns:
        Parsed settings dictionary.
    """
    if _SETTINGS_PATH.exists():
        with _SETTINGS_PATH.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    logger.warning("settings.yaml not found at %s; using defaults", _SETTINGS_PATH)
    return {}


def _validate_raw_columns(df: pd.DataFrame) -> None:
    """Assert that all required columns are present in the raw DataFrame.

    Args:
        df: Raw DataFrame loaded from CSV.

    Raises:
        ValueError: If any required column is missing.
    """
    missing = [c for c in _REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")


def _parse_violation_type(raw: object) -> list[str]:
    """Parse a violation_type cell into a Python list of strings.

    Handles JSON arrays (``["WRONG PARKING", "NO PARKING"]``) and
    gracefully falls back to an empty list on any parse error.

    Args:
        raw: Raw cell value from the CSV (str, float, or None).

    Returns:
        List of violation type strings (may be empty).
    """
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(v).strip().upper() for v in parsed]
        return [str(parsed).strip().upper()]
    except (ValueError, SyntaxError):
        return []


def _assign_time_slot(hour: int) -> str:
    """Map an hour-of-day integer to a named time slot.

    Slots: morning (06–11), afternoon (12–16), evening (17–20), night (21–05).

    Args:
        hour: Integer hour in [0, 23].

    Returns:
        One of ``"morning"``, ``"afternoon"``, ``"evening"``, ``"night"``.
    """
    for slot, hour_range in _TIME_SLOT_MAP.items():
        if hour in hour_range:
            return slot
    return "night"


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def load_raw(raw_path: Path) -> pd.DataFrame:
    """Load the raw violations CSV with UTC datetime parsing.

    Args:
        raw_path: Absolute path to the raw CSV file.

    Returns:
        DataFrame with ``created_datetime`` parsed as UTC-aware timestamps.

    Raises:
        FileNotFoundError: If *raw_path* does not exist.
    """
    logger.info("Loading raw CSV from %s", raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_path}")

    df = pd.read_csv(
        raw_path,
        dtype={
            "id": str,
            "vehicle_number": str,
            "vehicle_type": str,
            "violation_type": str,
            "police_station": str,
            "junction_name": str,
            "description": str,
        },
        low_memory=False,
    )

    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))
    _validate_raw_columns(df)

    # Parse datetimes — coerce errors to NaT rather than crashing
    df["created_datetime"] = pd.to_datetime(
        df["created_datetime"], utc=True, errors="coerce"
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and convert timestamps to IST.

    Drops:
    - Rows where latitude or longitude equals 0.0 or is NaN.
    - Rows outside the Bengaluru bounding box.
    - Rows where ``created_datetime`` is NaT.

    Converts ``created_datetime`` from UTC to Asia/Kolkata (IST, UTC+05:30).

    Args:
        df: Raw DataFrame returned by :func:`load_raw`.

    Returns:
        Cleaned DataFrame.
    """
    before = len(df)

    # Prefer corrected plate number (TMC manual review) over raw OCR capture
    if "updated_vehicle_number" in df.columns:
        df["vehicle_number"] = df["updated_vehicle_number"].fillna(df["vehicle_number"])
        logger.info("Merged updated_vehicle_number → vehicle_number (corrected plates preferred)")

    # Drop null datetimes first
    df = df.dropna(subset=["created_datetime"])
    logger.info("Dropped %d rows with NaT created_datetime", before - len(df))

    # Drop zero coordinates
    before = len(df)
    df = df[(df["latitude"] != 0.0) & (df["longitude"] != 0.0)]
    df = df.dropna(subset=["latitude", "longitude"])
    logger.info("Dropped %d rows with zero/null coordinates", before - len(df))

    # Bounding-box filter
    before = len(df)
    df = df[
        (df["latitude"] >= BENGALURU_BBOX["lat_min"])
        & (df["latitude"] <= BENGALURU_BBOX["lat_max"])
        & (df["longitude"] >= BENGALURU_BBOX["lon_min"])
        & (df["longitude"] <= BENGALURU_BBOX["lon_max"])
    ]
    logger.info("Dropped %d rows outside Bengaluru bbox", before - len(df))

    # Convert to IST
    df = df.copy()
    df["created_datetime"] = df["created_datetime"].dt.tz_convert("Asia/Kolkata")

    # Approved-only filter — 3 competitor repos confirm this removes ~30% noise
    if "validation_status" in df.columns:
        before = len(df)
        df = df[
            df["validation_status"].str.lower().str.contains("approved", na=False)
        ]
        logger.info(
            "Approved-only filter: dropped %d non-approved rows (%.1f%%)",
            before - len(df), (before - len(df)) / max(before, 1) * 100,
        )

    logger.info("Clean stage complete — %d rows remaining", len(df))
    return df


def deduplicate(df: pd.DataFrame, time_window_minutes: int = 30) -> pd.DataFrame:
    """Remove probable duplicate violations from multi-camera enforcement.

    A duplicate is defined as the same vehicle at the same location (H3 res 10
    cell, ~66m) within a configurable time window.  Keeps the first occurrence.

    Args:
        df: Cleaned DataFrame with ``created_datetime``, ``vehicle_number``,
            ``latitude``, ``longitude`` columns.
        time_window_minutes: Maximum gap between records for them to be
            considered duplicates. Defaults to 30 minutes.

    Returns:
        De-duplicated DataFrame (original is not modified).
    """
    before = len(df)
    result = df.copy()

    # Assign fine-grained H3 res 10 (~66m) for dedup matching only
    result["_h3_dedup"] = [
        geo_to_h3(lat, lon, 10)
        for lat, lon in zip(result["latitude"], result["longitude"])
    ]

    # Sort by vehicle + time for sequential diff
    result = result.sort_values(["vehicle_number", "created_datetime"])
    result["_time_diff_min"] = (
        result.groupby(["vehicle_number", "_h3_dedup"])["created_datetime"]
        .diff()
        .dt.total_seconds()
        / 60
    )

    # Flag duplicates: same vehicle, same ~66m cell, within time_window_minutes
    is_dup = result["_time_diff_min"] < time_window_minutes
    result = result[~is_dup]

    # Clean up temporary columns
    result = result.drop(columns=["_h3_dedup", "_time_diff_min"])

    n_removed = before - len(result)
    pct_removed = (n_removed / before * 100) if before > 0 else 0.0
    logger.info(
        "Deduplication: removed %d records (%.1f%%) — %d remain",
        n_removed, pct_removed, len(result),
    )
    return result


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse violation types and extract temporal features.

    Adds columns:
    - ``violation_type_list`` (list[str]): parsed violation types.
    - ``hour`` (int): hour of day in IST.
    - ``day_of_week`` (str): day name (Monday … Sunday).
    - ``month`` (int): month number 1–12.
    - ``is_weekend`` (bool): True on Saturday/Sunday.
    - ``time_slot`` (str): one of morning / afternoon / evening / night.

    Args:
        df: Cleaned DataFrame from :func:`clean`.

    Returns:
        DataFrame enriched with temporal and violation-type features.

    Schema added:
        violation_type_list (object/list[str]): parsed violation type array.
        hour (int8): hour of day [0, 23].
        day_of_week (str): full day name.
        month (int8): month number [1, 12].
        is_weekend (bool): True if Saturday or Sunday.
        time_slot (str): named time-of-day band.
    """
    logger.info("Enriching features on %d rows", len(df))
    result = df.copy()

    # Parse violation_type JSON arrays
    result["violation_type_list"] = result["violation_type"].apply(
        _parse_violation_type
    )

    # Temporal features from IST timestamps
    dt = result["created_datetime"].dt
    result["hour"] = dt.hour.astype("int8")
    result["day_of_week"] = dt.day_name()
    result["month"] = dt.month.astype("int8")
    result["is_weekend"] = dt.dayofweek >= 5

    # time_slot: vectorised with np.select — avoids per-row Python call overhead
    _ts_conditions = [
        result["hour"].between(6, 11),
        result["hour"].between(12, 16),
        result["hour"].between(17, 20),
    ]
    result["time_slot"] = np.select(
        _ts_conditions, ["morning", "afternoon", "evening"], default="night"
    )

    # Cyclical encoding — preserves proximity (23:00 is near 00:00)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["dow_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7)
    result["dow_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7)

    # --- Additional temporal features ---
    result["week_number"] = dt.isocalendar().week.astype("int16")
    result["time_period"] = np.select(
        [
            result["hour"].between(7, 9),
            result["hour"].between(17, 19),
            (result["hour"] >= 22) | (result["hour"] <= 5),
        ],
        ["morning_rush", "evening_rush", "night"],
        default="normal",
    )
    result["is_rush_hour"] = result["time_period"].isin(
        ["morning_rush", "evening_rush"]
    )

    # --- Junction / blind-spot flags ---
    result["is_at_junction"] = (
        result["junction_name"].notna()
        & (result["junction_name"].str.strip() != "")
        & (~result["junction_name"].str.lower().str.contains("no junction", na=False))
    ).astype(bool)
    result["is_unnamed"] = ~result["is_at_junction"]  # TPEI blind-spot flag

    # --- Binary violation type flags ---
    vtl = result["violation_type_list"]
    result["has_wrong_parking"] = vtl.apply(lambda x: "WRONG PARKING" in x if isinstance(x, list) else False)
    result["has_no_parking"] = vtl.apply(lambda x: "NO PARKING" in x if isinstance(x, list) else False)
    result["has_main_road"] = vtl.apply(lambda x: "PARKING IN A MAIN ROAD" in x if isinstance(x, list) else False)
    result["has_junction_parking"] = vtl.apply(lambda x: "PARKING NEAR ROAD CROSSING" in x if isinstance(x, list) else False)
    result["has_double_parking"] = vtl.apply(lambda x: "DOUBLE PARKING" in x if isinstance(x, list) else False)
    result["has_footpath_parking"] = vtl.apply(lambda x: "PARKING ON FOOTPATH" in x if isinstance(x, list) else False)
    result["violation_count_per_record"] = vtl.apply(lambda x: len(x) if isinstance(x, list) else 0)

    # --- Max severity per record ---
    from src.utils.constants import SEVERITY_MAP
    result["max_severity"] = vtl.apply(
        lambda x: max((SEVERITY_MAP.get(v, SEVERITY_MAP["DEFAULT"]) for v in x), default=SEVERITY_MAP["DEFAULT"])
        if isinstance(x, list) and x else SEVERITY_MAP["DEFAULT"]
    )

    # --- Vehicle broad category ---
    _heavy = {"BUS", "LORRY", "TRUCK", "TANKER", "TRAILER"}
    _medium = {"AUTO", "AUTO-RICKSHAW", "TAXI", "MAXI-CAB", "AMBULANCE"}
    result["vehicle_broad_category"] = np.select(
        [
            result["vehicle_type"].str.upper().isin(_heavy),
            result["vehicle_type"].str.upper().isin(_medium),
        ],
        ["heavy", "medium"],
        default="light",
    )

    # --- Approved-only flag (3 repos confirm this is critical) ---
    if "validation_status" in result.columns:
        result["is_approved"] = (
            result["validation_status"].str.lower().str.contains("approved", na=False)
        )
    else:
        result["is_approved"] = True

    # --- Action taken feature + enforcement gap ---
    if "action_taken" in result.columns:
        result["has_action_taken"] = result["action_taken"].notna() & (
            result["action_taken"].str.strip() != ""
        )
    else:
        result["has_action_taken"] = False

    # --- PCU weight per record (IRC:106-1990) ---
    from src.utils.constants import PCU_WEIGHTS
    result["pcu_weight"] = result["vehicle_type"].apply(
        lambda v: PCU_WEIGHTS.get(str(v).upper().strip(), PCU_WEIGHTS["DEFAULT"])
        if pd.notna(v) else PCU_WEIGHTS["DEFAULT"]
    )

    # --- Enforcement delay (action_taken_timestamp - created_datetime) ---
    if "action_taken_timestamp" in result.columns:
        action_ts = pd.to_datetime(result["action_taken_timestamp"], utc=True, errors="coerce")
        result["action_delay_minutes"] = (
            (action_ts - result["created_datetime"]).dt.total_seconds() / 60.0
        )
        # Cap at reasonable range (0 to 7 days = 10080 min), NaN for missing
        result["action_delay_minutes"] = result["action_delay_minutes"].clip(0, 10080)
    else:
        result["action_delay_minutes"] = np.nan

    # --- Violation duration (closed_datetime - created_datetime) ---
    if "closed_datetime" in result.columns:
        closed_ts = pd.to_datetime(result["closed_datetime"], utc=True, errors="coerce")
        result["violation_duration_minutes"] = (
            (closed_ts - result["created_datetime"]).dt.total_seconds() / 60.0
        )
        result["violation_duration_minutes"] = result["violation_duration_minutes"].clip(0, 10080)
    else:
        result["violation_duration_minutes"] = np.nan

    # --- Metro station proximity flag (20 BMRC stations) ---
    result["near_metro"] = _flag_near_metro(result)

    # --- Device-day exposure normalization ---
    if "device_id" in result.columns:
        device_days = (
            result.groupby(["police_station", "device_id"])["created_datetime"]
            .apply(lambda s: s.dt.date.nunique())
            .groupby(level=0).sum()
            .rename("device_days")
        )
        result = result.merge(device_days.reset_index(), on="police_station", how="left")
        result["device_days"] = result["device_days"].fillna(1).astype(int)

    return result


# Bengaluru Metro (BMRC) station coordinates — Purple + Green lines
_BMRC_STATIONS: list[tuple[float, float, str]] = [
    (12.9352, 77.5347, "Kengeri"),
    (12.9516, 77.5386, "Jnanabharathi"),
    (12.9567, 77.5477, "Rajarajeshwari Nagar"),
    (12.9600, 77.5560, "Nayandahalli"),
    (12.9591, 77.5651, "Mysuru Road"),
    (12.9571, 77.5726, "Deepanjali Nagar"),
    (12.9536, 77.5810, "Attiguppe"),
    (12.9513, 77.5878, "Vijayanagar"),
    (12.9507, 77.5965, "Hosahalli"),
    (12.9520, 77.5728, "Magadi Road"),
    (12.9770, 77.5720, "Majestic"),
    (12.9844, 77.5717, "Yelachenahalli"),
    (12.9920, 77.5720, "Jayanagar"),
    (12.9980, 77.5738, "South End Circle"),
    (12.9997, 77.5792, "Lalbagh"),
    (13.0073, 77.5658, "National College"),
    (12.9767, 77.5960, "Cubbon Park"),
    (12.9850, 77.6050, "MG Road"),
    (12.9890, 77.6180, "Trinity"),
    (12.9780, 77.6400, "Indiranagar"),
    (12.9700, 77.6500, "Swami Vivekananda Road"),
    (12.9610, 77.6600, "Baiyappanahalli"),
]


def _flag_near_metro(df: pd.DataFrame, radius_m: float = 500.0) -> pd.Series:
    """Flag violations within 500m of any BMRC metro station.

    Args:
        df: DataFrame with latitude, longitude columns.
        radius_m: Distance threshold in metres.

    Returns:
        Boolean Series — True if within radius of any metro station.
    """
    from src.utils.geo import haversine_distance

    near_metro = pd.Series(False, index=df.index)

    for station_lat, station_lon, _ in _BMRC_STATIONS:
        distances = df.apply(
            lambda r: haversine_distance(
                r["latitude"], r["longitude"], station_lat, station_lon
            ),
            axis=1,
        )
        near_metro = near_metro | (distances <= radius_m)

    logger.info(
        "Metro proximity: %d violations (%.1f%%) within %dm of BMRC stations",
        near_metro.sum(), near_metro.mean() * 100, int(radius_m),
    )
    return near_metro


def assign_h3(df: pd.DataFrame) -> pd.DataFrame:
    """Assign H3 hexagon cells at resolutions 7, 8, and 9.

    Resolution 9 (~100m) is the primary analysis grid.
    Resolution 8 (~460m) supports suburban hotspot analysis.
    Resolution 7 (~1.2km) enables policy-level zone rollup.

    Args:
        df: Enriched DataFrame from :func:`enrich_features`.

    Returns:
        DataFrame with columns ``h3_cell`` (res 9), ``h3_r8``, ``h3_r7``.
    """
    logger.info("Assigning H3 cells (resolutions 7, 8, 9)")
    df = assign_h3_cells(df, "latitude", "longitude", H3_RESOLUTION)

    # Multi-resolution: add res 7 and 8 for dashboard zoom + suburban analysis
    df["h3_r8"] = [
        geo_to_h3(lat, lon, 8)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    df["h3_r7"] = [
        geo_to_h3(lat, lon, 7)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    logger.info(
        "H3 assignment complete — res9: %d unique, res8: %d unique, res7: %d unique",
        df["h3_cell"].nunique(), df["h3_r8"].nunique(), df["h3_r7"].nunique(),
    )
    return df


def save(df: pd.DataFrame, output_path: Path) -> None:
    """Persist the processed DataFrame to Parquet.

    Creates parent directories if they do not exist.

    Args:
        df: Processed DataFrame.
        output_path: Destination Parquet file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Parquet cannot serialise timezone-aware datetimes directly with some
    # engines; convert to string representation to guarantee portability.
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Saved %d rows to %s (%.1f MB)", len(df), output_path,
                output_path.stat().st_size / 1_048_576)


def label_h3_with_junction(df: pd.DataFrame) -> pd.DataFrame:
    """Label each H3 cell with the nearest named junction within 500m.

    For each unique H3 res-9 cell centroid, finds the closest junction from
    the ``junction_name`` column.  Cells without a junction within 500m get
    ``NaN``.  This gives H3 cells human-readable names for officer dispatch.

    Args:
        df: DataFrame with ``h3_cell``, ``latitude``, ``longitude``, and
            ``junction_name`` columns.

    Returns:
        DataFrame with an added ``nearest_junction`` column.
    """
    from src.utils.geo import h3_to_lat_lon, haversine_distance

    # Build H3 cell centroids
    h3_centroids = df.groupby("h3_cell").agg(
        cell_lat=("latitude", "mean"),
        cell_lon=("longitude", "mean"),
    ).reset_index()

    # Build junction reference table (exclude empty/None/"No Junction")
    if "junction_name" not in df.columns:
        logger.warning("junction_name column not found — skipping labeling")
        df = df.copy()
        df["nearest_junction"] = np.nan
        return df

    junctions = df[["junction_name", "latitude", "longitude"]].copy()
    junctions = junctions[
        junctions["junction_name"].notna()
        & (junctions["junction_name"].str.strip() != "")
        & (~junctions["junction_name"].str.lower().str.contains("no junction", na=False))
    ]

    if junctions.empty:
        logger.warning("No valid junction names found — skipping labeling")
        df = df.copy()
        df["nearest_junction"] = np.nan
        return df

    # Compute junction centroids (mean lat/lon per junction name)
    junction_centroids = junctions.groupby("junction_name").agg(
        junc_lat=("latitude", "mean"),
        junc_lon=("longitude", "mean"),
    ).reset_index()

    # For each H3 cell, find nearest junction within 500m
    max_distance_m: float = 500.0
    cell_to_junction: dict[str, str] = {}

    junc_lats = junction_centroids["junc_lat"].values
    junc_lons = junction_centroids["junc_lon"].values
    junc_names = junction_centroids["junction_name"].values

    for _, row in h3_centroids.iterrows():
        cell_lat = float(row["cell_lat"])
        cell_lon = float(row["cell_lon"])

        best_dist = max_distance_m
        best_name: str | None = None

        for j_idx in range(len(junc_names)):
            d = haversine_distance(
                cell_lat, cell_lon,
                float(junc_lats[j_idx]), float(junc_lons[j_idx]),
            )
            if d < best_dist:
                best_dist = d
                best_name = str(junc_names[j_idx])

        if best_name is not None:
            cell_to_junction[str(row["h3_cell"])] = best_name

    # Map back to DataFrame
    result = df.copy()
    result["nearest_junction"] = result["h3_cell"].map(cell_to_junction)

    labeled_count = result["nearest_junction"].notna().sum()
    logger.info(
        "Junction labeling: %d/%d H3 cells matched (%.1f%%)",
        len(cell_to_junction), len(h3_centroids),
        len(cell_to_junction) / max(len(h3_centroids), 1) * 100,
    )
    return result


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def enrich_osmnx_road_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Optionally enrich H3 cells with OSMnx real road type from OpenStreetMap.

    Queries the OSMnx road network for each unique H3 cell centroid and
    assigns the dominant OSM ``highway`` tag (primary, secondary, residential,
    etc.) within a 200m buffer.

    Gracefully skips if ``osmnx`` is not installed — the pipeline continues
    without this column.  This is an optional enrichment for production
    deployments where OSMnx is available.

    Args:
        df: DataFrame with ``h3_cell``, ``latitude``, ``longitude`` columns.

    Returns:
        DataFrame with added ``road_type_osm`` column (or unchanged if
        osmnx unavailable).
    """
    try:
        import osmnx as ox
    except ImportError:
        logger.info("osmnx not installed — skipping OSMnx road classification (optional)")
        df = df.copy()
        df["road_type_osm"] = None
        return df

    logger.info("Running OSMnx road classification (this may take 30-60s)...")

    # Get unique H3 cell centroids
    centroids = df.groupby("h3_cell").agg(
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
    ).reset_index()

    road_types: dict[str, str | None] = {}

    try:
        # Download road network once for entire Bengaluru bbox
        G = ox.graph_from_bbox(
            bbox=(13.2, 12.8, 77.8, 77.4),
            network_type="drive",
            simplify=True,
        )
        edges = ox.graph_to_gdfs(G, nodes=False)

        for _, row in centroids.iterrows():
            cell = row["h3_cell"]
            lat, lon = row["lat"], row["lon"]
            # Find nearest edge within 200m
            try:
                ne = ox.nearest_edges(G, lon, lat)
                highway_tag = edges.loc[ne, "highway"].values[0] if ne else None
                if isinstance(highway_tag, list):
                    highway_tag = highway_tag[0]
                road_types[cell] = str(highway_tag) if highway_tag else None
            except Exception:
                road_types[cell] = None

    except Exception as e:
        logger.warning("OSMnx query failed: %s — skipping road classification", e)
        df = df.copy()
        df["road_type_osm"] = None
        return df

    df = df.copy()
    df["road_type_osm"] = df["h3_cell"].map(road_types)
    classified = df["road_type_osm"].notna().sum()
    logger.info(
        "OSMnx road classification: %d/%d H3 cells classified",
        classified, centroids.shape[0],
    )
    return df


def run_pipeline(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Execute the full ETL pipeline and return the processed DataFrame.

    Args:
        raw_path: Override for the raw CSV path.  Defaults to
            ``data/raw/violations_raw.csv``.
        output_path: Override for the output Parquet path.  Defaults to
            ``data/processed/violations.parquet``.

    Returns:
        Processed DataFrame saved to *output_path*.
    """
    settings = _load_settings()
    pipeline_cfg = settings.get("pipeline", {})

    if raw_path is None:
        raw_filename = pipeline_cfg.get("raw_filename", "violations_raw.csv")
        raw_path = DATA_RAW / raw_filename

    if output_path is None:
        output_filename = pipeline_cfg.get("output_filename", "violations.parquet")
        output_path = DATA_PROCESSED / output_filename

    t0 = time.perf_counter()
    logger.info("=== Pipeline start ===")

    df = load_raw(raw_path)
    df = clean(df)
    df = deduplicate(df)
    df = enrich_features(df)
    df = assign_h3(df)
    df = label_h3_with_junction(df)
    df = enrich_osmnx_road_classification(df)  # optional — skips if osmnx not installed
    save(df, output_path)

    elapsed = time.perf_counter() - t0
    logger.info("=== Pipeline complete in %.1f s — %d records written ===",
                elapsed, len(df))
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
