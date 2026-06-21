"""Geospatial utility functions for Namma Traffic Lens.

All coordinate pairs follow the order (latitude, longitude) throughout this
module — never swapped.  Distances are computed via the Haversine formula so
they are meaningful on the curved earth surface.
"""

import logging
import math

import h3
import pandas as pd

from src.utils.constants import BENGALURU_BBOX, BENGALURU_CENTER, EARTH_RADIUS_METERS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal h3-py version adapters (v3 ↔ v4 API)
# ---------------------------------------------------------------------------

def geo_to_h3(lat: float, lon: float, resolution: int) -> str:
    """Return an H3 cell index, compatible with h3-py v3 and v4.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        resolution: H3 resolution level (0–15).

    Returns:
        H3 cell index string.
    """
    if hasattr(h3, "latlng_to_cell"):          # h3-py >= 4.x
        return h3.latlng_to_cell(lat, lon, resolution)
    return h3.geo_to_h3(lat, lon, resolution)  # h3-py 3.x


def _h3_to_geo(h3_index: str) -> tuple[float, float]:
    """Return (lat, lon) centre of an H3 cell, compatible with h3-py v3 and v4.

    Args:
        h3_index: Valid H3 cell index string.

    Returns:
        Tuple of (latitude, longitude) in decimal degrees.
    """
    if hasattr(h3, "cell_to_latlng"):          # h3-py >= 4.x
        return h3.cell_to_latlng(h3_index)
    return h3.h3_to_geo(h3_index)              # h3-py 3.x


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def assign_h3_cells(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    resolution: int = 9,
) -> pd.DataFrame:
    """Assign H3 hexagon cell indices to every row in *df*.

    Rows with non-finite coordinates receive an empty string.  The function
    never modifies the input DataFrame (Copy-on-Write safe).

    Args:
        df: Input DataFrame containing coordinate columns.
        lat_col: Name of the latitude column (default ``"latitude"``).
        lon_col: Name of the longitude column (default ``"longitude"``).
        resolution: H3 resolution level.  Resolution 9 gives ≈ 100 m hexagons.

    Returns:
        DataFrame with an added ``h3_cell`` (str) column.

    Schema added:
        h3_cell (str): H3 cell index at the requested resolution,
                       or empty string for invalid coordinates.
    """
    logger.info(
        "Assigning H3 cells at resolution %d to %d rows", resolution, len(df)
    )

    def _row_to_h3(row: pd.Series) -> str:
        lat, lon = float(row[lat_col]), float(row[lon_col])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return ""
        try:
            return geo_to_h3(lat, lon, resolution)
        except Exception:
            return ""

    result = df.copy()
    result["h3_cell"] = result[[lat_col, lon_col]].apply(_row_to_h3, axis=1)
    empty_count = (result["h3_cell"] == "").sum()
    logger.info("H3 assignment complete — empty cells: %d", empty_count)
    return result


def is_within_bbox(lat: float, lon: float) -> bool:
    """Return True if the coordinate falls inside the Bengaluru bounding box.

    Uses ``BENGALURU_BBOX`` from :mod:`src.utils.constants`.

    Args:
        lat: Latitude in decimal degrees (WGS84).
        lon: Longitude in decimal degrees (WGS84).

    Returns:
        True when the point is inside the bounding box, False otherwise.
    """
    return (
        BENGALURU_BBOX["lat_min"] <= lat <= BENGALURU_BBOX["lat_max"]
        and BENGALURU_BBOX["lon_min"] <= lon <= BENGALURU_BBOX["lon_max"]
    )


def haversine_distance(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute the Haversine great-circle distance between two points.

    Coordinate order is always (latitude, longitude) — never swapped.

    Args:
        lat1: Latitude of point A in decimal degrees.
        lon1: Longitude of point A in decimal degrees.
        lat2: Latitude of point B in decimal degrees.
        lon2: Longitude of point B in decimal degrees.

    Returns:
        Distance in metres.
    """
    lat1_r = math.radians(lat1)
    lon1_r = math.radians(lon1)
    lat2_r = math.radians(lat2)
    lon2_r = math.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METERS * math.asin(math.sqrt(a))


def h3_to_lat_lon(h3_index: str) -> tuple[float, float]:
    """Return the (latitude, longitude) of the centre of an H3 cell.

    Args:
        h3_index: Valid H3 cell index string.

    Returns:
        Tuple of (latitude, longitude) in decimal degrees.
    """
    return _h3_to_geo(h3_index)


def distance_to_city_center(lat: float, lon: float) -> float:
    """Return Haversine distance (metres) from a point to ``BENGALURU_CENTER``.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.

    Returns:
        Distance in metres from Bengaluru city centre.
    """
    return haversine_distance(lat, lon, BENGALURU_CENTER[0], BENGALURU_CENTER[1])
