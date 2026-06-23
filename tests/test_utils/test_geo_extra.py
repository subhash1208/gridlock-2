"""Extra coverage for src/utils/geo.py — assign_h3_cells function."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src.utils.geo import assign_h3_cells


def _base_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"latitude": [12.9716, 12.9352], "longitude": [77.5946, 77.6245]}
    )


def test_assign_h3_cells_adds_column() -> None:
    df = _base_df()
    result = assign_h3_cells(df)
    assert "h3_cell" in result.columns


def test_assign_h3_cells_valid_coords_non_empty() -> None:
    df = _base_df()
    result = assign_h3_cells(df)
    assert all(len(c) > 0 for c in result["h3_cell"])


def test_assign_h3_cells_non_finite_coords_return_empty_string() -> None:
    df = pd.DataFrame(
        {"latitude": [float("nan"), math.inf], "longitude": [77.5946, 77.6245]}
    )
    result = assign_h3_cells(df)
    assert all(c == "" for c in result["h3_cell"])


def test_assign_h3_cells_does_not_modify_input() -> None:
    df = _base_df()
    original_cols = list(df.columns)
    assign_h3_cells(df)
    assert list(df.columns) == original_cols


def test_assign_h3_cells_custom_resolution() -> None:
    df = _base_df()
    r8 = assign_h3_cells(df, resolution=8)
    r9 = assign_h3_cells(df, resolution=9)
    # Different resolutions produce different cell IDs
    assert list(r8["h3_cell"]) != list(r9["h3_cell"])


def test_assign_h3_cells_custom_col_names() -> None:
    df = pd.DataFrame({"lat": [12.97], "lng": [77.59]})
    result = assign_h3_cells(df, lat_col="lat", lon_col="lng")
    assert len(result["h3_cell"].iloc[0]) > 0
