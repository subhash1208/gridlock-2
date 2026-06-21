"""Unit tests for the ETL data pipeline (src.data.pipeline).

Tests use a synthetic mini-DataFrame to avoid depending on the 109 MB raw CSV,
making the test suite fast and CI-friendly.
"""

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.data.pipeline import (
    _assign_time_slot,
    _parse_violation_type,
    clean,
    enrich_features,
    load_raw,
)
from src.utils.constants import BENGALURU_BBOX


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def raw_df() -> pd.DataFrame:
    """Minimal synthetic raw DataFrame matching the real CSV schema."""
    data = {
        "id": ["FKID000001", "FKID000002", "FKID000003", "FKID000004", "FKID000005"],
        "latitude":  [12.9716,  0.0,    12.5000, 12.9254, 13.1500],
        "longitude": [77.5946, 77.5946, 77.6000, 77.6185, 77.7200],
        "location": ["Loc A", "Loc B", "Loc C", "Loc D", "Loc E"],
        "vehicle_number": ["KA01AB1234"] * 5,
        "vehicle_type": ["CAR"] * 5,
        "description": ["NULL"] * 5,
        "violation_type": [
            '["WRONG PARKING", "PARKING NEAR ROAD CROSSING"]',
            '["NO PARKING"]',
            '["DOUBLE PARKING"]',
            '["PARKING ON FOOTPATH"]',
            '["NO PARKING"]',
        ],
        "offence_code": ["[112]"] * 5,
        "created_datetime": [
            "2023-11-20 00:28:46+00",
            "2023-11-21 08:15:00+00",
            "2023-11-22 17:00:00+00",
            "2023-11-23 22:45:00+00",
            "2023-11-24 06:00:00+00",
        ],
        "closed_datetime": [None] * 5,
        "modified_datetime": [None] * 5,
        "device_id": ["FKDEV00000"] * 5,
        "created_by_id": ["FKUSR00000"] * 5,
        "center_code": [9] * 5,
        "police_station": ["Madiwala", "Bellandur", "Jayanagar", "Madiwala", "Bellandur"],
        "data_sent_to_scita": ["TRUE"] * 5,
        "junction_name": ["No Junction"] * 5,
        "action_taken_timestamp": [None] * 5,
        "data_sent_to_scita_timestamp": [None] * 5,
        "updated_vehicle_number": [None] * 5,
        "updated_vehicle_type": [None] * 5,
        "validation_status": ["approved"] * 5,
        "validation_timestamp": [None] * 5,
    }
    df = pd.DataFrame(data)
    # Parse datetime with UTC so it looks exactly like load_raw output
    df["created_datetime"] = pd.to_datetime(df["created_datetime"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Tests: coordinate cleaning
# ---------------------------------------------------------------------------

class TestClean:
    """Tests for the clean() pipeline stage."""

    def test_drops_zero_latitude_rows(self, raw_df: pd.DataFrame) -> None:
        """Row with latitude=0.0 must be removed."""
        cleaned = clean(raw_df)
        assert 0.0 not in cleaned["latitude"].values

    def test_drops_bbox_outliers(self, raw_df: pd.DataFrame) -> None:
        """Row with latitude=12.5 (outside Bengaluru bbox) must be removed."""
        cleaned = clean(raw_df)
        assert (cleaned["latitude"] >= BENGALURU_BBOX["lat_min"]).all()
        assert (cleaned["latitude"] <= BENGALURU_BBOX["lat_max"]).all()
        assert (cleaned["longitude"] >= BENGALURU_BBOX["lon_min"]).all()
        assert (cleaned["longitude"] <= BENGALURU_BBOX["lon_max"]).all()

    def test_row_count_after_cleaning(self, raw_df: pd.DataFrame) -> None:
        """Two rows should be removed: lat=0.0 (idx 1) and lat=12.5 (idx 2)."""
        cleaned = clean(raw_df)
        assert len(cleaned) == 3

    def test_datetime_converted_to_ist(self, raw_df: pd.DataFrame) -> None:
        """created_datetime should be timezone-aware IST after clean()."""
        cleaned = clean(raw_df)
        tzname = str(cleaned["created_datetime"].dt.tz)
        assert "Asia/Kolkata" in tzname or "UTC+05:30" in tzname or "IST" in tzname


# ---------------------------------------------------------------------------
# Tests: violation_type parsing
# ---------------------------------------------------------------------------

class TestParseViolationType:
    """Tests for _parse_violation_type helper."""

    def test_parses_single_item_array(self) -> None:
        result = _parse_violation_type('["NO PARKING"]')
        assert result == ["NO PARKING"]

    def test_parses_multi_item_array(self) -> None:
        result = _parse_violation_type('["WRONG PARKING", "PARKING NEAR ROAD CROSSING"]')
        assert result == ["WRONG PARKING", "PARKING NEAR ROAD CROSSING"]

    def test_handles_null_string(self) -> None:
        assert _parse_violation_type("NULL") == []

    def test_handles_empty_string(self) -> None:
        assert _parse_violation_type("") == []

    def test_handles_none(self) -> None:
        assert _parse_violation_type(None) == []  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tests: temporal feature extraction
# ---------------------------------------------------------------------------

class TestEnrichFeatures:
    """Tests for the enrich_features() pipeline stage."""

    def test_temporal_columns_added(self, raw_df: pd.DataFrame) -> None:
        """All temporal feature columns must be present after enrichment."""
        cleaned = clean(raw_df)
        enriched = enrich_features(cleaned)
        expected_cols = {"hour", "day_of_week", "month", "is_weekend", "time_slot"}
        assert expected_cols.issubset(set(enriched.columns))

    def test_violation_type_list_parsed(self, raw_df: pd.DataFrame) -> None:
        """violation_type_list must be a list of strings after enrichment."""
        cleaned = clean(raw_df)
        enriched = enrich_features(cleaned)
        for vlist in enriched["violation_type_list"]:
            assert isinstance(vlist, list)
            for item in vlist:
                assert isinstance(item, str)

    def test_hour_range_valid(self, raw_df: pd.DataFrame) -> None:
        """hour column must be in [0, 23]."""
        cleaned = clean(raw_df)
        enriched = enrich_features(cleaned)
        assert enriched["hour"].between(0, 23).all()

    def test_time_slot_values(self, raw_df: pd.DataFrame) -> None:
        """time_slot must be one of the four defined bands."""
        cleaned = clean(raw_df)
        enriched = enrich_features(cleaned)
        valid_slots = {"morning", "afternoon", "evening", "night"}
        assert set(enriched["time_slot"].unique()).issubset(valid_slots)


# ---------------------------------------------------------------------------
# Tests: time-slot helper
# ---------------------------------------------------------------------------

class TestAssignTimeSlot:
    """Tests for _assign_time_slot helper."""

    @pytest.mark.parametrize("hour,expected", [
        (6,  "morning"),
        (11, "morning"),
        (12, "afternoon"),
        (16, "afternoon"),
        (17, "evening"),
        (20, "evening"),
        (21, "night"),
        (3,  "night"),
        (0,  "night"),
    ])
    def test_slot_assignment(self, hour: int, expected: str) -> None:
        assert _assign_time_slot(hour) == expected
