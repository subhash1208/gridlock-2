"""Shared fixtures for service-layer unit tests.

Provides a rich synthetic DataFrame (service_df) with ALL columns that
services expect, built from a small reproducible synthetic dataset.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def service_df() -> pd.DataFrame:
    """Rich synthetic DataFrame with all columns services expect.

    50 rows, 3 zones, multiple weeks, all derived temporal columns pre-computed.
    Coordinates are valid Bengaluru-area points.
    """
    rng = np.random.default_rng(42)
    n = 50
    zones = ["Madiwala"] * 20 + ["Bellandur"] * 15 + ["Jayanagar"] * 15

    base_time = datetime(2024, 3, 1, tzinfo=timezone.utc)
    # Spread rows across ~8 weeks (56 days)
    datetimes = [base_time + timedelta(days=int(rng.integers(0, 56)), hours=int(rng.integers(0, 24))) for _ in range(n)]

    hours = [dt.hour for dt in datetimes]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_of_week = [days[dt.weekday()] for dt in datetimes]
    is_weekend = [dt.weekday() >= 5 for dt in datetimes]
    week_numbers = [dt.isocalendar().week for dt in datetimes]
    months = [dt.month for dt in datetimes]

    def hour_to_slot(h: int) -> str:
        if 6 <= h < 12:
            return "morning"
        elif 12 <= h < 18:
            return "afternoon"
        elif 18 <= h < 22:
            return "evening"
        return "night"

    violation_types_raw = rng.choice(
        ['["WRONG PARKING"]', '["NO PARKING"]', '["DOUBLE PARKING"]'],
        size=n,
    )
    violation_type_lists = [eval(v) for v in violation_types_raw]  # noqa: S307

    lats = np.where(
        np.array(zones) == "Madiwala",
        rng.uniform(12.92, 12.96, n),
        np.where(
            np.array(zones) == "Bellandur",
            rng.uniform(12.91, 12.95, n),
            rng.uniform(12.88, 12.92, n),
        ),
    )
    lons = np.where(
        np.array(zones) == "Madiwala",
        rng.uniform(77.61, 77.65, n),
        np.where(
            np.array(zones) == "Bellandur",
            rng.uniform(77.63, 77.67, n),
            rng.uniform(77.57, 77.61, n),
        ),
    )

    vehicle_types = rng.choice(["CAR", "MAXI-CAB", "AUTO-RICKSHAW", "BUS"], size=n)
    # Repeat some vehicle numbers to create repeat offenders
    vehicle_pool = [f"KA01MX{i:04d}" for i in range(20)]
    vehicle_numbers = [vehicle_pool[int(rng.integers(0, len(vehicle_pool)))] for _ in range(n)]

    validation_statuses = rng.choice(["approved", "rejected"], size=n, p=[0.8, 0.2])
    junction_names = rng.choice(["Junction A", "Junction B", "No Junction", None], size=n, p=[0.4, 0.4, 0.1, 0.1])

    # H3 cells — one per zone to keep it simple
    h3_map = {"Madiwala": "8a3d1d91b517fff", "Bellandur": "8a3d1d91b53ffff", "Jayanagar": "8a3d1d91b527fff"}
    h3_cells = [h3_map[z] for z in zones]

    df = pd.DataFrame({
        "id": [f"VIO-{i:04d}" for i in range(n)],
        "latitude": lats,
        "longitude": lons,
        "location": [f"Test Location {i}" for i in range(n)],
        "vehicle_number": vehicle_numbers,
        "vehicle_type": vehicle_types,
        "violation_type": violation_types_raw,
        "violation_type_list": violation_type_lists,
        "offence_code": ["[112]"] * n,
        "created_datetime": pd.to_datetime(datetimes),
        "police_station": zones,
        "junction_name": junction_names,
        "device_id": [f"CAM-{i:03d}" for i in range(n)],
        "validation_status": validation_statuses,
        "hour": hours,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "week_number": week_numbers,
        "month": months,
        "time_slot": [hour_to_slot(h) for h in hours],
        "h3_cell": h3_cells,
    })
    return df
