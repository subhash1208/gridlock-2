"""Shared pytest fixtures for the Namma Traffic Lens test suite."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.core.config import get_settings


# ---------------------------------------------------------------------------
# FastAPI app fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def app() -> Any:
    """Create a FastAPI test application instance (fresh per test).

    Returns:
        FastAPI: Configured test application.
    """
    from src.api.main import create_app

    return create_app()


# ---------------------------------------------------------------------------
# Async HTTP client — uses ASGI transport (no network required)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture()
async def client(app: Any) -> AsyncGenerator[AsyncClient, None]:
    """Yield an httpx AsyncClient connected to the test app via ASGI transport.

    No actual network connections are made. The full ASGI lifespan runs,
    initialising DuckDB and structured logging.

    Args:
        app: The FastAPI application from the `app` fixture.

    Yields:
        AsyncClient: Configured async HTTP client for endpoint testing.
    """
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        yield ac


# ---------------------------------------------------------------------------
# Sample violation data fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_violation_data() -> pd.DataFrame:
    """Return a small, clean DataFrame of parking violation records.

    Suitable for unit testing services and data-processing functions without
    loading the full 298K-row production dataset.

    Returns:
        pd.DataFrame: 10-row sample with all required columns and valid
            Bengaluru-area coordinates.
    """
    data: list[dict[str, Any]] = [
        {
            "id": f"VIO-{i:04d}",
            "latitude": 12.9716 + (i * 0.001),
            "longitude": 77.5946 + (i * 0.001),
            "location": f"MG Road junction {i}, Bengaluru",
            "vehicle_number": f"KA01MX{i:04d}",
            "vehicle_type": "CAR" if i % 2 == 0 else "MAXI-CAB",
            "violation_type": '["WRONG PARKING"]' if i % 3 != 0 else '["NO PARKING"]',
            "offence_code": "[112]",
            "created_datetime": datetime(2024, 6, 1, 8 + (i % 12), 0, 0, tzinfo=timezone.utc),
            "police_station": "Madiwala" if i < 5 else "Bellandur",
            "junction_name": f"Junction {i}",
            "device_id": f"CAM-00{i}",
            "validation_status": "approved",
        }
        for i in range(10)
    ]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Settings cache teardown — ensures test isolation
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    """Clear the lru_cache on get_settings before each test.

    Prevents settings leakage between tests that modify environment variables.
    """
    get_settings.cache_clear()
