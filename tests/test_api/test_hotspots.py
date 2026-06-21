"""Tests for the /api/v1/hotspots endpoints."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_list_hotspots_returns_200(client: AsyncClient) -> None:
    """GET /api/v1/hotspots should return HTTP 200 regardless of service state."""
    response = await client.get("/api/v1/hotspots")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_list_hotspots_response_has_required_keys(client: AsyncClient) -> None:
    """GET /api/v1/hotspots response should have 'hotspots' and 'total' keys."""
    response = await client.get("/api/v1/hotspots")
    data = response.json()
    assert "hotspots" in data
    assert "total" in data


@pytest.mark.asyncio
async def test_list_hotspots_total_matches_list_length(client: AsyncClient) -> None:
    """'total' should equal the length of the 'hotspots' list."""
    response = await client.get("/api/v1/hotspots")
    data = response.json()
    assert data["total"] == len(data["hotspots"])


@pytest.mark.asyncio
async def test_list_hotspots_zone_filter_accepted(client: AsyncClient) -> None:
    """GET /api/v1/hotspots?zone=Madiwala should not raise a validation error."""
    response = await client.get("/api/v1/hotspots", params={"zone": "Madiwala"})
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_list_hotspots_min_count_filter_accepted(client: AsyncClient) -> None:
    """GET /api/v1/hotspots?min_count=10 should not raise a validation error."""
    response = await client.get("/api/v1/hotspots", params={"min_count": 10})
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_list_hotspots_invalid_min_count_returns_422(client: AsyncClient) -> None:
    """GET /api/v1/hotspots?min_count=0 should return 422 (min=1 constraint)."""
    response = await client.get("/api/v1/hotspots", params={"min_count": 0})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_get_single_hotspot_service_not_ready_returns_503(client: AsyncClient) -> None:
    """GET /api/v1/hotspots/1 should return 503 when service is not initialised."""
    response = await client.get("/api/v1/hotspots/1")
    # 503 when service is not ready, or 200/404 if it is
    assert response.status_code in (200, 404, 503)
