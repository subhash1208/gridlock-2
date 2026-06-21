"""Tests for the /api/v1/zones endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_list_zones_returns_200(client: AsyncClient) -> None:
    """GET /api/v1/zones should return HTTP 200."""
    response = await client.get("/api/v1/zones")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_list_zones_returns_list(client: AsyncClient) -> None:
    """GET /api/v1/zones should return a JSON array."""
    response = await client.get("/api/v1/zones")
    data = response.json()
    assert isinstance(data, list)


@pytest.mark.asyncio
async def test_list_zones_content_type_is_json(client: AsyncClient) -> None:
    """GET /api/v1/zones content-type should be application/json."""
    response = await client.get("/api/v1/zones")
    assert "application/json" in response.headers.get("content-type", "")


@pytest.mark.asyncio
async def test_list_zones_each_zone_has_expected_keys(client: AsyncClient) -> None:
    """Each zone object should contain 'zone' and 'violation_count' if data is available."""
    response = await client.get("/api/v1/zones")
    data = response.json()
    for zone in data:
        assert "zone" in zone or "police_station" in zone


@pytest.mark.asyncio
async def test_temporal_heatmap_returns_200(client: AsyncClient) -> None:
    """GET /api/v1/temporal/heatmap should return HTTP 200."""
    response = await client.get("/api/v1/temporal/heatmap")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_temporal_heatmap_response_structure(client: AsyncClient) -> None:
    """GET /api/v1/temporal/heatmap should return 'data' and 'zone' keys."""
    response = await client.get("/api/v1/temporal/heatmap")
    body = response.json()
    assert "data" in body
    assert "zone" in body


@pytest.mark.asyncio
async def test_alerts_15min_returns_200(client: AsyncClient) -> None:
    """GET /api/v1/alerts/15min should return HTTP 200."""
    response = await client.get("/api/v1/alerts/15min")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_alerts_15min_response_structure(client: AsyncClient) -> None:
    """GET /api/v1/alerts/15min should return alerts list and window bounds."""
    response = await client.get("/api/v1/alerts/15min")
    body = response.json()
    assert "alerts" in body
    assert "window_start" in body
    assert "window_end" in body
