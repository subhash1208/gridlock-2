"""Tests for the /health endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_returns_200(client: AsyncClient) -> None:
    """GET /health should return HTTP 200."""
    response = await client.get("/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_returns_status_ok(client: AsyncClient) -> None:
    """GET /health body should contain status='ok'."""
    response = await client.get("/health")
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_health_returns_version(client: AsyncClient) -> None:
    """GET /health body should contain a non-empty version string."""
    response = await client.get("/health")
    data = response.json()
    assert "version" in data
    assert len(data["version"]) > 0


@pytest.mark.asyncio
async def test_health_returns_timestamp(client: AsyncClient) -> None:
    """GET /health body should contain a timestamp field."""
    response = await client.get("/health")
    data = response.json()
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_health_content_type_is_json(client: AsyncClient) -> None:
    """GET /health should respond with application/json content-type."""
    response = await client.get("/health")
    assert "application/json" in response.headers.get("content-type", "")


@pytest.mark.asyncio
async def test_health_version_matches_expected(client: AsyncClient) -> None:
    """GET /health version should match the configured application version."""
    from src.core.config import get_settings

    settings = get_settings()
    response = await client.get("/health")
    data = response.json()
    assert data["version"] == settings.VERSION
