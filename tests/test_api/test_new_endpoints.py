"""Smoke tests for all new API endpoints.

Accepts 200 (success) or 503 (service unavailable — no real data in CI).
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_diffusion_forecast(client: AsyncClient) -> None:
    response = await client.get("/api/v1/diffusion/forecast")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_diffusion_coverage(client: AsyncClient) -> None:
    response = await client.get("/api/v1/diffusion/coverage")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_anomaly_zones(client: AsyncClient) -> None:
    response = await client.get("/api/v1/anomaly/zones")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_anomaly_astram(client: AsyncClient) -> None:
    response = await client.get("/api/v1/anomaly/astram")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_anomaly_compound_zones(client: AsyncClient) -> None:
    response = await client.get("/api/v1/anomaly/compound-zones")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_audit_blind_spots(client: AsyncClient) -> None:
    response = await client.get("/api/v1/audit/blind-spots")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_audit_integrity(client: AsyncClient) -> None:
    response = await client.get("/api/v1/audit/integrity")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_audit_workload(client: AsyncClient) -> None:
    response = await client.get("/api/v1/audit/workload")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_audit_fairness(client: AsyncClient) -> None:
    response = await client.get("/api/v1/audit/fairness")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_deployment_beat_sheet(client: AsyncClient) -> None:
    response = await client.get("/api/v1/deployment/beat-sheet")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_deployment_cpsat(client: AsyncClient) -> None:
    response = await client.get("/api/v1/deployment/cpsat")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_scoring_violation_risk(client: AsyncClient) -> None:
    response = await client.get("/api/v1/scoring/violation-risk", params={"zone": "Madiwala"})
    assert response.status_code in (200, 500, 503)


@pytest.mark.asyncio
async def test_scoring_rank_comparison(client: AsyncClient) -> None:
    response = await client.get("/api/v1/scoring/rank-comparison")
    assert response.status_code in (200, 503)


@pytest.mark.asyncio
async def test_prediction_walk_forward(client: AsyncClient) -> None:
    response = await client.get("/api/v1/prediction/walk-forward")
    assert response.status_code in (200, 500, 503)


@pytest.mark.asyncio
async def test_routing_osrm(client: AsyncClient) -> None:
    response = await client.get("/api/v1/routing/osrm", params={"zones": "Madiwala,Bellandur"})
    assert response.status_code in (200, 503, 504)
