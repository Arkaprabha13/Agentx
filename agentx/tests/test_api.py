"""API endpoint tests using httpx AsyncClient against the FastAPI app."""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, patch

from httpx import AsyncClient, ASGITransport

from agentx.main import app


# ===================================================================
# Fixtures
# ===================================================================

@pytest_asyncio.fixture
async def client():
    """Async HTTP client wired to the FastAPI ASGI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ===================================================================
# Health Check
# ===================================================================

class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "healthy"}


# ===================================================================
# Agents
# ===================================================================

class TestAgentsEndpoint:
    @pytest.mark.asyncio
    async def test_list_agents(self, client):
        resp = await client.get("/agents")
        assert resp.status_code == 200
        agents = resp.json()
        assert isinstance(agents, list)
        assert len(agents) >= 3  # contract, risk, compliance defaults
        types = {a["agent_type"] for a in agents}
        assert "contract_review" in types
        assert "risk_analysis" in types
        assert "compliance_analysis" in types

    @pytest.mark.asyncio
    async def test_register_agent(self, client):
        resp = await client.post("/agents", json={
            "agent_id": "test-reg-cr",
            "agent_type": "contract_review",
            "name": "Test Registered Agent",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["agent_id"] == "test-reg-cr"
        assert data["name"] == "Test Registered Agent"

    @pytest.mark.asyncio
    async def test_register_duplicate_fails(self, client):
        body = {
            "agent_id": "dup-agent",
            "agent_type": "risk_analysis",
            "name": "Dup Agent",
        }
        resp1 = await client.post("/agents", json=body)
        assert resp1.status_code == 201
        resp2 = await client.post("/agents", json=body)
        assert resp2.status_code == 400


# ===================================================================
# Tasks
# ===================================================================

class TestTasksEndpoint:
    @pytest.mark.asyncio
    async def test_submit_task_empty_input(self, client):
        resp = await client.post("/tasks", json={
            "input_data": "   ",
            "agent_type": "contract_review",
        })
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_get_task_not_found(self, client):
        resp = await client.get("/tasks/nonexistent-id")
        assert resp.status_code == 404


# ===================================================================
# Logs
# ===================================================================

class TestLogsEndpoint:
    @pytest.mark.asyncio
    async def test_logs_not_found(self, client):
        resp = await client.get("/logs/nonexistent-id")
        assert resp.status_code == 404


# ===================================================================
# Dashboard
# ===================================================================

class TestDashboard:
    @pytest.mark.asyncio
    async def test_dashboard_serves_html(self, client):
        resp = await client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
