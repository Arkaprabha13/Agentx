"""Shared pytest fixtures for the AgentX test suite.

All agent fixtures mock ChatGroq at construction so tests run without
a real GROQ_API_KEY.
"""

import sys
sys.path.insert(0, "d:/EURON_PROJECT")

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch

# Patch ChatGroq globally before any agent modules are imported so that
# instantiating an agent never needs an API key.
_chatgroq_patcher = patch(
    "langchain_groq.ChatGroq",
    return_value=MagicMock(),
)
_chatgroq_patcher.start()

from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.agents.compliance import ComplianceAnalysisAgent
from agentx.core.agent_manager import AgentManager
from agentx.core.memory import MemoryStore
from agentx.core.orchestrator import AgentOrchestrator


# -- Core component fixtures ------------------------------------------------

@pytest.fixture
def memory_store():
    """Fresh in-memory MemoryStore."""
    return MemoryStore()


@pytest.fixture
def agent_manager():
    """Fresh AgentManager with no agents registered."""
    return AgentManager()


@pytest.fixture
def contract_agent():
    """ContractReviewAgent — ChatGroq mocked, no API key needed."""
    return ContractReviewAgent(agent_id="cr-test", name="Test Contract Reviewer")


@pytest.fixture
def risk_agent():
    """RiskAnalysisAgent — ChatGroq mocked, no API key needed."""
    return RiskAnalysisAgent(agent_id="ra-test", name="Test Risk Analyst")


@pytest.fixture
def compliance_agent():
    """ComplianceAnalysisAgent — ChatGroq mocked, no API key needed."""
    return ComplianceAnalysisAgent(agent_id="ca-test", name="Test Compliance Analyst")


@pytest.fixture
def populated_manager(agent_manager, contract_agent, risk_agent, compliance_agent):
    """AgentManager with all three agent types registered."""
    agent_manager.register_agent(contract_agent)
    agent_manager.register_agent(risk_agent)
    agent_manager.register_agent(compliance_agent)
    return agent_manager


@pytest.fixture
def orchestrator(populated_manager, memory_store):
    """AgentOrchestrator wired to a populated manager and memory store."""
    return AgentOrchestrator(populated_manager, memory_store)
