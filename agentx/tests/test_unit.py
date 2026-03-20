"""Unit tests for AgentX schemas, MemoryStore, AgentManager, and Config."""

import pytest
from agentx.models.schemas import (
    TaskRequest, AgentState, AgentResponse, MemoryRecord,
    AgentRegistrationRequest, AgentInfo,
    TaskStatus, AgentStatus, AgentType,
)
from agentx.core.config import Settings


# ===================================================================
# Pydantic Schema Tests
# ===================================================================

class TestTaskRequest:
    def test_default_task_id_generated(self):
        req = TaskRequest(input_data="Review this contract")
        assert req.task_id  # UUID auto-generated
        assert req.agent_type == AgentType.GENERAL

    def test_custom_fields(self):
        req = TaskRequest(
            task_id="custom-123",
            input_data="NDA review",
            agent_type=AgentType.CONTRACT_REVIEW,
            metadata={"priority": "high"},
        )
        assert req.task_id == "custom-123"
        assert req.metadata["priority"] == "high"

    def test_empty_input_rejected(self):
        with pytest.raises(Exception):
            TaskRequest(input_data="")


class TestAgentResponse:
    def test_completed_response(self):
        resp = AgentResponse(
            task_id="t-1",
            output_data="Analysis complete",
            status=TaskStatus.COMPLETED,
            execution_time_ms=42.5,
        )
        assert resp.status == TaskStatus.COMPLETED
        assert resp.errors == []

    def test_failed_response(self):
        resp = AgentResponse(
            task_id="t-2",
            output_data="",
            status=TaskStatus.FAILED,
            errors=["LLM timeout"],
        )
        assert len(resp.errors) == 1


class TestAgentState:
    def test_default_values(self):
        state = AgentState()
        assert state.status == TaskStatus.PENDING
        assert state.agent_type == AgentType.GENERAL
        assert state.errors == []
        assert state.history == []


class TestEnums:
    def test_task_status_values(self):
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.COMPLETED.value == "completed"

    def test_agent_type_includes_compliance(self):
        assert AgentType.COMPLIANCE_ANALYSIS.value == "compliance_analysis"

    def test_agent_status_values(self):
        assert AgentStatus.IDLE.value == "idle"
        assert AgentStatus.BUSY.value == "busy"


# ===================================================================
# MemoryStore Tests
# ===================================================================

class TestMemoryStore:
    def test_save_and_load(self, memory_store):
        record = memory_store.save_context("agent-1", "conv-1", {"key": "value"})
        assert record.agent_id == "agent-1"
        loaded = memory_store.load_context("agent-1", "conv-1")
        assert loaded is not None
        assert loaded.data["key"] == "value"

    def test_load_nonexistent(self, memory_store):
        assert memory_store.load_context("nope", "nope") is None

    def test_delete_context(self, memory_store):
        memory_store.save_context("a", "c", {"x": 1})
        assert memory_store.delete_context("a", "c") is True
        assert memory_store.load_context("a", "c") is None

    def test_delete_nonexistent(self, memory_store):
        assert memory_store.delete_context("nope", "nope") is False

    def test_list_conversations(self, memory_store):
        memory_store.save_context("a", "c1", {})
        memory_store.save_context("a", "c2", {})
        convs = memory_store.list_conversations("a")
        assert set(convs) == {"c1", "c2"}

    def test_clear_agent(self, memory_store):
        memory_store.save_context("a", "c1", {})
        memory_store.save_context("a", "c2", {})
        count = memory_store.clear_agent("a")
        assert count == 2
        assert memory_store.list_conversations("a") == []

    def test_clear_all(self, memory_store):
        memory_store.save_context("a", "c", {})
        memory_store.save_context("b", "c", {})
        memory_store.clear_all()
        assert memory_store.load_context("a", "c") is None
        assert memory_store.load_context("b", "c") is None

    def test_overwrite_existing(self, memory_store):
        memory_store.save_context("a", "c", {"v": 1})
        memory_store.save_context("a", "c", {"v": 2})
        loaded = memory_store.load_context("a", "c")
        assert loaded.data["v"] == 2


# ===================================================================
# AgentManager Tests
# ===================================================================

class TestAgentManager:
    def test_register_and_get(self, agent_manager, contract_agent):
        agent_manager.register_agent(contract_agent)
        assert agent_manager.get_agent("cr-test") is contract_agent

    def test_duplicate_raises(self, agent_manager, contract_agent):
        agent_manager.register_agent(contract_agent)
        with pytest.raises(ValueError, match="already registered"):
            agent_manager.register_agent(contract_agent)

    def test_get_nonexistent(self, agent_manager):
        assert agent_manager.get_agent("nope") is None

    def test_get_by_type(self, populated_manager):
        agent = populated_manager.get_agent_by_type(AgentType.CONTRACT_REVIEW)
        assert agent is not None
        assert type(agent).__name__ == "ContractReviewAgent"

    def test_get_by_type_compliance(self, populated_manager):
        agent = populated_manager.get_agent_by_type(AgentType.COMPLIANCE_ANALYSIS)
        assert agent is not None
        assert type(agent).__name__ == "ComplianceAnalysisAgent"

    def test_list_agents(self, populated_manager):
        agents = populated_manager.list_agents()
        assert len(agents) == 3
        types = {a.agent_type for a in agents}
        assert AgentType.CONTRACT_REVIEW in types
        assert AgentType.RISK_ANALYSIS in types
        assert AgentType.COMPLIANCE_ANALYSIS in types

    def test_remove_agent(self, agent_manager, contract_agent):
        agent_manager.register_agent(contract_agent)
        assert agent_manager.remove_agent("cr-test") is True
        assert agent_manager.get_agent("cr-test") is None

    def test_remove_nonexistent(self, agent_manager):
        assert agent_manager.remove_agent("nope") is False

    def test_count(self, populated_manager):
        assert populated_manager.count == 3


# ===================================================================
# Config Tests
# ===================================================================

class TestConfig:
    def test_defaults(self):
        settings = Settings()
        assert settings.groq_model == "qwen/qwen3-32b"
        assert settings.groq_temperature == 0.2
        assert settings.memory_backend == "dict"
        assert settings.max_chunk_tokens == 28000
