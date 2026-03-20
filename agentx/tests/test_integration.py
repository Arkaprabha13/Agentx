"""Integration tests for the LangGraph workflow (LLM calls mocked)."""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, patch

from agentx.models.schemas import AgentType, TaskRequest, TaskStatus


# ===================================================================
# Full Workflow Tests
# ===================================================================

class TestContractReviewWorkflow:
    @pytest.mark.asyncio
    async def test_successful_contract_review(self, orchestrator, contract_agent):
        mock_output = "## Contract Analysis\n\n**Key Clauses:** NDA, IP Assignment\n**Risk:** Low"
        with patch.object(contract_agent, "invoke_llm", new_callable=AsyncMock, return_value=mock_output):
            req = TaskRequest(
                input_data="This NDA agreement between Party A and Party B...",
                agent_type=AgentType.CONTRACT_REVIEW,
            )
            result = await orchestrator.run_workflow(req)

        assert result.status == TaskStatus.COMPLETED
        assert "Contract Analysis" in result.output_data
        assert result.execution_time_ms is not None
        assert result.execution_time_ms > 0
        assert not result.errors

    @pytest.mark.asyncio
    async def test_result_cached(self, orchestrator, contract_agent):
        with patch.object(contract_agent, "invoke_llm", new_callable=AsyncMock, return_value="OK"):
            req = TaskRequest(input_data="Test", agent_type=AgentType.CONTRACT_REVIEW)
            result = await orchestrator.run_workflow(req)

        cached = orchestrator.get_task_result(req.task_id)
        assert cached is not None
        assert cached.task_id == result.task_id


class TestRiskAnalysisWorkflow:
    @pytest.mark.asyncio
    async def test_successful_risk_analysis(self, orchestrator, risk_agent):
        mock_output = "## Risk Report\n\n**Overall Rating:** Medium\n**Score:** 6/10"
        with patch.object(risk_agent, "invoke_llm", new_callable=AsyncMock, return_value=mock_output):
            req = TaskRequest(
                input_data="Employment agreement with non-compete clause...",
                agent_type=AgentType.RISK_ANALYSIS,
            )
            result = await orchestrator.run_workflow(req)

        assert result.status == TaskStatus.COMPLETED
        assert "Risk Report" in result.output_data


class TestComplianceWorkflow:
    @pytest.mark.asyncio
    async def test_successful_compliance_analysis(self, orchestrator, compliance_agent):
        mock_output = "## Compliance Report\n\nGDPR: Compliant\nHIPAA: Non-Compliant\nScore: 65/100"
        with patch.object(compliance_agent, "invoke_llm", new_callable=AsyncMock, return_value=mock_output):
            req = TaskRequest(
                input_data="Data processing agreement for EU customers...",
                agent_type=AgentType.COMPLIANCE_ANALYSIS,
            )
            result = await orchestrator.run_workflow(req)

        assert result.status == TaskStatus.COMPLETED
        assert "Compliance Report" in result.output_data


# ===================================================================
# Log Retrieval Tests
# ===================================================================

class TestLogs:
    @pytest.mark.asyncio
    async def test_logs_generated(self, orchestrator, contract_agent):
        with patch.object(contract_agent, "invoke_llm", new_callable=AsyncMock, return_value="OK"):
            req = TaskRequest(input_data="Test", agent_type=AgentType.CONTRACT_REVIEW)
            await orchestrator.run_workflow(req)

        logs = orchestrator.get_logs(req.task_id)
        assert len(logs) > 0
        stages = {log.stage for log in logs}
        assert "route_task" in stages
        assert "process_task" in stages
        assert "save_memory" in stages
        assert "finalise" in stages

    @pytest.mark.asyncio
    async def test_logs_empty_for_unknown_task(self, orchestrator):
        assert orchestrator.get_logs("nonexistent-task") == []


# ===================================================================
# Memory Persistence Tests
# ===================================================================

class TestMemoryPersistence:
    @pytest.mark.asyncio
    async def test_context_saved_after_workflow(self, orchestrator, contract_agent, memory_store):
        with patch.object(contract_agent, "invoke_llm", new_callable=AsyncMock, return_value="Done"):
            req = TaskRequest(input_data="NDA", agent_type=AgentType.CONTRACT_REVIEW)
            await orchestrator.run_workflow(req)

        record = memory_store.load_context("cr-test", req.task_id)
        assert record is not None
        assert "input" in record.data
        assert "output" in record.data


# ===================================================================
# Edge Cases
# ===================================================================

class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_no_agent_registered(self, memory_store):
        """Workflow should handle missing agent gracefully."""
        from agentx.core.agent_manager import AgentManager
        from agentx.core.orchestrator import AgentOrchestrator

        empty_manager = AgentManager()
        orch = AgentOrchestrator(empty_manager, memory_store)
        req = TaskRequest(input_data="No agent for this")
        result = await orch.run_workflow(req)

        assert result.status in (TaskStatus.PENDING, TaskStatus.FAILED)

    @pytest.mark.asyncio
    async def test_llm_failure_handled(self, orchestrator, contract_agent):
        """Agent should catch LLM errors and mark task as FAILED."""
        with patch.object(
            contract_agent, "invoke_llm",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Connection timeout"),
        ):
            req = TaskRequest(input_data="Fail test", agent_type=AgentType.CONTRACT_REVIEW)
            result = await orchestrator.run_workflow(req)

        assert result.status == TaskStatus.FAILED
        assert any("timeout" in e.lower() for e in result.errors)
