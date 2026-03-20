"""End-to-end integration test for AgentX (no real LLM calls)."""
import asyncio
import sys
sys.path.insert(0, "d:/EURON_PROJECT")

from unittest.mock import AsyncMock, patch

from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.core.agent_manager import AgentManager
from agentx.core.memory import MemoryStore
from agentx.core.orchestrator import AgentOrchestrator
from agentx.models.schemas import AgentType, TaskRequest, TaskStatus


async def main():
    # Setup
    ms = MemoryStore()
    am = AgentManager()
    orch = AgentOrchestrator(am, ms)

    cr = ContractReviewAgent(agent_id="cr-1", name="CR Agent")
    ra = RiskAnalysisAgent(agent_id="ra-1", name="RA Agent")
    am.register_agent(cr)
    am.register_agent(ra)
    print(f"[OK] Agents registered: {am.count}")

    # Mock the LLM call so we don't need a real API key
    mock_response = "Mock analysis: No issues found in the contract."

    with patch.object(cr, "invoke_llm", new_callable=AsyncMock, return_value=mock_response):
        req = TaskRequest(
            input_data="This is a sample NDA contract for review.",
            agent_type=AgentType.CONTRACT_REVIEW,
        )
        result = await orch.run_workflow(req)

        print(f"[OK] Task ID:       {result.task_id}")
        print(f"[OK] Status:        {result.status}")
        print(f"[OK] Output:        {result.output_data[:60]}...")
        print(f"[OK] Errors:        {result.errors}")
        print(f"[OK] Execution ms:  {result.execution_time_ms}")

        assert result.status == TaskStatus.COMPLETED, f"Expected COMPLETED, got {result.status}"
        assert "Mock analysis" in result.output_data
        assert not result.errors

    # Verify task result retrieval
    cached = orch.get_task_result(req.task_id)
    assert cached is not None
    print("[OK] Task result retrieved from cache")

    # Verify logs
    logs = orch.get_logs(req.task_id)
    assert len(logs) > 0
    print(f"[OK] Logs retrieved: {len(logs)} entries")
    for log in logs:
        print(f"     [{log.stage}] {log.message}")

    # Verify memory store
    mem = ms.load_context("cr-1", req.task_id)
    assert mem is not None
    print("[OK] Memory context persisted")

    # Test risk analysis agent
    with patch.object(ra, "invoke_llm", new_callable=AsyncMock, return_value="Risk: LOW"):
        req2 = TaskRequest(
            input_data="Employment agreement for review.",
            agent_type=AgentType.RISK_ANALYSIS,
        )
        result2 = await orch.run_workflow(req2)
        assert result2.status == TaskStatus.COMPLETED
        assert "Risk: LOW" in result2.output_data
        print("[OK] Risk analysis agent works correctly")

    # Test no-agent scenario
    am2 = AgentManager()  # empty manager
    orch2 = AgentOrchestrator(am2, ms)
    req3 = TaskRequest(input_data="No agent registered for this.")
    result3 = await orch2.run_workflow(req3)
    assert result3.status in (TaskStatus.PENDING, TaskStatus.FAILED)
    print(f"[OK] No-agent scenario handled (status={result3.status})")

    print("\n=== ALL INTEGRATION TESTS PASSED ===")


asyncio.run(main())
