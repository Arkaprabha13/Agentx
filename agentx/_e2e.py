"""Full end-to-end test: modules, workflow, FastAPI + frontend."""
import asyncio, sys
sys.path.insert(0, "d:/EURON_PROJECT")

from dotenv import load_dotenv
load_dotenv("d:/EURON_PROJECT/agentx/.env")

from unittest.mock import AsyncMock, patch
from agentx.models.schemas import TaskRequest, AgentType, TaskStatus
from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.core.memory import MemoryStore
from agentx.core.agent_manager import AgentManager
from agentx.core.orchestrator import AgentOrchestrator

async def main():
    ms = MemoryStore()
    am = AgentManager()
    orch = AgentOrchestrator(am, ms)
    cr = ContractReviewAgent(agent_id="cr-1", name="CR Agent")
    ra = RiskAnalysisAgent(agent_id="ra-1", name="RA Agent")
    am.register_agent(cr)
    am.register_agent(ra)
    print(f"[OK] Agents: {am.count}")

    with patch.object(cr, "invoke_llm", new_callable=AsyncMock, return_value="Contract OK"):
        r = await orch.run_workflow(TaskRequest(input_data="NDA", agent_type=AgentType.CONTRACT_REVIEW))
        assert r.status == TaskStatus.COMPLETED and "Contract OK" in r.output_data
        print(f"[OK] Contract workflow: {r.status.value} in {r.execution_time_ms}ms")

    with patch.object(ra, "invoke_llm", new_callable=AsyncMock, return_value="Risk: LOW"):
        r2 = await orch.run_workflow(TaskRequest(input_data="Assess", agent_type=AgentType.RISK_ANALYSIS))
        assert r2.status == TaskStatus.COMPLETED
        print(f"[OK] Risk workflow: {r2.status.value}")

    assert orch.get_task_result(r.task_id) is not None
    assert len(orch.get_logs(r.task_id)) > 0
    assert ms.load_context("cr-1", r.task_id) is not None
    print("[OK] Cache, logs, memory all working")

    from agentx.main import app
    routes = [r.path for r in app.routes if hasattr(r, "methods")]
    for need in ["/", "/tasks", "/agents", "/health", "/logs/{task_id}"]:
        assert need in routes, f"Missing route: {need}"
    print(f"[OK] FastAPI: {len(routes)} routes including / dashboard")

    print("\n=== ALL CHECKS PASSED ===")

asyncio.run(main())
