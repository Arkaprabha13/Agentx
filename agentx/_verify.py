"""Full verification: imports, instantiation, workflow, FastAPI app."""
import asyncio
import sys
sys.path.insert(0, "d:/EURON_PROJECT")

from unittest.mock import AsyncMock, patch

# 1. Verify all imports
from agentx.models.schemas import (
    TaskRequest, AgentState, AgentResponse, MemoryRecord,
    LogEntry, AgentRegistrationRequest, AgentInfo,
    TaskStatus, AgentType, AgentStatus,
)
from agentx.agents.base import LegalAgent
from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.core.memory import MemoryStore
from agentx.core.agent_manager import AgentManager
from agentx.core.orchestrator import AgentOrchestrator
print("[OK] All module imports passed")

# 2. Verify ChatGroq is used (not ChatOpenAI)
import agentx.agents.base as base_mod
source = open(base_mod.__file__).read()
assert "ChatGroq" in source and "ChatOpenAI" not in source
print("[OK] ChatGroq is used, ChatOpenAI fully removed")

# 3. Verify GROQ_API_KEY env var is referenced
assert "GROQ_API_KEY" in source and "OPENAI_API_KEY" not in source
print("[OK] GROQ_API_KEY env var used, OPENAI_API_KEY fully removed")

# 4. Verify model default is qwen/qwen3-32b (now in config.py)
import agentx.core.config as config_mod
config_source = open(config_mod.__file__).read()
assert 'qwen/qwen3-32b' in config_source
print("[OK] Default model is qwen/qwen3-32b (via config.py)")

# 5. Verify .env loading in main.py
import agentx.main as main_mod
main_source = open(main_mod.__file__).read()
assert "load_dotenv" in main_source
print("[OK] main.py loads .env via dotenv")

# 6. Instantiation test
ms = MemoryStore()
am = AgentManager()
orch = AgentOrchestrator(am, ms)
cr = ContractReviewAgent(agent_id="cr-1", name="CR Agent")
ra = RiskAnalysisAgent(agent_id="ra-1", name="RA Agent")
am.register_agent(cr)
am.register_agent(ra)
print(f"[OK] Agents registered: {am.count}")

# 7. Memory store
rec = ms.save_context("cr-1", "conv-1", {"data": "test"})
loaded = ms.load_context("cr-1", "conv-1")
assert loaded is not None
print("[OK] MemoryStore save/load works")

# 8. Full workflow with mocked LLM
async def test_workflow():
    mock_out = "Groq analysis: contract looks compliant."
    with patch.object(cr, "invoke_llm", new_callable=AsyncMock, return_value=mock_out):
        req = TaskRequest(input_data="Review NDA", agent_type=AgentType.CONTRACT_REVIEW)
        res = await orch.run_workflow(req)
        assert res.status == TaskStatus.COMPLETED
        assert "Groq analysis" in res.output_data
        assert not res.errors
        print(f"[OK] Workflow completed: status={res.status.value}, time={res.execution_time_ms}ms")

    with patch.object(ra, "invoke_llm", new_callable=AsyncMock, return_value="Risk: LOW"):
        req2 = TaskRequest(input_data="Assess risk", agent_type=AgentType.RISK_ANALYSIS)
        res2 = await orch.run_workflow(req2)
        assert res2.status == TaskStatus.COMPLETED
        print(f"[OK] Risk agent workflow completed")

    logs = orch.get_logs(req.task_id)
    assert len(logs) > 0
    print(f"[OK] Logs retrieved: {len(logs)} entries")

    cached = orch.get_task_result(req.task_id)
    assert cached is not None
    print("[OK] Task result cache works")

asyncio.run(test_workflow())

# 9. FastAPI app loads
from agentx.main import app
routes = [r.path for r in app.routes if hasattr(r, "methods")]
assert "/tasks" in routes
assert "/agents" in routes
print(f"[OK] FastAPI app loaded with routes: {routes}")

# 10. .env file exists
from pathlib import Path
env_path = Path("d:/EURON_PROJECT/agentx/.env")
assert env_path.exists()
print("[OK] .env file exists")

print("\n=== ALL VERIFICATIONS PASSED ===")
