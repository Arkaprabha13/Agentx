"""Smoke-test: verify all agentx imports and basic instantiation."""
import sys
sys.path.insert(0, "d:/EURON_PROJECT")

from agentx.models.schemas import (
    TaskRequest, AgentState, AgentResponse, MemoryRecord, LogEntry,
    AgentRegistrationRequest, AgentInfo,
)
from agentx.agents.base import LegalAgent
from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.core.memory import MemoryStore
from agentx.core.agent_manager import AgentManager
from agentx.core.orchestrator import AgentOrchestrator

print("All imports OK")

ms = MemoryStore()
am = AgentManager()
orch = AgentOrchestrator(am, ms)
cr = ContractReviewAgent(agent_id="test-cr", name="Test CR")
ra = RiskAnalysisAgent(agent_id="test-ra", name="Test RA")
am.register_agent(cr)
am.register_agent(ra)
print(f"Agents registered: {am.count}")
print(f"Agent list: {[a.name for a in am.list_agents()]}")

rec = ms.save_context("test-cr", "conv-1", {"data": "hello"})
loaded = ms.load_context("test-cr", "conv-1")
print(f"Memory save/load OK: {loaded is not None}")

req = TaskRequest(input_data="Review this contract")
print(f"TaskRequest created: task_id={req.task_id}")

print("All smoke tests PASSED")
