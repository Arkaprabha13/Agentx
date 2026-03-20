"""
AgentX - Advanced Expert Agents

High-value specialised agents for B2B legal workflows:
  * RedlinerAgent       - rewrites risky clauses with safer alternatives
  * CrossReferencerAgent - compares two legal documents for contradictions
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

from agentx.agents.base import LegalAgent
from agentx.models.schemas import AgentState, AgentType, MemoryRecord, TaskStatus

logger = logging.getLogger(__name__)


class RedlinerAgent(LegalAgent):
    """Rewrite problematic legal clauses in favor of the requesting party."""

    SYSTEM_PROMPT = (
        "You are a senior legal redlining counsel. "
        "Identify risky or one-sided clauses and rewrite them to better protect the user. "
        "Return STRICT JSON with this shape: "
        "{\"summary\": str, \"changes\": ["
        "{\"clause_title\": str, \"risk_level\": \"low|medium|high\", "
        "\"original\": str, \"proposed\": str, \"rationale\": str}]}."
    )

    async def process_input(self, state: AgentState) -> AgentState:
        logger.info("RedlinerAgent %s processing task %s", self.agent_id, state.task_id)
        state.status = TaskStatus.IN_PROGRESS
        state.agent_id = self.agent_id

        try:
            raw = await self.invoke_llm(
                self.SYSTEM_PROMPT,
                state.input_data,
                run_metadata={
                    "task_id": state.task_id,
                    "thread_id": state.thread_id,
                    "agent_type": AgentType.REDLINER.value,
                },
            )
            parsed = self._normalize_redline_json(raw)
            route_info = self.get_last_route_info()

            state.output_data = json.dumps(parsed, indent=2)
            state.status = TaskStatus.COMPLETED
            state.history.append({
                "agent": self.agent_id,
                "action": "redline_contract",
                "timestamp": datetime.utcnow().isoformat(),
                "summary": parsed.get("summary", ""),
                "llm_route": route_info,
            })

            self.add_memory(MemoryRecord(
                agent_id=self.agent_id,
                conversation_id=state.task_id,
                data={"input": state.input_data[:500], "output": state.output_data[:500]},
            ))
        except RuntimeError as exc:
            state.status = TaskStatus.FAILED
            state.errors.append(str(exc))
            logger.error("RedlinerAgent failed: %s", exc)

        return state

    @staticmethod
    def _normalize_redline_json(raw: str) -> dict:
        """Try to parse JSON output and enforce expected keys."""
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Top-level JSON is not an object")
            parsed.setdefault("summary", "Proposed clause revisions generated")
            parsed.setdefault("changes", [])
            return parsed
        except Exception:
            # Fallback so callers always receive valid JSON.
            return {
                "summary": "Redlining output could not be parsed as strict JSON; raw text included.",
                "changes": [
                    {
                        "clause_title": "Unstructured Output",
                        "risk_level": "medium",
                        "original": "",
                        "proposed": raw,
                        "rationale": "Model did not return strict JSON format.",
                    }
                ],
            }


class CrossReferencerAgent(LegalAgent):
    """Find contradictions across two legal texts (e.g., MSA vs SOW)."""

    SYSTEM_PROMPT = (
        "You are a legal cross-document consistency specialist. "
        "Compare two legal documents and find contradictions, conflicts, and mismatch risks. "
        "Return a structured report with sections: Contradictions, Severity, Impact, Remediation."
    )

    async def process_input(self, state: AgentState) -> AgentState:
        logger.info("CrossReferencerAgent %s processing task %s", self.agent_id, state.task_id)
        state.status = TaskStatus.IN_PROGRESS
        state.agent_id = self.agent_id

        if not state.secondary_input_data.strip():
            state.status = TaskStatus.FAILED
            state.errors.append("cross_referencer requires secondary_input_data")
            return state

        combined = (
            "PRIMARY DOCUMENT:\n"
            f"{state.input_data}\n\n"
            "SECONDARY DOCUMENT:\n"
            f"{state.secondary_input_data}"
        )

        try:
            result = await self.invoke_llm(
                self.SYSTEM_PROMPT,
                combined,
                run_metadata={
                    "task_id": state.task_id,
                    "thread_id": state.thread_id,
                    "agent_type": AgentType.CROSS_REFERENCER.value,
                },
            )
            route_info = self.get_last_route_info()
            state.output_data = result
            state.status = TaskStatus.COMPLETED
            state.history.append({
                "agent": self.agent_id,
                "action": "cross_reference",
                "timestamp": datetime.utcnow().isoformat(),
                "summary": result[:200],
                "llm_route": route_info,
            })

            self.add_memory(MemoryRecord(
                agent_id=self.agent_id,
                conversation_id=state.task_id,
                data={"input": combined[:500], "output": result[:500]},
            ))
        except RuntimeError as exc:
            state.status = TaskStatus.FAILED
            state.errors.append(str(exc))
            logger.error("CrossReferencerAgent failed: %s", exc)

        return state
