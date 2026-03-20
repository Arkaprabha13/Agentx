"""
AgentX - Specialised Compliance Analysis Agent

Regulatory compliance analysis for legal documents: GDPR, HIPAA, SOX, etc.
"""

from __future__ import annotations

import logging
from datetime import datetime

from agentx.agents.base import LegalAgent
from agentx.models.schemas import AgentState, AgentType, MemoryRecord, TaskStatus

logger = logging.getLogger(__name__)


class ComplianceAnalysisAgent(LegalAgent):
    """Evaluates legal documents against major regulatory frameworks.

    System prompt instructs the LLM to check for compliance with GDPR,
    HIPAA, SOX, PCI-DSS, and other relevant regulations, returning a
    structured compliance report with pass/fail verdicts per framework.
    """

    SYSTEM_PROMPT = (
        "You are an expert regulatory compliance analyst specialising in "
        "legal document review. When given legal text, perform the following:\n"
        "1. Identify which regulatory frameworks apply (GDPR, HIPAA, SOX, "
        "PCI-DSS, CCPA, AML/KYC, etc.).\n"
        "2. For each applicable framework, assess compliance status "
        "(Compliant / Partially Compliant / Non-Compliant).\n"
        "3. List specific clauses or sections that violate or fall short of "
        "requirements.\n"
        "4. Recommend concrete remediation steps for each finding.\n"
        "5. Provide an overall compliance score (0-100) and a summary verdict.\n"
        "Return your analysis in a clear, structured format with headers "
        "for each regulatory framework."
    )

    async def process_input(self, state: AgentState) -> AgentState:
        """Run compliance analysis on the input data."""
        logger.info(
            "ComplianceAnalysisAgent %s processing task %s",
            self.agent_id,
            state.task_id,
        )
        state.status = TaskStatus.IN_PROGRESS
        state.agent_id = self.agent_id

        try:
            result = await self.invoke_llm(
                self.SYSTEM_PROMPT,
                state.input_data,
                run_metadata={
                    "task_id": state.task_id,
                    "thread_id": state.thread_id,
                    "agent_type": AgentType.COMPLIANCE_ANALYSIS.value,
                },
            )
            route_info = self.get_last_route_info()

            state.output_data = result
            state.status = TaskStatus.COMPLETED
            state.history.append({
                "agent": self.agent_id,
                "action": "compliance_analysis",
                "timestamp": datetime.utcnow().isoformat(),
                "summary": result[:200],
                "llm_route": route_info,
            })

            self.add_memory(MemoryRecord(
                agent_id=self.agent_id,
                conversation_id=state.task_id,
                data={"input": state.input_data[:500], "output": result[:500]},
            ))

        except RuntimeError as exc:
            state.status = TaskStatus.FAILED
            state.errors.append(str(exc))
            logger.error("ComplianceAnalysisAgent failed: %s", exc)

        return state
