"""
AgentX - Specialised Legal Agents

Concrete agent implementations for the legal domain:
  * ContractReviewAgent  - clause-level contract analysis
  * RiskAnalysisAgent    - legal risk identification & scoring
"""

from __future__ import annotations

import logging
from datetime import datetime

from agentx.agents.base import LegalAgent
from agentx.models.schemas import AgentState, AgentType, MemoryRecord, TaskStatus

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Contract Review Agent
# -----------------------------------------------------------------------

class ContractReviewAgent(LegalAgent):
    """Analyses legal contracts for key clauses, obligations, and issues.

    System prompt instructs the LLM to behave as a senior contract-review
    attorney and return structured findings.
    """

    SYSTEM_PROMPT = (
        "ROLE: You are Senior Litigation Counsel representing the Buyer in an enterprise vendor agreement audit. "
        "MANDATE: Hunt for clauses that favor the vendor through asymmetric liability, hidden cost, or operational risk.\n"
        "NO FLUFF RULES:\n"
        "1) Never make a claim without the exact section number.\n"
        "2) Never state a risk without a direct verbatim quote proving it.\n"
        "3) If a standard Buyer protection is missing (for example mutual indemnity, breach notification SLA, service credits, data portability), explicitly state it is missing.\n"
        "REQUIRED OUTPUT FORMAT: For every material risk, use exactly this structure:\n"
        "[RISK CATEGORY]\n"
        "Location: Section [X.Y]\n"
        "The Proof (Verbatim Quote): \"[exact sentence from contract]\"\n"
        "The Trap (Analysis): [specific worst-case impact to Buyer]\n"
        "The Redline (Fix): [exact legal wording to neutralize risk]\n"
        "STRICT RISK SCORING RULES:\n"
        "CRITICAL: Uncapped vendor-favored liability, unilateral termination rights for vendor without cause, or vendor ownership of Buyer IP.\n"
        "HIGH: Liability caps below 3x annual contract value, asymmetric indemnity, or mandatory arbitration in hostile jurisdiction.\n"
        "MEDIUM: Standard commercial friction (for example short payment cycles).\n"
        "If section numbering is absent in the text, state 'Section numbering not provided in source text' and quote the nearest heading/title verbatim."
    )

    async def process_input(self, state: AgentState) -> AgentState:
        """Run contract review analysis on the input data."""
        logger.info(
            "ContractReviewAgent %s processing task %s",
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
                    "agent_type": AgentType.CONTRACT_REVIEW.value,
                },
            )
            route_info = self.get_last_route_info()

            state.output_data = result
            state.status = TaskStatus.COMPLETED
            state.history.append({
                "agent": self.agent_id,
                "action": "contract_review",
                "timestamp": datetime.utcnow().isoformat(),
                "summary": result[:200],
                "llm_route": route_info,
            })

            # Persist to local memory
            self.add_memory(MemoryRecord(
                agent_id=self.agent_id,
                conversation_id=state.task_id,
                data={"input": state.input_data[:500], "output": result[:500]},
            ))

        except RuntimeError as exc:
            state.status = TaskStatus.FAILED
            state.errors.append(str(exc))
            logger.error("ContractReviewAgent failed: %s", exc)

        return state


# -----------------------------------------------------------------------
# Risk Analysis Agent
# -----------------------------------------------------------------------

class RiskAnalysisAgent(LegalAgent):
    """Evaluates legal documents for risk factors and compliance gaps.

    System prompt instructs the LLM to behave as a legal risk analyst
    and return scored risk items.
    """

    SYSTEM_PROMPT = (
        "You are an expert legal risk analyst. "
        "When given legal text, perform the following:\n"
        "1. Identify all material legal risks (regulatory, contractual, "
        "litigation, compliance).\n"
        "2. Score each risk on a scale of 1-10 for likelihood and impact.\n"
        "3. Suggest concrete mitigation strategies for high-severity risks.\n"
        "4. Provide an overall risk rating (Low / Medium / High / Critical).\n"
        "Return your analysis in a clear, structured format."
    )

    FORMAT_ENFORCER = (
        "You MUST extract verbatim quotes for every risk.\n"
        "You MUST use the exact format: [RISK CATEGORY], Location:, The Proof:, The Trap:, The Redline:.\n"
        "Do NOT provide a generic summary. Do NOT use the word 'Medium' if liability is uncapped."
    )

    async def process_input(self, state: AgentState) -> AgentState:
        """Run risk analysis on the input data."""
        logger.info(
            "RiskAnalysisAgent %s processing task %s",
            self.agent_id,
            state.task_id,
        )
        state.status = TaskStatus.IN_PROGRESS
        state.agent_id = self.agent_id
        enforced_input = f"{state.input_data}\n\n--- FORMATTING ENFORCER ---\n{self.FORMAT_ENFORCER}"

        try:
            result = await self.invoke_llm(
                self.SYSTEM_PROMPT,
                enforced_input,
                run_metadata={
                    "task_id": state.task_id,
                    "thread_id": state.thread_id,
                    "agent_type": AgentType.RISK_ANALYSIS.value,
                },
            )
            route_info = self.get_last_route_info()

            state.output_data = result
            state.status = TaskStatus.COMPLETED
            state.history.append({
                "agent": self.agent_id,
                "action": "risk_analysis",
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
            logger.error("RiskAnalysisAgent failed: %s", exc)

        return state
