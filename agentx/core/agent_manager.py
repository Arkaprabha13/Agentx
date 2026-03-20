"""
AgentX - AgentManager

Registry that holds live agent instances and provides look-up by ID or type.
"""

from __future__ import annotations

import logging
from typing import Optional

from agentx.agents.base import LegalAgent
from agentx.models.schemas import AgentInfo, AgentStatus, AgentType

logger = logging.getLogger(__name__)


class AgentManager:
    """Central registry for all live agent instances.

    Provides ``register_agent`` / ``get_agent`` plus convenience helpers for
    listing and removing agents.
    """

    def __init__(self) -> None:
        self._agents: dict[str, LegalAgent] = {}

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def register_agent(self, agent: LegalAgent) -> None:
        """Register a new agent instance.

        Args:
            agent: A fully constructed LegalAgent subclass instance.

        Raises:
            ValueError: If an agent with the same ID is already registered.
        """
        if agent.agent_id in self._agents:
            raise ValueError(
                f"Agent with id '{agent.agent_id}' is already registered"
            )
        self._agents[agent.agent_id] = agent
        logger.info("Registered agent '%s' (id=%s)", agent.name, agent.agent_id)

    def get_agent(self, agent_id: str) -> Optional[LegalAgent]:
        """Retrieve an agent by its unique ID.

        Returns:
            The agent instance, or ``None`` if not found.
        """
        return self._agents.get(agent_id)

    # ------------------------------------------------------------------
    # Extended helpers
    # ------------------------------------------------------------------

    def get_agent_by_type(self, agent_type: AgentType) -> Optional[LegalAgent]:
        """Return the first registered agent matching the given type.

        The match is determined by convention: ContractReviewAgent maps to
        ``AgentType.CONTRACT_REVIEW``, RiskAnalysisAgent maps to
        ``AgentType.RISK_ANALYSIS``, etc.
        """
        type_to_class = {
            AgentType.CONTRACT_REVIEW: "ContractReviewAgent",
            AgentType.RISK_ANALYSIS: "RiskAnalysisAgent",
            AgentType.COMPLIANCE_ANALYSIS: "ComplianceAnalysisAgent",
            AgentType.REDLINER: "RedlinerAgent",
            AgentType.CROSS_REFERENCER: "CrossReferencerAgent",
        }
        target_cls = type_to_class.get(agent_type)
        for agent in self._agents.values():
            if target_cls and type(agent).__name__ == target_cls:
                return agent
        # Fallback: return any available agent
        if self._agents:
            return next(iter(self._agents.values()))
        return None

    def list_agents(self) -> list[AgentInfo]:
        """Return public info for every registered agent."""
        results: list[AgentInfo] = []
        for agent in self._agents.values():
            agent_type = self._infer_type(agent)
            results.append(AgentInfo(
                agent_id=agent.agent_id,
                agent_type=agent_type,
                name=agent.name,
                status=agent.status,
            ))
        return results

    def remove_agent(self, agent_id: str) -> bool:
        """Unregister an agent by ID.

        Returns:
            True if the agent was removed, False if it was not found.
        """
        if agent_id in self._agents:
            del self._agents[agent_id]
            logger.info("Removed agent id=%s", agent_id)
            return True
        return False

    @property
    def count(self) -> int:
        """Number of currently registered agents."""
        return len(self._agents)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_type(agent: LegalAgent) -> AgentType:
        """Derive AgentType from the runtime class name."""
        cls_name = type(agent).__name__
        mapping = {
            "ContractReviewAgent": AgentType.CONTRACT_REVIEW,
            "RiskAnalysisAgent": AgentType.RISK_ANALYSIS,
            "ComplianceAnalysisAgent": AgentType.COMPLIANCE_ANALYSIS,
            "RedlinerAgent": AgentType.REDLINER,
            "CrossReferencerAgent": AgentType.CROSS_REFERENCER,
        }
        return mapping.get(cls_name, AgentType.GENERAL)
