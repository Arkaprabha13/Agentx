"""
AgentX - LegalAgent Base Class

Abstract base class for all legal-domain agents. Every specialised agent
inherits from LegalAgent and implements the `process_input` method.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agentx.core.utils import estimate_tokens, get_optimal_llm
from agentx.models.schemas import AgentState, AgentStatus, MemoryRecord

logger = logging.getLogger(__name__)


def _sanitize_llm_output(raw: str) -> str:
    """Remove internal reasoning blocks and return user-safe output text."""
    if not raw:
        return ""

    # Some models emit hidden reasoning in <think>...</think>; never expose it.
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


class LegalAgent(ABC):
    """Base class for every legal-domain agent in the framework.

    Attributes:
        agent_id:   Unique identifier for this agent instance.
        name:       Human-readable name.
        status:     Current operational state (idle / busy / error).
        memory:     List of persisted MemoryRecords for this agent.
    """

    def __init__(
        self,
        agent_id: str,
        name: str,
        model: str | None = None,
        temperature: float | None = None,
        config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.status = AgentStatus.IDLE
        self.memory: list[MemoryRecord] = []
        self.config = config or {}
        self._last_route_info: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def process_input(self, state: AgentState) -> AgentState:
        """Process the incoming task and return updated state.

        Every concrete agent MUST implement this. The method receives the
        current workflow state, performs its specialisation, and returns the
        mutated state (including output_data, status, errors, etc.).
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    async def invoke_llm(
        self,
        system_prompt: str,
        user_input: str,
        run_metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Call the underlying LLM with a system + user message pair.

        Returns:
            The raw string content of the assistant response.
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_input),
        ]
        payload = user_input or ""
        print(f"DEBUG: First 100 chars of payload: {payload[:100]}")
        try:
            self.status = AgentStatus.BUSY
            estimated_tokens = estimate_tokens(user_input)
            llm, model_name, tier = get_optimal_llm(estimated_tokens)
            route_info = {
                "tier": tier,
                "model": model_name,
                "estimated_tokens": estimated_tokens,
            }
            self._last_route_info = dict(route_info)
            logger.info(
                "Payload estimated at %d tokens. Routing to %s.",
                estimated_tokens,
                model_name,
            )
            logger.info(
                "Agent %s routing to %s (%s) for estimated_tokens=%d",
                self.agent_id,
                model_name,
                tier,
                estimated_tokens,
            )

            trace_metadata = {
                "agent_id": self.agent_id,
                "llm_tier": tier,
                "llm_model": model_name,
                "estimated_tokens": estimated_tokens,
            }
            if run_metadata:
                trace_metadata.update(run_metadata)

            invocation_config = {
                "tags": ["agentx", "waterfall-router", tier, model_name],
                "metadata": trace_metadata,
            }

            response = await llm.ainvoke(messages, config=invocation_config)
            return _sanitize_llm_output(str(response.content))
        except Exception as exc:
            message = str(exc).lower()
            logger.exception("LLM invocation failed for agent %s", self.agent_id)
            self.status = AgentStatus.ERROR

            # Graceful UX for rate limits / transient provider failures.
            if any(token in message for token in ["rate", "quota", "429", "too many requests"]):
                self.status = AgentStatus.IDLE
                return (
                    "We are receiving high traffic from the AI provider right now. "
                    "Please retry in a few moments; your thread history is safely saved."
                )

            self.status = AgentStatus.IDLE
            return (
                "The analysis engine is temporarily unavailable. "
                "Please retry shortly; your request context has been preserved."
            )
        finally:
            if self.status != AgentStatus.ERROR:
                self.status = AgentStatus.IDLE

    def add_memory(self, record: MemoryRecord) -> None:
        """Append a memory record to this agent's local memory list."""
        self.memory.append(record)

    def get_last_route_info(self) -> dict[str, Any]:
        """Return metadata for the most recent LLM routing decision."""
        return dict(self._last_route_info)

    def get_info(self) -> dict[str, Any]:
        """Return a serialisable summary of this agent."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "status": self.status.value,
            "memory_records": len(self.memory),
        }
