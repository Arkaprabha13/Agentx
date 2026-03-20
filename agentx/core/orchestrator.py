"""
AgentX - Production Agent Orchestrator (LangGraph Workflow)

Implements a typed LangGraph workflow with PostgreSQL-backed persistence.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agentx.core.agent_manager import AgentManager
from agentx.core.chunker import chunk_text
from agentx.core.config import get_settings
from agentx.core.persistence import PostgresPersistence
from agentx.core.utils import estimate_tokens
from agentx.models.schemas import (
    AgentResponse,
    AgentState,
    AgentType,
    TaskRequest,
    ThreadLatestRun,
    TaskStatus,
    ThreadSummary,
)

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict):
    """Typed state schema carried through every LangGraph node."""

    agent_state: AgentState
    selected: bool
    error: str


class AgentOrchestrator:
    """Manages LangGraph workflow execution with persistent checkpoints."""

    def __init__(
        self,
        agent_manager: AgentManager,
        persistence: PostgresPersistence,
        checkpointer: Any | None = None,
    ) -> None:
        self.agent_manager = agent_manager
        self.persistence = persistence
        self.settings = get_settings()
        self._checkpointer = checkpointer
        self._graph = self._build_graph(checkpointer=checkpointer)

    def set_checkpointer(self, checkpointer: Any | None) -> None:
        """Attach/replace a graph checkpointer and rebuild the graph."""
        self._checkpointer = checkpointer
        self._graph = self._build_graph(checkpointer=checkpointer)

    def _build_graph(self, checkpointer: Any | None = None) -> Any:
        graph = StateGraph(WorkflowState)
        graph.add_node("route_task", self._node_route_task)
        graph.add_node("process_task", self._node_process_task)
        graph.add_node("save_memory", self._node_save_memory)
        graph.add_node("finalise", self._node_finalise)

        graph.set_entry_point("route_task")
        graph.add_conditional_edges(
            "route_task",
            self._should_process,
            {
                "process": "process_task",
                "skip": "finalise",
            },
        )
        graph.add_edge("process_task", "save_memory")
        graph.add_edge("save_memory", "finalise")
        graph.add_edge("finalise", END)

        if checkpointer is not None:
            return graph.compile(checkpointer=checkpointer)
        return graph.compile()

    async def _node_route_task(self, state: WorkflowState) -> WorkflowState:
        agent_state = state["agent_state"]
        task_id = agent_state.task_id
        thread_id = agent_state.thread_id

        agent_type = agent_state.agent_type
        if not isinstance(agent_type, AgentType):
            try:
                agent_type = AgentType(str(agent_type))
            except ValueError:
                agent_type = AgentType.GENERAL

        agent = self.agent_manager.get_agent_by_type(agent_type)
        await self._log(task_id, thread_id, "route_task", f"Routing to agent type={agent_type.value}")

        if agent is None:
            state["selected"] = False
            state["error"] = f"No agent registered for type '{agent_type.value}'"
            await self._log(task_id, thread_id, "route_task", "No suitable agent found")
            return state

        state["selected"] = True
        state["error"] = ""
        agent_state.agent_id = agent.agent_id
        state["agent_state"] = agent_state

        await self._log(
            task_id,
            thread_id,
            "route_task",
            f"Selected agent '{agent.name}' (id={agent.agent_id})",
        )
        return state

    async def _node_process_task(self, state: WorkflowState) -> WorkflowState:
        agent_state = state["agent_state"]
        task_id = agent_state.task_id
        thread_id = agent_state.thread_id

        agent = self.agent_manager.get_agent(agent_state.agent_id)
        if agent is None:
            state["error"] = f"Agent '{agent_state.agent_id}' not found during processing"
            agent_state.status = TaskStatus.FAILED
            agent_state.errors.append(state["error"])
            state["agent_state"] = agent_state
            await self._log(task_id, thread_id, "process_task", state["error"])
            return state

        await self._log(task_id, thread_id, "process_task", f"Agent '{agent.name}' starting work")

        chunking_enabled = bool(agent_state.metadata.get("chunking_enabled")) if agent_state.metadata else False
        chunks_payload = agent_state.metadata.get("chunks") if agent_state.metadata else None
        if chunking_enabled and isinstance(chunks_payload, list) and len(chunks_payload) > 1:
            section_outputs: list[str] = []
            for idx, chunk in enumerate(chunks_payload, start=1):
                working_state = agent_state.model_copy(deep=True)
                working_state.input_data = str(chunk)
                chunk_result = await agent.process_input(working_state)
                if chunk_result.status == TaskStatus.FAILED:
                    agent_state.status = TaskStatus.FAILED
                    agent_state.errors.extend(chunk_result.errors)
                    state["agent_state"] = agent_state
                    await self._log(task_id, thread_id, "process_task", f"Chunk {idx} failed")
                    return state
                section_outputs.append(f"## Chunk {idx}\n\n{chunk_result.output_data}")

            agent_state.output_data = "\n\n".join(section_outputs)
            agent_state.status = TaskStatus.COMPLETED
            state["agent_state"] = agent_state
            await self._log(task_id, thread_id, "process_task", "Chunked processing completed")
            return state

        if isinstance(chunks_payload, list) and len(chunks_payload) > 1 and not chunking_enabled:
            await self._log(
                task_id,
                thread_id,
                "process_task",
                "Chunk payload present but chunking is disabled; processing in single shot",
            )

        result_state = await agent.process_input(agent_state)
        state["agent_state"] = result_state

        if result_state.history:
            last_event = result_state.history[-1]
            route_info = last_event.get("llm_route") if isinstance(last_event, dict) else None
            if isinstance(route_info, dict) and route_info:
                await self._log(
                    task_id,
                    thread_id,
                    "process_task",
                    (
                        "LLM route selected: "
                        f"tier={route_info.get('tier', 'n/a')}, "
                        f"model={route_info.get('model', 'n/a')}, "
                        f"estimated_tokens={route_info.get('estimated_tokens', 'n/a')}"
                    ),
                    details={"llm_route": route_info},
                )

        await self._log(
            task_id,
            thread_id,
            "process_task",
            f"Agent finished with status={result_state.status.value}",
        )
        return state

    async def _node_save_memory(self, state: WorkflowState) -> WorkflowState:
        agent_state = state["agent_state"]
        checkpoint_id = agent_state.checkpoint_id or str(uuid.uuid4())
        agent_state.checkpoint_id = checkpoint_id
        state["agent_state"] = agent_state

        payload = {
            "thread_id": agent_state.thread_id,
            "checkpoint_id": checkpoint_id,
            "task_id": agent_state.task_id,
            "agent_id": agent_state.agent_id,
            "agent_type": agent_state.agent_type.value,
            "status": agent_state.status.value,
            "errors": agent_state.errors,
            "input_data": agent_state.input_data,
            "secondary_input_data": agent_state.secondary_input_data,
            "output_data": agent_state.output_data,
            "history": agent_state.history,
            "metadata": agent_state.metadata,
        }
        await self.persistence.save_checkpoint_snapshot(
            thread_id=agent_state.thread_id,
            checkpoint_id=checkpoint_id,
            state_blob=self.persistence.serialize_state_blob(payload),
            state_json=payload,
        )
        await self._log(agent_state.task_id, agent_state.thread_id, "save_memory", "Checkpoint persisted")
        return state

    async def _node_finalise(self, state: WorkflowState) -> WorkflowState:
        agent_state = state["agent_state"]
        await self._log(agent_state.task_id, agent_state.thread_id, "finalise", "Workflow complete")
        return state

    @staticmethod
    def _should_process(state: WorkflowState) -> str:
        return "process" if state.get("selected", False) else "skip"

    async def run_workflow(self, request: TaskRequest, user_id: str) -> AgentResponse:
        task_id = request.task_id
        thread_id = request.thread_id
        await self._log(task_id, thread_id, "run_workflow", "Workflow started")

        estimated_tokens_total = estimate_tokens(request.input_data)
        metadata = dict(request.metadata)
        requested_chunking = bool(
            metadata.get("enable_chunking")
            or metadata.get("force_chunking")
            or metadata.get("chunking_enabled")
        )
        tier3_large = estimated_tokens_total >= 20000

        # Primary Tier 3 analysis must run as one-shot; chunking is opt-in otherwise.
        chunking_enabled = requested_chunking and not tier3_large
        chunks = chunk_text(request.input_data) if chunking_enabled else []

        metadata.update({
            "estimated_tokens": estimated_tokens_total,
            "chunking_requested": requested_chunking,
            "chunking_enabled": chunking_enabled,
            "chunk_count": len(chunks) if chunking_enabled else 1,
        })
        if chunking_enabled:
            metadata["chunks"] = [chunk.text for chunk in chunks]
        else:
            metadata.pop("chunks", None)

        start = time.perf_counter()
        initial_state: WorkflowState = {
            "agent_state": AgentState(
                thread_id=thread_id,
                task_id=task_id,
                input_data=request.input_data,
                secondary_input_data=request.secondary_input_data,
                metadata=metadata,
                agent_type=request.agent_type,
                status=TaskStatus.PENDING,
            ),
            "selected": False,
            "error": "",
        }

        run_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": self.settings.checkpoint_namespace,
            }
        }
        final_state = await self._graph.ainvoke(initial_state, config=run_config)

        elapsed_ms = (time.perf_counter() - start) * 1000
        final_agent_state = final_state.get("agent_state")
        if isinstance(final_agent_state, dict):
            final_agent_state = AgentState(**final_agent_state)

        if not isinstance(final_agent_state, AgentState):
            raise RuntimeError("Invalid final graph state received")

        errors = list(final_agent_state.errors)
        if final_state.get("error") and final_state["error"] not in errors:
            errors.append(final_state["error"])

        response = AgentResponse(
            thread_id=thread_id,
            task_id=task_id,
            checkpoint_id=final_agent_state.checkpoint_id,
            output_data=final_agent_state.output_data,
            status=final_agent_state.status,
            llm_metadata=self._extract_llm_metadata(final_agent_state),
            errors=errors,
            execution_time_ms=round(elapsed_ms, 2),
        )

        await self.persistence.upsert_task_result(
            user_id=user_id,
            thread_id=thread_id,
            checkpoint_id=response.checkpoint_id,
            task_id=task_id,
            agent_type=request.agent_type,
            input_data=request.input_data,
            secondary_input_data=request.secondary_input_data,
            source_metadata=metadata,
            llm_metadata=response.llm_metadata,
            response=response,
        )

        await self._log(task_id, thread_id, "run_workflow", f"Workflow finished ({elapsed_ms:.1f} ms)")
        return response

    async def get_task_result(self, task_id: str, user_id: str) -> AgentResponse | None:
        return await self.persistence.get_task_result(task_id, user_id)

    async def get_logs(self, task_id: str, user_id: str):
        return await self.persistence.get_logs(task_id, user_id)

    async def list_threads(self, user_id: str, limit: int = 100) -> list[ThreadSummary]:
        return await self.persistence.list_threads(user_id=user_id, limit=limit)

    async def get_latest_thread_run(self, user_id: str, thread_id: str) -> ThreadLatestRun | None:
        return await self.persistence.get_latest_thread_run(user_id=user_id, thread_id=thread_id)

    async def _log(
        self,
        task_id: str,
        thread_id: str,
        stage: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        logger.info("[%s][%s] %s", task_id, stage, message)
        await self.persistence.save_log(task_id, thread_id, stage, message, details=details)

    @staticmethod
    def _extract_llm_metadata(agent_state: AgentState) -> dict[str, Any]:
        """Extract user-facing model/tier metadata from latest history event."""
        if not agent_state.history:
            return {}

        last_event = agent_state.history[-1]
        if not isinstance(last_event, dict):
            return {}

        route = last_event.get("llm_route")
        if not isinstance(route, dict):
            return {}

        tier_key = str(route.get("tier", "")).strip().lower()
        tier_labels = {
            "tier_1_short": "Tier 1 (Short)",
            "tier_2_medium": "Tier 2 (Medium)",
            "tier_3_large": "Tier 3 (Large)",
        }

        return {
            "model": str(route.get("model", "")),
            "tier": tier_labels.get(tier_key, str(route.get("tier", ""))),
            "estimated_tokens": route.get("estimated_tokens", 0),
        }
