"""
AgentX - PostgreSQL Persistence for Supabase

Stores checkpoints, task runs, and logs in Supabase PostgreSQL.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import asyncpg

from agentx.models.schemas import AgentResponse, AgentType, LogEntry, TaskStatus, ThreadLatestRun, ThreadSummary

logger = logging.getLogger(__name__)


class PostgresPersistence:
    """Async persistence adapter backed by Supabase PostgreSQL."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        if self._pool is not None:
            return
        if not self._dsn:
            raise RuntimeError("SUPABASE_POSTGRES_DSN is required for production persistence")
        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=10)
        logger.info("Connected to Supabase PostgreSQL")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ensure_schema(self) -> None:
        pool = self._require_pool()
        schema_path = Path(__file__).resolve().parents[1] / "sql" / "supabase_schema.sql"
        sql = schema_path.read_text(encoding="utf-8")
        async with pool.acquire() as conn:
            await conn.execute(sql)

    async def save_checkpoint_snapshot(
        self,
        thread_id: str,
        checkpoint_id: str,
        state_blob: bytes,
        state_json: dict[str, Any] | None = None,
    ) -> None:
        pool = self._require_pool()
        state_json = state_json or {}
        async with pool.acquire() as conn:
            await conn.execute(
                """
                insert into agentx_checkpoints (thread_id, checkpoint_id, state_blob, state_json)
                values ($1, $2, $3, $4::jsonb)
                on conflict (thread_id, checkpoint_id)
                do update set state_blob = excluded.state_blob,
                              state_json = excluded.state_json,
                              created_at = now()
                """,
                thread_id,
                checkpoint_id,
                state_blob,
                json.dumps(state_json),
            )

    async def upsert_task_result(
        self,
        user_id: str,
        thread_id: str,
        checkpoint_id: str,
        task_id: str,
        agent_type: AgentType,
        input_data: str,
        secondary_input_data: str,
        source_metadata: dict[str, Any],
        llm_metadata: dict[str, Any],
        response: AgentResponse,
    ) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                insert into agentx_task_runs (
                    task_id, user_id, thread_id, checkpoint_id, agent_type, status,
                    input_data, secondary_input_data, source_metadata, llm_metadata,
                    output_data, errors, execution_time_ms
                )
                values ($1, $2::uuid, $3, $4, $5, $6, $7, $8, $9::jsonb, $10::jsonb, $11, $12::jsonb, $13)
                on conflict (task_id)
                do update set
                    user_id = excluded.user_id,
                    thread_id = excluded.thread_id,
                    checkpoint_id = excluded.checkpoint_id,
                    agent_type = excluded.agent_type,
                    status = excluded.status,
                    input_data = excluded.input_data,
                    secondary_input_data = excluded.secondary_input_data,
                    source_metadata = excluded.source_metadata,
                    llm_metadata = excluded.llm_metadata,
                    output_data = excluded.output_data,
                    errors = excluded.errors,
                    execution_time_ms = excluded.execution_time_ms,
                    updated_at = now()
                """,
                task_id,
                user_id,
                thread_id,
                checkpoint_id,
                agent_type.value,
                response.status.value,
                input_data,
                secondary_input_data,
                json.dumps(source_metadata or {}),
                json.dumps(llm_metadata or {}),
                response.output_data,
                json.dumps(response.errors),
                response.execution_time_ms,
            )

    async def get_task_result(self, task_id: str, user_id: str) -> AgentResponse | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                select task_id, thread_id, checkpoint_id, output_data, status, llm_metadata, errors, execution_time_ms
                from agentx_task_runs
                where task_id = $1 and user_id = $2::uuid
                """,
                task_id,
                user_id,
            )

        if row is None:
            return None

        return AgentResponse(
            thread_id=row["thread_id"],
            task_id=row["task_id"],
            checkpoint_id=row["checkpoint_id"],
            output_data=row["output_data"],
            status=TaskStatus(row["status"]),
            llm_metadata=row["llm_metadata"] or {},
            errors=row["errors"] or [],
            execution_time_ms=row["execution_time_ms"],
        )

    async def list_threads(self, user_id: str, limit: int = 100) -> list[ThreadSummary]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                with ranked as (
                    select
                        thread_id,
                        task_id,
                        agent_type,
                        status,
                        updated_at,
                        row_number() over (partition by thread_id order by updated_at desc) as rn
                    from agentx_task_runs
                    where user_id = $1::uuid
                )
                select thread_id, task_id, agent_type, status, updated_at
                from ranked
                where rn = 1
                order by updated_at desc
                limit $2
                """,
                user_id,
                limit,
            )

        summaries: list[ThreadSummary] = []
        for row in rows:
            summaries.append(ThreadSummary(
                thread_id=row["thread_id"],
                last_task_id=row["task_id"],
                last_agent_type=AgentType(row["agent_type"]),
                last_status=TaskStatus(row["status"]),
                updated_at=row["updated_at"],
            ))
        return summaries

    async def get_latest_thread_run(self, user_id: str, thread_id: str) -> ThreadLatestRun | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                select
                    thread_id,
                    task_id,
                    agent_type,
                    status,
                    input_data,
                    secondary_input_data,
                    source_metadata,
                    llm_metadata,
                    output_data,
                    updated_at
                from agentx_task_runs
                where user_id = $1::uuid and thread_id = $2
                order by updated_at desc
                limit 1
                """,
                user_id,
                thread_id,
            )

        if row is None:
            return None

        return ThreadLatestRun(
            thread_id=row["thread_id"],
            task_id=row["task_id"],
            agent_type=AgentType(row["agent_type"]),
            status=TaskStatus(row["status"]),
            input_data=row["input_data"] or "",
            secondary_input_data=row["secondary_input_data"] or "",
            source_metadata=row["source_metadata"] or {},
            llm_metadata=row["llm_metadata"] or {},
            output_data=row["output_data"] or "",
            updated_at=row["updated_at"],
        )

    async def save_log(
        self,
        task_id: str,
        thread_id: str,
        stage: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        pool = self._require_pool()
        details = details or {}
        async with pool.acquire() as conn:
            await conn.execute(
                """
                insert into agentx_logs (task_id, thread_id, stage, message, details)
                values ($1, $2, $3, $4, $5::jsonb)
                """,
                task_id,
                thread_id,
                stage,
                message,
                json.dumps(details),
            )

    async def get_logs(self, task_id: str, user_id: str) -> list[LogEntry]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                select l.task_id, l.created_at, l.stage, l.message, l.details
                from agentx_logs l
                join agentx_task_runs tr on tr.task_id = l.task_id
                where l.task_id = $1 and tr.user_id = $2::uuid
                order by l.created_at asc
                """,
                task_id,
                user_id,
            )

        return [
            LogEntry(
                task_id=row["task_id"],
                timestamp=row["created_at"],
                stage=row["stage"],
                message=row["message"],
                details=row["details"] or {},
            )
            for row in rows
        ]

    @staticmethod
    def serialize_state_blob(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, default=str).encode("utf-8")

    def _require_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database pool is not initialized")
        return self._pool

    async def ensure_profile(self, user_id: str, email: str) -> None:
        """Guarantee a profile row exists for the authenticated user."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                insert into public.profiles (user_id, email)
                values ($1::uuid, $2)
                on conflict (user_id)
                do update set email = excluded.email
                """,
                user_id,
                email,
            )

    async def get_profile(self, user_id: str) -> dict[str, Any] | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                select user_id::text as user_id, email, role, credits
                from public.profiles
                where user_id = $1::uuid
                """,
                user_id,
            )
        return dict(row) if row else None

    async def deduct_credit(self, user_id: str) -> int | None:
        """Deduct one credit atomically for users with remaining quota."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                update public.profiles
                set credits = credits - 1,
                    updated_at = now()
                where user_id = $1::uuid
                  and role = 'user'
                  and credits > 0
                returning credits
                """,
                user_id,
            )
        if row is None:
            return None
        return int(row["credits"])

    async def save_user_activity(
        self,
        user_id: str,
        action: str,
        status: str = "info",
        source: str = "web",
        thread_id: str | None = None,
        task_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Persist a user-originated activity event for auditability."""
        pool = self._require_pool()
        payload = details or {}
        async with pool.acquire() as conn:
            await conn.execute(
                """
                insert into agentx_user_activity_logs (user_id, action, status, source, thread_id, task_id, details)
                values ($1::uuid, $2, $3, $4, $5, $6, $7::jsonb)
                """,
                user_id,
                action,
                status,
                source,
                thread_id,
                task_id,
                json.dumps(payload),
            )

    async def list_user_activity(self, user_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Return latest activity events for a user in reverse chronological order."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                select id, user_id::text as user_id, action, status, source, thread_id, task_id, details, created_at
                from agentx_user_activity_logs
                where user_id = $1::uuid
                order by created_at desc
                limit $2
                """,
                user_id,
                limit,
            )
        return [
            {
                "id": int(row["id"]),
                "user_id": row["user_id"],
                "action": row["action"],
                "status": row["status"],
                "source": row["source"],
                "thread_id": row["thread_id"],
                "task_id": row["task_id"],
                "details": row["details"] or {},
                "timestamp": row["created_at"],
            }
            for row in rows
        ]

    async def list_user_documents(self, user_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Return persisted file/text submissions for dashboard document history."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                select
                    task_id,
                    thread_id,
                    agent_type,
                    status,
                    source_metadata,
                    input_data,
                    secondary_input_data,
                    updated_at
                from agentx_task_runs
                where user_id = $1::uuid
                order by updated_at desc
                limit $2
                """,
                user_id,
                limit,
            )

        documents: list[dict[str, Any]] = []
        for row in rows:
            source_metadata = row["source_metadata"] or {}
            if isinstance(source_metadata, str):
                try:
                    source_metadata = json.loads(source_metadata)
                except Exception:
                    source_metadata = {}
            if not isinstance(source_metadata, dict):
                source_metadata = {}

            primary_preview = (row["input_data"] or "").strip()
            secondary_preview = (row["secondary_input_data"] or "").strip()

            try:
                agent_type = AgentType(str(row["agent_type"]))
            except Exception:
                agent_type = AgentType.GENERAL

            try:
                status = TaskStatus(str(row["status"]))
            except Exception:
                status = TaskStatus.FAILED

            documents.append(
                {
                    "task_id": row["task_id"],
                    "thread_id": row["thread_id"],
                    "agent_type": agent_type,
                    "status": status,
                    "primary_source_type": str(source_metadata.get("primary_source_type", "text") or "text"),
                    "secondary_source_type": str(source_metadata.get("secondary_source_type", "none") or "none"),
                    "filename": str(source_metadata.get("filename", "inline-text") or "inline-text"),
                    "content_type": str(source_metadata.get("content_type", "text/plain") or "text/plain"),
                    "detected_type": str(source_metadata.get("detected_type", "text") or "text"),
                    "secondary_filename": str(source_metadata.get("secondary_filename", "") or ""),
                    "extracted_characters": int(len(primary_preview)),
                    "primary_preview": primary_preview[:400],
                    "secondary_preview": secondary_preview[:280],
                    "updated_at": row["updated_at"],
                }
            )

        return documents
