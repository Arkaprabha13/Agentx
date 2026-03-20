"""
AgentX - FastAPI Application (Production SaaS)

Production-ready API with Supabase persistence, LangGraph checkpointing,
file ingestion, and multi-agent orchestration.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Load .env early to ensure downstream imports see configured values.
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(_env_path)

from agentx.agents.advanced import CrossReferencerAgent, RedlinerAgent
from agentx.agents.compliance import ComplianceAnalysisAgent
from agentx.agents.specialized import ContractReviewAgent, RiskAnalysisAgent
from agentx.core.agent_manager import AgentManager
from agentx.core.auth import AuthIdentity, verify_supabase_jwt
from agentx.core.config import get_settings
from agentx.core.file_processing import UnsupportedFileTypeError, extract_text_from_upload
from agentx.core.orchestrator import AgentOrchestrator
from agentx.core.persistence import PostgresPersistence
from agentx.models.schemas import (
    AgentInfo,
    AgentRegistrationRequest,
    AgentResponse,
    AgentType,
    LogEntry,
    TaskRequest,
    ThreadLatestRun,
    ThreadSummary,
    UploadResponse,
    UserDocumentRecord,
    UserActivityEventRequest,
    UserActivityLogEntry,
    UserProfile,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()
agent_manager = AgentManager()
persistence = PostgresPersistence(settings.supabase_postgres_dsn)
orchestrator = AgentOrchestrator(agent_manager, persistence)

_checkpointer_context = None


async def _probe_upload_bytes(upload: UploadFile, probe_size: int = 64 * 1024) -> int:
    """Read a small prefix to confirm uploaded bytes are accessible, then reset pointer."""
    await upload.seek(0)
    probe = await upload.read(probe_size)
    await upload.seek(0)
    return len(probe)


def _configure_langsmith() -> None:
    """Set tracing environment variables for LangSmith observability."""
    tracing_requested = str(settings.langchain_tracing_v2).strip().lower() in {"1", "true", "yes", "on"}
    project = (settings.langchain_project or "").strip()
    api_key = (settings.langchain_api_key or "").strip()
    endpoint = (
        os.getenv("LANGCHAIN_ENDPOINT")
        or os.getenv("LANGSMITH_ENDPOINT")
        or "https://eu.api.smith.langchain.com"
    ).strip()
    tenant = (os.getenv("LANGCHAIN_TENANT_ID") or "").strip()

    if not tracing_requested:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return

    if not api_key or not project:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.warning(
            "LangSmith tracing disabled: missing LANGCHAIN_API_KEY or LANGCHAIN_PROJECT",
        )
        return

    # Trust the official LangChain/LangSmith SDK for project/workspace validation.
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_ENDPOINT"] = endpoint
    if tenant:
        os.environ["LANGCHAIN_TENANT_ID"] = tenant


def _bootstrap_default_agents() -> None:
    """Register built-in specialised agents for immediate routing."""
    defaults = [
        ContractReviewAgent(agent_id="contract-review-default", name="Default Contract Reviewer"),
        RiskAnalysisAgent(agent_id="risk-analysis-default", name="Default Risk Analyst"),
        ComplianceAnalysisAgent(agent_id="compliance-analysis-default", name="Default Compliance Analyst"),
        RedlinerAgent(agent_id="redliner-default", name="Default Redliner"),
        CrossReferencerAgent(agent_id="cross-referencer-default", name="Default Cross-Referencer"),
    ]

    existing = {info.agent_id for info in agent_manager.list_agents()}
    for agent in defaults:
        if agent.agent_id not in existing:
            agent_manager.register_agent(agent)

    logger.info("Default agents bootstrapped (%d total)", agent_manager.count)


# Keep defaults available in environments that do not execute lifespan hooks.
_bootstrap_default_agents()


async def _setup_async_postgres_saver() -> None:
    """Attach LangGraph AsyncPostgresSaver for checkpointing on Supabase."""
    global _checkpointer_context

    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except Exception as exc:
        logger.warning("AsyncPostgresSaver import failed; continuing without graph checkpointer: %s", exc)
        return

    if not settings.supabase_postgres_dsn:
        logger.warning("SUPABASE_POSTGRES_DSN not configured; LangGraph checkpointer disabled")
        return

    _checkpointer_context = AsyncPostgresSaver.from_conn_string(settings.supabase_postgres_dsn)
    checkpointer = _checkpointer_context

    if hasattr(_checkpointer_context, "__aenter__"):
        checkpointer = await _checkpointer_context.__aenter__()

    setup_callable = getattr(checkpointer, "setup", None)
    if callable(setup_callable):
        setup_result = setup_callable()
        if inspect.isawaitable(setup_result):
            await setup_result

    orchestrator.set_checkpointer(checkpointer)
    logger.info("LangGraph AsyncPostgresSaver configured")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_langsmith()
    await persistence.connect()
    await persistence.ensure_schema()
    await _setup_async_postgres_saver()
    _bootstrap_default_agents()

    logger.info("AgentX SaaS backend is ready")
    yield

    if _checkpointer_context is not None and hasattr(_checkpointer_context, "__aexit__"):
        await _checkpointer_context.__aexit__(None, None, None)

    await persistence.close()
    logger.info("AgentX shutdown complete")


app = FastAPI(
    title="AgentX - Legal AI SaaS",
    description=(
        "Production multi-agent legal intelligence platform with LangGraph, "
        "Supabase persistence, and LangSmith observability."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

_static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", include_in_schema=False)
async def dashboard():
    return FileResponse(str(_static_dir / "index.html"))


@app.get("/auth/callback/google", include_in_schema=False)
async def google_auth_callback():
    """Serve dashboard for Supabase OAuth redirect completion."""
    return FileResponse(str(_static_dir / "index.html"))


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/health/details", tags=["system"])
async def health_details() -> dict[str, str]:
    return {
        "status": "healthy",
        "langsmith_tracing": os.getenv("LANGCHAIN_TRACING_V2", "false"),
        "langsmith_project": os.getenv("LANGCHAIN_PROJECT", ""),
        "checkpoint_backend": "postgres" if settings.supabase_postgres_dsn else "disabled",
    }


@app.get("/auth/config", tags=["auth"])
async def auth_config() -> dict[str, str]:
    """Frontend auth bootstrap values (safe public config only)."""
    return {
        "supabase_url": settings.supabase_url,
        "supabase_anon_key": settings.supabase_anon_key,
        "google_redirect_uri": settings.google_redirect_uri,
    }


async def get_current_profile(identity: Annotated[AuthIdentity, Depends(verify_supabase_jwt)]) -> UserProfile:
    """Resolve and upsert the authenticated user's profile record."""
    await persistence.ensure_profile(identity.user_id, identity.email)
    profile = await persistence.get_profile(identity.user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User profile not found",
        )
    return UserProfile(**profile)


@app.get("/me", response_model=UserProfile, tags=["auth"])
async def get_me(profile: Annotated[UserProfile, Depends(get_current_profile)]) -> UserProfile:
    return profile


@app.get("/threads", response_model=list[ThreadSummary], tags=["threads"])
async def list_threads(
    limit: int = 100,
    profile: UserProfile = Depends(get_current_profile),
) -> list[ThreadSummary]:
    return await orchestrator.list_threads(user_id=profile.user_id, limit=limit)


@app.get("/threads/me", response_model=list[ThreadSummary], tags=["threads"])
async def list_my_threads(
    limit: int = 100,
    profile: UserProfile = Depends(get_current_profile),
) -> list[ThreadSummary]:
    return await orchestrator.list_threads(user_id=profile.user_id, limit=limit)


@app.get("/threads/{thread_id}/latest", response_model=ThreadLatestRun, tags=["threads"])
async def get_latest_thread_run(
    thread_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> ThreadLatestRun:
    latest = await orchestrator.get_latest_thread_run(user_id=profile.user_id, thread_id=thread_id)
    if latest is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No stored runs found for thread '{thread_id}'",
        )
    return latest


@app.get("/threads/{thread_id}/latest/me", response_model=ThreadLatestRun, tags=["threads"])
async def get_latest_thread_run_me(
    thread_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> ThreadLatestRun:
    latest = await orchestrator.get_latest_thread_run(user_id=profile.user_id, thread_id=thread_id)
    if latest is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No stored runs found for thread '{thread_id}'",
        )
    return latest


@app.get("/thread/{thread_id}", tags=["threads"])
async def get_thread_safe(
    thread_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> dict:
    """Corruption-safe thread retrieval endpoint for sidebar resume flow."""
    try:
        latest = await orchestrator.get_latest_thread_run(user_id=profile.user_id, thread_id=thread_id)
        if latest is None:
            return {
                "status": "error",
                "message": "Thread state corrupted or incomplete.",
            }

        return {
            "status": "ok",
            "data": latest.model_dump(),
        }
    except Exception:
        logger.exception("Failed to load thread payload for thread_id=%s", thread_id)
        return {
            "status": "error",
            "message": "Thread state corrupted or incomplete.",
        }


@app.get("/thread/{thread_id}/me", tags=["threads"])
async def get_thread_safe_me(
    thread_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> dict:
    """Corruption-safe, user-scoped thread retrieval endpoint."""
    try:
        latest = await orchestrator.get_latest_thread_run(user_id=profile.user_id, thread_id=thread_id)
        if latest is None:
            return {
                "status": "error",
                "message": "Thread state corrupted or incomplete.",
            }

        return {
            "status": "ok",
            "data": latest.model_dump(),
        }
    except Exception:
        logger.exception("Failed to load thread payload for thread_id=%s", thread_id)
        return {
            "status": "error",
            "message": "Thread state corrupted or incomplete.",
        }


@app.post(
    "/tasks",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    tags=["tasks"],
)
async def submit_task(
    request: TaskRequest,
    profile: UserProfile = Depends(get_current_profile),
) -> AgentResponse:
    return await submit_task_me(request, profile)


@app.post(
    "/tasks/me",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    tags=["tasks"],
)
async def submit_task_me(
    request: TaskRequest,
    profile: UserProfile = Depends(get_current_profile),
) -> AgentResponse:
    if not request.input_data or not request.input_data.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="input_data must not be empty",
        )

    if profile.role != "admin" and profile.credits <= 0:
        await persistence.save_user_activity(
            user_id=profile.user_id,
            action="task.submit.blocked_quota",
            status="warning",
            source="backend",
            thread_id=request.thread_id,
            task_id=request.task_id,
            details={"agent_type": request.agent_type.value},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Quota Exceeded",
        )

    await persistence.save_user_activity(
        user_id=profile.user_id,
        action="task.submit.started",
        status="info",
        source="backend",
        thread_id=request.thread_id,
        task_id=request.task_id,
        details={"agent_type": request.agent_type.value},
    )

    try:
        result = await orchestrator.run_workflow(request, user_id=profile.user_id)
        if profile.role == "admin":
            result.credits_remaining = profile.credits
            await persistence.save_user_activity(
                user_id=profile.user_id,
                action="task.submit.completed",
                status="success",
                source="backend",
                thread_id=result.thread_id,
                task_id=result.task_id,
                details={"agent_type": request.agent_type.value, "execution_time_ms": result.execution_time_ms},
            )
            return result

        remaining = await persistence.deduct_credit(profile.user_id)
        result.credits_remaining = remaining if remaining is not None else max(0, profile.credits - 1)
        await persistence.save_user_activity(
            user_id=profile.user_id,
            action="task.submit.completed",
            status="success",
            source="backend",
            thread_id=result.thread_id,
            task_id=result.task_id,
            details={"agent_type": request.agent_type.value, "execution_time_ms": result.execution_time_ms},
        )
        return result
    except Exception as exc:
        await persistence.save_user_activity(
            user_id=profile.user_id,
            action="task.submit.failed",
            status="error",
            source="backend",
            thread_id=request.thread_id,
            task_id=request.task_id,
            details={"agent_type": request.agent_type.value, "error": str(exc)},
        )
        logger.exception("Workflow execution failed for task %s", request.task_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Workflow execution failed: {exc}",
        ) from exc


@app.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["upload"],
)
async def upload_and_process(
    file: UploadFile | None = File(default=None),
    secondary_file: UploadFile | None = File(default=None),
    primary_input_text: str | None = Form(default=None),
    secondary_input_text: str | None = Form(default=None),
    agent_type: AgentType = Form(default=AgentType.CONTRACT_REVIEW),
    thread_id: str | None = Form(default=None),
    metadata_json: str | None = Form(default=None),
    profile: UserProfile = Depends(get_current_profile),
) -> UploadResponse:
    return await upload_and_process_me(
        file=file,
        secondary_file=secondary_file,
        primary_input_text=primary_input_text,
        secondary_input_text=secondary_input_text,
        agent_type=agent_type,
        thread_id=thread_id,
        metadata_json=metadata_json,
        profile=profile,
    )


@app.post(
    "/upload/me",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["upload"],
)
async def upload_and_process_me(
    file: UploadFile | None = File(default=None),
    secondary_file: UploadFile | None = File(default=None),
    primary_input_text: str | None = Form(default=None),
    secondary_input_text: str | None = Form(default=None),
    agent_type: AgentType = Form(default=AgentType.CONTRACT_REVIEW),
    thread_id: str | None = Form(default=None),
    metadata_json: str | None = Form(default=None),
    profile: UserProfile = Depends(get_current_profile),
) -> UploadResponse:
    if profile.role != "admin" and profile.credits <= 0:
        await persistence.save_user_activity(
            user_id=profile.user_id,
            action="upload.process.blocked_quota",
            status="warning",
            source="backend",
            thread_id=thread_id,
            details={"agent_type": agent_type.value},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Quota Exceeded",
        )

    primary_text = ""
    primary_source_type = "text"
    detected_type = "text"

    if file is not None:
        try:
            probed_bytes = await _probe_upload_bytes(file)
            if probed_bytes <= 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded primary file is empty")

            primary_text, detected_type = await extract_text_from_upload(file)
            primary_source_type = "file"

            if file.filename and primary_text.strip() == file.filename.strip():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Primary extraction produced filename instead of document text.",
                )

            if len(primary_text.strip()) < 50:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Primary file extraction returned too little text (<50 chars). Upload a readable document.",
                )
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Primary file extraction failed: {exc}") from exc
    else:
        primary_text = (primary_input_text or "").strip()

    secondary_text = (secondary_input_text or "").strip()
    secondary_source_type = "text" if secondary_text else "none"
    if secondary_file is not None:
        try:
            secondary_text, _ = await extract_text_from_upload(secondary_file)
            secondary_source_type = "file"
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Secondary file extraction failed: {exc}") from exc

    if not primary_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide primary_input_text or upload a primary file",
        )

    if agent_type == AgentType.CROSS_REFERENCER and not secondary_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cross-Referencer requires secondary text or a secondary file",
        )

    metadata = {
        "source": "mixed_input",
        "primary_source_type": primary_source_type,
        "secondary_source_type": secondary_source_type,
        "filename": file.filename if file else "inline-text",
        "content_type": (file.content_type if file else "text/plain") or "application/octet-stream",
        "secondary_filename": secondary_file.filename if secondary_file else "",
        "detected_type": detected_type,
        "primary_content_length": len(primary_text),
        "secondary_content_length": len(secondary_text),
        "input_mode": "file" if file else "text",
    }
    if metadata_json:
        try:
            metadata.update(json.loads(metadata_json))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="metadata_json must be valid JSON") from exc

    task = TaskRequest(
        thread_id=thread_id or str(uuid.uuid4()),
        input_data=primary_text,
        secondary_input_data=secondary_text,
        metadata=metadata,
        agent_type=agent_type,
    )
    logger.info(
        "Upload task prepared thread=%s type=%s extracted_chars=%d preview=%r",
        task.thread_id,
        detected_type,
        len(primary_text),
        primary_text[:100],
    )
    await persistence.save_user_activity(
        user_id=profile.user_id,
        action="upload.process.started",
        status="info",
        source="backend",
        thread_id=task.thread_id,
        task_id=task.task_id,
        details={
            "agent_type": agent_type.value,
            "primary_source_type": primary_source_type,
            "secondary_source_type": secondary_source_type,
        },
    )
    try:
        result = await orchestrator.run_workflow(task, user_id=profile.user_id)
        if profile.role == "admin":
            result.credits_remaining = profile.credits
        else:
            remaining = await persistence.deduct_credit(profile.user_id)
            result.credits_remaining = remaining if remaining is not None else max(0, profile.credits - 1)
    except Exception as exc:
        await persistence.save_user_activity(
            user_id=profile.user_id,
            action="upload.process.failed",
            status="error",
            source="backend",
            thread_id=task.thread_id,
            task_id=task.task_id,
            details={"agent_type": agent_type.value, "error": str(exc)},
        )
        raise

    await persistence.save_user_activity(
        user_id=profile.user_id,
        action="upload.process.completed",
        status="success",
        source="backend",
        thread_id=result.thread_id,
        task_id=result.task_id,
        details={
            "agent_type": agent_type.value,
            "execution_time_ms": result.execution_time_ms,
            "primary_source_type": primary_source_type,
            "secondary_source_type": secondary_source_type,
        },
    )

    return UploadResponse(
        filename=file.filename if file else "inline-text",
        content_type=(file.content_type if file else "text/plain") or "application/octet-stream",
        extracted_characters=len(primary_text),
        chunk_count=1,
        task_result=result,
    )


@app.get("/tasks/{task_id}", response_model=AgentResponse, tags=["tasks"])
async def get_task(
    task_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> AgentResponse:
    return await get_task_me(task_id, profile)


@app.get("/tasks/{task_id}/me", response_model=AgentResponse, tags=["tasks"])
async def get_task_me(
    task_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> AgentResponse:
    result = await orchestrator.get_task_result(task_id, user_id=profile.user_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )
    return result


@app.get("/agents", response_model=list[AgentInfo], tags=["agents"])
async def list_agents() -> list[AgentInfo]:
    return agent_manager.list_agents()


@app.post(
    "/agents",
    response_model=AgentInfo,
    status_code=status.HTTP_201_CREATED,
    tags=["agents"],
)
async def register_agent(request: AgentRegistrationRequest) -> AgentInfo:
    agent_cls_map: dict[AgentType, type] = {
        AgentType.CONTRACT_REVIEW: ContractReviewAgent,
        AgentType.RISK_ANALYSIS: RiskAnalysisAgent,
        AgentType.COMPLIANCE_ANALYSIS: ComplianceAnalysisAgent,
        AgentType.REDLINER: RedlinerAgent,
        AgentType.CROSS_REFERENCER: CrossReferencerAgent,
    }

    cls = agent_cls_map.get(request.agent_type)
    if cls is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported agent_type '{request.agent_type.value}'. "
                f"Supported: {[t.value for t in agent_cls_map]}"
            ),
        )

    agent = cls(
        agent_id=request.agent_id,
        name=request.name,
        **request.config,
    )

    try:
        agent_manager.register_agent(agent)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return AgentInfo(
        agent_id=agent.agent_id,
        agent_type=request.agent_type,
        name=agent.name,
        status=agent.status,
    )


@app.get("/logs/{task_id}", response_model=list[LogEntry], tags=["logs"])
async def get_logs(
    task_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> list[LogEntry]:
    return await get_logs_me(task_id, profile)


@app.get("/logs/{task_id}/me", response_model=list[LogEntry], tags=["logs"])
async def get_logs_me(
    task_id: str,
    profile: UserProfile = Depends(get_current_profile),
) -> list[LogEntry]:
    logs = await orchestrator.get_logs(task_id, user_id=profile.user_id)
    if not logs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No logs found for task '{task_id}'",
        )
    return logs


@app.post("/activity", status_code=status.HTTP_202_ACCEPTED, tags=["activity"])
async def track_user_activity(
    event: UserActivityEventRequest,
    profile: UserProfile = Depends(get_current_profile),
) -> dict[str, str]:
    return await track_user_activity_me(event, profile)


@app.post("/activity/me", status_code=status.HTTP_202_ACCEPTED, tags=["activity"])
async def track_user_activity_me(
    event: UserActivityEventRequest,
    profile: UserProfile = Depends(get_current_profile),
) -> dict[str, str]:
    await persistence.save_user_activity(
        user_id=profile.user_id,
        action=event.action,
        status=event.status,
        source=event.source,
        thread_id=event.thread_id,
        task_id=event.task_id,
        details=event.details,
    )
    return {"status": "accepted"}


@app.get("/activity", response_model=list[UserActivityLogEntry], tags=["activity"])
async def get_user_activity(
    limit: int = 200,
    profile: UserProfile = Depends(get_current_profile),
) -> list[UserActivityLogEntry]:
    return await get_user_activity_me(limit, profile)


@app.get("/activity/me", response_model=list[UserActivityLogEntry], tags=["activity"])
async def get_user_activity_me(
    limit: int = 200,
    profile: UserProfile = Depends(get_current_profile),
) -> list[UserActivityLogEntry]:
    rows = await persistence.list_user_activity(user_id=profile.user_id, limit=min(max(limit, 1), 500))

    parsed_rows: list[UserActivityLogEntry] = []
    for row in rows:
        details = row.get("details")
        if isinstance(details, str):
            try:
                row["details"] = json.loads(details)
            except json.JSONDecodeError:
                row["details"] = {}
        elif not isinstance(details, dict):
            row["details"] = {}

        parsed_rows.append(UserActivityLogEntry(**row))

    return parsed_rows


@app.get("/documents", response_model=list[UserDocumentRecord], tags=["documents"])
async def get_user_documents(
    limit: int = 200,
    profile: UserProfile = Depends(get_current_profile),
) -> list[UserDocumentRecord]:
    return await get_user_documents_me(limit, profile)


@app.get("/documents/me", response_model=list[UserDocumentRecord], tags=["documents"])
async def get_user_documents_me(
    limit: int = 200,
    profile: UserProfile = Depends(get_current_profile),
) -> list[UserDocumentRecord]:
    rows = await persistence.list_user_documents(user_id=profile.user_id, limit=min(max(limit, 1), 500))
    return [UserDocumentRecord(**row) for row in rows]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("agentx.main:app", host=settings.host, port=settings.port, reload=True)
