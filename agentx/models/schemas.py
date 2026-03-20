"""
AgentX - Pydantic Data Models

Defines all request/response schemas and internal state models
for the Multi-Agent Collaboration Framework.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    """Lifecycle states of a legal task."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentStatus(str, Enum):
    """Operational states of an agent."""
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"


class AgentType(str, Enum):
    """Supported specialised agent types."""
    CONTRACT_REVIEW = "contract_review"
    RISK_ANALYSIS = "risk_analysis"
    COMPLIANCE_ANALYSIS = "compliance_analysis"
    REDLINER = "redliner"
    CROSS_REFERENCER = "cross_referencer"
    GENERAL = "general"


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class TaskRequest(BaseModel):
    """Incoming request to submit a new legal task."""
    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Conversation/thread identifier")
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique task identifier")
    input_data: str = Field(..., min_length=1, description="The legal text or query to process")
    secondary_input_data: str = Field(default="", description="Optional second document text for cross-referencing")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata for the task")
    agent_type: AgentType = Field(default=AgentType.GENERAL, description="Target agent specialisation")


class AgentResponse(BaseModel):
    """Response returned after task execution."""
    thread_id: str
    task_id: str
    checkpoint_id: str = ""
    output_data: str
    status: TaskStatus
    llm_metadata: dict[str, Any] = Field(default_factory=dict)
    credits_remaining: Optional[int] = None
    errors: list[str] = Field(default_factory=list)
    execution_time_ms: Optional[float] = None


class UploadResponse(BaseModel):
    """Response for file-upload + processing workflow."""
    filename: str
    content_type: str
    extracted_characters: int
    chunk_count: int
    task_result: AgentResponse


class UserDocumentRecord(BaseModel):
    """Persisted user document/text submission metadata for dashboard history."""
    task_id: str
    thread_id: str
    agent_type: AgentType
    status: TaskStatus
    primary_source_type: str
    secondary_source_type: str
    filename: str
    content_type: str
    detected_type: str
    secondary_filename: str = ""
    extracted_characters: int = 0
    primary_preview: str = ""
    secondary_preview: str = ""
    updated_at: datetime


class ThreadSummary(BaseModel):
    """High-level thread metadata for chat history UI."""
    thread_id: str
    last_task_id: str
    last_agent_type: AgentType
    last_status: TaskStatus
    updated_at: datetime


class ThreadLatestRun(BaseModel):
    """Latest persisted task payload for a thread."""
    thread_id: str
    task_id: str
    agent_type: AgentType
    status: TaskStatus
    input_data: str
    secondary_input_data: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    llm_metadata: dict[str, Any] = Field(default_factory=dict)
    output_data: str
    updated_at: datetime


class AgentRegistrationRequest(BaseModel):
    """Payload to register a new specialised agent at runtime."""
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique agent identifier")
    agent_type: AgentType = Field(..., description="Specialisation type")
    name: str = Field(..., min_length=1, description="Human-readable agent name")
    config: dict[str, Any] = Field(default_factory=dict, description="Agent-specific configuration")


class AgentInfo(BaseModel):
    """Public details of a registered agent."""
    agent_id: str
    agent_type: AgentType
    name: str
    status: AgentStatus


class UserProfile(BaseModel):
    """Authenticated user profile and plan state."""
    user_id: str
    email: str
    role: str = "user"
    credits: int = 1


# ---------------------------------------------------------------------------
# Internal State Models
# ---------------------------------------------------------------------------

class AgentState(BaseModel):
    """Mutable state carried through the LangGraph workflow."""
    thread_id: str = ""
    checkpoint_id: str = ""
    agent_id: str = ""
    task_id: str = ""
    input_data: str = ""
    secondary_input_data: str = ""
    context: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    output_data: str = ""
    status: TaskStatus = TaskStatus.PENDING
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    agent_type: AgentType = AgentType.GENERAL


class MemoryRecord(BaseModel):
    """Persisted context snapshot for an agent + conversation pair."""
    agent_id: str
    conversation_id: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LogEntry(BaseModel):
    """Single execution-log line."""
    task_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    stage: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class UserActivityEventRequest(BaseModel):
    """Client-originated user action event for audit logging."""
    action: str = Field(..., min_length=1, max_length=120)
    status: str = Field(default="info", max_length=24)
    source: str = Field(default="web", max_length=32)
    thread_id: str | None = None
    task_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class UserActivityLogEntry(BaseModel):
    """Persisted user activity audit log row."""
    id: int
    user_id: str
    action: str
    status: str
    source: str
    thread_id: str | None = None
    task_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime
