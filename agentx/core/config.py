"""
AgentX - Centralized Configuration

All application settings loaded from environment variables via pydantic-settings.
Provides a single source of truth for model, memory, and API configuration.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class Settings(BaseSettings):
    """Application-wide configuration.

    Values are read from environment variables (case-insensitive) and
    from the ``.env`` file located in the package directory.
    """

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- Groq LLM ---------------------------------------------------------
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3-32b"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 8192  # safe default within 32K context
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash-preview"

    # -- LangSmith / observability ----------------------------------------
    langchain_tracing_v2: str = "true"
    langchain_project: str = "agentx-prod"
    langchain_api_key: str = ""

    # -- Database / checkpointing -----------------------------------------
    supabase_postgres_dsn: str = ""
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = ""
    checkpoint_namespace: str = "agentx"

    # -- Memory backend ----------------------------------------------------
    memory_backend: Literal["dict", "faiss"] = "dict"
    faiss_index_path: str = "./faiss_index"
    embedding_model: str = "all-MiniLM-L6-v2"

    # -- Token chunking ----------------------------------------------------
    max_chunk_tokens: int = 28000  # leave headroom inside Groq's 32K window
    chunk_overlap_tokens: int = 200

    # -- Uploads -----------------------------------------------------------
    max_upload_mb: int = 20

    # -- Server ------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"


@lru_cache()
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    return Settings()
