"""
AgentX - Supabase Authentication Helpers

Verifies JWT tokens via Supabase Auth API and returns authenticated identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from fastapi import Header, HTTPException, status
from supabase import Client, create_client

from agentx.core.config import get_settings


@dataclass
class AuthIdentity:
    user_id: str
    email: str


@lru_cache()
def get_supabase_client() -> Client:
    settings = get_settings()
    if not settings.supabase_url or not settings.supabase_service_role_key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required for auth")
    return create_client(settings.supabase_url, settings.supabase_service_role_key)


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
        )

    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization format. Use Bearer <token>",
        )
    return parts[1].strip()


async def verify_supabase_jwt(
    authorization: str | None = Header(default=None),
) -> AuthIdentity:
    """FastAPI dependency: verify JWT and return identity."""
    token = _extract_bearer_token(authorization)

    try:
        client = get_supabase_client()
        response = client.auth.get_user(token)
        user = getattr(response, "user", None)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc

    if user is None or not getattr(user, "id", None):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    return AuthIdentity(
        user_id=str(user.id),
        email=str(getattr(user, "email", "") or ""),
    )
