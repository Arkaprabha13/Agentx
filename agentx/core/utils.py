"""
AgentX - Lightweight LLM Routing Utilities

Implements a fast token estimator and a 3-tier waterfall LLM factory.
"""

from __future__ import annotations

import os
from typing import Any, Tuple

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agentx.core.config import get_settings


def estimate_tokens(text: str) -> int:
    """Fast, lightweight token estimator for routing decisions.

    Approximation: word_count * 1.3. This avoids heavy tokenizers and keeps
    routing non-blocking in the request path.
    """
    if not text or not text.strip():
        return 0
    return max(1, int(len(text.split()) * 1.3))


def get_optimal_llm(estimated_tokens: int) -> Tuple[Any, str, str]:
    """Return the best-fit chat model instance for a token size tier.

    Tiers:
      1) < 5,000    -> qwen/qwen3-32b (Groq)
      2) < 20,000   -> meta-llama/llama-4-scout-17b-16e-instruct (Groq)
      3) >= 20,000  -> gemini-3-flash-preview (Gemini)
    """
    settings = get_settings()

    groq_key = settings.groq_api_key or os.getenv("GROQ_API_KEY") or None
    gemini_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY") or None

    if estimated_tokens < 5000:
        model_name = "qwen/qwen3-32b"
        llm = ChatGroq(
            model=model_name,
            temperature=settings.groq_temperature,
            api_key=groq_key,  # type: ignore[arg-type]
        )
        return llm, model_name, "tier_1_short"

    if estimated_tokens < 20000:
        model_name = "meta-llama/llama-4-scout-17b-16e-instruct"
        llm = ChatGroq(
            model=model_name,
            temperature=settings.groq_temperature,
            api_key=groq_key,  # type: ignore[arg-type]
        )
        return llm, model_name, "tier_2_medium"

    model_name = settings.gemini_model or "gemini-3-flash-preview"
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=settings.groq_temperature,
        google_api_key=gemini_key,
    )
    return llm, model_name, "tier_3_large"
