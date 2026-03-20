"""
AgentX - Token-Aware Text Chunker

Splits long legal documents into chunks that fit within Groq's context window
while preserving clause and paragraph boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from agentx.core.config import get_settings


@dataclass
class TextChunk:
    """A single chunk of the original document."""
    index: int
    text: str
    estimated_tokens: int
    start_char: int
    end_char: int


def estimate_tokens(text: str) -> int:
    """Estimate token count using the ~4 chars/token heuristic.

    This is a fast, dependency-free approximation suitable for Groq's
    tokenizer (OpenAI-compatible BPE). For exact counts, swap in
    ``tiktoken`` if installed.
    """
    return max(1, len(text) // 4)


def _find_split_point(text: str, max_chars: int) -> int:
    """Find the best split point that preserves clause/paragraph boundaries.

    Priority order:
      1. Double newline (paragraph break)
      2. Single newline
      3. Period followed by space (sentence boundary)
      4. Hard cut at max_chars
    """
    search_region = text[max(0, max_chars - 500): max_chars]

    # Look for paragraph breaks
    for pattern in [r"\n\n", r"\n", r"\.\s"]:
        matches = list(re.finditer(pattern, search_region))
        if matches:
            last_match = matches[-1]
            return max(0, max_chars - 500) + last_match.end()

    return max_chars


def chunk_text(
    text: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> List[TextChunk]:
    """Split *text* into token-bounded chunks with overlap.

    Args:
        text:           The full document text.
        max_tokens:     Maximum tokens per chunk (default from settings).
        overlap_tokens: Token overlap between consecutive chunks (default from settings).

    Returns:
        Ordered list of ``TextChunk`` objects.
    """
    settings = get_settings()
    max_tokens = max_tokens or settings.max_chunk_tokens
    overlap_tokens = overlap_tokens or settings.chunk_overlap_tokens

    # Convert token limits to approximate character limits
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4

    if estimate_tokens(text) <= max_tokens:
        return [TextChunk(
            index=0,
            text=text,
            estimated_tokens=estimate_tokens(text),
            start_char=0,
            end_char=len(text),
        )]

    chunks: list[TextChunk] = []
    start = 0
    idx = 0

    while start < len(text):
        end = min(start + max_chars, len(text))

        if end < len(text):
            end = _find_split_point(text, end)

        chunk_text_str = text[start:end]
        chunks.append(TextChunk(
            index=idx,
            text=chunk_text_str,
            estimated_tokens=estimate_tokens(chunk_text_str),
            start_char=start,
            end_char=end,
        ))

        idx += 1
        start = max(start + 1, end - overlap_chars)

    return chunks
