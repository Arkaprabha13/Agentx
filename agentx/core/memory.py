"""
AgentX - MemoryStore

Dual-backend context store:
  * **DictMemoryStore** – ultra-fast, in-memory Python dict (default).
  * **FAISSMemoryStore** – FAISS vector index for semantic retrieval.

Both implement the same public API so they are swappable via config.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Optional, List

from agentx.models.schemas import MemoryRecord

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# In-Memory Dict Backend (default)
# -----------------------------------------------------------------------

class MemoryStore:
    """Thread-safe, in-memory context store.

    Internal layout::

        _store[agent_id][conversation_id] -> MemoryRecord

    All public methods are synchronous because the backing store is a plain
    dict; swap this implementation for a Redis adapter when horizontal
    scaling is required.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, MemoryRecord]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_context(
        self,
        agent_id: str,
        conversation_id: str,
        data: dict[str, Any],
    ) -> MemoryRecord:
        """Persist (or overwrite) context for a given agent + conversation.

        Args:
            agent_id:        The agent this record belongs to.
            conversation_id: Logical conversation / task identifier.
            data:            Arbitrary context payload.

        Returns:
            The newly created MemoryRecord.
        """
        record = MemoryRecord(
            agent_id=agent_id,
            conversation_id=conversation_id,
            data=data,
            timestamp=datetime.utcnow(),
        )
        self._store.setdefault(agent_id, {})[conversation_id] = record
        logger.debug(
            "Saved context for agent=%s conversation=%s",
            agent_id,
            conversation_id,
        )
        return record

    def load_context(
        self,
        agent_id: str,
        conversation_id: str,
    ) -> Optional[MemoryRecord]:
        """Retrieve the stored context for an agent + conversation pair.

        Returns:
            The MemoryRecord if found, otherwise ``None``.
        """
        record = self._store.get(agent_id, {}).get(conversation_id)
        if record is None:
            logger.debug(
                "No context found for agent=%s conversation=%s",
                agent_id,
                conversation_id,
            )
        return record

    def delete_context(
        self,
        agent_id: str,
        conversation_id: str,
    ) -> bool:
        """Remove a single context record.

        Returns:
            True if a record was deleted, False if it did not exist.
        """
        agent_records = self._store.get(agent_id, {})
        if conversation_id in agent_records:
            del agent_records[conversation_id]
            logger.debug(
                "Deleted context for agent=%s conversation=%s",
                agent_id,
                conversation_id,
            )
            return True
        return False

    def list_conversations(self, agent_id: str) -> list[str]:
        """Return all conversation IDs stored for the given agent."""
        return list(self._store.get(agent_id, {}).keys())

    def clear_agent(self, agent_id: str) -> int:
        """Delete every record belonging to *agent_id*.

        Returns:
            The number of records removed.
        """
        count = len(self._store.pop(agent_id, {}))
        logger.info("Cleared %d records for agent=%s", count, agent_id)
        return count

    def clear_all(self) -> None:
        """Wipe the entire store."""
        self._store.clear()
        logger.info("Memory store cleared entirely")


# -----------------------------------------------------------------------
# FAISS Vector Backend (opt-in via MEMORY_BACKEND=faiss)
# -----------------------------------------------------------------------

class FAISSMemoryStore(MemoryStore):
    """MemoryStore subclass that adds FAISS-powered semantic search.

    Inherits the full dict-based CRUD API and adds a ``search_similar``
    method that uses sentence-transformer embeddings + FAISS for
    approximate nearest-neighbour retrieval over past task outputs.

    Install dependencies::

        pip install faiss-cpu sentence-transformers
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        index_path: str = "./faiss_index",
    ) -> None:
        super().__init__()
        self._index_path = index_path
        self._documents: list[dict[str, Any]] = []

        try:
            import faiss  # noqa: F401
            from sentence_transformers import SentenceTransformer  # noqa: F401
            self._encoder = SentenceTransformer(embedding_model)
            self._dimension = self._encoder.get_sentence_embedding_dimension()
            self._index = faiss.IndexFlatL2(self._dimension)
            self._faiss_available = True
            logger.info(
                "FAISS memory initialised (model=%s, dim=%d)",
                embedding_model,
                self._dimension,
            )
        except ImportError:
            self._faiss_available = False
            self._encoder = None  # type: ignore[assignment]
            self._index = None  # type: ignore[assignment]
            self._dimension = 0
            logger.warning(
                "faiss-cpu or sentence-transformers not installed. "
                "FAISSMemoryStore will fall back to dict-only mode."
            )

    # Override save_context to also index embeddings
    def save_context(
        self,
        agent_id: str,
        conversation_id: str,
        data: dict[str, Any],
    ) -> MemoryRecord:
        record = super().save_context(agent_id, conversation_id, data)

        if self._faiss_available and self._encoder is not None:
            text = json.dumps(data, default=str)
            embedding = self._encoder.encode([text])
            self._index.add(embedding)
            self._documents.append({
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "data": data,
                "index": self._index.ntotal - 1,
            })
            logger.debug("Indexed document %d in FAISS", self._index.ntotal - 1)

        return record

    def search_similar(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[dict[str, Any]]:
        """Find the *top_k* most semantically similar past contexts.

        Args:
            query:  Free-text search query.
            top_k:  Number of results to return.

        Returns:
            List of dicts with ``agent_id``, ``conversation_id``, ``data``,
            and ``score`` (L2 distance — lower is more similar).
        """
        if not self._faiss_available or self._encoder is None:
            logger.warning("FAISS not available; returning empty results")
            return []

        if self._index.ntotal == 0:
            return []

        embedding = self._encoder.encode([query])
        k = min(top_k, self._index.ntotal)
        distances, indices = self._index.search(embedding, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self._documents):
                doc = self._documents[idx].copy()
                doc["score"] = float(dist)
                results.append(doc)

        return results

    def clear_all(self) -> None:
        """Wipe both the dict store and the FAISS index."""
        super().clear_all()
        self._documents.clear()
        if self._faiss_available:
            import faiss
            self._index = faiss.IndexFlatL2(self._dimension)
        logger.info("FAISS index cleared")
