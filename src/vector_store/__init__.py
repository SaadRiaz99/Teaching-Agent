from typing import Optional

from .base import BaseVectorStore, ScoredChunk
from .chroma_store import ChromaStore

_store: Optional[BaseVectorStore] = None


def get_vector_store() -> BaseVectorStore:
    """Return a process-wide vector store singleton."""
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store


def reset_vector_store() -> None:
    global _store
    _store = None


__all__ = ["BaseVectorStore", "ScoredChunk", "ChromaStore", "get_vector_store", "reset_vector_store"]
