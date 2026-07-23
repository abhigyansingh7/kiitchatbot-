"""
Production-grade ONNX Runtime embedding backend.

Replaces the previous PyTorch-based `HuggingFaceEmbeddings`
(all-MiniLM-L6-v2 via sentence-transformers/torch) with an ONNX Runtime
powered implementation using FastEmbed. FastEmbed ships pre-exported ONNX
graphs for `sentence-transformers/all-MiniLM-L6-v2` — the exact same model
checkpoint used to build the existing Chroma index — so vector space
compatibility with the existing database is preserved.

Exposes a thread-safe, lazily-initialized singleton so the (relatively
expensive) ONNX session is created exactly once per process, no matter how
many times `get_embeddings()` is called.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional

from langchain_core.embeddings import Embeddings

logger = logging.getLogger("kiitmate.embeddings")

# ---------------------------------------------------------------------------
# Configuration (overridable via environment variables)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_CACHE_DIR = os.getenv(
    "EMBEDDING_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".onnx_cache"),
)
EMBEDDING_THREADS = int(os.getenv("EMBEDDING_THREADS", str(os.cpu_count() or 4)))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))


class ONNXEmbeddings(Embeddings):
    """
    LangChain-compatible `Embeddings` implementation backed by FastEmbed /
    ONNX Runtime. Drop-in replacement for `HuggingFaceEmbeddings` for the
    same underlying model, with lower startup latency, lower RAM usage, and
    faster multi-threaded CPU inference (no torch/transformers dependency).
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        cache_dir: str = EMBEDDING_CACHE_DIR,
        threads: int = EMBEDDING_THREADS,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        # Imported lazily so the dependency is only pulled in when embeddings
        # are actually needed (keeps import-time cost down for callers that
        # don't need it, e.g. quick metadata scripts).
        from fastembed import TextEmbedding

        os.makedirs(cache_dir, exist_ok=True)

        logger.info(
            "Initializing ONNX embedding model '%s' (threads=%d, batch_size=%d)",
            model_name,
            threads,
            batch_size,
        )

        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=threads,
            providers=["CPUExecutionProvider"],
        )
        self._batch_size = batch_size
        # ONNX Runtime sessions are generally thread-safe for concurrent
        # `run()` calls, but we serialize batch submissions with a lock to
        # avoid CPU oversubscription when many requests embed concurrently
        # on a constrained dyno/container.
        self._lock = threading.Lock()

        logger.info("ONNX embedding model ready.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Batch-embed a list of documents using multi-threaded ONNX inference."""
        if not texts:
            return []
        with self._lock:
            vectors = list(self._model.embed(texts, batch_size=self._batch_size))
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        with self._lock:
            vector = next(iter(self._model.embed([text], batch_size=1)))
        return vector.tolist()


# ---------------------------------------------------------------------------
# Thread-safe singleton accessor
# ---------------------------------------------------------------------------
_embeddings_singleton: Optional[ONNXEmbeddings] = None
_embeddings_lock = threading.Lock()


def get_embeddings() -> ONNXEmbeddings:
    """Return the process-wide singleton ONNX embedding model, creating it on first use."""
    global _embeddings_singleton
    if _embeddings_singleton is None:
        with _embeddings_lock:
            if _embeddings_singleton is None:
                _embeddings_singleton = ONNXEmbeddings()
    return _embeddings_singleton
