"""Local embedding gate for feed-poll triggers.

Scores each candidate item against a trigger's natural-language ``relevance_query``
by cosine similarity under a small ONNX embedding model (BAAI/bge-base-en-v1.5).
Items at or above ``SCORE_FLOOR`` pass through to advisor verification; items below
are skipped while the cursor advances.

Contract: one instance per ``StrategyManager``, and it is the process's only
embedding service. Every model call (load and inference) runs on one dedicated
thread, one text per run, and each distinct text is embedded once per process
however many feed loops ask for it. A model failure on one text fail-safes that
text (``passed=True``) so a real fire isn't dropped: the gate is best-effort, the
advisor is authoritative.
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import structlog

from printer.support.utils import error_text

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = structlog.get_logger().bind(component="relevance_gate")

# Absolute cosine floor, validated against prod's true fires: at 0.55,
# finance/macro noise (crypto roundups, earnings, listicles) leaks through at
# 0.56-0.65, while real fires sit from ~0.66.
SCORE_FLOOR = 0.62

# BGE-base-en-v1.5 (fastembed serves its quantized ONNX export). BGE-large was
# *worse* on short headlines despite being bigger.
_MODEL_NAME = "BAAI/bge-base-en-v1.5"
_EMBEDDING_DIM = 768

# At least the news stream's cache, so any text a feed loop can still be handed is
# embedded once however far that loop lags; one 768-dim float32 vector is 3 KB.
_VECTOR_CACHE_MAX = 2048
_QUERY_CACHE_MAX = 256


@dataclass(frozen=True, slots=True)
class ClassifyResult:
    passed: bool
    score: float
    # True when the model failed on this text and we defaulted to passed=True.
    fail_safe: bool = False


# Reused across every fail-safe path — frozen dataclass makes sharing safe.
_FAIL_SAFE: Final = ClassifyResult(passed=True, score=0.0, fail_safe=True)


class _ModelError(Exception):
    """The model itself failed on one text (as opposed to the gate's own plumbing)."""


class _VectorLru:
    """Text → unit vector, evicting the least recently used past *capacity*."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._vectors: OrderedDict[str, np.ndarray] = OrderedDict()

    def missing(self, texts: Sequence[str]) -> list[str]:
        """The distinct uncached *texts*, in order.

        Marks the cached ones most recently used, so the ``put`` calls that follow
        can't evict a text this call still needs. Raises ``ValueError`` when the
        call's distinct texts exceed capacity, since that guarantee would break.
        """
        distinct = dict.fromkeys(texts)
        if len(distinct) > self._capacity:
            msg = f"{len(distinct)} distinct texts exceed the vector cache ({self._capacity})"
            raise ValueError(msg)
        uncached: list[str] = []
        for text in distinct:
            if text in self._vectors:
                self._vectors.move_to_end(text)
            else:
                uncached.append(text)
        return uncached

    def put(self, text: str, vector: np.ndarray) -> None:
        self._vectors[text] = vector
        self._vectors.move_to_end(text)
        while len(self._vectors) > self._capacity:
            self._vectors.popitem(last=False)

    def get(self, text: str) -> np.ndarray:
        return self._vectors[text]

    def matrix(self, texts: Sequence[str]) -> np.ndarray:
        """A ``(len(texts), dim)`` stack; every text must be cached."""
        if not texts:
            return np.empty((0, _EMBEDDING_DIM), dtype=np.float32)
        return np.stack([self._vectors[text] for text in texts])


class EmbeddingGate:
    """Cosine-similarity gate over fastembed BGE-base; see the module docstring."""

    def __init__(self) -> None:
        self._model: TextEmbedding | None = None
        # Once the model has failed to load, every later call would otherwise
        # re-enter the 3s blocking load; the failure is sticky for the process.
        self._load_failed = False
        # Every model call (load and inference) runs on this one thread: never two ONNX
        # runs at once, and inference never takes a slot in the shared default executor.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedding")
        # Held from cache look-up through scoring, so feed loops woken by the same burst
        # wait for the first one and then read its vectors.
        self._lock = asyncio.Lock()
        self._texts = _VectorLru(_VECTOR_CACHE_MAX)
        self._queries = _VectorLru(_QUERY_CACHE_MAX)

    async def _ensure_model(self) -> TextEmbedding | None:
        """Load the embedding model on first use. Returns None on a load failure."""
        if self._model is not None:
            return self._model
        if self._load_failed:
            return None
        async with self._lock:
            if self._model is not None:
                return self._model
            if self._load_failed:
                return None
            try:
                loop = asyncio.get_running_loop()
                self._model = await loop.run_in_executor(self._executor, _load_model)
            except Exception as e:
                logger.error("embedding_model_load_failed", error=error_text(e), exc_info=True)
                self._load_failed = True
                self._model = None
        return self._model

    async def warmup(self) -> bool:
        """Load the embedding model now; ``True`` on success, ``False`` on a sticky failure."""
        return (await self._ensure_model()) is not None

    async def classify_batch(
        self, candidate_texts: Sequence[str], *, query: str
    ) -> list[ClassifyResult]:
        """Score each candidate against ``query``; the result at ``i`` is for text ``i``.

        A model failure on the query fail-safes every result; on a candidate, only
        that candidate. Raises when the model is unavailable, and lets any other
        error (the gate's own plumbing) propagate.
        """
        if not candidate_texts:
            return []
        model = await self._ensure_model()
        if model is None:
            msg = "embedding model unavailable"
            raise RuntimeError(msg)
        async with self._lock:
            for text in self._queries.missing([query]):
                try:
                    self._queries.put(text, await self._embed(model, text))
                except _ModelError as e:
                    logger.warning("embedding_embed_failed", count=1, query=True, exc_info=e)
                    return [_FAIL_SAFE] * len(candidate_texts)
            failed: set[str] = set()
            first_error: _ModelError | None = None
            for text in self._texts.missing(candidate_texts):
                try:
                    self._texts.put(text, await self._embed(model, text))
                except _ModelError as e:
                    failed.add(text)
                    first_error = first_error or e
            if first_error is not None:
                logger.warning("embedding_embed_failed", count=len(failed), exc_info=first_error)
            # No await from here: every scored text is still cached.
            scorable = [text for text in candidate_texts if text not in failed]
            scores = iter((self._texts.matrix(scorable) @ self._queries.get(query)).tolist())
        return [
            _FAIL_SAFE
            if text in failed
            else ClassifyResult(passed=(score := next(scores)) >= SCORE_FLOOR, score=score)
            for text in candidate_texts
        ]

    async def _embed(self, model: TextEmbedding, text: str) -> np.ndarray:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, _embed_one, model, text)

    def close(self) -> None:
        """Stop the model thread; later calls that need it raise."""
        self._executor.shutdown(wait=False, cancel_futures=True)


# ── Model functions (run on the model thread) ────────────────────────────────


def _load_model() -> TextEmbedding:
    """Import fastembed and instantiate the model.

    ``FASTEMBED_CACHE_DIR`` lets the Docker image bake the model file into a
    known location so the container doesn't hit HuggingFace at boot. Unset
    locally so fastembed picks its own default cache.
    """
    from fastembed import TextEmbedding

    return TextEmbedding(
        model_name=_MODEL_NAME,
        cache_dir=os.environ.get("FASTEMBED_CACHE_DIR") or None,
        # ORT's CPU arena keeps every buffer it ever grew to for the life of the process.
        enable_cpu_mem_arena=False,
        # ORT's default counts the host's cores, not the CPUs this process may run on
        # (affinity). CPU quota isn't seen; PYTHON_CPU_COUNT overrides where one applies.
        threads=os.process_cpu_count(),
    )


def _embed_one(model: TextEmbedding, text: str) -> np.ndarray:
    """One text through the model, as a float32 unit vector.

    One text per run bounds the run's working memory to a single input, and on CPU
    batching news-length text buys no throughput.
    """
    try:
        vector = np.asarray(next(iter(model.embed([text]))), dtype=np.float32)
    except Exception as e:
        raise _ModelError(str(e)) from e
    if vector.shape != (_EMBEDDING_DIM,):
        msg = f"embedding has shape {vector.shape}, expected ({_EMBEDDING_DIM},)"
        raise _ModelError(msg)
    return vector
