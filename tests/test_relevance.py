"""Tests for the embedding gate (``relevance.py``).

The real fastembed model is too heavy for unit tests, so a ``FakeModel`` stands in
through the ``_load_model`` seam. It records every ``embed`` call, maps each text to
a fixed unit vector, and tracks how many runs overlap. Every wait in it is bounded:
the gate's model thread is joined at interpreter exit, so an unbounded wait would
hang the test process.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from printer.agents.sleep import feed_streams
from printer.agents.sleep.relevance import (
    _EMBEDDING_DIM,
    _VECTOR_CACHE_MAX,
    SCORE_FLOOR,
    EmbeddingGate,
    _embed_one,
    _ModelError,
    _VectorLru,
)
from printer.agents.sleep.relevance import _load_model as real_load_model

_WAIT = 5.0


def _unit(*components: float) -> np.ndarray:
    """A unit vector of the model's width whose leading components are *components*."""
    v = np.zeros(_EMBEDDING_DIM, dtype=np.float32)
    v[: len(components)] = components
    return v / np.linalg.norm(v)


def _axis(i: int) -> np.ndarray:
    v = np.zeros(_EMBEDDING_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


class FakeModel:
    """Stands in for fastembed's ``TextEmbedding``."""

    def __init__(self, vectors: dict[str, np.ndarray] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls: list[list[str]] = []
        self.fail_on: set[str] = set()
        self.delay = 0.0
        self.block_on: str | None = None
        self.blocked = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    @property
    def embedded(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def embed(self, texts: Sequence[str]) -> Iterator[np.ndarray]:
        with self._lock:
            self.calls.append(list(texts))
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            for text in texts:
                if text == self.block_on:
                    self.blocked.set()
                    self.release.wait(timeout=_WAIT)
                if self.delay:
                    time.sleep(self.delay)
                if text in self.fail_on:
                    raise RuntimeError(f"model choked on {text!r}")
            vectors = [self._vector(text) for text in texts]
        finally:
            with self._lock:
                self.in_flight -= 1
        return iter(vectors)

    def _vector(self, text: str) -> np.ndarray:
        if text in self.vectors:
            return self.vectors[text]
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        v = rng.standard_normal(_EMBEDDING_DIM).astype(np.float32)
        return v / np.linalg.norm(v)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr("printer.agents.sleep.relevance._load_model", lambda: fake)
    return fake


class TestModelLoad:
    @pytest.mark.parametrize("cache_dir", [None, "/opt/fastembed-models"])
    def test_model_loads_arena_off_with_usable_cpu_threads(
        self, monkeypatch: pytest.MonkeyPatch, cache_dir: str | None
    ) -> None:
        recorded: list[dict[str, Any]] = []

        def text_embedding(**kwargs: Any) -> object:
            recorded.append(kwargs)
            return object()

        fastembed = ModuleType("fastembed")
        fastembed.TextEmbedding = text_embedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", fastembed)
        if cache_dir is None:
            monkeypatch.delenv("FASTEMBED_CACHE_DIR", raising=False)
        else:
            monkeypatch.setenv("FASTEMBED_CACHE_DIR", cache_dir)

        real_load_model()

        (kwargs,) = recorded
        assert kwargs["model_name"] == "BAAI/bge-base-en-v1.5"
        assert kwargs["enable_cpu_mem_arena"] is False
        assert kwargs["threads"] == os.process_cpu_count()
        assert kwargs.get("cache_dir") == cache_dir

    def test_onnxruntime_loads_with_telemetry_off(self, tmp_path: Path) -> None:
        """onnxruntime uploads telemetry, keeping a device ID under HOME, unless the env
        says no before its first import. Importing printer says no."""
        env = {
            key: value
            for key, value in os.environ.items()
            # CI's own variables also turn it off, which would hide a regression.
            if key not in {"ORT_DISABLE_TELEMETRY", "CI", "GITHUB_ACTIONS"}
        }
        probe = "import printer, onnxruntime, os; print(os.environ['ORT_DISABLE_TELEMETRY'])"
        ran = subprocess.run(
            [sys.executable, "-c", probe],
            env={**env, "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        assert ran.stdout.strip() == "1"
        assert not list(tmp_path.rglob("*DeveloperTools*"))

    async def test_load_failure_is_sticky(
        self, monkeypatch: pytest.MonkeyPatch, embedding_gate: EmbeddingGate
    ) -> None:
        """A failed load isn't retried: each retry would block ~3s on the model thread."""
        load_calls = 0

        def fake_load() -> object:
            nonlocal load_calls
            load_calls += 1
            raise RuntimeError("huggingface unreachable")

        monkeypatch.setattr("printer.agents.sleep.relevance._load_model", fake_load)
        for _ in range(5):
            assert await embedding_gate.warmup() is False
        assert load_calls == 1

    async def test_warmup_true_once_loaded(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        assert await embedding_gate.warmup() is True

    async def test_classify_raises_without_a_model(
        self, monkeypatch: pytest.MonkeyPatch, embedding_gate: EmbeddingGate
    ) -> None:
        def fake_load() -> object:
            raise RuntimeError("model corrupt")

        monkeypatch.setattr("printer.agents.sleep.relevance._load_model", fake_load)
        with pytest.raises(RuntimeError, match="unavailable"):
            await embedding_gate.classify_batch(["c"], query="q")


class TestClassify:
    async def test_scores_against_the_floor(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        model.vectors = {
            "Q": _axis(0),
            "match": _unit(0.95, 0.05),
            "miss": _axis(1),
            "just above": _unit(0.63, (1 - 0.63**2) ** 0.5),
            "just below": _unit(0.61, (1 - 0.61**2) ** 0.5),
        }
        texts = ["match", "miss", "just above", "just below"]
        results = await embedding_gate.classify_batch(texts, query="Q")
        assert [r.passed for r in results] == [True, False, True, False]
        assert results[0].score > 0.99
        assert results[1].score == pytest.approx(0.0, abs=1e-6)
        assert results[2].score == pytest.approx(0.63, abs=1e-5)
        assert not any(r.fail_safe for r in results)

    async def test_empty_batch_returns_empty(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        assert await embedding_gate.classify_batch([], query="Q") == []
        assert model.calls == []

    async def test_every_model_call_embeds_one_text(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        await embedding_gate.classify_batch([f"t{i}" for i in range(10)], query="Q")
        assert model.calls
        assert all(len(call) == 1 for call in model.calls)

    async def test_concurrent_loops_embed_each_text_once(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        """Feed loops woken by one burst share the work: each text runs once."""
        texts = [f"t{i}" for i in range(20)]
        queries = [f"q{j}" for j in range(6)]
        model.vectors = {q: _axis(j) for j, q in enumerate(queries)}
        model.vectors |= {t: _axis(i % 6) for i, t in enumerate(texts)}
        model.delay = 0.001

        results = await asyncio.gather(
            *(embedding_gate.classify_batch(texts, query=q) for q in queries)
        )

        assert sorted(model.embedded) == sorted(texts + queries)
        for j, per_query in enumerate(results):
            assert [r.passed for r in per_query] == [i % 6 == j for i in range(20)]

    async def test_model_never_runs_concurrently(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        """Including while a cancelled caller's last item is still on the model thread."""
        model.delay = 0.001
        model.block_on = "x3"
        doomed = asyncio.create_task(
            embedding_gate.classify_batch([f"x{i}" for i in range(8)], query="Q")
        )
        assert await asyncio.to_thread(model.blocked.wait, _WAIT)
        doomed.cancel()
        with pytest.raises(asyncio.CancelledError):
            await doomed
        others = [
            asyncio.create_task(
                embedding_gate.classify_batch([f"y{k}-{i}" for i in range(5)], query=f"Q{k}")
            )
            for k in range(4)
        ]
        await asyncio.sleep(0.01)  # the next caller queues behind the abandoned run
        model.release.set()
        await asyncio.gather(*others)
        assert model.max_in_flight == 1

    async def test_cancelled_call_keeps_what_it_embedded(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        texts = [f"t{i}" for i in range(6)]
        model.block_on = "t2"
        task = asyncio.create_task(embedding_gate.classify_batch(texts, query="Q"))
        assert await asyncio.to_thread(model.blocked.wait, _WAIT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        model.release.set()
        before = len(model.embedded)

        await embedding_gate.classify_batch(texts, query="Q")

        # t0 and t1 landed before the cancel; t2's result was abandoned with it.
        assert model.embedded[before:] == texts[2:]
        assert model.max_in_flight == 1


class TestFailures:
    async def test_model_error_fail_safes_only_that_candidate(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        model.vectors = {"Q": _axis(0), "good": _axis(0), "bad-shape": np.ones(3)}
        model.fail_on = {"broken"}

        results = await embedding_gate.classify_batch(["good", "broken", "bad-shape"], query="Q")

        assert results[0].passed and not results[0].fail_safe
        assert results[1].fail_safe and results[1].passed
        assert results[2].fail_safe and results[2].passed
        # Failed texts never reach the cache, so another loop that asks for them retries the model.
        assert embedding_gate._texts.missing(["good", "broken", "bad-shape"]) == [
            "broken",
            "bad-shape",
        ]

    def test_wrong_shape_vector_is_a_model_error(self) -> None:
        fake = FakeModel({"x": np.ones(3, dtype=np.float32)})
        with pytest.raises(_ModelError, match="shape"):
            _embed_one(fake, "x")

    async def test_query_model_error_fail_safes_all(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        model.fail_on = {"Q"}
        results = await embedding_gate.classify_batch(["c1", "c2"], query="Q")
        assert all(r.fail_safe and r.passed for r in results)

    async def test_plumbing_error_propagates(
        self, model: FakeModel, embedding_gate: EmbeddingGate
    ) -> None:
        """Only model errors fail-safe; a broken gate raises so the feed loop holds its cursor."""
        # Loaded first: a load failure would be sticky, not a plumbing error.
        assert await embedding_gate.warmup() is True
        embedding_gate.close()
        with pytest.raises(RuntimeError):
            await embedding_gate.classify_batch(["never cached"], query="Q")


class TestVectorLru:
    def test_lru_evicts_least_recently_used(self) -> None:
        lru = _VectorLru(3)
        for text in ("a", "b", "c"):
            lru.put(text, _axis(0))
        # Touching "a" makes "b" the oldest.
        assert lru.missing(["a"]) == []
        lru.put("d", _axis(0))
        assert lru.missing(["b"]) == ["b"]
        # This call's hits are protected from its own puts: "e" evicts "d", not "a"/"c".
        assert lru.missing(["a", "c", "e"]) == ["e"]
        lru.put("e", _axis(0))
        assert lru.missing(["d"]) == ["d"]
        assert lru.missing(["a", "c", "e"]) == []

    def test_call_larger_than_cache_raises(self) -> None:
        with pytest.raises(ValueError, match="exceed"):
            _VectorLru(2).missing(["a", "b", "c"])

    def test_vector_cache_covers_the_news_stream(self) -> None:
        assert _VECTOR_CACHE_MAX >= feed_streams._ALPACA_NEWS_CACHE_LIMIT


def test_score_floor_is_062() -> None:
    """Prod-validated constant — guard against silent changes."""
    assert SCORE_FLOOR == 0.62
