"""Concurrency ceiling for one-shot agent completions.

Only completions are pooled, and that's what makes it deadlock-free: they are
leaves — ``complete()`` runs with ``max_turns=1`` and no MCP config, so it
cannot call a tool and can never wait on another slot.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from printer.support.proc_memory import sample_memory

# A CLI completion's process plus its Python-side run state.
_BYTES_PER_SLOT = 400_000_000
# For the app itself plus every unpooled CLI spawn — per-session cycles, plus
# watchers, dreams, the ops monitor and subagents via run_role_agent. Assumes a
# handful of sessions; _check_memory is the backstop when that stops holding.
_RESERVED_BYTES = 2_000_000_000

MIN_COMPLETION_SLOTS = 2
_MAX_SLOTS = 8


def default_completion_pool() -> CompletionPool:
    """Pool sized for the memory ceiling this process runs under."""
    return CompletionPool(default_completion_limit(sample_memory().ceiling_bytes))


def default_completion_limit(ceiling_bytes: int | None) -> int:
    """Slots to allow given the memory ceiling the process runs under.

    Falls back to ``MIN_COMPLETION_SLOTS`` when the ceiling is unknown — an unmeasurable
    box is not a licence to run unbounded.
    """
    if ceiling_bytes is None:
        return MIN_COMPLETION_SLOTS
    slots = (ceiling_bytes - _RESERVED_BYTES) // _BYTES_PER_SLOT
    return max(MIN_COMPLETION_SLOTS, min(_MAX_SLOTS, slots))


class QueueTimeoutError(Exception):
    """No slot came free within the caller's budget.

    Distinct from ``TimeoutError`` so a model-side timeout — which is also what
    a socket ETIMEDOUT raises, since ``TimeoutError`` is an ``OSError`` — can't
    be misread as pool contention.
    """


class CompletionPool:
    """Bounds how many one-shot completions may be in flight at once."""

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError(f"CompletionPool limit must be >= 1, got {limit}")
        self.limit = limit
        self._sem = asyncio.Semaphore(limit)

    @contextlib.asynccontextmanager
    async def slot(self, *, timeout: float) -> AsyncIterator[None]:
        """Hold a slot, waiting up to *timeout* seconds for one.

        Raises :class:`QueueTimeoutError` if none frees up in time, which callers
        treat the same as a completion that timed out.
        """
        try:
            async with asyncio.timeout(timeout):
                await self._sem.acquire()
        except TimeoutError as e:
            raise QueueTimeoutError from e
        try:
            yield
        finally:
            self._sem.release()
