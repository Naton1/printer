"""EventSink implementation that persists typed events to the DB."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from printer.support.types import AgentRole
from printer.tracking.models import CycleEvent, split_metadata

if TYPE_CHECKING:
    from printer.tracking.store import TrackingStore


class EventWriter:
    """EventSink implementation that persists typed events to ``cycle_events``.

    One :class:`CycleEvent` per :meth:`emit` call lands as one row. Empty
    ``content`` is dropped. Safe for concurrent ``emit`` calls within a single
    event loop: a lock serializes the append+increment so concurrent emits get
    distinct ``(run_id, seq)`` keys, while keeping the increment *after* a
    successful append — a failed append reuses its seq instead of leaving a
    permanent gap.
    """

    __slots__ = ("_lock", "_role", "_run_id", "_seq", "_store")

    def __init__(
        self,
        store: TrackingStore,
        run_id: str,
        role: AgentRole = AgentRole.AGENT,
    ) -> None:
        self._store = store
        self._run_id = run_id
        self._role = role
        self._seq: int = 0
        self._lock = asyncio.Lock()

    async def emit(self, event: CycleEvent) -> None:
        if not event.content:
            return
        if not self._run_id:
            return
        tool_name, tool_call_id, parent_id = split_metadata(event)
        # Lock the read-append-increment so concurrent emitters don't reuse a seq
        # (see class docstring). Increment only after a successful append.
        async with self._lock:
            await self._store.append_event(
                self._run_id,
                seq=self._seq,
                event_type=event.event_type,
                content=event.content,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                role=self._role,
                parent_tool_use_id=parent_id,
            )
            self._seq += 1
