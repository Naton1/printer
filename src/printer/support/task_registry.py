"""Unified background-task registry. One instance per MCP host, threaded
through to AgentRunner via constructor injection."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import structlog

from printer.support.utils import cancel_and_gather, error_text


def log_dead_task(task: asyncio.Task[Any], log: structlog.stdlib.BoundLogger, event: str) -> None:
    """Retrieve and log a done task's exception.

    Without this the GC eventually emits ``Task exception was never retrieved``
    with no app-level context.
    """
    if task.cancelled():
        return
    if (exc := task.exception()) is not None:
        log.error(event, error=error_text(exc), error_type=type(exc).__name__)


def terminal_status(task: asyncio.Task[Any]) -> Literal["cancelled", "failed", "completed"]:
    """Triage a done asyncio.Task into a terminal status string."""
    if task.cancelled():
        return "cancelled"
    if task.exception() is not None:
        return "failed"
    return "completed"


@dataclass
class TaskActivity:
    """Liveness of one background subagent run, stamped by its runner tree."""

    tool_calls: int = 0
    last_at: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_at = time.monotonic()

    @property
    def quiet_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.last_at)


@dataclass
class TaskHandle:
    """A background subagent. It dies when its owning AgentRunner.run() ends."""

    task_id: str
    # Run-scope key for cancel/notify: the spawning runner's own task-owner id.
    owner_id: str
    # Auth scope checked by task_status / kill_task: the session the spawning
    # run belongs to, so any bearer of that session can poll/kill the task.
    session_id: str
    task: asyncio.Task[Any]
    spawned_at: float
    subagent_name: str
    activity: TaskActivity = field(default_factory=TaskActivity)
    # Stamped automatically when the task finishes.
    finished_at: float | None = None
    completed_at: datetime | None = None

    @property
    def elapsed_seconds(self) -> float:
        """Runtime so far — frozen at ``finished_at`` once the task is done."""
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.spawned_at)


def _stamp_finished(handle: TaskHandle) -> None:
    handle.finished_at = time.monotonic()
    handle.completed_at = datetime.now(UTC)


class BackgroundTaskRegistry:
    """In-memory registry of running background tasks. Single instance per process."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskHandle] = {}

    def register(self, handle: TaskHandle) -> None:
        if handle.task_id in self._tasks:
            raise ValueError(f"Task {handle.task_id!r} already registered")
        self._tasks[handle.task_id] = handle
        handle.task.add_done_callback(lambda _: _stamp_finished(handle))

    def get(self, task_id: str) -> TaskHandle | None:
        return self._tasks.get(task_id)

    def remove(self, task_id: str) -> None:
        self._tasks.pop(task_id, None)

    def completed_for_owner(self, owner_id: str, *, exclude: set[str]) -> list[TaskHandle]:
        """Finished tasks of ``owner_id`` not in ``exclude``, in spawn order."""
        return [
            h
            for h in self._tasks.values()
            if h.owner_id == owner_id and h.task_id not in exclude and h.task.done()
        ]

    def inflight_for_session(self, session_id: str) -> list[TaskHandle]:
        """Still-running tasks of the session: each one's lifetime binds it to the
        run that launched it."""
        return [h for h in self._tasks.values() if not h.task.done() and h.session_id == session_id]

    async def cancel_owner_tasks(self, owner_id: str) -> None:
        targets = [h for h in list(self._tasks.values()) if h.owner_id == owner_id]
        await cancel_and_gather(*(h.task for h in targets))
        for h in targets:
            self._tasks.pop(h.task_id, None)

    async def shutdown(self) -> None:
        """Cancel and await every registered task. Called at MCP server shutdown."""
        await cancel_and_gather(*(h.task for h in self._tasks.values() if not h.task.done()))
        self._tasks.clear()
