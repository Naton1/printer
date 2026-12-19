"""Generic ``task_status`` and ``kill_task`` MCP tools.

Polls / cancels a background subagent in the unified ``BackgroundTaskRegistry``;
its result lives on the in-memory ``asyncio.Task``. Cycle-scoped.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.mcp.auth import (
    BACKGROUND_TASKS_TAG,
    LOCAL_DELETE,
    LOCAL_READ,
    resolve_run_context_from_request,
    tool_spec,
)
from printer.mcp.state import get_lifespan_resources
from printer.mcp.tools.meta.structured_output import ensure_submit_output_allowed
from printer.support.task_registry import TaskHandle, terminal_status

if TYPE_CHECKING:
    from printer.mcp.run_context import AgentRunContext


MAX_WAIT_SECONDS = 300
_POLL_INTERVAL_SECONDS = 2.0


TaskStatusValue = Literal["running", "completed", "failed", "cancelled"]


class TaskStatusResponse(BaseModel):
    task_id: str
    # Always "subagent", the only kind of task; kept because agents already read it.
    kind: str
    status: TaskStatusValue
    elapsed_seconds: float
    completed_at: datetime | None = None
    # A dict when the output decodes to a JSON object, else the raw string.
    result: dict[str, Any] | str | None = None
    error: str | None = None
    # Liveness for running tasks; None once a task is done.
    tool_calls_made: int | None = None
    seconds_since_last_activity: float | None = None


def _decode_result(raw: str | None) -> dict[str, Any] | str | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(parsed, dict):
        return parsed
    return raw


class KillTaskResponse(BaseModel):
    task_id: str
    killed: bool
    was_status: TaskStatusValue


def _require_task_session(handle: TaskHandle, session_id: str) -> None:
    """Auth gate — called at each tool entry point."""
    if handle.session_id != session_id:
        raise ToolError(f"task_id {handle.task_id!r} does not belong to this session")


def _subagent_status_from_handle(handle: TaskHandle) -> TaskStatusResponse:
    """Build status from the in-memory asyncio.Task."""
    elapsed = handle.elapsed_seconds
    kind = "subagent"
    if not handle.task.done():
        return TaskStatusResponse(
            task_id=handle.task_id,
            kind=kind,
            status="running",
            elapsed_seconds=elapsed,
            tool_calls_made=handle.activity.tool_calls,
            seconds_since_last_activity=handle.activity.quiet_seconds,
        )
    match terminal_status(handle.task):
        case "cancelled":
            return TaskStatusResponse(
                task_id=handle.task_id,
                kind=kind,
                status="cancelled",
                elapsed_seconds=elapsed,
                completed_at=handle.completed_at,
                error="task was cancelled",
            )
        case "failed":
            exc = handle.task.exception()
            return TaskStatusResponse(
                task_id=handle.task_id,
                kind=kind,
                status="failed",
                elapsed_seconds=elapsed,
                completed_at=handle.completed_at,
                error=f"{type(exc).__name__}: {exc}",
            )
        case "completed":
            raw = handle.task.result()
            return TaskStatusResponse(
                task_id=handle.task_id,
                kind=kind,
                status="completed",
                elapsed_seconds=elapsed,
                completed_at=handle.completed_at,
                result=_decode_result(str(raw) if raw is not None else None),
            )
        case other:
            raise ValueError(f"unexpected terminal_status: {other!r}")


async def _wait_for_done(is_done: Callable[[], bool], wait_seconds: float) -> None:
    if wait_seconds <= 0 or is_done():
        return
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)
        if is_done():
            return


@tool_spec(LOCAL_READ, tags=BACKGROUND_TASKS_TAG)
async def task_status(
    task_id: Annotated[
        str,
        Field(description="Task ID returned when you spawned the background work."),
    ],
    ctx: Context,
    wait_seconds: Annotated[
        int,
        Field(
            default=0,
            ge=0,
            description=(
                f"Block up to this many seconds waiting for the task to finish "
                f"(0 to {MAX_WAIT_SECONDS}; 0 returns immediately)."
            ),
        ),
    ] = 0,
) -> TaskStatusResponse:
    """Check a background task's status; returns the result on completion.

    A running subagent also reports tool_calls_made and
    seconds_since_last_activity, both covering the subagent and anything it
    launched. Web searches count as activity, not as tool calls. One slow
    tool call, or a model reasoning without output, still reads as quiet
    time. Judge by sustained silence across polls, not by total elapsed
    time.
    """
    lifespan = get_lifespan_resources(ctx)
    parent = resolve_run_context_from_request(lifespan.registry)
    if parent is None:
        raise ToolError("missing or invalid session context")
    wait = min(wait_seconds, MAX_WAIT_SECONDS)

    handle = lifespan.background_tasks.get(task_id)
    if handle is None:
        raise ToolError(f"task_id {task_id!r} not found or expired")
    _require_task_session(handle, parent.session_id)
    await _wait_for_done(lambda: handle.task.done(), wait)
    return _subagent_status_from_handle(handle)


@tool_spec(LOCAL_DELETE, tags=BACKGROUND_TASKS_TAG)
async def kill_task(
    task_id: Annotated[str, Field(description="Task ID to cancel.")],
    ctx: Context,
) -> KillTaskResponse:
    """Cancel a background task. Returns the pre-kill status."""
    lifespan = get_lifespan_resources(ctx)
    parent = resolve_run_context_from_request(lifespan.registry)
    if parent is None:
        raise ToolError("missing or invalid session context")

    handle = lifespan.background_tasks.get(task_id)
    if handle is None:
        raise ToolError(f"task_id {task_id!r} not found or expired")

    _require_task_session(handle, parent.session_id)
    pre = _subagent_status_from_handle(handle)

    killed = False
    if pre.status == "running":
        handle.task.cancel()
        killed = True
    return KillTaskResponse(
        task_id=task_id,
        killed=killed,
        was_status=pre.status,
    )


BACKGROUND_TASK_TOOLS: tuple[Callable[..., Any], ...] = (task_status, kill_task)
BACKGROUND_TASK_TOOL_NAMES: tuple[str, ...] = tuple(fn.__name__ for fn in BACKGROUND_TASK_TOOLS)


def ensure_task_tools_allowed(session: AgentRunContext, *, has_subagents: bool) -> AgentRunContext:
    """For runs that can launch background subagents — custom harness with
    subagents registered — keep task collection reachable: append
    ``task_status``/``kill_task`` to a restrictive ``only_these_tools``
    allowlist, so ``task_status(wait_seconds=N)`` (the zero-turn wait
    primitive) stays visible. No-op otherwise, so single-shot roles keep their
    minimal tool lists; read-only and tag-predicate filters still compose on
    top.
    """
    if not (session.harness.is_custom and has_subagents and session.only_these_tools):
        return session
    missing = tuple(
        name for name in BACKGROUND_TASK_TOOL_NAMES if name not in session.only_these_tools
    )
    if not missing:
        return session
    return replace(session, only_these_tools=(*session.only_these_tools, *missing))


def ensure_run_tools_allowed(session: AgentRunContext, *, has_subagents: bool) -> AgentRunContext:
    """Keep a run's own plumbing reachable under a restrictive allowlist:
    ``submit_output`` for harnesses that route output through it
    (:func:`ensure_submit_output_allowed`), and task collection for runs that
    can launch background subagents (:func:`ensure_task_tools_allowed`)."""
    return ensure_task_tools_allowed(
        ensure_submit_output_allowed(session), has_subagents=has_subagents
    )
