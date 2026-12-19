"""Soft-deadline enforcement for time-budgeted agent runs.

Every run context can carry a ``soft_deadline`` — the wall-clock point where
the run should stop gathering and finalize (set from the run's hard timeout
minus a wrap-up lead). Past it, delivery of the wrap-up *notice* is handled by
the notice board (``notices.py`` / ``NoticeMiddleware``); this middleware is
the enforcement half, active only for ``deadline_mode="block"`` runs (deep
dreams): non-exempt tools refuse with an escalating submit-now message.
Refusal is what demonstrably makes a dream deliver its review within budget
instead of being hard-killed mid-read. Warn-mode runs (acting roles) pass
through untouched — trading tools must never refuse.

Because subagent contexts inherit the parent's deadline, a runaway research
subagent of a block-mode run hits the same refusals. The audit middleware,
registered outside this one, records each refusal as a refused row.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from printer.mcp.auth import bearer_token_from_request
from printer.mcp.middleware.refusal import ALWAYS_CALLABLE, refuse_tool_call

if TYPE_CHECKING:
    import mcp.types as mt
    from fastmcp.tools.base import ToolResult

    from printer.mcp.run_context import RunContextRegistry


_REFUSAL_TEXT = (
    "Your review time budget is nearly spent. Stop gathering history and "
    "submit your findings now with what you already have."
)


class DeadlineMiddleware(Middleware):
    """Refuses non-exempt tools for block-mode runs past their soft deadline."""

    def __init__(self, registry: RunContextRegistry) -> None:
        self._registry = registry

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if (token := bearer_token_from_request()) is None:
            return await call_next(context)
        run_context = self._registry.lookup(token)
        board = self._registry.notices(token)
        if (
            run_context is None
            or board is None
            or run_context.deadline_mode != "block"
            or run_context.soft_deadline is None
            or datetime.now(UTC) < run_context.soft_deadline
            or context.message.name in ALWAYS_CALLABLE
        ):
            return await call_next(context)

        raise refuse_tool_call(
            run_context,
            board,
            context.message,
            _REFUSAL_TEXT,
            log_event="deadline_refused_tool",
        )
