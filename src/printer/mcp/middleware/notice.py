"""Tool-result carrier for run notices — the channel that reaches every harness.

Drains the bearer's :class:`~printer.mcp.notices.RunNotices` board after each
tool call and stamps whatever is due (research-capacity stage, deadline wrap-up,
periodic status line — see ``notices.py`` for the policy) into the result.

Both channels carry the same value so a notice reaches every harness: a
``<tag>`` content text block (read by harnesses that consume content text —
custom_openai, codex) and a ``__tag__`` key on structuredContent (read by
the Claude harness, which consumes structuredContent and drops extra content
blocks — anthropics/claude-code#55677, closed wontfix). Keeping the channels
semantically equivalent also follows MCP SEP-1624's content/structuredContent
guidance.

Tool exclusions live here — this is the carrier that has a tool name:
``submit_output`` results are never stamped (it terminates the run), and tools
that already return the current time drop the status line's clock part while
keeping the rest. An excluded tool doesn't consume a gate; the notice fires on
the next eligible call.

Bearers whose board is attached to a native carrier (``native_delivery`` — the
custom harness injects notices into the conversation itself) are skipped
entirely: one carrier per bearer, so a notice can't be double-delivered or ride
a tool result the model sees only in truncated form. So are calls a workspace
script makes under the agent's bearer (``request_from_script``): the script
discards the stamped blocks, so a notice drained there would never reach the
agent — it waits for the agent's own next call.

Registration order matters: this middleware must sit *outside*
``ToolBudgetMiddleware`` so budget accounting runs first — stamps never count
against the char ledger, and a stage crossing is stamped onto the same call
that caused it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import mcp.types as mt
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from printer.mcp.auth import bearer_token_from_request, request_from_script
from printer.mcp.notices import notice_key, wrap_notice
from printer.mcp.tools.common import get_current_time
from printer.mcp.tools.market.trading import get_trading_clock
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME

if TYPE_CHECKING:
    from fastmcp.tools.base import ToolResult

    from printer.mcp.run_context import RunContextRegistry

# Tools that already return the current time — a clock reading there is noise.
# Only that part drops; the rest of the status line still goes.
_SUPPRESS_CLOCK = frozenset({get_current_time.__name__, get_trading_clock.__name__})


class NoticeMiddleware(Middleware):
    """Stamps due run notices into tool results (both channels)."""

    def __init__(self, registry: RunContextRegistry) -> None:
        self._registry = registry

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        tool_name = context.message.name
        if tool_name == SUBMIT_FN_NAME:
            return result
        if (token := bearer_token_from_request()) is None:
            return result
        board = self._registry.notices(token)
        if board is None or board.native_delivery or request_from_script():
            return result
        suppress = frozenset({"clock"}) if tool_name in _SUPPRESS_CLOCK else frozenset()
        for tag, text in board.due(datetime.now(UTC), suppress=suppress):
            result.content.append(mt.TextContent(type="text", text=wrap_notice(tag, text)))
            if isinstance(result.structured_content, dict):
                result.structured_content[notice_key(tag)] = text
        return result
