"""Shared refusal path for enforcement middlewares."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from printer.mcp.auth import request_from_script
from printer.mcp.errors import RefusedToolError
from printer.mcp.tools.introspection import get_previous_reviews
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME

if TYPE_CHECKING:
    import mcp.types as mt

    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import AgentRunContext

logger = structlog.get_logger().bind(component="middleware_refusal")

# The calls every enforcement gate must leave open: the submit path, and the
# prior-review read a dreamer must make before finalizing.
ALWAYS_CALLABLE = frozenset({SUBMIT_FN_NAME, get_previous_reviews.__name__})


def refuse_tool_call(
    run_context: AgentRunContext,
    board: RunNotices,
    message: mt.CallToolRequestParams,
    base_text: str,
    *,
    log_event: str,
    **log_fields: object,
) -> RefusedToolError:
    """Refuse a tool call: count it against the bearer, escalate the message,
    log, and return the ``RefusedToolError`` for the gate to raise — the audit
    middleware records it as a refused row.

    The escalation suffix appears from the bearer's second refusal on, counted
    across every gate and including its scripts' refusals — but never on a
    script's own refusal, which code reads.
    """
    refusal_count = board.next_refusal()
    text = base_text
    if refusal_count > 1 and not request_from_script():
        text += f" (Refusal {refusal_count} — further gathering will keep refusing; finalize now.)"
    logger.warning(
        log_event,
        tool=message.name,
        refusal_count=refusal_count,
        role=run_context.role,
        session_id=run_context.session_id,
        **log_fields,
    )
    return RefusedToolError(text)
