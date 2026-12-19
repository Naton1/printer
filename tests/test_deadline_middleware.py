"""Tests for ``DeadlineMiddleware`` — block-mode refusals past the soft deadline.

Warn-mode wrap-up *notices* are policy on the notice board — see
``test_notices.py`` and ``test_notice_middleware.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from printer.config import Settings
from printer.mcp.errors import RefusedToolError
from printer.mcp.middleware.deadline import DeadlineMiddleware
from printer.mcp.middleware.tool_budget import ToolBudgetMiddleware
from printer.mcp.run_context import (
    AgentRunContext,
    RunContextRegistry,
    ToolBudget,
    ToolMeta,
    warn_deadline,
)
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.types import AgentRole
from tests.helpers import RecordingCallNext, call_ctx, fake_request, make_run_context, tool_result

_make_context = make_run_context


_PAST = datetime.now(UTC) - timedelta(seconds=5)
_FUTURE = datetime.now(UTC) + timedelta(hours=6)  # stays future for any suite run


def _setup(context: AgentRunContext) -> tuple[DeadlineMiddleware, RunContextRegistry, str]:
    registry = RunContextRegistry()
    token = registry.register(context, Settings())
    return DeadlineMiddleware(registry), registry, token


# ── pass-through paths ───────────────────────────────────────────────────────


async def test_no_deadline_passes_through_untouched() -> None:
    middleware, _, token = _setup(_make_context(soft_deadline=None))
    result = tool_result()
    call_next = RecordingCallNext(result)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), call_next)

    assert call_next.calls == 1
    assert len(out.content) == 1


async def test_before_deadline_passes_through_untouched() -> None:
    middleware, _, token = _setup(_make_context(soft_deadline=_FUTURE, deadline_mode="block"))
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_cycle_history"), call_next)

    assert call_next.calls == 1
    assert len(out.content) == 1


async def test_warn_mode_never_blocks() -> None:
    # Acting roles run warn mode — trading tools must always pass; the wrap-up
    # notice is the board's job, not this middleware's.
    middleware, _, token = _setup(_make_context(soft_deadline=_PAST))
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("place_order"), call_next)

    assert call_next.calls == 1
    assert len(out.content) == 1  # enforcement layer adds nothing


# ── block mode ───────────────────────────────────────────────────────────────


async def test_block_refuses_non_exempt_tools() -> None:
    middleware, _, token = _setup(
        _make_context(soft_deadline=_PAST, deadline_mode="block", role=AgentRole.DREAMER)
    )
    call_next = RecordingCallNext(tool_result())

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)),
        pytest.raises(RefusedToolError, match="submit your findings now"),
    ):
        await middleware.on_call_tool(call_ctx("get_cycle_history"), call_next)

    assert call_next.calls == 0


async def test_block_refusals_escalate() -> None:
    middleware, _, token = _setup(_make_context(soft_deadline=_PAST, deadline_mode="block"))
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        with pytest.raises(ToolError):
            await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
        with pytest.raises(ToolError, match="Refusal 2"):
            await middleware.on_call_tool(call_ctx("get_trade_history"), call_next)


async def test_escalation_counts_refusals_from_every_gate() -> None:
    """A deep dream past both its read budget and its deadline is one agent
    being refused — the second refusal escalates whichever gate issues it."""
    ctx = _make_context(
        soft_deadline=_PAST,
        deadline_mode="block",
        role=AgentRole.DREAMER,
        tool_budget=ToolBudget(call_limit=1, calls=1),
    )
    deadline, registry, token = _setup(ctx)
    registry.set_tool_catalog(
        {"fetch_webpage": ToolMeta(tags=frozenset({"readonly"}), read_only_hint=True)}
    )
    budget = ToolBudgetMiddleware(registry)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        with pytest.raises(ToolError, match="Research capacity"):
            await budget.on_call_tool(call_ctx("fetch_webpage"), call_next)
        with pytest.raises(ToolError, match="Refusal 2"):
            await deadline.on_call_tool(call_ctx("fetch_webpage"), call_next)


async def test_script_refusals_never_escalate() -> None:
    # Code reads a script's refusal — the finalize escalation is for the agent.
    middleware, _, token = _setup(_make_context(soft_deadline=_PAST, deadline_mode="block"))

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token, script=True)):
        for _ in range(2):
            with pytest.raises(ToolError) as excinfo:
                await middleware.on_call_tool(
                    call_ctx("fetch_webpage"), RecordingCallNext(tool_result())
                )
            assert "Refusal" not in str(excinfo.value)


@pytest.mark.parametrize("tool_name", [SUBMIT_FN_NAME, "get_previous_reviews"])
async def test_block_exempt_tools_still_callable(tool_name: str) -> None:
    middleware, _, token = _setup(_make_context(soft_deadline=_PAST, deadline_mode="block"))
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx(tool_name), call_next)

    assert call_next.calls == 1


async def test_no_http_context_is_noop() -> None:
    middleware, _, _ = _setup(_make_context(soft_deadline=_PAST, deadline_mode="block"))
    call_next = RecordingCallNext(tool_result())

    out = await middleware.on_call_tool(call_ctx("get_quote"), call_next)

    assert call_next.calls == 1
    assert len(out.content) == 1


# ── warn_deadline lead scaling ───────────────────────────────────────────────


def test_warn_deadline_lead_scales_with_budget() -> None:
    now = datetime.now(UTC)

    def lead(timeout: float) -> float:
        return timeout - (warn_deadline(timeout) - now).total_seconds()

    assert lead(2700) == pytest.approx(405, abs=1)  # 15% of a full cycle budget
    assert lead(7200) == pytest.approx(900, abs=1)  # capped at 15 minutes
    assert lead(300) == pytest.approx(45, abs=1)  # advisor/watcher: floored at 45s
    assert lead(120) == pytest.approx(45, abs=1)  # floored at 45s
    assert lead(1000) == pytest.approx(150, abs=1)  # 15% in between
