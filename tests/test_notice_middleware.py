"""Tests for ``NoticeMiddleware`` — the tool-result carrier for run notices.

Carrier concerns only: dual-channel stamping, per-tool exclusions, the
Notice→ToolBudget chain (stage crossings stamp on the call that caused them,
stamps stay out of the char ledger), carrier selection, and one real
in-process HTTP roundtrip through ``create_unified_mcp`` to prove a stamp
reaches the wire on both channels with the production middleware order.
Notice *policy* (gates, intervals, role/harness rules) is ``test_notices.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import mcp.types as mt
import pytest
from fastmcp.client.client import CallToolResult
from fastmcp.tools.base import ToolResult

from printer.config import Settings
from printer.mcp.middleware.notice import NoticeMiddleware
from printer.mcp.middleware.tool_budget import ToolBudgetMiddleware
from printer.mcp.notices import STATUS_MIN_INTERVAL_S, RunNotices
from printer.mcp.run_context import RunContextRegistry, ToolBudget, ToolMeta
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from tests.helpers import (
    RecordingCallNext,
    call_ctx,
    fake_request,
    loopback_socket,
    make_run_context,
    make_settings,
    mcp_client_roundtrip,
    production_mcp,
    result_texts,
    running_mcp_server,
    tool_result,
)

_PAST = datetime.now(UTC) - timedelta(seconds=5)


def _setup(**context_overrides: object) -> tuple[NoticeMiddleware, RunContextRegistry, str]:
    registry = RunContextRegistry()
    token = registry.register(make_run_context(**context_overrides), Settings())
    return NoticeMiddleware(registry), registry, token


def _board(registry: RunContextRegistry, token: str) -> RunNotices:
    board = registry.notices(token)
    assert board is not None
    return board


def _backdate_status(registry: RunContextRegistry, token: str, seconds: float) -> None:
    # Age the seeded last-status time so the gate considers a status line due.
    _board(registry, token).last_status_at = datetime.now(UTC) - timedelta(seconds=seconds)


# ── dual-channel stamping ────────────────────────────────────────────────────


async def test_due_notice_stamped_on_both_channels() -> None:
    middleware, registry, token = _setup()
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
    result = tool_result()

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(result))

    marker = out.content[-1]
    assert isinstance(marker, mt.TextContent)
    assert marker.text.startswith("<run_status>") and marker.text.endswith("</run_status>")
    # Claude harnesses read structuredContent and drop extra content blocks —
    # the same value must land there too, without clobbering the tool's data.
    assert out.structured_content is not None
    assert "__run_status__" in out.structured_content
    assert out.structured_content["value"] == 42


async def test_deadline_notice_rides_any_tool_without_blocking() -> None:
    middleware, _, token = _setup(soft_deadline=_PAST)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("place_order"), call_next)

    assert call_next.calls == 1
    assert any("<time_remaining>" in t for t in result_texts(out))
    assert out.structured_content is not None
    assert "__time_remaining__" in out.structured_content


# ── per-tool exclusions (the carrier owns tool identity) ─────────────────────


@pytest.mark.parametrize("tool_name", ["get_current_time", "get_trading_clock"])
async def test_clock_tools_never_carry_a_clock_reading(tool_name: str) -> None:
    middleware, registry, token = _setup()
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)  # would be due

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx(tool_name), RecordingCallNext(tool_result()))

    # Clock was the line's only part here, so nothing is stamped at all.
    assert len(out.content) == 1
    # The gate wasn't consumed — the next eligible call still gets the status.
    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))
    assert any("<run_status>" in t for t in result_texts(out))


async def test_clock_tools_still_carry_the_capacity_readout() -> None:
    # Only the clock part is suppressed. Hiding the numbers on these calls would
    # reopen the gap this signal exists to close.
    middleware, registry, token = _setup(tool_budget=ToolBudget(call_limit=100, calls=70))

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        # The 60% stage carries the count first; the status line repeats it after.
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))
        assert _capacity_stamp(out) is not None
        _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
        out = await middleware.on_call_tool(
            call_ctx("get_trading_clock"), RecordingCallNext(tool_result())
        )

    assert "<run_status>30 tool calls left</run_status>" in result_texts(out)


async def test_clock_tools_still_carry_deadline_notices() -> None:
    # Exclusion is clock-only: the wrap-up warning deliberately rides clock
    # tools (prod evidence: get_trading_clock was its only carrier once).
    middleware, _, token = _setup(soft_deadline=_PAST)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(
            call_ctx("get_trading_clock"), RecordingCallNext(tool_result())
        )

    assert any("<time_remaining>" in t for t in result_texts(out))


async def test_submit_output_never_stamped_and_consumes_no_gate() -> None:
    middleware, registry, token = _setup(soft_deadline=_PAST)
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(
            call_ctx(SUBMIT_FN_NAME), RecordingCallNext(tool_result())
        )

    assert len(out.content) == 1
    assert not _board(registry, token).deadline_delivered


# ── budget stages through the composed Notice→ToolBudget chain ───────────────

_CATALOG = {
    "fetch_webpage": ToolMeta(tags=frozenset({"readonly"}), read_only_hint=True),
    "get_positions": ToolMeta(tags=frozenset({"core", "readonly"}), read_only_hint=True),
}


def _chain_setup(
    **context_overrides: object,
) -> tuple[NoticeMiddleware, ToolBudgetMiddleware, RunContextRegistry, str]:
    registry = RunContextRegistry()
    registry.set_tool_catalog(dict(_CATALOG))
    token = registry.register(make_run_context(**context_overrides), Settings())
    return (
        NoticeMiddleware(registry),
        ToolBudgetMiddleware(registry),
        registry,
        token,
    )


async def _through_chain(
    notice: NoticeMiddleware,
    budget: ToolBudgetMiddleware,
    tool_name: str,
    result: ToolResult | None = None,
) -> ToolResult:
    """Production nesting: Notice outside ToolBudget (server.py order)."""
    ctx = call_ctx(tool_name)

    async def inner(_c: object) -> ToolResult:
        return await budget.on_call_tool(ctx, RecordingCallNext(result or tool_result()))

    return await notice.on_call_tool(ctx, inner)


def _capacity_stamp(out: ToolResult) -> str | None:
    return next((t for t in result_texts(out) if "<research_capacity>" in t), None)


async def test_stage_crossing_stamps_on_the_causing_call() -> None:
    """The 60% crossing happens via ToolBudget's own increment inside the
    chain — the outer Notice pass must see the updated ledger and stamp the
    same call, not the next one."""
    notice, budget, _, token = _chain_setup(tool_budget=ToolBudget(call_limit=10, calls=5))

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await _through_chain(notice, budget, "fetch_webpage")  # calls: 5 → 6 = 60%

    assert _capacity_stamp(out) is not None
    assert (out.structured_content or {}).get("__research_capacity__")


async def test_exhausted_bearer_gets_spent_stamp_on_exempt_call() -> None:
    """A bearer first acting past exhaustion is told capacity is gone —
    not "nearly" gone — on the calls that still pass."""
    notice, budget, _, token = _chain_setup(tool_budget=ToolBudget(call_limit=10, calls=10))

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await _through_chain(notice, budget, "get_positions")

    stamp = _capacity_stamp(out)
    assert stamp is not None and "gathering tools now refuse" in stamp


async def test_stamps_never_count_into_char_ledger() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(char_limit=1000), soft_deadline=_PAST)
    registry = RunContextRegistry()
    registry.set_tool_catalog(dict(_CATALOG))
    token = registry.register(ctx, Settings())
    notice = NoticeMiddleware(registry)
    budget = ToolBudgetMiddleware(registry)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await _through_chain(notice, budget, "fetch_webpage")

    assert any("<time_remaining>" in t for t in result_texts(out))  # stamp landed...
    assert ctx.tool_budget.chars == len("data")  # ...but only the tool's text counted


# ── carrier selection / fail-closed ──────────────────────────────────────────


async def test_native_delivery_bearer_skipped_entirely() -> None:
    middleware, registry, token = _setup(soft_deadline=_PAST)
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
    board = _board(registry, token)
    board.native_delivery = True

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))

    assert len(out.content) == 1
    # Gates untouched — the native carrier delivers on its own schedule.
    assert not board.deadline_delivered


async def test_script_call_neither_stamped_nor_consumes_a_gate() -> None:
    """A workspace script discards stamped blocks, so its calls leave due
    notices for the agent's own next call."""
    middleware, registry, token = _setup(soft_deadline=_PAST)
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
    board = _board(registry, token)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token, script=True)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))

    assert len(out.content) == 1
    assert not board.deadline_delivered


async def test_deregistered_token_never_stamped() -> None:
    middleware, registry, token = _setup(soft_deadline=_PAST)
    registry.deregister(token)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))

    assert len(out.content) == 1


async def test_no_http_context_is_noop() -> None:
    middleware, registry, token = _setup(soft_deadline=_PAST)
    _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)

    with patch("printer.mcp.auth.get_http_request", side_effect=RuntimeError("no http")):
        out = await middleware.on_call_tool(call_ctx("get_quote"), RecordingCallNext(tool_result()))

    assert len(out.content) == 1


# ── de-risk: real HTTP roundtrip through create_unified_mcp ───────────────────


def _texts(result: CallToolResult) -> list[str]:
    return [b.text for b in result.content if isinstance(b, mt.TextContent)]


async def test_notices_reach_client_over_http_in_production_order() -> None:
    """Full production wiring: on_call_tool fires on a real tools/call; the
    marker reaches the client on both channels, and a budget stage crossing
    caused by this same call is stamped onto it — which holds only if
    NoticeMiddleware sits outside ToolBudgetMiddleware (the documented
    server.py registration order)."""
    sock, port = loopback_socket()
    async with production_mcp() as (mcp, registry, _):
        # calls=5 of 10: this call's own increment crosses the 60% stage.
        token = registry.register(
            make_run_context(tool_budget=ToolBudget(call_limit=10, calls=5)), make_settings()
        )
        _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
        async with running_mcp_server(mcp, sock):
            result = await mcp_client_roundtrip(port, token, lambda c: c.call_tool("get_notes", {}))

    # content channel (custom_openai / codex read this)
    texts = _texts(result)
    assert any("<run_status>" in t for t in texts), texts
    assert any("<research_capacity>" in t for t in texts), texts
    # structuredContent channel (Claude harnesses read this) — get_notes returns a dict
    assert result.structured_content is not None
    assert "__run_status__" in result.structured_content
    assert "__research_capacity__" in result.structured_content


async def test_script_tagged_call_over_http_leaves_notice_for_the_agent() -> None:
    """The script tag survives the real transport: a tagged call through the
    production server isn't stamped, and the agent's next call gets the notice."""
    sock, port = loopback_socket()
    async with production_mcp() as (mcp, registry, _):
        token = registry.register(make_run_context(), make_settings())
        _backdate_status(registry, token, STATUS_MIN_INTERVAL_S + 10)
        async with running_mcp_server(mcp, sock):
            script = await mcp_client_roundtrip(
                port,
                token,
                lambda c: c.call_tool("get_notes", {}),
                headers={"X-Printer-Caller": "script"},
            )
            agent = await mcp_client_roundtrip(port, token, lambda c: c.call_tool("get_notes", {}))

    assert not any("<run_status>" in t for t in _texts(script))
    assert any("<run_status>" in t for t in _texts(agent))
