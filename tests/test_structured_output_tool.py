"""Tests for the submit_output MCP tool."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import replace as dc_replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from printer.agents.sleep.numeric_triggers import OptimizedWatcher
from printer.agents.sleep.watcher_spec import WatcherCheckResult
from printer.config import RiskLimits, Settings
from printer.mcp.auth import (
    REQUIRES_OUTPUT_MODEL_TAG,
    get_tool_spec,
    passes_tag_predicates,
)
from printer.mcp.errors import BenignToolError
from printer.mcp.run_context import (
    AgentRunContext,
    HarnessTask,
    OutputCapture,
    RunContextRegistry,
    StrategyToolFilters,
    build_role_call_context,
)
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME, submit_output
from printer.support.task_registry import (
    BackgroundTaskRegistry,
    TaskHandle,
)
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from tests.helpers import (
    harness_mock,
    loopback_socket,
    make_settings,
    mcp_client_roundtrip,
    production_mcp,
    running_mcp_server,
    seed_registry_token,
)


class _DemoOutput(BaseModel):
    """Toy output model used by the validation tests."""

    name: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)


def _make_session(
    *,
    output_model: type[BaseModel] | None = _DemoOutput,
    harness: AgentHarnessType = AgentHarnessType.CLAUDE_AGENT_SDK,
    role: AgentRole = AgentRole.AGENT,
    cycle_id: str = "cycle-1",
    run_id: str | None = None,
    output_capture: OutputCapture | None = None,
) -> AgentRunContext:
    return AgentRunContext(
        cycle_id=cycle_id,
        session_id="sess-1",
        strategy_name="test",
        read_only=False,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("1000"),
        harness=harness,
        model="opus",
        effort="medium",
        market_types=frozenset({MarketType.STOCKS}),
        role=role,
        # Top-level agent_run.id == cycle_id by default
        # (see tracking._cycles.create_cycle).
        run_id=run_id if run_id is not None else cycle_id,
        output_model=output_model,
        output_capture=output_capture
        if output_capture is not None
        else (OutputCapture() if output_model is not None else None),
        strategy_tools=StrategyToolFilters(),
    )


def _ctx_with_session(
    session: AgentRunContext | None,
    background_tasks: BackgroundTaskRegistry | None = None,
) -> MagicMock:
    registry = RunContextRegistry()
    if session is not None:
        seed_registry_token(registry, "fake-token", session)
    lifespan = MagicMock()
    lifespan.registry = registry
    lifespan.settings = Settings()
    lifespan.tracker = MagicMock()
    # Real (empty by default) registry — a MagicMock here would read as
    # truthy in-flight tasks and falsely trigger the submit nudge.
    lifespan.background_tasks = background_tasks or BackgroundTaskRegistry()
    ctx = MagicMock()
    ctx.lifespan_context = lifespan
    return ctx


def test_tool_carries_requires_output_model_tag() -> None:
    spec = get_tool_spec(submit_output)
    assert REQUIRES_OUTPUT_MODEL_TAG in spec.tags


async def test_valid_input_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_session(output_model=_DemoOutput)
    ctx = _ctx_with_session(session)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    result = await submit_output(
        output={"name": "ok", "count": 3},
        ctx=ctx,
    )
    assert result == {"ok": True}


async def test_invalid_input_raises_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_session(output_model=_DemoOutput)
    ctx = _ctx_with_session(session)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError) as exc_info:
        await submit_output(
            output={"name": "", "count": -1},  # both fields fail constraints
            ctx=ctx,
        )
    # Clean, field-located messages — no pydantic wrapper noise reaches the agent.
    msg = str(exc_info.value)
    assert "name:" in msg
    assert "count:" in msg
    for noise in ("validation error", "[type=", "input_value=", "errors.pydantic.dev"):
        assert noise not in msg


async def test_works_with_cycle_report_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool is generic — works for any registered Pydantic model."""
    from printer.harnesses.models import CycleReport

    session = _make_session(output_model=CycleReport)
    ctx = _ctx_with_session(session)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    result = await submit_output(
        output={
            "summary": "did the thing",
            "next_cycle_plan": "do another",
            "wait_seconds": 120,
        },
        ctx=ctx,
    )
    assert result == {"ok": True}


async def test_works_with_watcher_check_result_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _make_session(output_model=WatcherCheckResult)
    ctx = _ctx_with_session(session)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    result = await submit_output(
        output={"triggered": True, "reason": "price hit level", "summary": "AAPL@200"},
        ctx=ctx,
    )
    assert result == {"ok": True}


# ── Tag-filter visibility ──────────────────────────────────────────────────


def _component_with_tag(name: str, tags: frozenset[str]) -> Any:
    component = MagicMock()
    component.tags = tags
    component.name = name
    return component


def _auth_ctx(tags: frozenset[str]) -> Any:
    ctx = MagicMock()
    ctx.component = _component_with_tag("mcp__trading__submit_output", tags)
    return ctx


def test_filter_hides_tool_when_no_output_model() -> None:
    """A session with output_model=None should fail the visibility check."""
    session = _make_session(output_model=None)
    tags = frozenset({REQUIRES_OUTPUT_MODEL_TAG})
    assert passes_tag_predicates(session, tags) is False


def test_filter_shows_tool_when_output_model_set() -> None:
    session = _make_session(output_model=_DemoOutput)
    tags = frozenset({REQUIRES_OUTPUT_MODEL_TAG})
    assert passes_tag_predicates(session, tags) is True


def test_filter_shows_tool_for_submit_output_harnesses() -> None:
    """The SDK and the custom harness route structured output through
    submit_output (the SDK to avoid the native-channel tool-call XML leak; the
    custom harness reads the validated value back from OutputCapture), so the
    tool must be VISIBLE for them when output_model is set."""
    tags = frozenset({REQUIRES_OUTPUT_MODEL_TAG})
    for harness in (
        AgentHarnessType.CLAUDE_AGENT_SDK,
        AgentHarnessType.CUSTOM_OPENAI,
    ):
        session = _make_session(output_model=_DemoOutput, harness=harness)
        assert passes_tag_predicates(session, tags) is True, harness


def test_filter_hides_tool_for_native_output_harnesses() -> None:
    """The AND in the predicate still matters — Codex/NoOp keep their own
    structured-output channel, so submit_output stays hidden for them even when
    output_model is set."""
    tags = frozenset({REQUIRES_OUTPUT_MODEL_TAG})
    for harness in (
        AgentHarnessType.CODEX,
        AgentHarnessType.NOOP,
    ):
        session = _make_session(output_model=_DemoOutput, harness=harness)
        assert passes_tag_predicates(session, tags) is False, harness


# ── ensure_submit_output_allowed ──────────────────────────────────────────


def test_ensure_submit_output_allowed_noop_for_native_channel() -> None:
    """Native-channel harnesses (Codex) get no submit_output massaging — they
    don't route output through it."""
    from printer.mcp.tools.meta.structured_output import ensure_submit_output_allowed

    session = _make_session(harness=AgentHarnessType.CODEX)
    assert ensure_submit_output_allowed(session) is session


def test_ensure_submit_output_allowed_noop_when_only_these_empty() -> None:
    """No allowlist → no restriction → no need to append."""
    from printer.mcp.tools.meta.structured_output import ensure_submit_output_allowed

    session = _make_session(harness=AgentHarnessType.CLAUDE_AGENT_SDK)
    assert session.only_these_tools == ()
    assert ensure_submit_output_allowed(session) is session


def test_ensure_submit_output_allowed_appends_to_restrictive_allowlist() -> None:
    from dataclasses import replace

    from printer.mcp.tools.meta.structured_output import (
        SUBMIT_FN_NAME,
        ensure_submit_output_allowed,
    )

    base = _make_session(harness=AgentHarnessType.CLAUDE_AGENT_SDK)
    session = replace(base, only_these_tools=("get_quote",))
    out = ensure_submit_output_allowed(session)
    assert SUBMIT_FN_NAME in out.only_these_tools
    assert "get_quote" in out.only_these_tools


def test_ensure_submit_output_allowed_idempotent_when_submit_already_present() -> None:
    from dataclasses import replace

    from printer.mcp.tools.meta.structured_output import (
        SUBMIT_FN_NAME,
        ensure_submit_output_allowed,
    )

    base = _make_session(harness=AgentHarnessType.CLAUDE_AGENT_SDK)
    session = replace(base, only_these_tools=("get_quote", SUBMIT_FN_NAME))
    out = ensure_submit_output_allowed(session)
    assert out.only_these_tools == ("get_quote", SUBMIT_FN_NAME)


def test_ensure_submit_output_allowed_strips_disabled_for_submit_harness() -> None:
    """``additional_disabled_tools: [submit_output]`` on a submit_output strategy would
    otherwise break every cycle (MAX_CONTINUATIONS → missing_output)."""
    from dataclasses import replace

    from printer.mcp.tools.meta.structured_output import (
        SUBMIT_FN_NAME,
        ensure_submit_output_allowed,
    )

    base = _make_session(harness=AgentHarnessType.CLAUDE_AGENT_SDK)
    session = replace(base, additional_disabled_tools=("get_news", SUBMIT_FN_NAME))
    out = ensure_submit_output_allowed(session)
    assert SUBMIT_FN_NAME not in out.additional_disabled_tools
    assert "get_news" in out.additional_disabled_tools


def test_ensure_submit_output_allowed_preserves_disabled_for_native_channel() -> None:
    """Native-channel harnesses (Codex) don't use submit_output, so the helper
    leaves additional_disabled_tools untouched."""
    from dataclasses import replace

    from printer.mcp.tools.meta.structured_output import (
        SUBMIT_FN_NAME,
        ensure_submit_output_allowed,
    )

    base = _make_session(harness=AgentHarnessType.CODEX)
    session = replace(base, additional_disabled_tools=(SUBMIT_FN_NAME,))
    out = ensure_submit_output_allowed(session)
    assert SUBMIT_FN_NAME in out.additional_disabled_tools


# ── Registry round-trip + resubmit ────────────────────────────────────


def _ctx_with_real_registry(session: AgentRunContext, registry: RunContextRegistry) -> MagicMock:
    """Like ``_ctx_with_session`` but uses a real ``RunContextRegistry`` so the
    tool can resolve the session by its registered bearer."""
    lifespan = MagicMock()
    lifespan.registry = registry
    lifespan.settings = Settings()
    lifespan.tracker = MagicMock()
    lifespan.background_tasks = BackgroundTaskRegistry()
    ctx = MagicMock()
    ctx.lifespan_context = lifespan
    return ctx


async def test_valid_input_writes_to_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = OutputCapture()
    session = _make_session(output_model=_DemoOutput, output_capture=capture)
    registry = RunContextRegistry()
    registry.register(session, Settings())
    ctx = _ctx_with_real_registry(session, registry)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    await submit_output(
        output={"name": "hello", "count": 7},
        ctx=ctx,
    )
    assert isinstance(capture.value, _DemoOutput)
    assert capture.value.name == "hello"
    assert capture.value.count == 7


_ALREADY_SUBMITTED_RESULT = {
    "ok": True,
    "note": (
        "Already submitted. The report you submitted earlier stands; this call was not recorded."
    ),
}


def _direct_case(monkeypatch: pytest.MonkeyPatch) -> tuple[OutputCapture, MagicMock]:
    capture = OutputCapture()
    session = _make_session(output_model=_DemoOutput, output_capture=capture)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    return capture, _ctx_with_session(session)


async def test_second_submit_keeps_first_report_over_http() -> None:
    """Regression: an optimizer's full plan followed by an all-empty
    one left the watcher with no fast-path triggers. Driven through the
    production middleware over real HTTP."""
    full_plan = {
        "price_triggers": [
            {
                "market": "prediction",
                "symbol": "KXSAMPLEGDP-26-B3.1",
                "price_side": "bid",
                "contract_side": "yes",
                "direction": "above",
                "threshold": 0.6599,
            }
        ],
        "order_fill_triggers": [{}],
        "residual_conditions": ["official release"],
    }
    empty_plan = OptimizedWatcher().model_dump()
    capture = OutputCapture()
    # The optimizer's context, with the overlay run_role_agent applies.
    session = dc_replace(
        build_role_call_context(
            cycle_id="cycle-1",
            session_id="sess-1",
            role=AgentRole.OPTIMIZER,
            harness_inst=harness_mock(),
            only_these_tools=(SUBMIT_FN_NAME,),
        ),
        run_id="run-1",
        output_model=OptimizedWatcher,
        output_capture=capture,
    )

    async def submit_both(client: Any) -> tuple[Any, Any]:
        first = await client.call_tool("submit_output", {"output": full_plan}, raise_on_error=False)
        second = await client.call_tool(
            "submit_output", {"output": empty_plan}, raise_on_error=False
        )
        return first, second

    async with production_mcp() as (mcp, registry, _store):
        token = registry.register(session, make_settings())
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            first, second = await mcp_client_roundtrip(port, token, submit_both)

    assert not first.is_error
    assert first.structured_content == {"ok": True}
    assert not second.is_error
    assert second.structured_content == _ALREADY_SUBMITTED_RESULT
    assert capture.value == OptimizedWatcher.model_validate(full_plan)


async def test_identical_resubmit_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    import structlog.testing

    capture, ctx = _direct_case(monkeypatch)
    payload = {"name": "first", "count": 1}
    await submit_output(output=payload, ctx=ctx)
    kept = capture.value
    with structlog.testing.capture_logs() as captured:
        result = await submit_output(output=payload, ctx=ctx)
    assert result == _ALREADY_SUBMITTED_RESULT
    assert capture.value is kept
    assert [(log["event"], log["log_level"]) for log in captured] == [("resubmit_ignored", "info")]


async def test_invalid_payload_after_submit_is_not_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validation error would invite a corrected resubmit that is then ignored."""
    capture, ctx = _direct_case(monkeypatch)
    await submit_output(output={"name": "first", "count": 1}, ctx=ctx)
    kept = capture.value
    result = await submit_output(output={"name": "", "count": -1}, ctx=ctx)
    assert result == _ALREADY_SUBMITTED_RESULT
    assert capture.value is kept


async def test_invalid_then_valid_captures(monkeypatch: pytest.MonkeyPatch) -> None:
    capture, ctx = _direct_case(monkeypatch)
    with pytest.raises(ToolError):
        await submit_output(output={"name": "", "count": -1}, ctx=ctx)
    assert capture.value is None
    result = await submit_output(output={"name": "fixed", "count": 2}, ctx=ctx)
    assert result == {"ok": True}
    assert capture.value == _DemoOutput(name="fixed", count=2)


# ── In-flight background-task nudge ────────────────────────────────────────


def _spawn_handle(
    *,
    session_id: str = "sess-1",
    label: str = "challenger",
) -> TaskHandle:
    async def _park() -> None:
        await asyncio.sleep(30)

    return TaskHandle(
        task_id="task-1",
        owner_id=session_id,
        session_id=session_id,
        task=asyncio.create_task(_park()),
        spawned_at=time.monotonic(),
        subagent_name=label,
    )


@contextlib.asynccontextmanager
async def _nudge_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    delegated: bool = False,
    soft_deadline: datetime | None = None,
):
    """One in-flight parked task + a session pointed at it; cancels on exit."""
    session = _make_session(output_model=_DemoOutput)
    if delegated or soft_deadline is not None:
        session = dc_replace(session, delegated=delegated, soft_deadline=soft_deadline)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    bg = BackgroundTaskRegistry()
    handle = _spawn_handle()
    bg.register(handle)
    try:
        yield session, bg, handle
    finally:
        handle.task.cancel()


async def _submit(session: AgentRunContext, bg: BackgroundTaskRegistry) -> dict[str, Any]:
    ctx = _ctx_with_session(session, background_tasks=bg)
    return await submit_output(
        output={"name": "done", "count": 1},
        ctx=ctx,
    )


async def test_inflight_subagent_refuses_once_then_submits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First submit with a still-running spawned task returns the task list;
    an immediate resubmit finalizes — the nudge costs at most one turn."""
    async with _nudge_case(monkeypatch) as (session, bg, _):
        with pytest.raises(BenignToolError) as exc_info:
            await _submit(session, bg)
        assert "task-1" in str(exc_info.value)
        assert "challenger" in str(exc_info.value)
        assert "check with task_status" in str(exc_info.value)
        assert session.output_capture is not None and session.output_capture.value is None

        assert await _submit(session, bg) == {"ok": True}
        kept = session.output_capture.value
        assert kept == _DemoOutput(name="done", count=1)

        # The stored report is the second call's, so the note can't say "first".
        third = await submit_output(
            output={"name": "amended", "count": 2},
            ctx=_ctx_with_session(session, background_tasks=bg),
        )
        assert third == _ALREADY_SUBMITTED_RESULT
        assert session.output_capture.value is kept


async def test_harness_tasks_refuse_once_then_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Background work the harness runs natively (its own subagents, background
    commands) is invisible to the task registry; the harness lists it on the
    capture slot and the nudge counts it the same way."""
    session = _make_session(output_model=_DemoOutput)
    assert session.output_capture is not None
    session.output_capture.harness_tasks["a1b2c3"] = HarnessTask(
        "local_agent", "Verify the thesis", time.monotonic() - 95
    )
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session,
    )
    bg = BackgroundTaskRegistry()
    with pytest.raises(BenignToolError) as exc_info:
        await _submit(session, bg)
    msg = str(exc_info.value)
    assert "a1b2c3: local_agent: Verify the thesis (running 95s; end your turn and" in msg
    # Regression: told only that late results "cannot reach" it, an
    # agent wrote "findings NOT reflected anywhere — RE-RUN" into its report
    # while the full report sat in its own event log.
    assert "stay in this cycle's event log" in msg
    assert "introspection subagent" in msg
    assert session.output_capture.value is None

    assert await _submit(session, bg) == {"ok": True}
    assert session.output_capture.value is not None


async def test_delegated_run_is_exempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A delegated run shares the session but never owns a cycle report —
    the main agent's in-flight tasks must not refuse its submit."""
    async with _nudge_case(monkeypatch, delegated=True) as (session, bg, _):
        assert await _submit(session, bg) == {"ok": True}


async def test_no_nudge_past_wrapup_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the wrap-up point, closing with stragglers is the right call —
    the nudge must not add a turn under deadline pressure."""
    async with _nudge_case(monkeypatch, soft_deadline=datetime.now(UTC) - timedelta(seconds=1)) as (
        session,
        bg,
        _,
    ):
        assert await _submit(session, bg) == {"ok": True}


async def test_finished_task_does_not_nag(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _nudge_case(monkeypatch) as (session, bg, handle):
        handle.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await handle.task
        assert await _submit(session, bg) == {"ok": True}


async def test_per_run_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two concurrent runs each have their own session with
    their own OutputCapture — A's submit doesn't bleed into B's."""
    registry = RunContextRegistry()

    capture_a = OutputCapture()
    session_a = _make_session(output_model=_DemoOutput, run_id="run-a", output_capture=capture_a)
    registry.register(session_a, Settings())
    ctx_a = _ctx_with_real_registry(session_a, registry)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session_a,
    )
    await submit_output(
        output={"name": "from_a", "count": 1},
        ctx=ctx_a,
    )

    # Sibling run under the SAME cycle_id, different run_id + capture.
    capture_b = OutputCapture()
    session_b = _make_session(output_model=_DemoOutput, run_id="run-b", output_capture=capture_b)
    registry.register(session_b, Settings())
    ctx_b = _ctx_with_real_registry(session_b, registry)
    # Re-point the per-request resolver at session_b for the second submit.
    monkeypatch.setattr(
        "printer.mcp.tools.meta.structured_output.resolve_run_context_from_request",
        lambda _r: session_b,
    )
    await submit_output(
        output={"name": "from_b", "count": 2},
        ctx=ctx_b,
    )
    assert isinstance(capture_a.value, _DemoOutput)
    assert capture_a.value.name == "from_a"
    assert capture_a.value.count == 1
    assert isinstance(capture_b.value, _DemoOutput)
    assert capture_b.value.name == "from_b"
    assert capture_b.value.count == 2
