"""Tests for ScriptedHarness and the Script Protocol/ScriptContext helpers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic import BaseModel

from printer.harnesses.models import CycleReport
from printer.harnesses.scripted import ScriptedHarness
from printer.mcp.run_context import McpConfig
from printer.mcp.tools.notes import note_not_found_message
from printer.scripted.base import Script, ScriptContext, ScriptToolError
from printer.tracking.models import EventType
from tests.helpers import UNCONFINED, BlockCaptureSink, DispatchMCPClient, FakeToolResult


class _FakeMCPClient:
    """Minimal MCPClient stand-in that returns canned results."""

    def __init__(self, responses: dict[str, list[FakeToolResult]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __aenter__(self) -> _FakeMCPClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def call_tool(self, name: str, args: dict[str, Any]) -> FakeToolResult:
        self.calls.append((name, dict(args)))
        queue = self._responses.get(name)
        if not queue:
            raise AssertionError(f"unexpected tool call: {name}")
        return queue.pop(0)


@asynccontextmanager
async def _patched_mcp(
    monkeypatch: pytest.MonkeyPatch,
    client: _FakeMCPClient,
) -> AsyncIterator[None]:
    """Replace MCPClient(url=..., bearer_token=...) with a fake."""

    def factory(url: str, bearer_token: str) -> _FakeMCPClient:
        return client

    monkeypatch.setattr("printer.harnesses.scripted.MCPClient", factory)
    yield


def _mcp_config() -> McpConfig:
    return McpConfig.for_trading("http://localhost:9999/mcp/", "fake-token")


# ── Sample scripts ──────────────────────────────────────────────────────────


class _CannedScript(Script):
    """Returns a predetermined CycleReport without any tool calls."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.report = CycleReport(
            summary=config.get("summary", "ok"),
            next_cycle_plan="continue",
            wait_seconds=60,
        )

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        await ctx.emit_text("hello from canned script")
        return self.report


class _ToolCallingScript(Script):
    def __init__(self, config: dict[str, Any]) -> None:
        self.tool_name = config.get("tool", "get_quote")

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        result = await ctx.call_tool(self.tool_name, {"x": 1})
        return CycleReport(
            summary=f"tool returned: {result}",
            next_cycle_plan="next",
            wait_seconds=60,
        )


class _RaisingScript(Script):
    def __init__(self, config: dict[str, Any]) -> None:
        pass

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        raise RuntimeError("boom")


class _BadReturnScript(Script):
    def __init__(self, config: dict[str, Any]) -> None:
        pass

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        return "not a cycle report"  # type: ignore[return-value]


class _SlowScript(Script):
    def __init__(self, config: dict[str, Any]) -> None:
        pass

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        await asyncio.sleep(10)
        return CycleReport(summary="never", next_cycle_plan="never", wait_seconds=60)


# ── Tests ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_canned_script_returns_cycle_report(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_CannedScript, config={"summary": "ok!"})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="ignored",
            mcp_config=_mcp_config(),
            session_id="sess-1",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert result.exited_clean
    assert isinstance(result.structured_output, CycleReport)
    assert result.structured_output.summary == "ok!"
    # Opening event + script's emit_text + summary event
    types = [e.event_type for e in sink.events]
    assert EventType.TEXT in types
    assert EventType.SUMMARY in types


@pytest.mark.asyncio
async def test_call_tool_emits_events_and_parses_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({"get_quote": [FakeToolResult(text='{"price": 42}')]})
    harness = ScriptedHarness(script_class=_ToolCallingScript, config={})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-2",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert result.exited_clean
    assert client.calls == [("get_quote", {"x": 1})]
    types = [e.event_type for e in sink.events]
    assert EventType.TOOL_CALL in types
    assert EventType.TOOL_RESULT in types
    # Parsed dict made it into the summary
    assert isinstance(result.structured_output, CycleReport)
    assert "{'price': 42}" in result.structured_output.summary


@pytest.mark.asyncio
async def test_call_tool_raises_on_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({"get_quote": [FakeToolResult(text="boom", is_error=True)]})
    harness = ScriptedHarness(script_class=_ToolCallingScript, config={})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-3",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    # Script raised ScriptToolError → AgentResult exit_code=1
    assert result.exit_code == 1
    assert "boom" in result.error
    types = [e.event_type for e in sink.events]
    assert EventType.TOOL_ERROR in types


@pytest.mark.asyncio
async def test_call_tool_falls_back_to_raw_text_on_non_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _Capture(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            captured["result"] = await ctx.call_tool("opaque", {})
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    client = _FakeMCPClient({"opaque": [FakeToolResult(text="raw plain text")]})
    harness = ScriptedHarness(script_class=_Capture, config={})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-4",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert captured["result"] == "raw plain text"


@pytest.mark.asyncio
async def test_call_tool_validates_response_model(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _Item(BaseModel):
        price: int

    class _Cap(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            captured["item"] = await ctx.call_tool(
                "get_quote",
                {},
                response_model=_Item,
            )
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    client = _FakeMCPClient({"get_quote": [FakeToolResult(text='{"price": 7}')]})
    harness = ScriptedHarness(script_class=_Cap, config={})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-5",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert isinstance(captured["item"], _Item)
    assert captured["item"].price == 7


@pytest.mark.asyncio
async def test_call_tool_wraps_validation_error_as_script_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result that doesn't match the response_model surfaces as ScriptToolError
    (catchable by try_* variants), not a raw ValidationError that crashes the cycle."""
    captured: dict[str, Any] = {}

    class _Item(BaseModel):
        price: int

    class _Cap(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            try:
                await ctx.call_tool("get_quote", {}, response_model=_Item)
            except ScriptToolError as e:
                captured["err"] = str(e)
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    client = _FakeMCPClient({"get_quote": [FakeToolResult(text='{"price": "not-a-number"}')]})
    harness = ScriptedHarness(script_class=_Cap, config={})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-ve",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert "get_quote" in captured["err"]
    assert "unparseable" in captured["err"]


@pytest.mark.asyncio
async def test_script_exception_returns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_RaisingScript, config={})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-6",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert result.exit_code == 1
    assert result.error_type == "runner"
    assert "boom" in result.error
    assert any(e.event_type == EventType.ERROR for e in sink.events)


@pytest.mark.asyncio
async def test_script_bad_return_type_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_BadReturnScript, config={})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-7",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert result.exit_code == 1
    assert result.error_type == "runner"
    assert "must return CycleReport" in result.error


@pytest.mark.asyncio
async def test_script_timeout_returns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_SlowScript, config={})
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-8",
            output=sink,
            timeout=0.1,
            spawn=UNCONFINED,
        )
    assert result.exit_code == 1
    assert result.error_type == "timeout"


@pytest.mark.asyncio
async def test_save_state_load_state_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _StateScript(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            await ctx.save_state("foo", {"n": 42})
            captured["loaded"] = await ctx.load_state("foo")
            captured["missing"] = await ctx.load_state("missing", default="dflt")
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    saved_content: dict[str, str] = {}

    async def fake_call(name: str, args: dict[str, Any]) -> FakeToolResult:
        if name == "save_note":
            saved_content[args["key"]] = args["content"]
            return FakeToolResult(text=json.dumps({"status": "saved", "key": args["key"]}))
        if name == "get_note":
            key = args["key"]
            if key in saved_content:
                return FakeToolResult(
                    text=json.dumps(
                        {"key": key, "content": saved_content[key], "updated_at": "now"}
                    )
                )
            return FakeToolResult(text=note_not_found_message(key), is_error=True)
        raise AssertionError(name)

    monkeypatch.setattr(
        "printer.harnesses.scripted.MCPClient",
        lambda **_kw: DispatchMCPClient(fake_call),
    )
    harness = ScriptedHarness(script_class=_StateScript, config={})
    result = await harness.run(
        prompt="",
        mcp_config=_mcp_config(),
        session_id="sess-9",
        output=sink,
        timeout=10,
        spawn=UNCONFINED,
    )
    assert result.exited_clean, result.error
    assert captured["loaded"] == {"n": 42}
    assert captured["missing"] == "dflt"


@pytest.mark.asyncio
async def test_load_state_response_model_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _Item(BaseModel):
        n: int

    class _LoadTyped(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            await ctx.save_state("foo", {"n": 7})
            captured["typed"] = await ctx.load_state("foo", response_model=_Item)
            captured["missing"] = await ctx.load_state(
                "missing", default=None, response_model=_Item
            )
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    saved: dict[str, str] = {}

    async def fake_call(name: str, args: dict[str, Any]) -> FakeToolResult:
        if name == "save_note":
            saved[args["key"]] = args["content"]
            return FakeToolResult(text=json.dumps({"status": "saved", "key": args["key"]}))
        if name == "get_note":
            key = args["key"]
            if key in saved:
                return FakeToolResult(
                    text=json.dumps({"key": key, "content": saved[key], "updated_at": "now"})
                )
            return FakeToolResult(text=note_not_found_message(key), is_error=True)
        raise AssertionError(name)

    monkeypatch.setattr(
        "printer.harnesses.scripted.MCPClient",
        lambda **_kw: DispatchMCPClient(fake_call),
    )
    harness = ScriptedHarness(script_class=_LoadTyped, config={})
    result = await harness.run(
        prompt="",
        mcp_config=_mcp_config(),
        session_id="sess-typed",
        output=sink,
        timeout=10,
        spawn=UNCONFINED,
    )
    assert result.exited_clean, result.error
    assert isinstance(captured["typed"], _Item)
    assert captured["typed"].n == 7
    assert captured["missing"] is None


@pytest.mark.asyncio
async def test_delete_state_returns_true_when_existed_false_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, bool] = {}

    class _DeleteScript(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            await ctx.save_state("foo", {"n": 1})
            captured["deleted_present"] = await ctx.delete_state("foo")
            captured["deleted_missing"] = await ctx.delete_state("never-there")
            return CycleReport(summary="ok", next_cycle_plan="ok", wait_seconds=60)

    sink = BlockCaptureSink()
    saved: dict[str, str] = {}

    async def fake_call(name: str, args: dict[str, Any]) -> FakeToolResult:
        if name == "save_note":
            saved[args["key"]] = args["content"]
            return FakeToolResult(text=json.dumps({"status": "saved", "key": args["key"]}))
        if name == "delete_note":
            key = args["key"]
            if key in saved:
                del saved[key]
                return FakeToolResult(text=json.dumps({"status": "deleted", "key": key}))
            return FakeToolResult(text=json.dumps({"status": "not_found", "key": key}))
        raise AssertionError(name)

    monkeypatch.setattr(
        "printer.harnesses.scripted.MCPClient",
        lambda **_kw: DispatchMCPClient(fake_call),
    )
    harness = ScriptedHarness(script_class=_DeleteScript, config={})
    result = await harness.run(
        prompt="",
        mcp_config=_mcp_config(),
        session_id="sess-del",
        output=sink,
        timeout=10,
        spawn=UNCONFINED,
    )
    assert result.exited_clean, result.error
    assert captured["deleted_present"] is True
    assert captured["deleted_missing"] is False


@pytest.mark.asyncio
async def test_missing_mcp_config_returns_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = BlockCaptureSink()
    harness = ScriptedHarness(script_class=_CannedScript, config={})
    result = await harness.run(
        prompt="",
        mcp_config=McpConfig.empty(),
        session_id="sess-10",
        output=sink,
        timeout=10,
        spawn=UNCONFINED,
    )
    assert result.exit_code == 1
    assert result.error_type == "config"


@pytest.mark.asyncio
async def test_complete_raises() -> None:
    harness = ScriptedHarness(script_class=_CannedScript, config={})
    with pytest.raises(NotImplementedError):
        await harness.complete("hi", spawn=UNCONFINED)


# ── Typed config (via __init__ annotation) ──────────────────────────────────


class _TypedConfig(BaseModel):
    threshold: float
    label: str = "default"


class _TypedConfigScript(Script):
    """Script with Pydantic-typed __init__; harness must pass an instance."""

    def __init__(self, config: _TypedConfig) -> None:
        # If harness passes a raw dict instead of a typed instance, this fails.
        assert isinstance(config, _TypedConfig)
        self.cfg = config

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        return CycleReport(
            summary=f"{self.cfg.label}={self.cfg.threshold}",
            next_cycle_plan="next",
            wait_seconds=60,
        )


@pytest.mark.asyncio
async def test_scripted_harness_passes_typed_config_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = BlockCaptureSink()
    client = _FakeMCPClient(responses={})
    harness = ScriptedHarness(
        script_class=_TypedConfigScript,
        config={"threshold": 0.42, "label": "live"},
    )
    async with _patched_mcp(monkeypatch, client):
        result = await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-typed-cfg",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert result.exited_clean, result.error
    assert result.structured_output is not None
    assert isinstance(result.structured_output, CycleReport)
    assert result.structured_output.summary == "live=0.42"


@pytest.mark.asyncio
async def test_cycle_report_emitted_as_text_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """summary, next_cycle_plan, wait_seconds should land in a TEXT block."""

    class _ReportingScript(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            return CycleReport(
                summary="bought 3 contracts",
                next_cycle_plan="check fills in 5min",
                wait_seconds=300,
            )

    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_ReportingScript, config={})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-report",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )

    text_blocks = [e.body for e in sink.events if e.event_type == EventType.TEXT]
    report_block = next((b for b in text_blocks if "Summary:" in b), None)
    assert report_block is not None
    assert "bought 3 contracts" in report_block
    assert "check fills in 5min" in report_block
    assert "300s" in report_block


@pytest.mark.asyncio
async def test_cycle_report_text_block_skipped_when_all_fields_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No report block when summary/plan empty and wait_seconds is None."""

    class _EmptyScript(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            pass

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            return CycleReport()

    sink = BlockCaptureSink()
    client = _FakeMCPClient({})
    harness = ScriptedHarness(script_class=_EmptyScript, config={})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-empty",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )

    text_blocks = [e.body for e in sink.events if e.event_type == EventType.TEXT]
    assert not any("Summary:" in b or "Next:" in b or "Wait:" in b for b in text_blocks)


@pytest.mark.asyncio
async def test_scripted_harness_passes_raw_dict_when_no_config_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _CannedScript declares no Config — receives raw dict.
    captured: dict[str, Any] = {}

    class _RecordingScript(Script):
        def __init__(self, config: dict[str, Any]) -> None:
            captured["received"] = config

        async def cycle(self, ctx: ScriptContext) -> CycleReport:
            return CycleReport(summary="x", next_cycle_plan="y", wait_seconds=60)

    sink = BlockCaptureSink()
    client = _FakeMCPClient(responses={})
    harness = ScriptedHarness(script_class=_RecordingScript, config={"foo": "bar"})
    async with _patched_mcp(monkeypatch, client):
        await harness.run(
            prompt="",
            mcp_config=_mcp_config(),
            session_id="sess-no-cfg",
            output=sink,
            timeout=10,
            spawn=UNCONFINED,
        )
    assert captured["received"] == {"foo": "bar"}
    assert isinstance(captured["received"], dict)


# ── script_config_type helper ──────────────────────────────────────────────
# Classes for these tests must live at module level: with
# ``from __future__ import annotations`` on, ``typing.get_type_hints`` can't
# resolve forward refs to function-local classes.


class _CfgFixture(BaseModel):
    x: int


class _TypedScriptFixture:
    def __init__(self, config: _CfgFixture) -> None:
        self.config = config


class _UntypedScriptFixture:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config


class _NoAnnotScriptFixture:
    def __init__(self, config) -> None:  # type: ignore[no-untyped-def]
        self.config = config


def test_script_config_type_returns_pydantic_class_when_init_typed() -> None:
    from printer.scripted.base import script_config_type

    assert script_config_type(_TypedScriptFixture) is _CfgFixture


def test_script_config_type_returns_none_when_init_untyped() -> None:
    """Untyped config (`config: dict`) → no Pydantic validation; raw dict reaches script."""
    from printer.scripted.base import script_config_type

    assert script_config_type(_UntypedScriptFixture) is None


def test_script_config_type_returns_none_when_init_unannotated() -> None:
    from printer.scripted.base import script_config_type

    assert script_config_type(_NoAnnotScriptFixture) is None


# ── Concurrent emit safety ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_concurrent_call_tool_does_not_corrupt_event_log() -> None:
    """Two gathered call_tool invocations must each emit their args + result exactly once."""
    from unittest.mock import MagicMock

    captured_calls: list[tuple[str, dict[str, Any]]] = []

    async def slow_dispatch(name: str, args: dict[str, Any]) -> FakeToolResult:
        captured_calls.append((name, args))
        # Yield repeatedly to maximize interleaving with the other coroutine.
        for _ in range(5):
            await asyncio.sleep(0)
        return FakeToolResult(text=json.dumps({"echo": name}))

    sink = BlockCaptureSink()
    ctx = ScriptContext(
        session_id="s",
        mcp=DispatchMCPClient(slow_dispatch),  # type: ignore[arg-type]
        log=MagicMock(),
        sink=sink,
    )

    await asyncio.gather(
        ctx.call_tool("alpha", {"k": "A"}),
        ctx.call_tool("beta", {"k": "B"}),
    )

    # Each tool's args text and result text must appear exactly once.
    bodies = [e.body for e in sink.events]
    assert sum('"k": "A"' in b for b in bodies) == 1, bodies
    assert sum('"k": "B"' in b for b in bodies) == 1, bodies
    assert sum('"echo": "alpha"' in b for b in bodies) == 1, bodies
    assert sum('"echo": "beta"' in b for b in bodies) == 1, bodies

    # Each call's TOOL_CALL block immediately precedes its TOOL_RESULT block
    # (atomicity invariant — no other call's events interleave between them).
    for tool in ("alpha", "beta"):
        call_idx = next(
            i
            for i, e in enumerate(sink.events)
            if e.event_type == EventType.TOOL_CALL and e.tool_name == tool
        )
        assert sink.events[call_idx + 1].event_type == EventType.TOOL_RESULT
        assert sink.events[call_idx + 1].tool_name == tool
