"""Smoke tests for the custom-harness agent runtime.

Exercises the pieces that don't need network: tool dispatch partitioning,
JSON repair, runner + fake provider end-to-end, and CustomHarness creation.
The OpenAI provider itself is covered in test_openai_provider.py.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict

from printer.harnesses.custom.provider import RequestTemplate
from printer.harnesses.custom.result_storage import ResultStorage
from printer.harnesses.custom.tool_dispatch import partition
from printer.harnesses.custom.types import (
    Message,
    MessageStopEvent,
    ProviderErrorEvent,
    ProviderEvent,
    ServerToolCallEvent,
    StopReason,
    StreamResetEvent,
    TextBlock,
    TextDeltaEvent,
    TextStartEvent,
    TextStopEvent,
    ToolCall,
    ToolSchema,
    ToolUseBlock,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from printer.mcp.run_context import OutputCapture, StrategyToolFilters
from printer.support.types import AgentErrorType, AgentHarnessType
from tests.agent_fakes import (
    FakeMCPClient as _FakeMCPClient,
)
from tests.agent_fakes import FakeOpenAIAuth, submit_turn
from tests.agent_fakes import (
    RecordingSink as _RecordingSink,
)
from tests.agent_fakes import (
    ScriptedProvider as _ScriptedProvider,
)
from tests.helpers import UNCONFINED

# ── finalize_tool_use JSON parsing ──────────────────────────────────────────


class TestFinalizeToolUse:
    """Mirrors Claude Code's behavior: parse on success, fall back to {} otherwise."""

    def _build(self, raw: str) -> ToolUseBlock:
        from printer.harnesses.custom.types import AssistantMessage

        msg = AssistantMessage()
        msg.start_tool_use("tu_1", "my_tool")
        if raw:
            msg.tool_use_chunk("tu_1", raw)
        return msg.finalize_tool_use("tu_1")

    def test_empty_returns_empty_dict(self) -> None:
        assert self._build("").input == {}

    def test_well_formed_json(self) -> None:
        assert self._build('{"a": 1, "b": "x"}').input == {"a": 1, "b": "x"}

    def test_malformed_falls_back_to_empty(self) -> None:
        # Truncated JSON (e.g. from MAX_TOKENS mid-stream) falls back to {}
        # rather than being silently "repaired" into bogus args.
        assert self._build('{"a": 1').input == {}
        assert self._build('{"a": "unterminated').input == {}


# ── Tool dispatch partition ─────────────────────────────────────────────────


class TestPartition:
    def _safe(self, name: str) -> bool:
        return name.startswith("read_")

    def test_empty(self) -> None:
        assert partition([], self._safe) == []

    def test_all_safe_collapsed(self) -> None:
        calls = [ToolCall(id=f"c{i}", name=f"read_{i}", input={}) for i in range(3)]
        batches = partition(calls, self._safe)
        assert len(batches) == 1
        assert batches[0].parallel is True
        assert len(batches[0].calls) == 3

    def test_unsafe_isolates(self) -> None:
        calls = [
            ToolCall(id="r1", name="read_1", input={}),
            ToolCall(id="w1", name="write_1", input={}),
            ToolCall(id="r2", name="read_2", input={}),
            ToolCall(id="r3", name="read_3", input={}),
        ]
        batches = partition(calls, self._safe)
        assert len(batches) == 3
        assert batches[0].parallel is True and len(batches[0].calls) == 1
        assert batches[1].parallel is False and len(batches[1].calls) == 1
        assert batches[2].parallel is True and len(batches[2].calls) == 2


# ── CustomHarness creation ──────────────────────────────────────────────────


class TestCustomHarnessCreation:
    def test_create_custom_openai(self) -> None:
        from printer.harnesses.base import create_harness

        b = create_harness(
            AgentHarnessType.CUSTOM_OPENAI,
            "gpt-5.4",
            "xhigh",
            native_web_search=True,
            claude_api_key=None,
            openai_auth=FakeOpenAIAuth(),
        )
        assert b.harness_type == AgentHarnessType.CUSTOM_OPENAI

    def test_custom_openai_needs_the_process_auth(self) -> None:
        from printer.harnesses.base import create_harness

        with pytest.raises(ValueError, match="OpenAI auth"):
            create_harness(
                AgentHarnessType.CUSTOM_OPENAI,
                "gpt-5.4",
                "xhigh",
                native_web_search=True,
                claude_api_key=None,
                openai_auth=None,
            )

    def test_defaults_are_concrete_wire_ids(self) -> None:
        """The Claude harness resolves the agent role to a concrete wire id, not a
        short alias."""
        from printer.support.model_config import DEFAULTS, resolve_model
        from printer.support.types import AgentRole

        assert DEFAULTS[AgentRole.AGENT][AgentHarnessType.CLAUDE_AGENT_SDK][0] == "claude-opus-5-5"
        model, _ = resolve_model(AgentRole.AGENT, AgentHarnessType.CLAUDE_AGENT_SDK)
        assert model == "claude-opus-5-5"

    def test_openai_defaults_use_gpt6_role_tiers(self) -> None:
        from printer.support.model_config import DEFAULTS

        expected = {
            "agent": ("gpt-6.2-sol", "max"),
            "watcher": ("gpt-6-luna", "medium"),
            "advisor": ("gpt-6.2-sol", "medium"),
            "optimizer": ("gpt-6.2-sol", "medium"),
            "dreamer": ("gpt-6.2-sol", "max"),
            "screen": ("gpt-6-luna", "low"),
            "light": ("gpt-6.2-sol", "medium"),
            "ops": ("gpt-6.2-sol", "max"),
            "summarize": ("gpt-6-sol", "low"),
            "webprobe": ("gpt-6-luna", "low"),
        }

        assert {role.config_key for role in DEFAULTS} == set(expected)
        for role in DEFAULTS:
            assert DEFAULTS[role][AgentHarnessType.CODEX] == expected[role.config_key]
            assert DEFAULTS[role][AgentHarnessType.CUSTOM_OPENAI] == expected[role.config_key]


# ── Runner + fake provider end-to-end ───────────────────────────────────────


class _CycleResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    next_step: str


@pytest.mark.asyncio
async def test_runner_calls_submit_output_and_finishes(tmp_path: Path) -> None:
    """The agent calls submit_output once; runner captures the value and exits."""
    from printer.harnesses.custom.runner import AgentRunner

    structured_args = json.dumps({"output": {"summary": "did x", "next_step": "do y"}})

    turn1: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_1", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_1", json_fragment=structured_args),
        ToolUseStopEvent(tool_id="tu_1"),
        UsageEvent(usage=Usage(input_tokens=100, output_tokens=20)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]

    provider = _ScriptedProvider(turns=[turn1])
    sink = _RecordingSink()
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=sink,
        workspace=tmp_path,
        system_prompt="you are a test agent",
        user_prompt="say hi",
        output_capture=capture,
    )
    result = await runner.run()

    assert result.success
    assert result.structured_output is not None
    assert isinstance(result.structured_output, _CycleResult)
    assert result.structured_output.summary == "did x"
    assert result.usage.input_tokens == 100
    # prepare() runs once per run; the run ends as soon as submit_output lands.
    assert provider.prepare_calls == 1
    assert provider._turn_idx == 1
    # Sink saw the submit_output TOOL_CALL block and the SUMMARY block at the end.
    block_types = [e.event_type for e in sink.events]
    assert any("tool_call" in t for t in block_types)
    assert any("summary" in t for t in block_types)


def test_custom_openai_routes_output_through_submit_output() -> None:
    """The custom harness flows structured output through submit_output, so it
    must declare needs_output_model (drives the orchestrator + tool visibility)."""
    assert AgentHarnessType.CUSTOM_OPENAI.needs_output_model is True


@pytest.mark.asyncio
async def test_runner_natural_stop_returns_final_text(tmp_path: Path) -> None:
    """With no output_capture (raw-text mode), the runner ends on the first
    no-tool-call turn and returns the final assistant text as output."""
    from printer.harnesses.custom.runner import AgentRunner

    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="here is my report"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]
    provider = _ScriptedProvider(turns=[turn1])
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="report",
    )
    result = await runner.run()
    assert result.success
    assert result.structured_output is None
    assert result.output_text == "here is my report"


_EMPTY_END_TURN: list[ProviderEvent] = [
    UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
    MessageStopEvent(stop_reason=StopReason.END_TURN),
]


@pytest.mark.asyncio
async def test_runner_empty_natural_stop_asks_once_for_findings(tmp_path: Path) -> None:
    """A final message with no text (reasoning-only, or right after a
    server-side web_search) gets one re-prompt; the reply becomes the output."""
    report_turn: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="WAIT verdict: valuation stretched"),
        TextStopEvent(),
        *_EMPTY_END_TURN,
    ]
    runner = _bg_test_runner(tmp_path, _ScriptedProvider(turns=[_EMPTY_END_TURN, report_turn]))
    result = await runner.run()
    assert result.success
    assert result.output_text == "WAIT verdict: valuation stretched"
    nudge = runner.messages[-2]
    assert nudge.role == "user"
    assert any(
        isinstance(b, TextBlock) and "without a final message" in b.text for b in nudge.content
    )


@pytest.mark.asyncio
async def test_runner_empty_natural_stop_twice_returns_empty(tmp_path: Path) -> None:
    """The re-prompt is bounded: a second empty turn ends the run with no text."""
    runner = _bg_test_runner(
        tmp_path, _ScriptedProvider(turns=[_EMPTY_END_TURN, list(_EMPTY_END_TURN)])
    )
    result = await runner.run()
    assert result.success
    assert result.output_text == ""


@pytest.mark.asyncio
async def test_runner_publishes_streamed_usage_to_capture(tmp_path: Path) -> None:
    """Each UsageEvent refreshes the caller's UsageCapture snapshot, so a run
    killed mid-flight still has its partial spend on record."""
    from printer.harnesses.base import UsageCapture
    from printer.harnesses.custom.runner import AgentRunner

    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="thinking about it"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=100, output_tokens=20, cache_read_input_tokens=50)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]
    capture = UsageCapture()
    runner = AgentRunner(
        provider=_ScriptedProvider(turns=[turn1]),
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="report",
        usage_capture=capture,
    )
    await runner.run()
    assert capture.metadata["input_tokens"] == "100"
    assert capture.metadata["output_tokens"] == "20"
    assert capture.metadata["cache_read_input_tokens"] == "50"
    assert capture.metadata["cost_usd"] == "0"


@pytest.mark.asyncio
async def test_runner_fails_when_submit_output_missing(tmp_path: Path) -> None:
    """In submit mode, if the agent keeps ending its turn without calling
    submit_output, the runner re-prompts up to the cap then fails."""
    from printer.harnesses.base import MAX_OUTPUT_CONTINUATIONS
    from printer.harnesses.custom.runner import AgentRunner

    empty_turn: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="all done"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=2)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]
    # One initial empty turn + one per re-prompt, then the failing turn.
    provider = _ScriptedProvider(turns=[empty_turn] * (MAX_OUTPUT_CONTINUATIONS + 1))
    sink = _RecordingSink()
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=sink,
        workspace=tmp_path,
        system_prompt="",
        user_prompt="finish",
        output_capture=capture,
    )
    result = await runner.run()
    assert not result.success
    assert result.error_type == "missing_output"


@pytest.mark.asyncio
async def test_runner_handles_max_tokens_with_continuation(tmp_path: Path) -> None:
    """max_tokens stop_reason → runner appends 'continue' user msg and loops."""
    from printer.harnesses.custom.runner import AgentRunner

    truncated: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="partial"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=100, output_tokens=8192)),
        MessageStopEvent(stop_reason=StopReason.MAX_TOKENS),
    ]
    final: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_2", name="submit_output"),
        ToolUseDeltaEvent(
            tool_id="tu_2", json_fragment=json.dumps({"output": {"summary": "s", "next_step": "n"}})
        ),
        ToolUseStopEvent(tool_id="tu_2"),
        UsageEvent(usage=Usage(input_tokens=110, output_tokens=10)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    provider = _ScriptedProvider(turns=[truncated, final])
    sink = _RecordingSink()
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=sink,
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
        output_capture=capture,
    )
    result = await runner.run()
    assert result.success
    # turn 1 truncated → continue; turn 2 submit_output lands → done.
    assert result.num_turns == 2


@pytest.mark.asyncio
async def test_runner_max_tokens_dispatches_orphan_tool_use(tmp_path: Path) -> None:
    """MAX_TOKENS after a complete tool_use must dispatch the tool, NOT add a
    'continue' text — otherwise the provider rejects the orphaned tool call."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock as AToolResultBlock

    truncated_with_tool: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_x", name="some_tool"),
        ToolUseDeltaEvent(tool_id="tu_x", json_fragment=json.dumps({"x": 1})),
        ToolUseStopEvent(tool_id="tu_x"),
        UsageEvent(usage=Usage(input_tokens=100, output_tokens=8192)),
        MessageStopEvent(stop_reason=StopReason.MAX_TOKENS),
    ]
    final: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_done", name="submit_output"),
        ToolUseDeltaEvent(
            tool_id="tu_done",
            json_fragment=json.dumps({"output": {"summary": "s", "next_step": "n"}}),
        ),
        ToolUseStopEvent(tool_id="tu_done"),
        UsageEvent(usage=Usage(input_tokens=120, output_tokens=10)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    provider = _ScriptedProvider(turns=[truncated_with_tool, final])
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
        output_capture=capture,
    )
    result = await runner.run()
    assert result.success
    # After truncation, the orphan tool_use must have a paired tool_result.
    used_ids = {b.id for m in runner.messages for b in m.content if isinstance(b, ToolUseBlock)}
    paired_ids = {
        b.tool_use_id for m in runner.messages for b in m.content if isinstance(b, AToolResultBlock)
    }
    assert "tu_x" in paired_ids, "orphan tool_use from MAX_TOKENS turn was not dispatched"
    assert used_ids <= paired_ids


@pytest.mark.asyncio
async def test_runner_outer_except_synthesizes_cancelled_results(tmp_path: Path) -> None:
    """Unhandled exception during _loop with an in-flight tool_use must still
    emit a paired tool_result so persisted/resumed sessions don't 400."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock as AToolResultBlock

    @dataclass
    class _RaisingProvider(_ScriptedProvider):
        async def stream(
            self,
            *,
            template: RequestTemplate,
            messages: list[Message],
        ) -> AsyncGenerator[ProviderEvent]:
            yield ToolUseStartEvent(tool_id="tu_p", name="some_tool")
            yield ToolUseDeltaEvent(tool_id="tu_p", json_fragment=json.dumps({"x": 1}))
            yield ToolUseStopEvent(tool_id="tu_p")
            raise RuntimeError("boom mid-stream")

    runner = AgentRunner(
        provider=_RaisingProvider(),
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
    )
    result = await runner.run()
    assert not result.success
    used_ids = {b.id for m in runner.messages for b in m.content if isinstance(b, ToolUseBlock)}
    paired = [b for m in runner.messages for b in m.content if isinstance(b, AToolResultBlock)]
    assert used_ids == {b.tool_use_id for b in paired} == {"tu_p"}
    assert paired[0].content == (
        "Tool call cancelled — unhandled runner error: RuntimeError: boom mid-stream"
    )


@pytest.mark.asyncio
async def test_runner_max_tokens_twice_pairs_orphan(tmp_path: Path) -> None:
    """Two consecutive MAX_TOKENS — second turn has a complete tool_use that
    must be paired with a cancelled result before early-return."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock as AToolResultBlock

    no_tool_truncated: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="thinking..."),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=100, output_tokens=8192)),
        MessageStopEvent(stop_reason=StopReason.MAX_TOKENS),
    ]
    truncated_with_tool: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_orphan", name="some_tool"),
        ToolUseDeltaEvent(tool_id="tu_orphan", json_fragment=json.dumps({"x": 1})),
        ToolUseStopEvent(tool_id="tu_orphan"),
        UsageEvent(usage=Usage(input_tokens=110, output_tokens=8192)),
        MessageStopEvent(stop_reason=StopReason.MAX_TOKENS),
    ]
    provider = _ScriptedProvider(turns=[no_tool_truncated, truncated_with_tool])
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
    )
    result = await runner.run()
    assert not result.success
    assert result.error_type == "output_truncated"
    paired = {
        b.tool_use_id: b.content
        for m in runner.messages
        for b in m.content
        if isinstance(b, AToolResultBlock)
    }
    # Its own cause, not a provider error: the history stays resumable and honest.
    assert paired["tu_orphan"] == "Tool call cancelled — the output was truncated twice"


# ── Web-search citation spans in reports ────────────────────────────────────

_CITE = "\ue200cite\ue202turn1view0\ue202turn3search0\ue201"
_CITE_2 = "\ue200cite\ue202turn371279search1\ue201"


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        pytest.param(
            f"…Neither is a standing short. {_CITE} Verified Wednesday's exchange restricti…",
            "…Neither is a standing short. Verified Wednesday's exchange restricti…",
            id="report-sample-1",
        ),
        pytest.param(
            f"…No verified XYZ sourcing/cash effect; HOLD. {_CITE_2} No new ABC thesis veto"
            " observed.…",
            "…No verified XYZ sourcing/cash effect; HOLD. No new ABC thesis veto observed.…",
            id="report-sample-2",
        ),
        pytest.param(f"{_CITE} Opens the text.", "Opens the text.", id="start"),
        pytest.param(f"Closes the text. {_CITE}", "Closes the text.", id="end"),
        pytest.param(
            f"Two at once. {_CITE}{_CITE_2} Then on.", "Two at once. Then on.", id="adjacent"
        ),
        pytest.param(f"Ends a line. {_CITE}\nNext line.", "Ends a line.\nNext line.", id="newline"),
        pytest.param(
            f"No space before.{_CITE} Then on.", "No space before. Then on.", id="unspaced"
        ),
        pytest.param(
            f"Entry 12.50 {_CITE}13.00 target", "Entry 12.50 13.00 target", id="word-after"
        ),
        pytest.param(
            f"Entry 12.50 {_CITE}{_CITE_2}13.00 target",
            "Entry 12.50 13.00 target",
            id="word-after-two",
        ),
    ],
)
def test_strip_citations_cuts_each_span(text: str, clean: str) -> None:
    from printer.harnesses.custom.runner import strip_citations

    assert strip_citations(text) == clean


@pytest.mark.parametrize(
    "text",
    [
        "Plain report text.  Its double space and trailing newline stay.\n",
        "Other private-use characters stay: \ue000 \ue201 \ue202 \uf8ff.",
        "An unclosed span stays: \ue200cite\ue202turn0search0 and on.",
        "An opener \ue200 here,\nthe lines between,\nand a stray closer \ue201 stay.",
        "",
    ],
)
def test_strip_citations_leaves_text_without_a_span_byte_identical(text: str) -> None:
    from printer.harnesses.custom.runner import strip_citations

    assert strip_citations(text).encode() == text.encode()


def test_strip_citations_walks_json_without_mutating_it() -> None:
    from printer.harnesses.custom.runner import strip_citations

    value = {"a": [f"x {_CITE}", 3, 1.5, True, None], "b": {"c": f"{_CITE_2} y"}}
    original = json.dumps(value)

    assert strip_citations(value) == {"a": ["x", 3, 1.5, True, None], "b": {"c": "y"}}
    assert json.dumps(value) == original


@dataclass
class _RecordingMCP(_FakeMCPClient):
    """The fake MCP client, keeping every call's arguments as it received them."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    async def call_tool(self, name: str, args: dict[str, Any], **kw: Any) -> Any:
        self.calls.append((name, args))
        return await super().call_tool(name, args, **kw)


async def test_runner_submits_the_report_without_citations(tmp_path: Path) -> None:
    """submit_output gets the report with its citation spans cut from every text
    field, nested ones too; the conversation replayed to the provider, and another
    tool's arguments, keep them."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.models import CycleReport

    report = {
        "summary": f"…Neither is a standing short. {_CITE} Verified Wednesday's exchange"
        " restricti…",
        "next_cycle_plan": f"…No verified XYZ sourcing/cash effect; HOLD. {_CITE_2} No new ABC"
        " thesis veto observed.…",
        "wait_seconds": 1800,
        "watcher": {
            "prompt": f"Wake on a XYZ halt. {_CITE}",
            "symbols": ["XYZ"],
            "baseline": f"{_CITE_2} XYZ last 100.00.",
        },
    }
    clean = {
        "summary": "…Neither is a standing short. Verified Wednesday's exchange restricti…",
        "next_cycle_plan": "…No verified XYZ sourcing/cash effect; HOLD. No new ABC thesis veto"
        " observed.…",
        "wait_seconds": 1800,
        "watcher": {
            "prompt": "Wake on a XYZ halt.",
            "symbols": ["XYZ"],
            "baseline": "XYZ last 100.00.",
        },
    }
    note = {"key": "thesis", "content": f"Sourced. {_CITE}"}
    capture = OutputCapture()
    mcp = _RecordingMCP(output_capture=capture, output_model=CycleReport)
    runner = AgentRunner(
        provider=_ScriptedProvider(turns=[_tool_turn("save_note", note), submit_turn(report)]),
        mcp_client=mcp,  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="cycle",
        output_capture=capture,
    )
    result = await runner.run()

    assert result.success
    assert result.structured_output == CycleReport.model_validate(clean)
    assert "\ue200" not in result.output_text
    assert mcp.calls == [("save_note", note), ("submit_output", {"output": clean})]
    replayed = [b.input for m in runner.messages for b in m.content if isinstance(b, ToolUseBlock)]
    assert replayed == [note, {"output": report}]


# ── Resilience: tool_use must always have paired tool_result ────────────────


@pytest.mark.asyncio
async def test_runner_synthesizes_error_result_when_dispatch_raises(tmp_path: Path) -> None:
    """If a tool dispatch raises, the runner must still emit a paired
    ToolResultBlock so the next turn's input is well-formed (a provider rejects
    a tool call left without its result)."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock

    capture = OutputCapture()

    class _RaisingMCP:
        def list_descriptors(self) -> list[Any]:
            return []

        def is_concurrency_safe(self, name: str) -> bool:
            return True  # routes through the parallel branch

        async def call_tool(self, name: str, args: dict[str, Any], **kw: Any) -> Any:
            from printer.harnesses.custom.mcp_client import ToolResult

            if name == "submit_output":
                capture.value = _CycleResult.model_validate(args["output"])
                return ToolResult(text='{"ok": true}', is_error=False)
            raise RuntimeError("boom")

    args = json.dumps({"x": 1})
    turn1: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_a", name="some_tool"),
        ToolUseDeltaEvent(tool_id="tu_a", json_fragment=args),
        ToolUseStopEvent(tool_id="tu_a"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    final: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_b", name="submit_output"),
        ToolUseDeltaEvent(
            tool_id="tu_b",
            json_fragment=json.dumps({"output": {"summary": "ok", "next_step": "done"}}),
        ),
        ToolUseStopEvent(tool_id="tu_b"),
        UsageEvent(usage=Usage(input_tokens=20, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]

    provider = _ScriptedProvider(turns=[turn1, final])
    sink = _RecordingSink()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_RaisingMCP(),  # type: ignore[arg-type]
        sink=sink,
        workspace=tmp_path,
        system_prompt="",
        user_prompt="run",
        output_capture=capture,
    )
    result = await runner.run()

    # Recover and finish — error result for the first tool_use was synthesized.
    assert result.success, f"runner should recover, got {result.error}"
    # Inspect message history: every ToolUseBlock has a paired ToolResultBlock.
    used_ids = {b.id for m in runner.messages for b in m.content if isinstance(b, ToolUseBlock)}
    paired_ids = {
        b.tool_use_id for m in runner.messages for b in m.content if isinstance(b, ToolResultBlock)
    }
    assert used_ids <= paired_ids, f"unpaired tool_use ids: {used_ids - paired_ids}"


@pytest.mark.asyncio
async def test_runner_cancels_unanswered_tool_uses_on_provider_error(tmp_path: Path) -> None:
    """ProviderErrorEvent mid-turn — the partial assistant message contains a
    tool_use with no result; runner must inject a cancelled tool_result so
    a persisted+resumed session doesn't 400 next turn."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock

    args = json.dumps({"x": 1})
    poison_turn: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_x", name="some_tool"),
        ToolUseDeltaEvent(tool_id="tu_x", json_fragment=args),
        ToolUseStopEvent(tool_id="tu_x"),
        ProviderErrorEvent(kind="transient", message="connection dropped"),
    ]

    provider = _ScriptedProvider(turns=[poison_turn])
    sink = _RecordingSink()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=sink,
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
    )
    result = await runner.run()

    assert not result.success
    assert result.error_type == AgentErrorType.TRANSIENT
    used_ids = {b.id for m in runner.messages for b in m.content if isinstance(b, ToolUseBlock)}
    paired = [b for m in runner.messages for b in m.content if isinstance(b, ToolResultBlock)]
    assert used_ids == {b.tool_use_id for b in paired} == {"tu_x"}
    assert paired[0].content == (
        "Tool call cancelled — provider error (transient): connection dropped"
    )


@pytest.mark.asyncio
async def test_runner_captures_retry_after_hint(tmp_path: Path) -> None:
    """A rate-limit error's reset hint must reach RunnerResult — the orchestrator
    sleeps by it instead of the blind backoff ladder."""
    from printer.harnesses.custom.runner import AgentRunner

    turn: list[ProviderEvent] = [
        ProviderErrorEvent(kind="rate_limit", message="usage cap", retry_after_s=120.0),
    ]
    runner = AgentRunner(
        provider=_ScriptedProvider(turns=[turn]),
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="go",
    )
    result = await runner.run()

    assert not result.success
    assert result.error_type == "rate_limit"
    assert result.retry_after_s == 120.0


# ── Subagent tool-description manifests ─────────────────────────────────────


def test_subagent_registry_adds_no_builtins() -> None:
    """general-purpose is a registered spec like every other subagent — the
    registry adds nothing on its own, so no child can run on the parent's
    bearer."""
    from printer.harnesses.custom.subagent import SubagentRegistry

    assert len(SubagentRegistry.from_specs([])) == 0


def test_spawn_subagent_description_lists_available_subagents(tmp_path: Path) -> None:
    """The model needs to see WHAT each subagent does, not just bare names —
    the manifest lives in the tool description (Claude Code style)."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.subagent import SubagentEntry, SubagentRegistry

    registry = SubagentRegistry(
        [
            SubagentEntry(
                name="researcher",
                description="Deep web research with citations.",
                system_prompt="research",
                mcp_token="t",
            ),
        ]
    )
    runner = AgentRunner(
        provider=_ScriptedProvider(turns=[]),
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="x",
        subagents=registry,
    )
    tools = runner._build_tool_list()
    spawn = next(t for t in tools if t.name == "spawn_subagent")
    assert "Available subagents:" in spawn.description
    assert "researcher: Deep web research with citations." in spawn.description
    # Schema no longer constrains via enum — model picks freely from the description.
    assert "enum" not in json.dumps(spawn.input_schema)


# ── Background subagent task body ───────────────────────────────────────────


def _null_mcp_client(*args: Any, **kwargs: Any) -> Any:
    """Stands in for the MCPClient class inside the background task body."""
    from printer.harnesses.custom.mcp_client import MCPClient

    return MCPClient.null()


def _bg_test_runner(tmp_path: Path, provider: Any | None = None, **kwargs: Any) -> Any:
    from printer.harnesses.custom.runner import AgentRunner

    return AgentRunner(
        provider=provider if provider is not None else _ScriptedProvider(turns=[]),
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="",
        user_prompt="x",
        **kwargs,
    )


def _subagent_entry(token: str = "tok-child") -> Any:
    from printer.harnesses.custom.subagent import SubagentEntry

    return SubagentEntry(name="researcher", description="d", system_prompt="s", mcp_token=token)


def _subagent_registry() -> Any:
    from printer.harnesses.custom.subagent import SubagentRegistry

    return SubagentRegistry([_subagent_entry()])


class _StubChild:
    def __init__(self, result: Any) -> None:
        self._result = result
        # A real runner's result carries its running tally, the same object.
        self.usage = result.usage
        self.messages: list[Any] = []

    async def run(self) -> Any:
        return self._result


@pytest.mark.asyncio
async def test_background_subagent_child_error_fails_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child run ending with RunnerResult.error must fail the background task —
    not resolve as completed with an empty result."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import RunnerResult, SubagentTaskError
    from printer.support.task_registry import TaskActivity

    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    runner = _bg_test_runner(tmp_path)
    failed = RunnerResult(
        structured_output=None, output_text="", error="connection reset", error_type="transient"
    )
    monkeypatch.setattr(runner, "_make_child_runner", lambda **kw: _StubChild(failed))

    entry = _subagent_entry()
    with pytest.raises(SubagentTaskError, match="transient: connection reset"):
        await runner._run_subagent_task(
            entry=entry,
            prompt="p",
            parent_id="tu_1",
            conversation_id="bg_test",
            activity=TaskActivity(),
        )


@pytest.mark.asyncio
async def test_background_subagent_empty_output_gets_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful child with no final text returns the explicit no-output
    marker, matching the foreground spawn path."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import RunnerResult
    from printer.support.task_registry import TaskActivity

    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    runner = _bg_test_runner(tmp_path)
    empty = RunnerResult(structured_output=None, output_text="")
    monkeypatch.setattr(runner, "_make_child_runner", lambda **kw: _StubChild(empty))

    out = await runner._run_subagent_task(
        entry=_subagent_entry(),
        prompt="p",
        parent_id="tu_1",
        conversation_id="bg_test",
        activity=TaskActivity(),
    )
    assert out.startswith("Subagent finished with no output.")
    assert 'conversation_id="bg_test"' in out


def test_make_child_runner_threads_session_scope(tmp_path: Path) -> None:
    """Child runners keep the parent's session scope (bg-task auth) while
    owning their background tasks under a fresh id."""
    from printer.harnesses.custom.subagent import SubagentRegistry

    runner = _bg_test_runner(tmp_path, subagents=SubagentRegistry([]), session_scope="sess-1")
    child = runner._make_child_runner(
        system_prompt="s", user_prompt="u", child_mcp=_FakeMCPClient(), activity=(), cache_key="ck"
    )
    assert child.session_scope == "sess-1"
    assert child.cache_key == "ck"
    assert child._task_owner != runner._task_owner


def test_runners_own_their_tasks_even_when_sharing_a_session(tmp_path: Path) -> None:
    a = _bg_test_runner(tmp_path, session_scope="sess-1")
    b = _bg_test_runner(tmp_path, session_scope="sess-1")
    assert a._task_owner != b._task_owner


@pytest.mark.asyncio
async def test_spawn_subagent_background_registers_session_scoped_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registered handle carries the runner's task owner and session scope."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import RunnerResult
    from printer.support.task_registry import BackgroundTaskRegistry

    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    reg = BackgroundTaskRegistry()
    runner = _bg_test_runner(
        tmp_path,
        subagents=_subagent_registry(),
        background_tasks=reg,
        session_scope="sess-1",
    )
    ok = RunnerResult(structured_output=None, output_text="report")
    monkeypatch.setattr(runner, "_make_child_runner", lambda **kw: _StubChild(ok))

    block = await runner._handle_spawn_subagent(
        ToolCall(
            id="tu_bg",
            name="spawn_subagent",
            input={
                "subagent_type": "researcher",
                "description": "find",
                "prompt": "p",
                "run_in_background": True,
            },
        ),
        None,
    )
    task_id = json.loads(block.content)["task_id"]
    handle = reg.get(task_id)
    assert handle is not None
    assert handle.owner_id == runner._task_owner
    assert handle.session_id == "sess-1"
    report = await handle.task
    assert report.startswith("report")
    assert f'conversation_id="{task_id}"' in report


# ── Tool scoping check ──────────────────────────────────────────────────────


def test_custom_only_tools_tagged() -> None:
    """All tools in AGENT_BUILTIN_TOOLS carry the custom_only tag."""
    from printer.mcp.auth import CUSTOM_ONLY_TAG, get_tool_spec
    from printer.mcp.tools.meta.agent_builtins import AGENT_BUILTIN_TOOLS

    for fn in AGENT_BUILTIN_TOOLS:
        spec = get_tool_spec(fn)
        assert CUSTOM_ONLY_TAG in spec.tags, (
            f"{fn.__name__} missing {CUSTOM_ONLY_TAG!r} tag — would leak into Claude/Codex sessions"
        )


# ── Workspace path escape ───────────────────────────────────────────────────


def test_agent_grep_rejects_dotdot_glob() -> None:
    from printer.mcp.tools.meta.agent_builtins import _reject_escape_glob

    with pytest.raises(ToolError):
        _reject_escape_glob("../**/*")
    with pytest.raises(ToolError):
        _reject_escape_glob("/etc/passwd")
    with pytest.raises(ToolError):
        _reject_escape_glob("subdir/../../../etc/passwd")


def test_agent_grep_accepts_normal_glob() -> None:
    from printer.mcp.tools.meta.agent_builtins import _reject_escape_glob

    # Should not raise.
    _reject_escape_glob("**/*.py")
    _reject_escape_glob("src/**/*.json")
    _reject_escape_glob("notes/foo.md")
    # Filenames starting with two dots are legal — only ../ is an escape.
    _reject_escape_glob("..eslintrc")
    _reject_escape_glob("subdir/..rc")


# ── tool_filter_auth tag-predicate scoping ──────────────────────────────────


def test_custom_only_tools_present_in_registration() -> None:
    """All AGENT_BUILTIN_TOOLS carry the custom_only tag — confirms the tag
    constant flows through. Live HTTP scoping is exercised at runtime via
    ``tool_filter_auth``'s tag predicates checking the session's harness type.
    """
    from printer.mcp.auth import CUSTOM_ONLY_TAG, get_tool_spec
    from printer.mcp.tools.meta.agent_builtins import AGENT_BUILTIN_TOOLS

    for fn in AGENT_BUILTIN_TOOLS:
        spec = get_tool_spec(fn)
        assert CUSTOM_ONLY_TAG in spec.tags, (
            f"{fn.__name__} lost custom_only tag — would leak into Claude/Codex sessions"
        )


def test_tag_session_filter_predicates() -> None:
    """Predicate semantics: harness.is_custom + session.unrestricted."""
    from printer.support.types import AgentHarnessType

    cc = AgentHarnessType.CLAUDE_AGENT_SDK
    dc = AgentHarnessType.CUSTOM_OPENAI

    assert cc.is_custom is False
    assert dc.is_custom is True


def test_unrestricted_only_tag_on_write_exec_tools() -> None:
    """bash, write_file, edit_file must carry the unrestricted_only tag so the
    list_tools filter hides them from RESTRICTED sessions. read_file, grep,
    glob must NOT carry it — they're read-only and safe in restricted mode.
    """
    from printer.mcp.auth import UNRESTRICTED_ONLY_TAG, get_tool_spec
    from printer.mcp.tools.meta.agent_builtins import (
        bash,
        edit_file,
        glob,
        grep,
        read_file,
        write_file,
    )

    for fn in (bash, write_file, edit_file):
        spec = get_tool_spec(fn)
        assert UNRESTRICTED_ONLY_TAG in spec.tags, (
            f"{fn.__name__} missing {UNRESTRICTED_ONLY_TAG!r} — visible in restricted"
        )

    for fn in (read_file, grep, glob):
        spec = get_tool_spec(fn)
        assert UNRESTRICTED_ONLY_TAG not in spec.tags, (
            f"{fn.__name__} should not be {UNRESTRICTED_ONLY_TAG!r} — it's read-only"
        )


def test_scripted_only_tag_filters_non_scripted_harnesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agent (SCRIPTED_ONLY_TAG) is unreachable from non-SCRIPTED sessions.
    Privilege boundary — without it, LLM agents could spawn arbitrary CustomHarness sub-agents.
    """

    from printer.config import RiskLimits
    from printer.mcp.auth import SCRIPTED_ONLY_TAG, passes_tag_predicates
    from printer.mcp.run_context import AgentRunContext
    from printer.support.types import AgentHarnessType, AgentRole, MarketType

    def _session(harness: AgentHarnessType) -> AgentRunContext:
        return AgentRunContext(
            cycle_id="c",
            session_id="s",
            strategy_name="t",
            read_only=False,
            risk_overrides=RiskLimits(),
            unrestricted=False,
            capital_allocation=Decimal("1000"),
            harness=harness,
            model="m",
            effort="medium",
            market_types=frozenset({MarketType.PREDICTION}),
            role=AgentRole.AGENT,
            strategy_tools=StrategyToolFilters(),
        )

    tags = frozenset({SCRIPTED_ONLY_TAG})
    for bt in AgentHarnessType:
        expected = bt == AgentHarnessType.SCRIPTED
        assert passes_tag_predicates(_session(bt), tags) is expected, (
            f"SCRIPTED_ONLY_TAG predicate wrong for {bt}: expected {expected}"
        )


def test_get_running_memory_hidden_for_main_and_light_dream() -> None:
    from printer.mcp.auth import get_tool_spec
    from printer.mcp.tools.notes import get_running_memory
    from printer.support.types import AgentRole

    spec = get_tool_spec(get_running_memory)
    assert AgentRole.AGENT in spec.hidden_for_roles
    assert AgentRole.LIGHT_DREAMER in spec.hidden_for_roles
    for r in (AgentRole.DREAMER, AgentRole.DREAMER_SCREEN, AgentRole.OPS_MONITOR):
        assert r not in spec.hidden_for_roles


def test_hidden_for_role_predicate_logic() -> None:
    from printer.mcp.auth import _hidden_for_role_predicate
    from printer.support.types import AgentRole

    for role in AgentRole:
        pred = _hidden_for_role_predicate(role)
        assert pred(SimpleNamespace(role=role)) is False, f"should hide for {role}"  # type: ignore[arg-type]
        for other in AgentRole:
            if other is not role:
                assert pred(SimpleNamespace(role=other)) is True  # type: ignore[arg-type]


# ── ResultStorage ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_result_storage_small_passes_through(tmp_path: Path) -> None:
    rs = ResultStorage(workspace=tmp_path)
    out = await rs.maybe_persist(tool_use_id="t1", tool_name="x", full_text="hello")
    assert out == "hello"


@pytest.mark.asyncio
async def test_result_storage_threshold_persists(tmp_path: Path) -> None:
    from printer.harnesses.custom.result_storage import PREVIEW_CHARS

    rs = ResultStorage(workspace=tmp_path, threshold_chars=PREVIEW_CHARS + 100)
    payload = "x" * (PREVIEW_CHARS + 500)
    out = await rs.maybe_persist(tool_use_id="big", tool_name="t", full_text=payload)
    assert "<persisted-output" in out
    assert (tmp_path / "tool-results" / "big.txt").read_text() == payload


@pytest.mark.asyncio
async def test_result_storage_aggregate_budget_forces_placeholder(tmp_path: Path) -> None:
    from printer.harnesses.custom.result_storage import PREVIEW_CHARS

    size = PREVIEW_CHARS + 500
    rs = ResultStorage(
        workspace=tmp_path,
        threshold_chars=size + 1000,
        aggregate_budget_chars=size + (size // 2),
    )
    # First fits; second would push us past the aggregate budget.
    a = await rs.maybe_persist(tool_use_id="a", tool_name="t", full_text="a" * size)
    b = await rs.maybe_persist(tool_use_id="b", tool_name="t", full_text="b" * size)
    assert a == "a" * size
    assert "<persisted-output" in b


@pytest.mark.asyncio
async def test_result_storage_reset_turn_clears_counter(tmp_path: Path) -> None:
    from printer.harnesses.custom.result_storage import PREVIEW_CHARS

    size = PREVIEW_CHARS + 500
    rs = ResultStorage(
        workspace=tmp_path,
        threshold_chars=size + 1000,
        aggregate_budget_chars=size + (size // 2),
    )
    await rs.maybe_persist(tool_use_id="a", tool_name="t", full_text="a" * size)
    rs.reset_turn()
    out = await rs.maybe_persist(tool_use_id="b", tool_name="t", full_text="b" * size)
    assert out == "b" * size


@pytest.mark.asyncio
async def test_result_storage_sub_preview_result_inlined_even_over_budget(
    tmp_path: Path,
) -> None:
    """A sub-PREVIEW_CHARS result inlines even if the aggregate budget is blown."""
    from printer.harnesses.custom.result_storage import PREVIEW_CHARS

    rs = ResultStorage(workspace=tmp_path, threshold_chars=50_000, aggregate_budget_chars=100)
    # Exhaust the aggregate budget with a result that's larger than the preview
    # so it actually triggers persistence on its own.
    big = await rs.maybe_persist(
        tool_use_id="big", tool_name="t", full_text="x" * (PREVIEW_CHARS + 500)
    )
    assert "<persisted-output" in big
    # Now a tiny result lands. Without the early-return it would be persisted
    # solely because the budget is exhausted — but the placeholder would just
    # wrap the full text. Confirm it's inlined and no file is written for it.
    tiny = "hello world"
    out = await rs.maybe_persist(tool_use_id="tiny", tool_name="t", full_text=tiny)
    assert out == tiny
    assert not (tmp_path / "tool-results" / "tiny.txt").exists()


# ── Image content in tool results ───────────────────────────────────────────


def test_extract_chunks_preserves_image() -> None:
    from mcp.types import ImageContent, TextContent

    from printer.harnesses.custom.mcp_client import _extract_chunks
    from printer.harnesses.custom.types import ImageChunk, TextChunk

    blocks = [
        TextContent(type="text", text="captured"),
        ImageContent(type="image", mime_type="image/png", data="ZmFrZQ=="),
    ]
    chunks = _extract_chunks(blocks)
    assert chunks == [
        TextChunk(text="captured"),
        ImageChunk(media_type="image/png", data="ZmFrZQ=="),
    ]


def test_extract_chunks_drops_oversized_image() -> None:
    from mcp.types import ImageContent

    from printer.harnesses.custom.mcp_client import MAX_IMAGE_BYTES, _extract_chunks
    from printer.harnesses.custom.types import TextChunk

    oversize_b64 = "A" * ((MAX_IMAGE_BYTES + 100) * 4 // 3)
    [chunk] = _extract_chunks(
        [ImageContent(type="image", mime_type="image/png", data=oversize_b64)]
    )
    assert isinstance(chunk, TextChunk)
    assert "exceeds" in chunk.text


def test_partition_runs_two_spawn_subagent_calls_in_one_parallel_batch() -> None:
    from printer.harnesses.custom.runner import _SYNTHETIC_BY_NAME
    from printer.harnesses.custom.synthetics import SPAWN_SUBAGENT_TOOL
    from printer.harnesses.custom.tool_dispatch import partition

    def safe(name: str) -> bool:
        synth = _SYNTHETIC_BY_NAME.get(name)
        return bool(synth and synth.concurrency_safe)

    batches = partition(
        [
            ToolCall(id="t1", name=SPAWN_SUBAGENT_TOOL, input={"prompt": "x"}),
            ToolCall(id="t2", name=SPAWN_SUBAGENT_TOOL, input={"prompt": "y"}),
        ],
        safe,
    )
    assert len(batches) == 1
    assert batches[0].parallel is True
    assert [c.id for c in batches[0].calls] == ["t1", "t2"]


# ── Tool-less role runs: empty McpConfig (e.g. the watcher optimizer) ─────────


@pytest.mark.asyncio
async def test_null_mcp_client_exposes_no_tools() -> None:
    """A null client connects without a server and lists zero tools."""
    from printer.harnesses.custom.mcp_client import MCPClient

    async with MCPClient.null() as mcp:
        assert mcp.list_descriptors() == []


@pytest.mark.asyncio
async def test_custom_harness_runs_with_empty_mcp_config(tmp_path: Path) -> None:
    """Raw-text role runs (e.g. a scripted run_agent with no schema) hand the
    custom harness an empty McpConfig and no output model — the agent ends on a
    natural-stop final message, returned as the output. Previously an empty
    config failed with 'McpConfig has no trading server'."""
    from printer.harnesses.custom.harness import CustomHarness
    from printer.mcp.run_context import McpConfig

    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="the answer is 42"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]

    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-5.4", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider = _ScriptedProvider(turns=[turn1])  # no network

    result = await harness.run(
        prompt="what is the answer",
        mcp_config=McpConfig.empty(),
        session_id="raw-text-test",
        output=_RecordingSink(),  # type: ignore[arg-type]
        output_model=None,
        workspace=tmp_path,
        timeout=10,
        spawn=UNCONFINED,
    )

    assert result.exited_clean
    assert not result.error
    assert result.structured_output is None
    assert result.output == "the answer is 42"


@pytest.mark.asyncio
async def test_run_reports_dispatched_tool_calls(tmp_path: Path) -> None:
    """Every dispatched call counts toward ``tool_uses``, failed ones included —
    the orchestrator reads 0 as a run that never acted."""
    from printer.harnesses.custom.harness import CustomHarness
    from printer.mcp.run_context import McpConfig

    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-5.4", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider = _ScriptedProvider(  # no network
        turns=[_calls_turn("get_quote", "get_bars"), _text_turn("done")]
    )

    result = await harness.run(
        prompt="check SPY",
        mcp_config=McpConfig.empty(),
        session_id="tool-uses-test",
        output=_RecordingSink(),  # type: ignore[arg-type]
        output_model=None,
        workspace=tmp_path,
        timeout=10,
        spawn=UNCONFINED,
    )

    assert result.exited_clean
    assert result.tool_uses == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_model", "with_slot"),
    [
        pytest.param(_CycleResult, False, id="model-no-slot"),
        pytest.param(None, True, id="slot-no-model"),
    ],
)
async def test_run_refuses_a_half_wired_output_slot(
    tmp_path: Path, output_model: type[BaseModel] | None, with_slot: bool
) -> None:
    """An output model and its capture slot come together: either alone is a wiring
    bug, which the harness reports as a failed run like any other it raises."""
    from printer.harnesses.custom.harness import CustomHarness
    from printer.mcp.run_context import McpConfig

    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-5.4", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider = _ScriptedProvider(turns=[_text_turn("done")])  # no network

    result = await harness.run(
        prompt="p",
        mcp_config=McpConfig.empty(),
        session_id="half-wired-test",
        output=_RecordingSink(),  # type: ignore[arg-type]
        output_model=output_model,
        output_capture=OutputCapture() if with_slot else None,
        workspace=tmp_path,
        timeout=10,
        spawn=UNCONFINED,
    )

    assert not result.exited_clean
    assert result.error_type == "runner"
    assert "output_model and output_capture come together" in result.error


# ── Mid-stream drop recovery (StreamResetEvent) ──────────────────────────────


@pytest.mark.asyncio
async def test_runner_discards_partial_on_stream_reset(tmp_path: Path) -> None:
    """A mid-stream drop surfaces as StreamResetEvent; the runner discards the
    partial assistant content and consumes the re-requested turn cleanly, with
    no duplicated output. Mirrors the codex CLI's full-turn retry."""
    from printer.harnesses.custom.runner import AgentRunner

    structured_args = json.dumps({"output": {"summary": "final", "next_step": "go"}})
    # One provider turn: partial text → reset → the real submit_output call.
    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="PARTIAL_GARBAGE_discard_me"),
        StreamResetEvent(),
        ToolUseStartEvent(tool_id="tu_1", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_1", json_fragment=structured_args),
        ToolUseStopEvent(tool_id="tu_1"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]

    provider = _ScriptedProvider(turns=[turn1])
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="sys",
        user_prompt="hi",
        output_capture=capture,
    )
    result = await runner.run()

    assert result.success
    assert isinstance(result.structured_output, _CycleResult)
    assert result.structured_output.summary == "final"
    # The discarded partial text must not survive into conversation history.
    history = "".join(
        b.text for m in runner.messages for b in m.content if isinstance(b, TextBlock)
    )
    assert "PARTIAL_GARBAGE" not in history


# ── Per-event stall timeout ──────────────────────────────────────────────────


@dataclass
class _StallingProvider(_ScriptedProvider):
    """Emits a complete tool_use block, then goes silent forever."""

    async def stream(
        self,
        *,
        template: RequestTemplate,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        yield TextStartEvent()
        yield TextDeltaEvent(delta="working on it")
        yield TextStopEvent()
        yield ToolUseStartEvent(tool_id="tu_stall", name="any_tool")
        yield ToolUseDeltaEvent(tool_id="tu_stall", json_fragment="{}")
        yield ToolUseStopEvent(tool_id="tu_stall")
        await asyncio.sleep(3600)


@pytest.mark.asyncio
async def test_runner_stall_timeout_fails_and_pairs_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stream that stops yielding events (SSE keep-alives defeat the socket
    read timeout) hits the per-event stall deadline: the run fails with
    error_type='stall' and any in-flight tool_use gets a cancelled result so
    the conversation stays resumable."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.types import ToolResultBlock as AToolResultBlock

    monkeypatch.setattr(runner_module, "STALL_TIMEOUT", 0.05)

    capture = OutputCapture()
    runner = AgentRunner(
        provider=_StallingProvider(),
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="sys",
        user_prompt="hi",
        output_capture=capture,
    )
    result = await runner.run()

    assert not result.success
    assert result.error_type == "stall"
    assert "stalled" in (result.error or "")
    # The orphan tool_use got a paired cancelled tool_result.
    paired = [
        b
        for m in runner.messages
        for b in m.content
        if isinstance(b, AToolResultBlock) and b.tool_use_id == "tu_stall"
    ]
    assert len(paired) == 1
    assert paired[0].is_error


@dataclass
class _SlowDripProvider(_ScriptedProvider):
    """Yields each scripted event after a fixed delay — slower than nothing,
    but each event arrives within the stall deadline."""

    delay: float = 0.0

    async def stream(
        self,
        *,
        template: RequestTemplate,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        events = self.turns[self._turn_idx]
        self._turn_idx += 1
        for ev in events:
            await asyncio.sleep(self.delay)
            yield ev


@pytest.mark.asyncio
async def test_runner_stall_deadline_reschedules_per_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stall deadline is per-event, not per-turn: a slow but live stream
    whose total duration exceeds STALL_TIMEOUT still completes."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import AgentRunner

    monkeypatch.setattr(runner_module, "STALL_TIMEOUT", 0.5)

    structured_args = json.dumps({"output": {"summary": "done", "next_step": "sleep"}})
    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        *(TextDeltaEvent(delta=c) for c in "abc" * 11),
        TextStopEvent(),
        ToolUseStartEvent(tool_id="tu_1", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_1", json_fragment=structured_args),
        ToolUseStopEvent(tool_id="tu_1"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    # 40 events x 0.02s = 0.8s total, past the 0.5s deadline if it were fixed. The
    # 25x per-event margin keeps a loaded xdist run (14 workers) from stretching one
    # gap past the deadline — 0.04s gaps against 0.1s did, about once per full run.
    provider = _SlowDripProvider(turns=[turn1], delay=0.02)
    capture = OutputCapture()
    runner = AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt="sys",
        user_prompt="hi",
        output_capture=capture,
    )
    result = await runner.run()

    assert result.success
    assert isinstance(result.structured_output, _CycleResult)
    assert result.structured_output.summary == "done"


# ── Native notice carrier (RunNotices drain) ─────────────────────────────────

_PAST_DEADLINE = datetime.now(UTC) - timedelta(seconds=5)


def _notice_board(soft_deadline: Any = _PAST_DEADLINE) -> Any:
    """A cycle-shaped RunNotices board: deadline armed for the stream
    interrupt. ADVISOR role keeps marker noise out of these tests."""
    from printer.support.types import AgentRole
    from tests.helpers import make_notice_board

    board = make_notice_board(role=AgentRole.ADVISOR, soft_deadline=soft_deadline)
    board.arm_stream_interrupt = True
    return board


def _budget_board() -> Any:
    """A board with (only) a budget-stage notice due — deterministic boundary
    drains without the deadline's pre-stream fire."""
    from printer.mcp.run_context import ToolBudget
    from printer.support.types import AgentRole
    from tests.helpers import make_notice_board

    return make_notice_board(role=AgentRole.ADVISOR, tool_budget=ToolBudget(call_limit=10, calls=6))


def _notice_runner(
    tmp_path: Path,
    *,
    provider: Any,
    board: Any,
    sink: Any = None,
    capture: Any = None,
) -> Any:
    """An AgentRunner wired for the notice tests — submit mode unless capture is None."""
    from printer.harnesses.custom.runner import AgentRunner

    return AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(
            output_capture=capture, output_model=_CycleResult if capture else None
        ),  # type: ignore[arg-type]
        sink=sink if sink is not None else _RecordingSink(),
        workspace=tmp_path,
        system_prompt="sys",
        user_prompt="hi",
        output_capture=capture,
        notices=board,
    )


def _user_texts(runner: Any) -> list[str]:
    return [
        b.text
        for m in runner.messages
        if m.role == "user"
        for b in m.content
        if isinstance(b, TextBlock)
    ]


def _submit_turn() -> list[ProviderEvent]:
    structured_args = json.dumps({"output": {"summary": "done", "next_step": "sleep"}})
    return [
        ToolUseStartEvent(tool_id="tu_submit", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_submit", json_fragment=structured_args),
        ToolUseStopEvent(tool_id="tu_submit"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]


@pytest.mark.asyncio
async def test_runner_injects_due_notice_after_tool_turn(tmp_path: Path) -> None:
    """A due notice rides the outgoing user message after a tool turn — the
    conversation carrier — and is persisted as a NoticeEvent."""
    turn1: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_1", name="get_quote"),
        ToolUseDeltaEvent(tool_id="tu_1", json_fragment="{}"),
        ToolUseStopEvent(tool_id="tu_1"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    board = _budget_board()
    sink = _RecordingSink()
    runner = _notice_runner(
        tmp_path,
        provider=_ScriptedProvider(turns=[turn1, _submit_turn()]),
        board=board,
        sink=sink,
        capture=OutputCapture(),
    )
    result = await runner.run()

    assert result.success
    assert board.budget_notice_level > 0
    assert any("<research_capacity>" in t for t in _user_texts(runner))
    assert any(e.event_type == "notice" for e in sink.events)


@pytest.mark.asyncio
@pytest.mark.parametrize(("calls", "readout"), [(10, ""), (70, " · 30 tool calls left")])
async def test_runner_injects_the_acting_status_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: int, readout: str
) -> None:
    """The conversation carrier drains the same policy as tool results: an
    acting run hears the clock alone until a limit is 60% used."""
    import re

    from printer.mcp.notices import _clock_text
    from printer.mcp.run_context import ToolBudget
    from printer.support.types import AgentRole
    from tests.helpers import frozen_datetime, make_notice_board

    now = datetime.now(UTC)
    monkeypatch.setattr("printer.harnesses.custom.runner.datetime", frozen_datetime(now))
    board = make_notice_board(
        role=AgentRole.AGENT,
        soft_deadline=now + timedelta(minutes=30),
        tool_budget=ToolBudget(call_limit=100, calls=calls),
    )
    board.due(now)  # a crossed 60% stage is heard first, with the count
    board.last_status_at = now - timedelta(seconds=200)
    runner = _notice_runner(
        tmp_path,
        provider=_ScriptedProvider(turns=[_tool_turn("get_quote", {}), _submit_turn()]),
        board=board,
        capture=OutputCapture(),
    )
    assert (await runner.run()).success

    [status] = re.findall(r"<run_status>(.*?)</run_status>", "\n".join(_user_texts(runner)))
    assert status == _clock_text(now) + readout


@pytest.mark.asyncio
async def test_runner_injects_due_notice_on_submit_continuation(tmp_path: Path) -> None:
    """A tool-less turn (missing submit) still delivers the notice — appended
    to the continuation prompt. This is the path a tool-result carrier can
    never reach."""
    empty_turn: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="thinking out loud"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=2)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]
    board = _budget_board()
    runner = _notice_runner(
        tmp_path,
        provider=_ScriptedProvider(turns=[empty_turn, _submit_turn()]),
        board=board,
        capture=OutputCapture(),
    )
    result = await runner.run()

    assert result.success
    assert board.budget_notice_level > 0
    continuation = next(t for t in _user_texts(runner) if "submit_output" in t)
    assert "<research_capacity>" in continuation


@pytest.mark.asyncio
async def test_runner_never_drains_when_run_ends(tmp_path: Path) -> None:
    """A run that ends this turn must not consume (or emit) a notice."""
    board = _budget_board()
    sink = _RecordingSink()
    runner = _notice_runner(
        tmp_path,
        provider=_ScriptedProvider(turns=[_submit_turn()]),
        board=board,
        sink=sink,
        capture=OutputCapture(),
    )
    result = await runner.run()

    assert result.success
    assert board.budget_notice_level == 0  # gate untouched
    assert not any(e.event_type == "notice" for e in sink.events)


@pytest.mark.asyncio
async def test_custom_harness_takes_notice_ownership(tmp_path: Path) -> None:
    """CustomHarness flips native_delivery on attach, telling the middleware
    to stop stamping this bearer's tool results."""
    from printer.harnesses.custom.harness import CustomHarness
    from printer.mcp.run_context import McpConfig

    turn1: list[ProviderEvent] = [
        TextStartEvent(),
        TextDeltaEvent(delta="done"),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]
    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-5.4", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider = _ScriptedProvider(turns=[turn1])  # no network

    board = _notice_board(datetime.now(UTC) + timedelta(hours=1))
    result = await harness.run(
        prompt="hi",
        mcp_config=McpConfig.empty(),
        session_id="notice-ownership-test",
        output=_RecordingSink(),  # type: ignore[arg-type]
        output_model=None,
        workspace=tmp_path,
        timeout=10,
        notices=board,
        spawn=UNCONFINED,
    )

    assert result.exited_clean
    assert board.native_delivery
    # Natural stop on the first turn — nothing was due to drain.
    assert not board.deadline_delivered


# ── Soft-deadline stream interrupt ───────────────────────────────────────────


@dataclass
class _EndlessStreamProvider(_ScriptedProvider):
    """Streams text deltas forever on the first call; scripted turns after.

    ``closed_streams`` counts generator finalizations — the interrupt path must
    close the abandoned stream explicitly, not leave it to GC.
    """

    stream_calls: int = 0
    closed_streams: int = 0

    async def stream(
        self,
        *,
        template: RequestTemplate,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        self.stream_calls += 1
        if self.stream_calls == 1:
            try:
                while True:
                    yield TextDeltaEvent(delta="pondering position sizing ")
                    await asyncio.sleep(0.01)
            finally:
                self.closed_streams += 1
        else:
            async for ev in super().stream(template=template, messages=messages):
                yield ev


@pytest.mark.asyncio
async def test_deadline_interrupts_mid_stream_and_injects_notice(tmp_path: Path) -> None:
    """A generation streak riding past the soft deadline is interrupted once:
    the partial turn is discarded, the wrap-up notice lands as a user turn,
    and the run continues to submit with the full remaining lead."""
    board = _notice_board(datetime.now(UTC) + timedelta(seconds=0.3))

    provider = _EndlessStreamProvider(turns=[_submit_turn()])
    sink = _RecordingSink()
    runner = _notice_runner(
        tmp_path, provider=provider, board=board, sink=sink, capture=OutputCapture()
    )
    result = await runner.run()

    assert result.success  # the run recovered and submitted
    assert board.deadline_delivered
    assert provider.closed_streams == 1  # abandoned generator explicitly closed
    assert any("<time_remaining>" in t for t in _user_texts(runner))
    assert any(e.event_type == "notice" for e in sink.events)
    # Partial turn discarded StreamResetEvent-style: the notice user message
    # directly follows the prompt, with no partial assistant between them.
    roles = [m.role for m in runner.messages[:2]]
    assert roles == ["user", "user"]


@pytest.mark.asyncio
async def test_stall_with_far_deadline_still_classified_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine stall under an armed-but-distant deadline cap must remain a
    stall error, not a deadline interrupt."""
    from printer.harnesses.custom import runner as runner_module

    monkeypatch.setattr(runner_module, "STALL_TIMEOUT", 0.05)

    board = _notice_board(datetime.now(UTC) + timedelta(hours=1))

    runner = _notice_runner(
        tmp_path, provider=_StallingProvider(), board=board, capture=OutputCapture()
    )
    result = await runner.run()

    assert result.error_type == "stall"
    assert not board.deadline_delivered


@pytest.mark.asyncio
async def test_deadline_fire_classified_by_scope_not_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline/stall split must read which expiry the scope was armed
    with, never the loop clock. Under uvloop (uvicorn's default loop, so every
    prod run) ``loop.time()`` is millisecond-granular and ``call_at`` rounds
    to whole milliseconds, so a deadline timer fires while the clock still
    reads short of the float deadline — a clock re-read there filed a cycle
    as a 900s stall and destroyed its report.

    Modeled with uvloop's ``call_at`` rounding over a frozen clock: a cap
    0.4ms out schedules as an immediate callback the clock never catches up
    to, so only scope-based classification can take the deadline branch."""
    loop = asyncio.get_running_loop()
    frozen = loop.time()
    real_call_at = loop.call_at

    def uvloop_call_at(when: float, callback: Any, *args: Any, **kwargs: Any) -> Any:
        delay_ms = round((when - frozen) * 1000)
        if delay_ms == 0:
            return loop.call_soon(callback, *args, **kwargs)
        return real_call_at(frozen + delay_ms / 1000, callback, *args, **kwargs)

    monkeypatch.setattr(loop, "time", lambda: frozen)
    monkeypatch.setattr(loop, "call_at", uvloop_call_at)

    board = _notice_board()  # wrap-up notice due once the interrupt lands
    provider = _EndlessStreamProvider(turns=[_submit_turn()])
    runner = _notice_runner(tmp_path, provider=provider, board=board, capture=OutputCapture())
    real_cap_at = runner._deadline_cap_at
    monkeypatch.setattr(
        runner,
        "_deadline_cap_at",
        lambda: None if real_cap_at() is None else frozen + 0.0004,
    )
    result = await runner.run()

    assert result.error_type != "stall"
    assert result.success  # interrupted, informed, and submitted
    assert board.deadline_delivered
    assert provider.closed_streams == 1
    assert any("<time_remaining>" in t for t in _user_texts(runner))


@pytest.mark.asyncio
async def test_deadline_cap_arms_once_and_respects_delivery(tmp_path: Path) -> None:
    """The interrupt cap arms only while the shot is unspent and the notice
    undelivered — an informed or already-interrupted run streams uncapped."""
    board = _notice_board(datetime.now(UTC) + timedelta(hours=1))
    runner = _notice_runner(tmp_path, provider=_ScriptedProvider(turns=[]), board=board)
    assert runner._deadline_cap_at() is not None

    board.last_deadline_notice_at = datetime.now(UTC)  # delivered at a boundary
    assert runner._deadline_cap_at() is None

    board.last_deadline_notice_at = None
    runner._deadline_interrupted = True  # shot spent
    assert runner._deadline_cap_at() is None

    runner._deadline_interrupted = False
    board.closed = True  # run deregistered
    assert runner._deadline_cap_at() is None

    board.closed = False
    board.soft_deadline = None
    assert runner._deadline_cap_at() is None


@pytest.mark.asyncio
async def test_deadline_already_past_fires_before_streaming(tmp_path: Path) -> None:
    """A deadline that passed before the turn starts (e.g. during a long
    compaction) fires the interrupt without building/issuing a provider
    request that would only be discarded."""
    provider = _ScriptedProvider(turns=[_submit_turn()])
    board = _notice_board()  # deadline already past at run start
    sink = _RecordingSink()
    runner = _notice_runner(
        tmp_path, provider=provider, board=board, sink=sink, capture=OutputCapture()
    )
    result = await runner.run()

    assert result.success
    assert board.deadline_delivered
    # Exactly one stream consumed: turn 1 was the no-request interrupt.
    assert provider._turn_idx == 1
    # The notice is the run's first continuing user message, before any stream.
    assert any("<time_remaining>" in t for t in _user_texts(runner))
    assert any(e.event_type == "notice" for e in sink.events)


@pytest.mark.asyncio
async def test_deadline_fire_dispatches_completed_tool_calls(tmp_path: Path) -> None:
    """A turn that already streamed a complete submit_output when the deadline
    fires is mid-delivery, not a runaway — the interrupt must dispatch it, not
    discard it (discarding forces a redo that can't fit a short budget)."""
    structured_args = json.dumps({"output": {"summary": "done", "next_step": "sleep"}})

    @dataclass
    class _SubmitThenHangProvider(_ScriptedProvider):
        async def stream(
            self,
            *,
            template: RequestTemplate,
            messages: list[Message],
        ) -> AsyncGenerator[ProviderEvent]:
            self._turn_idx += 1
            yield ToolUseStartEvent(tool_id="tu_submit", name="submit_output")
            yield ToolUseDeltaEvent(tool_id="tu_submit", json_fragment=structured_args)
            yield ToolUseStopEvent(tool_id="tu_submit")
            await asyncio.sleep(3600)  # deadline fires while the stream idles

    board = _notice_board(datetime.now(UTC) + timedelta(seconds=0.3))
    capture = OutputCapture()
    runner = _notice_runner(
        tmp_path, provider=_SubmitThenHangProvider(), board=board, capture=capture
    )
    result = await runner.run()

    assert result.success
    assert result.structured_output is not None  # the deliverable survived
    assert capture.value is not None


@pytest.mark.asyncio
async def test_unarmed_board_never_interrupts(tmp_path: Path) -> None:
    """Role-run boards don't opt into the stream interrupt — their single turn
    is usually the deliverable. Boundary delivery still works; the cap never
    arms."""
    from printer.support.types import AgentRole
    from tests.helpers import make_notice_board

    board = make_notice_board(role=AgentRole.ADVISOR, soft_deadline=_PAST_DEADLINE)
    assert not board.arm_stream_interrupt
    runner = _notice_runner(
        tmp_path, provider=_ScriptedProvider(turns=[_submit_turn()]), board=board
    )
    assert runner._deadline_cap_at() is None


# ── message_subagent (continued subagent conversations) ──────────────────────


def _text_turn(text: str) -> list[ProviderEvent]:
    return [
        TextStartEvent(),
        TextDeltaEvent(delta=text),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=5, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]


def _msg_call(
    conversation_id: str, message: str = "and the source?", *, run_in_background: bool = False
) -> ToolCall:
    # The key is optional to the model, so a foreground call leaves it out.
    call_input: dict[str, Any] = {"conversation_id": conversation_id, "message": message}
    if run_in_background:
        call_input["run_in_background"] = True
    return ToolCall(id="tu_msg", name="message_subagent", input=call_input)


def _conv_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Any = None, **kwargs: Any
) -> Any:
    """Conversation-test preamble: null child MCP clients + a scripted provider."""
    from printer.harnesses.custom import runner as runner_module

    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    return _bg_test_runner(tmp_path, provider=provider, subagents=_subagent_registry(), **kwargs)


@pytest.mark.asyncio
async def test_a_follow_up_keeps_its_conversations_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up continues the same conversation, so its id stays the cache key
    (the whole prior history stays cached); a fresh spawn gets a key of its own."""
    provider = _ScriptedProvider(turns=[_text_turn("one"), _text_turn("two"), _text_turn("x")])
    runner = _conv_runner(tmp_path, monkeypatch, provider)
    spawn = {**_spawn_input(_subagent_entry().name), "run_in_background": False}
    block = await runner._handle_spawn_subagent(
        ToolCall(id="tu_spawn", name="spawn_subagent", input=spawn), None
    )
    [conversation_id] = runner._subagent_conversations
    assert conversation_id in block.content
    await runner._handle_message_subagent(_msg_call(conversation_id), None)
    await runner._handle_spawn_subagent(
        ToolCall(id="tu_other", name="spawn_subagent", input=spawn), None
    )
    first, follow_up, other = provider.cache_keys
    assert first == follow_up == conversation_id
    assert other not in (None, first)


async def test_a_message_phase_is_kept_on_its_text_block(tmp_path: Path) -> None:
    """The phase the API labels an assistant message with rides TextStopEvent onto
    the block, so later turns replay it."""
    provider = _ScriptedProvider(
        turns=[
            [
                TextStartEvent(),
                TextDeltaEvent(delta="done"),
                TextStopEvent(phase="final_answer"),
                UsageEvent(usage=Usage(input_tokens=1, output_tokens=1)),
                MessageStopEvent(stop_reason=StopReason.END_TURN),
            ]
        ]
    )
    runner = _bg_test_runner(tmp_path, provider=provider)
    await runner.run()
    [block] = runner.messages[-1].content
    assert block == TextBlock(text="done", phase="final_answer")


@pytest.mark.asyncio
async def test_continuation_carries_context_and_updates_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up seeds the child with its full prior history (a fact from
    run 1 is present in run 2's request) and the retained history advances."""
    provider = _ScriptedProvider(
        turns=[_text_turn("FACT: the answer is 42"), _text_turn("as I said, 42")]
    )
    runner = _conv_runner(tmp_path, monkeypatch, provider)

    # Seed a finished conversation via the production path.
    result, messages = await runner._run_child(
        entry=_subagent_entry(), user_prompt="find the answer", parent_id="tu_spawn", cache_key="ck"
    )
    assert result.success
    runner._retain_conversation("conv_abc123", _subagent_entry(), messages, "tu_spawn")

    block = await runner._handle_message_subagent(_msg_call("conv_abc123"), None)
    assert not block.is_error
    assert "as I said, 42" in block.content
    assert (
        '<subagent-conversation conversation_id="conv_abc123" follow-up="message_subagent" />'
        in block.content
    )

    # Run 2's request contained run 1's history (the fact block) + the follow-up.
    continuation_request = provider.stream_messages[-1]
    texts = [b.text for m in continuation_request for b in m.content if isinstance(b, TextBlock)]
    assert any("find the answer" in t for t in texts)
    assert any("and the source?" in t for t in texts)
    conv = runner._subagent_conversations["conv_abc123"]
    assert not conv.in_use
    # History advanced: now includes the follow-up exchange.
    assert len(conv.messages) > len(messages)


@pytest.mark.asyncio
async def test_foreground_spawn_registers_conversation_with_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _ScriptedProvider(turns=[_text_turn("report text")])
    runner = _conv_runner(tmp_path, monkeypatch, provider)

    spawn = ToolCall(
        id="tu_spawn1",
        name="spawn_subagent",
        input={"subagent_type": "researcher", "description": "find", "prompt": "go"},
    )
    block = await runner._handle_spawn_subagent(spawn, None)

    assert not block.is_error
    assert "report text" in block.content
    assert '<subagent-conversation conversation_id="conv_' in block.content
    (conv,) = runner._subagent_conversations.values()
    assert conv.parent_tool_use_id == "tu_spawn1"
    assert conv.entry.name == "researcher"


@pytest.mark.asyncio
async def test_unknown_conversation_errors(tmp_path: Path) -> None:
    runner = _bg_test_runner(tmp_path, subagents=_subagent_registry())
    block = await runner._handle_message_subagent(_msg_call("conv_nope"), None)
    assert block.is_error
    assert "Unknown conversation" in block.content
    assert "last only within your own run" in block.content


@pytest.mark.asyncio
async def test_busy_conversation_refuses_second_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent follow-ups to one conversation: one runs, one gets the
    busy error (the in_use guard is set synchronously before any await)."""
    # Slow drip: the first follow-up holds the in_use guard across awaits so
    # the second genuinely arrives mid-flight.
    provider = _SlowDripProvider(turns=[_text_turn("first reply")], delay=0.03)
    runner = _conv_runner(tmp_path, monkeypatch, provider)
    runner._retain_conversation("conv_busy", _subagent_entry(), [], "tu_spawn")

    a, b = await asyncio.gather(
        runner._handle_message_subagent(_msg_call("conv_busy", "one"), None),
        runner._handle_message_subagent(_msg_call("conv_busy", "two"), None),
    )
    results = sorted([a, b], key=lambda r: r.is_error)
    assert not results[0].is_error
    assert results[1].is_error and "busy" in results[1].content
    assert not runner._subagent_conversations["conv_busy"].in_use


@pytest.mark.asyncio
async def test_messaging_running_background_task_refuses_with_wait_hint(
    tmp_path: Path,
) -> None:
    from printer.support.task_registry import (
        BackgroundTaskRegistry,
        TaskHandle,
    )

    reg = BackgroundTaskRegistry()
    runner = _bg_test_runner(
        tmp_path, subagents=_subagent_registry(), background_tasks=reg, session_scope="sess-1"
    )
    task = asyncio.create_task(asyncio.sleep(3600))
    reg.register(
        TaskHandle(
            task_id="bg_running1",
            owner_id=runner._task_owner,
            session_id="sess-1",
            task=task,
            spawned_at=time.monotonic(),
            subagent_name="researcher",
        )
    )
    try:
        block = await runner._handle_message_subagent(_msg_call("bg_running1"), None)
        assert block.is_error
        assert "still running" in block.content
        assert "task_status(wait_seconds=N)" in block.content
    finally:
        task.cancel()


def test_message_subagent_gating_mirrors_spawn(tmp_path: Path) -> None:
    from printer.harnesses.custom.synthetics import build_message_subagent

    visible = _bg_test_runner(tmp_path, subagents=_subagent_registry())
    assert build_message_subagent(visible) is not None

    no_registry = _bg_test_runner(tmp_path)
    assert build_message_subagent(no_registry) is None

    at_depth = _bg_test_runner(tmp_path, subagents=_subagent_registry(), subagent_depth=2)
    assert build_message_subagent(at_depth) is None


def test_conversation_retention_evicts_lru(tmp_path: Path) -> None:
    from printer.harnesses.custom.runner import MAX_RETAINED_CONVERSATIONS

    runner = _bg_test_runner(tmp_path, subagents=_subagent_registry())
    for i in range(MAX_RETAINED_CONVERSATIONS + 1):
        runner._retain_conversation(f"conv_{i}", _subagent_entry(), [], "tu")
    assert len(runner._subagent_conversations) == MAX_RETAINED_CONVERSATIONS
    assert "conv_0" not in runner._subagent_conversations  # oldest evicted


@pytest.mark.asyncio
async def test_background_spawn_retains_conversation_keyed_by_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from printer.support.task_registry import BackgroundTaskRegistry

    provider = _ScriptedProvider(turns=[_text_turn("bg report")])
    reg = BackgroundTaskRegistry()
    runner = _conv_runner(tmp_path, monkeypatch, provider, background_tasks=reg)

    spawn = ToolCall(
        id="tu_bg",
        name="spawn_subagent",
        input={
            "subagent_type": "researcher",
            "description": "bg",
            "prompt": "go",
            "run_in_background": True,
        },
    )
    block = await runner._handle_spawn_subagent(spawn, None)
    task_id = json.loads(block.content)["task_id"]
    handle = reg.get(task_id)
    assert handle is not None
    report = await handle.task
    assert report.startswith("bg report")
    assert f'conversation_id="{task_id}"' in report
    conv = runner._subagent_conversations[task_id]
    assert conv.parent_tool_use_id == "tu_bg"  # nests under the original spawn


@pytest.mark.asyncio
async def test_killed_background_subagent_keeps_resumable_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killing a mid-flight subagent retains its history — the orphan tool_use
    paired with a cancelled result — so message_subagent can ask what it found.
    Its completed turns' usage folds into the parent."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.types import ToolResultBlock as AToolResultBlock
    from printer.support.task_registry import BackgroundTaskRegistry

    entered = asyncio.Event()
    hang = asyncio.Event()

    class _HangingMCP(_FakeMCPClient):
        async def __aenter__(self) -> _HangingMCP:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        async def call_tool(self, name: str, args: Any, **kw: Any) -> Any:
            entered.set()
            await hang.wait()

    tool_turn: list[ProviderEvent] = [
        ToolUseStartEvent(tool_id="tu_hang", name="get_stock_snapshot"),
        ToolUseDeltaEvent(tool_id="tu_hang", json_fragment="{}"),
        ToolUseStopEvent(tool_id="tu_hang"),
        UsageEvent(usage=Usage(input_tokens=5, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]
    provider = _ScriptedProvider(turns=[tool_turn])
    reg = BackgroundTaskRegistry()
    runner = _conv_runner(tmp_path, monkeypatch, provider, background_tasks=reg)
    monkeypatch.setattr(runner_module, "MCPClient", _HangingMCP)

    spawn = ToolCall(
        id="tu_kill_spawn",
        name="spawn_subagent",
        input={
            "subagent_type": "researcher",
            "description": "d",
            "prompt": "dig into X",
            "run_in_background": True,
        },
    )
    block = await runner._handle_spawn_subagent(spawn, None)
    task_id = json.loads(block.content)["task_id"]
    handle = reg.get(task_id)
    assert handle is not None
    await asyncio.wait_for(entered.wait(), timeout=5)
    handle.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await handle.task
    assert (runner.usage.input_tokens, runner.usage.output_tokens) == (5, 5)

    # History ends user-side with a cancelled result for the orphan tool_use.
    conv = runner._subagent_conversations[task_id]
    assert conv.messages[-1].role == "user"
    assert any(isinstance(b, AToolResultBlock) and b.is_error for b in conv.messages[-1].content)

    # The killed conversation accepts a follow-up and reports from its history.
    provider.turns.append(_text_turn("partial: found X"))
    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    follow = await runner._handle_message_subagent(
        _msg_call(task_id, "report what you found so far"), None
    )
    assert not follow.is_error
    assert "partial: found X" in follow.content


@pytest.mark.asyncio
async def test_continuation_reuses_child_bearer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.mcp_client import MCPClient as RealMCPClient

    seen_bearers: list[str] = []

    def _recording_client(*args: Any, **kwargs: Any) -> Any:
        seen_bearers.append(kwargs.get("bearer_token", ""))
        return RealMCPClient.null()

    monkeypatch.setattr(runner_module, "MCPClient", _recording_client)
    provider = _ScriptedProvider(turns=[_text_turn("ok")])
    runner = _bg_test_runner(tmp_path, provider=provider, subagents=_subagent_registry())
    runner._retain_conversation("conv_tok", _subagent_entry(token="tok-original"), [], "tu_spawn")

    block = await runner._handle_message_subagent(_msg_call("conv_tok"), None)
    assert not block.is_error
    assert seen_bearers == ["tok-original"]


@pytest.mark.asyncio
async def test_continuation_events_nest_under_original_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _ScriptedProvider(turns=[_text_turn("nested reply")])
    runner = _conv_runner(tmp_path, monkeypatch, provider)
    sink = runner._sink
    runner._retain_conversation("conv_nest", _subagent_entry(), [], "tu_original_spawn")

    await runner._handle_message_subagent(_msg_call("conv_nest"), None)

    child_text = [e for e in sink.events if e.event_type == "text"]
    assert child_text
    assert all(e.parent_tool_use_id == "tu_original_spawn" for e in child_text)


@pytest.mark.asyncio
async def test_failed_continuation_leaves_history_and_releases_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from printer.harnesses.custom.runner import RunnerResult

    runner = _conv_runner(tmp_path, monkeypatch)
    failed = RunnerResult(
        structured_output=None, output_text="", error="boom", error_type="transient"
    )
    monkeypatch.setattr(runner, "_make_child_runner", lambda **kw: _StubChild(failed))
    original_history = [Message(role="user", content=[TextBlock(text="prior")])]
    runner._retain_conversation("conv_err", _subagent_entry(), original_history, "tu_spawn")

    block = await runner._handle_message_subagent(_msg_call("conv_err"), None)

    assert block.is_error and "boom" in block.content
    conv = runner._subagent_conversations["conv_err"]
    assert conv.messages is original_history  # unchanged — retryable
    assert not conv.in_use


@pytest.mark.asyncio
async def test_background_follow_up_updates_history_and_releases_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """message_subagent(run_in_background=True): the conversation is held busy
    for the task's duration, the reply advances the retained history under the
    SAME conversation id, and child events nest under the original spawn."""
    from printer.support.task_registry import BackgroundTaskRegistry

    provider = _ScriptedProvider(turns=[_text_turn("bg follow-up reply")])
    reg = BackgroundTaskRegistry()
    runner = _conv_runner(tmp_path, monkeypatch, provider, background_tasks=reg)
    original_history = [Message(role="user", content=[TextBlock(text="prior")])]
    runner._retain_conversation("conv_bgf", _subagent_entry(), original_history, "tu_orig_spawn")

    call = ToolCall(
        id="tu_msg_bg",
        name="message_subagent",
        input={"conversation_id": "conv_bgf", "message": "more", "run_in_background": True},
    )
    block = await runner._handle_message_subagent(call, None)
    assert not block.is_error
    task_id = json.loads(block.content)["task_id"]
    conv = runner._subagent_conversations["conv_bgf"]
    assert conv.in_use  # held while the task runs

    handle = reg.get(task_id)
    assert handle is not None
    report = await handle.task
    assert report.startswith("bg follow-up reply")
    assert 'conversation_id="conv_bgf"' in report
    assert not conv.in_use  # released by the task body
    # Same conversation id, advanced history (prior + follow-up exchange).
    assert conv.conversation_id == "conv_bgf"
    assert len(conv.messages) > len(original_history)
    assert any(
        b.text == "prior" for m in conv.messages for b in m.content if isinstance(b, TextBlock)
    )


@pytest.mark.asyncio
async def test_background_follow_up_without_registry_releases_guard(
    tmp_path: Path,
) -> None:
    runner = _bg_test_runner(tmp_path, subagents=_subagent_registry())  # no registry
    runner._retain_conversation("conv_noreg", _subagent_entry(), [], "tu_spawn")

    call = ToolCall(
        id="tu_msg_nr",
        name="message_subagent",
        input={"conversation_id": "conv_noreg", "message": "x", "run_in_background": True},
    )
    block = await runner._handle_message_subagent(call, None)
    assert block.is_error
    assert not runner._subagent_conversations["conv_noreg"].in_use


# ── Background subagents across runners and at run end ──────────────────────


@dataclass
class _RoutedTemplate(RequestTemplate):
    system: str = ""


@dataclass
class _RoutedProvider(_ScriptedProvider):
    """Scripted turns per system prompt, so a runner and its subagents each
    follow their own script. ``hooks[(system, n)]`` runs before that script's
    n-th stream — a gate that orders the test deterministically."""

    routes: dict[str, list[list[ProviderEvent]]] = field(default_factory=dict)
    hooks: dict[tuple[str, int], Any] = field(default_factory=dict)
    requests: dict[str, list[list[Message]]] = field(default_factory=dict)

    def prepare(
        self,
        *,
        system: str,
        tools: list[ToolSchema],
        native_tools: bool = True,
        cache_key: str | None = None,
    ) -> RequestTemplate:
        self.prepare_calls += 1
        self.cache_keys.append(cache_key)
        return _RoutedTemplate(system=system)

    async def stream(
        self, *, template: RequestTemplate, messages: list[Message]
    ) -> AsyncGenerator[ProviderEvent]:
        assert isinstance(template, _RoutedTemplate)
        sent = self.requests.setdefault(template.system, [])
        sent.append(list(messages))
        hook = self.hooks.get((template.system, len(sent) - 1))
        if hook is not None:
            await hook()
        for ev in self.routes[template.system][len(sent) - 1]:
            yield ev


_PARENT = "sys"
_CHILD = "s"
_SIBLING = "s2"


def _spawn_input(subagent: str) -> dict[str, Any]:
    return {
        "subagent_type": subagent,
        "description": "d",
        "prompt": "go",
        "run_in_background": True,
    }


def _tool_turn(name: str, tool_input: dict[str, Any]) -> list[ProviderEvent]:
    return [
        ToolUseStartEvent(tool_id="tu_1", name=name),
        ToolUseDeltaEvent(tool_id="tu_1", json_fragment=json.dumps(tool_input)),
        ToolUseStopEvent(tool_id="tu_1"),
        UsageEvent(usage=Usage(input_tokens=5, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]


def _routed_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: _RoutedProvider,
    *,
    system: str = _PARENT,
    registry: Any = None,
) -> Any:
    """A submit-mode runner with real background subagents (null child MCP clients)."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.subagent import SubagentEntry, SubagentRegistry
    from printer.support.task_registry import BackgroundTaskRegistry

    monkeypatch.setattr(runner_module, "MCPClient", _null_mcp_client)
    capture = OutputCapture()
    return AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),
        workspace=tmp_path,
        system_prompt=system,
        user_prompt="go",
        output_capture=capture,
        subagents=SubagentRegistry(
            [
                _subagent_entry(token="t1"),
                SubagentEntry(
                    name="analyst", description="d", system_prompt=_SIBLING, mcp_token="t2"
                ),
            ]
        ),
        background_tasks=registry if registry is not None else BackgroundTaskRegistry(),
        session_scope="sess-1",
    )


def _last_user_text(messages: list[Message]) -> str:
    last = messages[-1]
    assert last.role == "user"
    return "\n".join(b.text for b in last.content if isinstance(b, TextBlock))


def _on_register(runner: Any, observe: Callable[[Any], None]) -> None:
    """Call ``observe`` on each task handle ``runner`` registers, at registration."""
    register = runner._background_tasks.register

    def keep(handle: Any) -> None:
        observe(handle)
        register(handle)

    runner._background_tasks.register = keep


@pytest.mark.asyncio
async def test_same_session_runners_do_not_cancel_or_notify_each_others_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run ending leaves a same-session run's subagents running, and a finished
    one's notice reaches only the runner that launched it."""
    from printer.support.task_registry import BackgroundTaskRegistry

    never = asyncio.Event()
    reg = BackgroundTaskRegistry()
    provider = _RoutedProvider(
        routes={
            _CHILD: [_text_turn("A's finished report")],
            _SIBLING: [_text_turn("never sent")],
            "sysB": [_tool_turn("some_tool", {}), _submit_turn()],
        },
        hooks={(_SIBLING, 0): never.wait},
    )
    a = _routed_runner(tmp_path, monkeypatch, provider, registry=reg)
    for i, sub in enumerate(("researcher", "analyst")):
        await a._handle_spawn_subagent(
            ToolCall(id=f"tu_{i}", name="spawn_subagent", input=_spawn_input(sub)), None
        )
    finished, running = sorted(
        (h for h in reg._tasks.values() if h.owner_id == a._task_owner),
        key=lambda h: h.subagent_name != "researcher",
    )
    await finished.task

    b = _routed_runner(tmp_path, monkeypatch, provider, system="sysB", registry=reg)
    result = await b.run()

    assert result.success
    assert not any("<task-completed" in _last_user_text(m) for m in provider.requests["sysB"])
    assert not running.task.done()
    assert [reg.get(h.task_id) for h in (finished, running)] == [finished, running]
    assert f'task_id="{finished.task_id}"' in a._collect_completed_task_notifications()
    running.task.cancel()
    await asyncio.gather(running.task, return_exceptions=True)


@pytest.mark.asyncio
async def test_turn_end_without_submit_reprompts_while_subagent_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn end without submit_output gets the continuation prompt straight away,
    a running subagent or not; run end then cancels that subagent."""
    from printer.harnesses.base import continuation_prompt

    never = asyncio.Event()
    provider = _RoutedProvider(
        routes={
            _PARENT: [
                _tool_turn("spawn_subagent", _spawn_input("researcher")),
                _text_turn("waiting"),
                _submit_turn(),
            ],
            _CHILD: [_text_turn("never sent")],
        },
        hooks={(_CHILD, 0): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    spawned: list[Any] = []
    _on_register(runner, spawned.append)

    result = await runner.run()

    assert result.success
    assert _last_user_text(provider.requests[_PARENT][2]) == continuation_prompt()
    [handle] = spawned
    assert handle.task.cancelled()


# ── Background subagent liveness (task_status activity) ─────────────────────


def _calls_turn(*names: str, hosted_searches: int = 0) -> list[ProviderEvent]:
    """One turn issuing a function call per name, after ``hosted_searches`` hosted ones."""
    events: list[ProviderEvent] = [
        ServerToolCallEvent(
            tool_id=f"ws_{i}", tool_name="web_search", input_summary="q", result_summary="r"
        )
        for i in range(hosted_searches)
    ]
    for name in names:
        events += [
            ToolUseStartEvent(tool_id=f"tu_{name}", name=name),
            ToolUseDeltaEvent(tool_id=f"tu_{name}", json_fragment="{}"),
            ToolUseStopEvent(tool_id=f"tu_{name}"),
        ]
    stop = StopReason.TOOL_USE if names else StopReason.END_TURN
    return [
        *events,
        UsageEvent(usage=Usage(input_tokens=5, output_tokens=5)),
        MessageStopEvent(stop_reason=stop),
    ]


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(2000):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


async def _spawn_background(runner: Any, subagent: str, call_id: str = "tu_spawn") -> Any:
    """Launch a background subagent from ``runner``; returns its registered handle."""
    block = await runner._handle_spawn_subagent(
        ToolCall(id=call_id, name="spawn_subagent", input=_spawn_input(subagent)), None
    )
    return runner._background_tasks.get(json.loads(block.content)["task_id"])


async def _stop(*handles: Any) -> None:
    for h in handles:
        h.task.cancel()
    await asyncio.gather(*(h.task for h in handles), return_exceptions=True)


_REWIND = 100.0


def _rewind(handle: Any) -> float:
    """Age the task's last activity so a later stamp is unmistakable; returns the aged value."""
    handle.activity.last_at -= _REWIND
    return float(handle.activity.last_at)


@pytest.mark.asyncio
async def test_hosted_searches_are_activity_not_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    never = asyncio.Event()
    provider = _RoutedProvider(
        routes={_CHILD: [_calls_turn(hosted_searches=2), _text_turn("never sent")]},
        hooks={(_CHILD, 1): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    handle = await _spawn_background(runner, "researcher")
    aged = _rewind(handle)

    await _until(lambda: len(provider.requests.get(_CHILD, [])) == 2)

    assert not handle.task.done()
    assert handle.activity.tool_calls == 0
    assert handle.activity.last_at > aged + _REWIND / 2
    await _stop(handle)


@pytest.mark.asyncio
async def test_function_calls_count_once_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counted when the model completes the call, hosted searches left out."""
    never = asyncio.Event()
    provider = _RoutedProvider(
        routes={
            _CHILD: [_calls_turn("tool_a", "tool_b", hosted_searches=1), _text_turn("never sent")]
        },
        hooks={(_CHILD, 1): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    handle = await _spawn_background(runner, "researcher")

    await _until(lambda: len(provider.requests.get(_CHILD, [])) == 2)

    assert handle.activity.tool_calls == 2
    await _stop(handle)


def _foreground_analyst_routes() -> dict[str, list[list[ProviderEvent]]]:
    """A researcher that runs a foreground analyst; the analyst makes one call."""
    return {
        _CHILD: [
            _tool_turn("spawn_subagent", {**_spawn_input("analyst"), "run_in_background": False}),
            _text_turn("researcher report"),
        ],
        _SIBLING: [_calls_turn("tool_a"), _text_turn("analyst report")],
    }


@pytest.mark.asyncio
async def test_foreground_grandchild_activity_stamps_background_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analyst_start, analyst_end = asyncio.Event(), asyncio.Event()
    provider = _RoutedProvider(
        routes=_foreground_analyst_routes(),
        hooks={(_SIBLING, 0): analyst_start.wait, (_SIBLING, 1): analyst_end.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    researcher = await _spawn_background(runner, "researcher")

    await _until(lambda: len(provider.requests.get(_SIBLING, [])) == 1)
    assert researcher.activity.tool_calls == 1  # its own spawn call
    aged = _rewind(researcher)

    # Only the analyst runs between its two gates.
    analyst_start.set()
    await _until(lambda: len(provider.requests[_SIBLING]) == 2)

    assert researcher.activity.tool_calls == 2
    assert researcher.activity.last_at > aged + _REWIND / 2
    await _stop(researcher)


@pytest.mark.asyncio
async def test_nested_background_grandchild_stamps_ancestor_and_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scout_start, never = asyncio.Event(), asyncio.Event()
    provider = _RoutedProvider(
        routes={
            _CHILD: [
                _tool_turn("spawn_subagent", _spawn_input("analyst")),
                _text_turn("never sent"),
            ],
            _SIBLING: [_calls_turn("tool_a"), _text_turn("scout report")],
        },
        hooks={(_CHILD, 1): never.wait, (_SIBLING, 0): scout_start.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    reg = runner._background_tasks
    researcher = await _spawn_background(runner, "researcher")

    await _until(lambda: len(provider.requests.get(_SIBLING, [])) == 1)
    [scout] = [h for h in reg._tasks.values() if h is not researcher]
    assert scout.activity.tool_calls == 0
    assert researcher.activity.tool_calls == 1  # its own spawn call
    aged = _rewind(researcher)

    scout_start.set()
    await scout.task

    assert scout.activity.tool_calls == 1
    assert researcher.activity.tool_calls == 2
    assert researcher.activity.last_at > aged + _REWIND / 2
    await _stop(researcher)


@pytest.mark.asyncio
async def test_idle_background_task_is_not_stamped_by_a_same_type_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    never = asyncio.Event()
    provider = _RoutedProvider(
        routes={_CHILD: [_text_turn("never sent"), _calls_turn("tool_a"), _text_turn("report")]},
        hooks={(_CHILD, 0): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    idler = await _spawn_background(runner, "researcher", "tu_0")
    launched_at = idler.activity.last_at
    await _until(lambda: len(provider.requests.get(_CHILD, [])) == 1)  # parked at its gate
    sibling = await _spawn_background(runner, "researcher", "tu_1")

    await sibling.task

    assert sibling.activity.tool_calls == 1
    assert idler.activity.tool_calls == 0
    assert idler.activity.last_at == launched_at
    await _stop(idler)


@pytest.mark.asyncio
async def test_background_follow_up_gets_fresh_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _RoutedProvider(
        routes={
            _CHILD: [
                _calls_turn("tool_a"),
                _text_turn("first report"),
                _calls_turn("tool_b", "tool_c"),
                _text_turn("follow-up report"),
            ]
        }
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    original = await _spawn_background(runner, "researcher")
    await original.task

    block = await runner._handle_message_subagent(
        _msg_call(original.task_id, run_in_background=True), None
    )
    follow_up = runner._background_tasks.get(json.loads(block.content)["task_id"])
    await follow_up.task

    assert follow_up.task_id != original.task_id
    assert follow_up.activity.tool_calls == 2
    assert original.activity.tool_calls == 1


@pytest.mark.asyncio
async def test_returning_tool_call_touches_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quiet while one call is in flight, active again the moment it returns."""
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.mcp_client import MCPClient, ToolResult

    in_call, finish_call, never = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_call(name: str, args: dict[str, Any], **kw: Any) -> ToolResult:
        in_call.set()
        await finish_call.wait()
        return ToolResult(text="ok", is_error=False)

    def slow_child_mcp(*args: Any, **kwargs: Any) -> MCPClient:
        client = MCPClient.null()
        monkeypatch.setattr(client, "call_tool", slow_call)
        return client

    provider = _RoutedProvider(
        routes={_CHILD: [_calls_turn("tool_a"), _text_turn("never sent")]},
        hooks={(_CHILD, 1): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    monkeypatch.setattr(runner_module, "MCPClient", slow_child_mcp)
    handle = await _spawn_background(runner, "researcher")
    await in_call.wait()
    aged = _rewind(handle)

    await asyncio.sleep(0)
    assert handle.activity.last_at == aged  # nothing stamps mid-call

    finish_call.set()
    await _until(lambda: len(provider.requests[_CHILD]) == 2)

    assert handle.activity.last_at > aged + _REWIND / 2
    await _stop(handle)


@pytest.mark.asyncio
async def test_stream_events_touch_activity_before_any_block_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    never = asyncio.Event()

    @dataclass
    class _OpenEndedProvider(_RoutedProvider):
        async def stream(
            self, *, template: RequestTemplate, messages: list[Message]
        ) -> AsyncGenerator[ProviderEvent]:
            async for ev in super().stream(template=template, messages=messages):
                yield ev
            await never.wait()

    start = asyncio.Event()
    provider = _OpenEndedProvider(
        routes={_CHILD: [[TextStartEvent(), TextDeltaEvent(delta="a long report, part one")]]},
        hooks={(_CHILD, 0): start.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    handle = await _spawn_background(runner, "researcher")
    await _until(lambda: len(provider.requests.get(_CHILD, [])) == 1)
    aged = _rewind(handle)
    emitted = len(runner._sink.events)

    start.set()
    await _until(lambda: handle.activity.last_at > aged + _REWIND / 2)

    assert len(runner._sink.events) == emitted
    assert handle.activity.tool_calls == 0
    await _stop(handle)


@pytest.mark.asyncio
async def test_main_run_emissions_do_not_stamp_its_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    never = asyncio.Event()
    provider = _RoutedProvider(
        routes={
            _PARENT: [
                _tool_turn("spawn_subagent", _spawn_input("researcher")),
                _tool_turn("some_tool", {}),
                _submit_turn(),
            ],
            _CHILD: [_text_turn("never sent")],
        },
        hooks={(_CHILD, 0): never.wait},
    )
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    launched: list[tuple[Any, float]] = []
    _on_register(runner, lambda h: launched.append((h, h.activity.last_at)))

    result = await runner.run()

    assert result.success
    [(handle, launched_at)] = launched
    assert len(provider.requests[_CHILD]) == 1  # the task got as far as its gate
    assert handle.activity.tool_calls == 0
    assert handle.activity.last_at == launched_at


@pytest.mark.asyncio
async def test_task_status_tool_reads_the_runners_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record the runner tree stamps is the one the tool reports."""
    from printer.mcp.tools.meta import background_tasks as bg_tasks_module
    from tests.helpers import make_ctx

    never = asyncio.Event()
    provider = _RoutedProvider(routes=_foreground_analyst_routes(), hooks={(_CHILD, 1): never.wait})
    runner = _routed_runner(tmp_path, monkeypatch, provider)
    handle = await _spawn_background(runner, "researcher")
    await _until(lambda: len(provider.requests.get(_CHILD, [])) == 2)

    monkeypatch.setattr(
        bg_tasks_module,
        "resolve_run_context_from_request",
        lambda _reg: SimpleNamespace(session_id="sess-1"),
    )
    lifespan = SimpleNamespace(background_tasks=runner._background_tasks, registry=None)
    status = await bg_tasks_module.task_status(
        task_id=handle.task_id, ctx=make_ctx(lifespan), wait_seconds=0
    )

    assert status.status == "running"
    assert status.tool_calls_made == handle.activity.tool_calls == 2
    assert status.seconds_since_last_activity is not None
    assert 0 <= status.seconds_since_last_activity < 5
    await _stop(handle)


# ── One-shot completions ─────────────────────────────────────────────────────


async def test_custom_complete_timeout_names_its_budget() -> None:
    from printer.harnesses.custom.harness import CustomHarness

    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-6-sol", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider = _StallingProvider()
    with pytest.raises(TimeoutError, match=r"^No answer within 0\.2s$"):
        await harness.complete("summarize this page", timeout=0.2, spawn=UNCONFINED)
