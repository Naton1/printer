"""Runner-level integration tests for context compaction.

Exercises the trigger guards, message reshape, summarizer-usage isolation,
graceful failure paths, and iterative-compaction prompt selection — all with
a scripted fake provider, no network.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from printer.harnesses.custom import compaction
from printer.harnesses.custom.provider import ProviderError
from printer.harnesses.custom.types import (
    MessageStopEvent,
    ProviderEvent,
    StopReason,
    TextBlock,
    TextDeltaEvent,
    TextStartEvent,
    TextStopEvent,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from tests.agent_fakes import (
    FakeMCPClient as _FakeMCPClient,
)
from tests.agent_fakes import (
    RecordingSink as _RecordingSink,
)
from tests.agent_fakes import (
    ScriptedProvider as _ScriptedProvider,
)


class _CycleResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = ""


# ── Helpers ─────────────────────────────────────────────────────────────────


def _structured_output_turn(args: dict[str, str], *, input_tokens: int) -> list[ProviderEvent]:
    """A turn where the model calls submit_output and we report `input_tokens`."""
    return [
        ToolUseStartEvent(tool_id="tu_so", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_so", json_fragment=json.dumps({"output": args})),
        ToolUseStopEvent(tool_id="tu_so"),
        UsageEvent(usage=Usage(input_tokens=input_tokens, output_tokens=20)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]


def _exit_turn() -> list[ProviderEvent]:
    """A trailing empty turn (submit mode early-stops, so usually unconsumed)."""
    return [
        TextStartEvent(),
        TextDeltaEvent(delta=""),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]


def _heavy_text_turn(text: str, *, input_tokens: int) -> list[ProviderEvent]:
    """A turn with text and high reported input_tokens — used to push _peak_context."""
    return [
        TextStartEvent(),
        TextDeltaEvent(delta=text),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=input_tokens, output_tokens=20)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]


_tool_ids = itertools.count(1)


def _heavy_tool_turn(
    text: str, *, input_tokens: int, cache_read_input_tokens: int = 0
) -> list[ProviderEvent]:
    """A turn that calls a fake tool — keeps the loop alive across many turns.

    Each tool call gets a unique id so the runner pairs them with results
    correctly in subsequent user messages.
    """
    tid = f"tu_{next(_tool_ids)}"
    usage = Usage(
        input_tokens=input_tokens,
        output_tokens=20,
        cache_read_input_tokens=cache_read_input_tokens,
    )
    return [
        TextStartEvent(),
        TextDeltaEvent(delta=text),
        TextStopEvent(),
        ToolUseStartEvent(tool_id=tid, name="any_tool"),
        ToolUseDeltaEvent(tool_id=tid, json_fragment="{}"),
        ToolUseStopEvent(tool_id=tid),
        UsageEvent(usage=usage),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]


def _make_runner(
    provider: _ScriptedProvider,
    *,
    user_prompt: str = "do the thing",
    tmp_path: Path,
) -> Any:
    from printer.harnesses.custom.runner import AgentRunner
    from printer.mcp.run_context import OutputCapture

    capture = OutputCapture()
    return AgentRunner(
        provider=provider,
        mcp_client=_FakeMCPClient(output_capture=capture, output_model=_CycleResult),  # type: ignore[arg-type]
        sink=_RecordingSink(),  # type: ignore[arg-type]
        workspace=tmp_path,
        system_prompt="you are a test agent",
        user_prompt=user_prompt,
        output_capture=capture,
    )


# ── Tests ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_compaction_below_threshold_does_not_fire(tmp_path: Path) -> None:
    """Peak context below 0.75 * 200k = 150k — no compaction."""
    provider = _ScriptedProvider(
        turns=[
            _heavy_text_turn("first", input_tokens=100_000),
            _structured_output_turn({"summary": "ok"}, input_tokens=100_000),
            _exit_turn(),
        ],
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.compactions == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("window", "compacts"), [(32_000, True), (200_000, False)])
async def test_compaction_is_measured_against_the_providers_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: int, compacts: bool
) -> None:
    """25k-token turns pass 75% of a 32k window, never of a 200k one."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    provider = _ScriptedProvider(
        context_window=window,
        turns=[
            *(_heavy_tool_turn(c * 200, input_tokens=25_000) for c in "abcde"),
            _structured_output_turn({"summary": "done"}, input_tokens=10_000),
            _exit_turn(),
        ],
        summarize_responses=[("# Goal\nsmall", Usage(input_tokens=10, output_tokens=10))],
    )
    result = await _make_runner(provider, tmp_path=tmp_path).run()
    assert (result.compactions >= 1) is compacts


@pytest.mark.asyncio
async def test_structured_output_pending_blocks_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once submit_output lands, no further compaction occurs.

    Earlier turns are below threshold; only the submit_output turn pushes peak
    past it — but the runner early-stops as soon as the value is captured, so the
    high-peak turn never triggers a follow-up compaction. compactions == 0.
    """
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 20)
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("a" * 200, input_tokens=50_000),
        _heavy_tool_turn("b" * 200, input_tokens=50_000),
        _heavy_tool_turn("c" * 200, input_tokens=50_000),
        _heavy_tool_turn("d" * 200, input_tokens=50_000),
        # submit_output captures the value (and reports peak >= threshold).
        _structured_output_turn({"summary": "ok"}, input_tokens=170_000),
        _exit_turn(),
    ]
    provider = _ScriptedProvider(turns=turns)
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.success
    assert result.structured_output is not None
    # The guard is the only thing preventing compaction on the post-SO iteration.
    assert result.compactions == 0
    assert provider.summarize_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("priced", [True, False])
async def test_compaction_fires_and_reshapes_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, priced: bool
) -> None:
    """Trigger threshold crossed AND cut-point found → compaction fires → reshape.
    A model with no known price compacts the same, its cost left unknown."""
    # Lower KEEP_RECENT_TOKENS so a few short turns are enough to find a cut.
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)

    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("a" * 200, input_tokens=170_000),
        _heavy_tool_turn("b" * 200, input_tokens=170_000),
        _heavy_tool_turn("c" * 200, input_tokens=170_000),
        _heavy_tool_turn("d" * 200, input_tokens=170_000),
        _heavy_tool_turn("e" * 200, input_tokens=170_000),
        _structured_output_turn({"summary": "done"}, input_tokens=80_000),
        _exit_turn(),
    ]
    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[
            ("# Goal\nthe test\n## Done\n- a\n- b", Usage(input_tokens=200, output_tokens=80))
        ],
    )
    if not priced:
        monkeypatch.setattr(provider, "cost_estimate", lambda _usage: None)
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert (result.cost_usd is not None) == priced
    # Compaction should fire at least once.
    assert result.compactions >= 1
    assert len(provider.summarize_calls) >= 1
    assert result.compaction_attempts == len(provider.summarize_calls)
    # Final messages: pin + summary_assistant + state_refresh_user + suffix...
    assert len(runner.messages) >= 4
    # messages[1] should be the assistant summary (or a later compacted one).
    second = runner.messages[1]
    assert second.role == "assistant"
    text_block = second.content[0]
    assert isinstance(text_block, TextBlock)
    assert compaction.COMPACTED_SUMMARY_OPEN in text_block.text
    # messages[2] should be the state-refresh user message.
    third = runner.messages[2]
    assert third.role == "user"
    third_text = third.content[0]
    assert isinstance(third_text, TextBlock)
    assert compaction.STATE_REFRESH_INSTRUCTION in third_text.text


@pytest.mark.asyncio
async def test_summarize_failure_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summarizer ProviderError → log + continue; cycle finishes normally."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    provider = _ScriptedProvider(
        turns=[
            _heavy_tool_turn("a" * 200, input_tokens=170_000),
            _heavy_tool_turn("b" * 200, input_tokens=170_000),
            _heavy_tool_turn("c" * 200, input_tokens=170_000),
            _heavy_tool_turn("d" * 200, input_tokens=170_000),
            _structured_output_turn({"summary": "ok"}, input_tokens=80_000),
            _exit_turn(),
        ],
        summarize_should_raise=ProviderError("boom"),
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    # Summarizer was attempted (proves _maybe_compact reached the call).
    assert len(provider.summarize_calls) >= 1
    # Cycle still completed successfully despite the failed summarizer.
    assert result.success
    assert result.compactions == 0
    assert result.compaction_attempts == len(provider.summarize_calls)


@pytest.mark.asyncio
async def test_summarize_timeout_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summarizer hangs past TIMEOUT_SECONDS → asyncio.wait_for fires, cycle survives."""
    monkeypatch.setattr(compaction, "TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    provider = _ScriptedProvider(
        turns=[
            _heavy_tool_turn("a" * 200, input_tokens=170_000),
            _heavy_tool_turn("b" * 200, input_tokens=170_000),
            _heavy_tool_turn("c" * 200, input_tokens=170_000),
            _heavy_tool_turn("d" * 200, input_tokens=170_000),
            _structured_output_turn({"summary": "ok"}, input_tokens=80_000),
            _exit_turn(),
        ],
        summarize_should_timeout=True,
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    # The summarizer hung; wait_for cancelled it; the cycle continued.
    assert result is not None
    assert result.compactions == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("input_tokens", "compacts"), [(100_000, False), (160_000, True)])
async def test_cache_reads_count_once_toward_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_tokens: int, compacts: bool
) -> None:
    """input_tokens already includes cache reads, so context is input_tokens alone
    and compaction trips on it crossing 0.75 * 200k = 150k."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    cached = input_tokens * 9 // 10
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn(c * 200, input_tokens=input_tokens, cache_read_input_tokens=cached)
        for c in "abcde"
    ]
    turns += [_structured_output_turn({"summary": "ok"}, input_tokens=50_000), _exit_turn()]
    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[("# Goal\ntest", Usage(input_tokens=10, output_tokens=10))],
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.success
    assert result.peak_context_tokens == input_tokens
    assert (result.compactions > 0) is compacts


@pytest.mark.asyncio
async def test_summarizer_usage_does_not_pollute_peak_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summarizer's own UsageEvent must not bump _peak_context."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("a" * 200, input_tokens=170_000),
        _heavy_tool_turn("b" * 200, input_tokens=170_000),
        _heavy_tool_turn("c" * 200, input_tokens=170_000),
        _heavy_tool_turn("d" * 200, input_tokens=170_000),
        _heavy_tool_turn("e" * 200, input_tokens=50_000),
        _structured_output_turn({"summary": "ok"}, input_tokens=50_000),
        _exit_turn(),
    ]
    # Summarizer reports HUGE input_tokens. Must NOT leak into _peak_context.
    big_usage = Usage(input_tokens=999_999, output_tokens=999_999)
    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[("# Goal\ntest", big_usage)],
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.compactions >= 1
    # Even though summarizer reported 999_999, peak only reflects main-loop turns.
    assert result.peak_context_tokens <= 200_000


@pytest.mark.asyncio
async def test_messages_zero_pinned_after_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """messages[0] (the user_prompt) is preserved verbatim across compactions."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("x" * 200, input_tokens=170_000),
        _heavy_tool_turn("y" * 200, input_tokens=170_000),
        _heavy_tool_turn("z" * 200, input_tokens=170_000),
        _heavy_tool_turn("w" * 200, input_tokens=170_000),
        _structured_output_turn({"summary": "ok"}, input_tokens=80_000),
        _exit_turn(),
    ]
    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[("# Goal\nfine", Usage(input_tokens=10, output_tokens=10))],
    )
    runner = _make_runner(provider, user_prompt="THE_PINNED_PROMPT", tmp_path=tmp_path)
    result = await runner.run()
    assert result.compactions >= 1
    first_block = runner.messages[0].content[0]
    assert isinstance(first_block, TextBlock)
    assert first_block.text == "THE_PINNED_PROMPT"


@pytest.mark.asyncio
async def test_max_compactions_per_run_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cap stops further compactions even if all other guards pass."""
    monkeypatch.setattr(compaction, "MAX_COMPACTIONS_PER_RUN", 1)
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    monkeypatch.setattr(compaction, "MIN_TURNS_BETWEEN", 1)
    # Long enough chain to trigger compaction multiple times if uncapped.
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("x" * 200, input_tokens=170_000) for _ in range(15)
    ]
    turns.append(_structured_output_turn({"summary": "ok"}, input_tokens=80_000))
    turns.append(_exit_turn())
    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[
            ("# Goal\nfirst", Usage(input_tokens=100, output_tokens=50)),
            ("# Goal\nsecond", Usage(input_tokens=100, output_tokens=50)),
            ("# Goal\nthird", Usage(input_tokens=100, output_tokens=50)),
        ],
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.compactions == 1
    assert len(provider.summarize_calls) == 1
    assert result.compaction_attempts == 1


@pytest.mark.asyncio
async def test_degraded_drop_on_summarize_failure_at_critical_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summarizer fails AND peak > 0.95 * window → drop compactable span without summary."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    # Peak well above 0.95 * 200_000 = 190_000.
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("a" * 200, input_tokens=195_000),
        _heavy_tool_turn("b" * 200, input_tokens=195_000),
        _heavy_tool_turn("c" * 200, input_tokens=195_000),
        _heavy_tool_turn("d" * 200, input_tokens=195_000),
        _structured_output_turn({"summary": "ok"}, input_tokens=195_000),
        _exit_turn(),
    ]
    provider = _ScriptedProvider(
        turns=turns,
        summarize_should_raise=ProviderError("boom"),
    )
    runner = _make_runner(provider, user_prompt="PIN", tmp_path=tmp_path)
    result = await runner.run()
    # Compaction itself didn't succeed (summarizer failed) → compactions stays 0.
    assert result.compactions == 0
    # Pin always preserved.
    first_block = runner.messages[0].content[0]
    assert isinstance(first_block, TextBlock)
    assert first_block.text == "PIN"
    # The summarizer was attempted (proving _maybe_compact reached the call).
    assert len(provider.summarize_calls) >= 1
    # No compacted-summary marker exists in messages — drop happened without summary.
    for msg in runner.messages:
        for block in msg.content:
            if isinstance(block, TextBlock):
                assert compaction.COMPACTED_SUMMARY_OPEN not in block.text


@pytest.mark.asyncio
async def test_cap_exhausted_emergency_drop_at_critical_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attempts cap burned on failures, then peak crosses critical → the
    emergency drop still fires, with no further summarizer calls."""
    from printer.tracking.models import CompactionEvent

    monkeypatch.setattr(compaction, "MAX_COMPACTIONS_PER_RUN", 2)
    monkeypatch.setattr(compaction, "MIN_TURNS_BETWEEN", 1)
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    turns: list[list[ProviderEvent]] = [
        # Above threshold (150k), below critical (190k): attempts burn here.
        _heavy_tool_turn("a" * 200, input_tokens=170_000),
        _heavy_tool_turn("b" * 200, input_tokens=170_000),
        _heavy_tool_turn("c" * 200, input_tokens=170_000),
        _heavy_tool_turn("d" * 200, input_tokens=170_000),
        # Above critical: with the cap exhausted, only the emergency drop remains.
        _heavy_tool_turn("e" * 200, input_tokens=195_000),
        _heavy_tool_turn("f" * 200, input_tokens=195_000),
        _structured_output_turn({"summary": "ok"}, input_tokens=100_000),
        _exit_turn(),
    ]
    provider = _ScriptedProvider(
        turns=turns,
        summarize_should_raise=ProviderError("boom"),
    )
    runner = _make_runner(provider, user_prompt="PIN", tmp_path=tmp_path)
    result = await runner.run()
    assert result.success
    # The cap bounded summarizer calls; the drop path makes none.
    assert len(provider.summarize_calls) == 2
    assert result.compactions == 0
    assert result.compaction_attempts == 2
    # Pin preserved; the early span was dropped without a summary.
    first_block = runner.messages[0].content[0]
    assert isinstance(first_block, TextBlock)
    assert first_block.text == "PIN"
    for msg in runner.messages:
        for block in msg.content:
            if isinstance(block, TextBlock):
                assert "a" * 200 not in block.text
                assert compaction.COMPACTED_SUMMARY_OPEN not in block.text
    drops = [
        ev
        for ev in runner._sink.events
        if isinstance(ev, CompactionEvent) and "cap_exhausted" in ev.content
    ]
    assert drops


@pytest.mark.asyncio
async def test_cap_exhausted_below_critical_no_drop_no_summarize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cap exhausted with peak below critical → no drop and zero further
    summarizer calls (billing protection holds)."""
    monkeypatch.setattr(compaction, "MAX_COMPACTIONS_PER_RUN", 2)
    monkeypatch.setattr(compaction, "MIN_TURNS_BETWEEN", 1)
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    markers = [chr(ord("a") + i) * 200 for i in range(10)]
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn(marker, input_tokens=170_000) for marker in markers
    ]
    turns.append(_structured_output_turn({"summary": "ok"}, input_tokens=170_000))
    turns.append(_exit_turn())
    provider = _ScriptedProvider(
        turns=turns,
        summarize_should_raise=ProviderError("boom"),
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    result = await runner.run()
    assert result.success
    assert len(provider.summarize_calls) == 2
    assert result.compactions == 0
    assert result.compaction_attempts == 2
    # Nothing was dropped: every marker survives in the message history.
    all_text = "\n".join(
        block.text
        for msg in runner.messages
        for block in msg.content
        if isinstance(block, TextBlock)
    )
    for marker in markers:
        assert marker in all_text


@pytest.mark.asyncio
async def test_iterative_compaction_uses_update_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second compaction within one run uses the update-summary prompt."""
    monkeypatch.setattr(compaction, "KEEP_RECENT_TOKENS", 50)
    monkeypatch.setattr(compaction, "MIN_TURNS_BETWEEN", 1)
    turns: list[list[ProviderEvent]] = [
        _heavy_tool_turn("x" * 200, input_tokens=170_000) for _ in range(15)
    ]
    turns.append(_structured_output_turn({"summary": "ok"}, input_tokens=80_000))
    turns.append(_exit_turn())

    provider = _ScriptedProvider(
        turns=turns,
        summarize_responses=[
            (
                "# Goal\nfirst summary\n## Done\n- step a",
                Usage(input_tokens=100, output_tokens=50),
            ),
            (
                "# Goal\nupdated\n## Done\n- step a\n- step b",
                Usage(input_tokens=100, output_tokens=50),
            ),
            (
                "# Goal\nupdated2\n## Done\n- step a\n- step b\n- step c",
                Usage(input_tokens=100, output_tokens=50),
            ),
            ("# Goal\nupdated3", Usage(input_tokens=100, output_tokens=50)),
            ("# Goal\nupdated4", Usage(input_tokens=100, output_tokens=50)),
        ],
    )
    runner = _make_runner(provider, tmp_path=tmp_path)
    await runner.run()
    assert len(provider.summarize_calls) >= 2
    # The second call's user_text must use the update prompt with prior summary.
    second_user_text = provider.summarize_calls[1][1]
    assert "<previous-summary>" in second_user_text
    assert "first summary" in second_user_text
    # The prior summary's body MUST NOT appear inside the <conversation> block
    # (regression guard against sending it to the summarizer twice).
    convo_start = second_user_text.index("<conversation>")
    convo_end = second_user_text.index("</conversation>")
    convo_section = second_user_text[convo_start:convo_end]
    assert "first summary" not in convo_section
