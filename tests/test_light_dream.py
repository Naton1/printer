"""Tests for the light dream system — per-cycle running memory observer."""

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog
import structlog.testing
from pydantic import ValidationError

from printer.agents.sleep.health import SleepAgentHealth
from printer.agents.sleep.light_dream import (
    _LIGHT_DREAM_TIMEOUT,
    _MAX_BACKLOG_CYCLES,
    _MAX_MEMORY_CHARS,
    CycleCapture,
    LightDreamResult,
    _build_user_prompt,
    format_backlog_reasoning,
    format_deleted_notes,
    format_reasoning,
    gather_light_dream,
    maybe_light_dream,
)
from printer.config import Settings
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentResult
from printer.mcp.tools.common import LIGHT_DREAM_TOOLS
from printer.prompts.builder import LiveCycleState, MemoryContext
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.models import CycleStatus, EventBlock, ToolCallRecord
from printer.tracking.store import TrackingStore
from printer.trading.models import StrategyAccount
from tests.helpers import (
    NOTES_BUDGET,
    complete_seeded_dream,
    create_test_cycle,
    cycle_prompt,
    frozen_datetime,
    harness_mock,
    make_dream_deps,
    make_health,
    seed_dream,
    seed_dream_screen,
    seed_light_dream_entry,
    seed_report_cycle,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def settings() -> Settings:
    return Settings(light_dream_enabled=True)


@pytest.fixture
def strategy() -> Strategy:
    return Strategy(
        name="test-strategy",
        description="Test",
        markets=[MarketType.STOCKS],
        harness=AgentHarnessType.NOOP,
        model="noop",
        strategy="Buy dips",
    )


def _make_account() -> StrategyAccount:
    return StrategyAccount(
        strategy_name="test",
        invested=Decimal("0"),
        realized_pnl=Decimal("0"),
        unrealized_pnl=Decimal("0"),
        total_pnl=Decimal("0"),
        position_count=0,
    )


# ── LightDreamResult model ──────────────────────────────────────────────────


class TestLightDreamResult:
    def test_valid_result(self) -> None:
        result = LightDreamResult(memory="Agent bought AAPL at $187 in cycle 3.")
        assert result.memory == "Agent bought AAPL at $187 in cycle 3."

    def test_empty_memory(self) -> None:
        result = LightDreamResult(memory="")
        assert result.memory == ""

    def test_frozen(self) -> None:
        result = LightDreamResult(memory="test")
        with pytest.raises(ValidationError):
            result.memory = "modified"  # type: ignore[misc]

    def test_no_schema_length_cap(self) -> None:
        # An oversized payload must construct (it's saved in full), never raise. A
        # schema cap here is what drove the model to overshoot and then discard the
        # whole update.
        result = LightDreamResult(memory="x" * (_MAX_MEMORY_CHARS * 2))
        assert len(result.memory) == _MAX_MEMORY_CHARS * 2

    def test_overshoot_above_target_accepted(self) -> None:
        result = LightDreamResult(memory="x" * 11000)
        assert len(result.memory) == 11000


# ── User prompt building ────────────────────────────────────────────────────


def _render(*, cycles: Sequence[CycleCapture], **kwargs: Any) -> str:
    """The prompt over *cycles* when they are the session's latest."""
    return _build_user_prompt(
        cycles=cycles, latest_cycle=cycles[-1].number if cycles else 0, **kwargs
    )


class TestBuildUserPrompt:
    def test_includes_cycle_info(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(5, "Bought AAPL", "Monitor AAPL")],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "cycle: 5" in prompt.lower() or "Latest completed cycle: 5" in prompt
        assert "Bought AAPL" in prompt
        assert "Monitor AAPL" in prompt

    def test_no_previous_memory(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(1, "First cycle", "Research")],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "first observation" in prompt.lower()

    def test_with_previous_memory(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(3, "Sold MSFT", "Look for entries")],
            strategy_text="Buy dips",
            current_memory="Agent entered MSFT at $400 in cycle 2 on earnings thesis.",
            now=datetime.now(UTC),
        )
        assert "MSFT at $400" in prompt
        assert "cycle 2" in prompt

    def test_includes_strategy_text(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(1, "test", "test")],
            strategy_text="You are a dip-buying specialist focused on tech stocks.",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "dip-buying specialist" in prompt
        assert "Strategy Mandate" in prompt

    def test_empty_cycle_output_fallback(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(2, "", "")],
            strategy_text="Buy dips",
            current_memory="Some existing memory",
            now=datetime.now(UTC),
        )
        assert "No structured output" in prompt
        assert "get_cycle_events" in prompt

    def test_with_operator_messages(self) -> None:
        prompt = _render(
            cycles=[
                CycleCapture(
                    5, "test", "test", operator_messages="Stop trading TSLA until earnings are out."
                )
            ],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "Messages Received This Cycle" in prompt
        assert "Stop trading TSLA" in prompt

    def test_with_deep_review(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory=None,
            deep_review="Entry timing has been strong. Exit discipline needs work.",
            now=datetime.now(UTC),
        )
        assert "Standing Background Review" in prompt
        assert "Entry timing has been strong" in prompt

    def test_with_notes(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory=None,
            notes="### watchlist (2 mins ago)\n<note>\nAAPL, MSFT\n</note>",
            now=datetime.now(UTC),
        )
        assert "Agent's Current Notes" in prompt
        assert "AAPL, MSFT" in prompt

    def test_omits_sections_when_none(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "Messages Received This Cycle" not in prompt
        assert "Background Review" not in prompt
        assert "Agent's Current Notes" not in prompt
        assert "Platform Mechanics" not in prompt

    def test_with_platform_mechanics(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory=None,
            platform_mechanics="- Broker: Alpaca\n- GTC orders auto-cancel after 90 days",
            now=datetime.now(UTC),
        )
        assert "Platform Mechanics — Ground Truth" in prompt
        assert "GTC orders auto-cancel after 90 days" in prompt

    def test_market_mechanics_text_resolves_broker_notes(self) -> None:
        from printer.prompts.system_rules import market_mechanics_text
        from printer.support.types import MarketType

        text = market_mechanics_text(frozenset({MarketType.STOCKS, MarketType.PREDICTION}))
        assert "Alpaca" in text
        assert "Kalshi" in text

    def test_budget_line_shown_when_over_target(self) -> None:
        over = _MAX_MEMORY_CHARS + 2000
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory="x" * over,
            now=datetime.now(UTC),
        )
        assert f"Currently {over:,} chars" in prompt
        assert f"above the ~{_MAX_MEMORY_CHARS:,} target" in prompt

    def test_budget_line_absent_when_under_target(self) -> None:
        # Under budget: no count, no nag — avoids anchoring the model upward.
        prompt = _render(
            cycles=[CycleCapture(5, "test", "test")],
            strategy_text="Buy dips",
            current_memory="a short durable note",
            now=datetime.now(UTC),
        )
        assert "## Current Running Memory" in prompt
        assert "a short durable note" in prompt
        assert "above the ~" not in prompt

    def test_budget_line_absent_when_no_memory(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(1, "test", "test")],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "above the ~" not in prompt


# ── Gating / preconditions ──────────────────────────────────────────────────


def _block(seq: int, event_type: str, content: str, parent: str | None = None) -> EventBlock:
    return {
        "seq": seq,
        "event_type": event_type,
        "timestamp": "2026-09-12T00:00:00+00:00",
        "content": content,
        "tool_name": None,
        "tool_call_id": None,
        "parent_tool_use_id": parent,
    }


class TestFormatReasoning:
    def test_labels_agent_and_subagent_blocks_in_sequence(self) -> None:
        blocks = [
            _block(0, "text", "Orienting on the book."),
            _block(1, "tool_call", '{"name": "get_quote"}'),
            _block(2, "thinking", "Spread looks wide."),
            _block(3, "text", "Checking filings.", parent="task-1"),
            _block(4, "thinking", "Sub thought.", parent="task-1"),
            _block(5, "text", "   "),
            _block(6, "text", "Closing recap."),
        ]
        assert format_reasoning(blocks, cycle_number=7) == (
            "[seq 0]\nOrienting on the book.\n\n"
            "[seq 2 · thinking]\nSpread looks wide.\n\n"
            "[seq 3 · subagent]\nChecking filings.\n\n"
            "[seq 4 · subagent thinking]\nSub thought.\n\n"
            "[seq 6]\nClosing recap."
        )

    def test_none_when_no_reasoning(self) -> None:
        blocks = [_block(0, "tool_call", "{}"), _block(1, "tool_result", "ok")]
        assert format_reasoning(blocks, cycle_number=7) is None
        assert format_reasoning([], cycle_number=7) is None

    def test_duplicates_render_once_and_the_agent_copy_wins(self) -> None:
        report = "REPORT " + "r" * 3000
        text = "Found the settlement source in the contract PDF."
        blocks = [
            _block(0, "text", text, parent="a"),
            _block(1, "text", text),
            _block(2, "text", report, parent="a"),
            _block(3, "text", report, parent="a"),
        ]
        out = format_reasoning(blocks, cycle_number=1)
        assert out == f"[seq 1]\n{text}\n\n[seq 2 · subagent]\n{report}"

    def test_agent_words_whole_then_subagent_blocks_whole_largest_first(self) -> None:
        own = [_block(0, "text", "A0 " + "o" * 3000), _block(9, "text", "A9 " + "o" * 3000)]
        sub = [
            _block(1, "text", "a-chatter " + "n" * 500, parent="a"),
            _block(2, "text", "a-report " + "r" * 6_000, parent="a"),
            _block(3, "text", "b-chatter " + "m" * 500, parent="b"),
            _block(4, "text", "b-report " + "s" * 4_000, parent="b"),
            _block(5, "text", "c-report " + "t" * 3_000, parent="c"),
        ]
        blocks = sorted(own + sub, key=lambda b: b["seq"])
        out = format_reasoning(blocks, cycle_number=42, max_chars=17_500)
        assert out is not None
        # The agent's own blocks render whole even though they are long
        assert "A0 " + "o" * 3000 in out and "A9 " + "o" * 3000 in out
        # Two subagent reports fit whole in size order; the third can't and the room
        # left is under the partial minimum, so it is counted while the chatter still fits
        assert "a-report " + "r" * 6_000 in out
        assert "b-report " + "s" * 4_000 in out
        assert "a-chatter " in out and "b-chatter " in out
        assert "c-report" not in out
        assert "_(1 block omitted (seq 5) — get_cycle_events(cycle_number=42) lists it.)_" in out
        assert len(out) <= 17_500

    def test_first_block_that_does_not_fit_gets_a_tail_partial(self) -> None:
        blocks = [
            _block(0, "text", "mine"),
            _block(1, "text", "HEAD " + "r" * 20_000 + " TAIL", parent="a"),
            _block(2, "text", "small " + "t" * 100, parent="b"),
        ]
        out = format_reasoning(blocks, cycle_number=5, max_chars=8_000)
        assert out is not None
        # The tail of the oversize block renders behind a marker with the exact fetch
        assert "[seq 1 · subagent]\n… (+" in out
        assert (
            "get_cycle_events(cycle_number=5, seq=1, max_content_chars=0) returns it in full)\n"
            in out
        )
        assert out.rstrip().endswith(" TAIL") or " TAIL\n\n" in out
        assert "HEAD " not in out
        # Nothing else is admitted after the partial
        assert "small " not in out
        assert len(out) <= 8_000

    def test_oversized_agent_block_gets_the_tail_partial(self) -> None:
        blocks = [_block(0, "text", "HEAD " + "x" * 200_000 + " END")]
        out = format_reasoning(blocks, cycle_number=2, max_chars=10_000)
        assert out is not None
        assert out.startswith("[seq 0]\n… (+")
        assert (
            "get_cycle_events(cycle_number=2, seq=0, max_content_chars=0) returns it in full)"
            in out
        )
        assert out.endswith(" END")
        assert "HEAD" not in out
        assert len(out) <= 10_000

    def test_overflowing_agent_words_keep_the_end_of_the_cycle(self) -> None:
        """A harness that attributes everything to the agent must not render the
        first N chars and drop the decisions at the end."""
        blocks = [_block(i, "text", f"L{i} " + "x" * 1000) for i in range(10)]
        out = format_reasoning(blocks, cycle_number=3, max_chars=4_500)
        assert out is not None
        assert "L9 " in out and "L8 " in out and "L7 " in out
        assert "L0 " not in out
        assert "blocks omitted between seq 0 and" in out
        assert len(out) <= 4_500


def _call(tool: str, args: str, *, error: str | None = None, subagent: str = "") -> ToolCallRecord:
    return ToolCallRecord(
        id="t", cycle_id="c", tool_name=tool, args_json=args, error=error, subagent_name=subagent
    )


class TestFormatDeletedNotes:
    def test_lists_deleted_keys_once(self) -> None:
        calls = [
            _call("save_note", '{"key": "thesis", "content": "abc"}'),
            _call("delete_note", '{"key": "old"}'),
            _call("delete_note", '{"key": "old"}'),
            _call("delete_note", '{"key": "stale"}'),
        ]
        assert format_deleted_notes(calls) == "- old\n- stale"

    def test_ignores_failed_and_subagent_deletes(self) -> None:
        calls = [
            _call("delete_note", '{"key": "a"}', error="No session context"),
            _call("delete_note", '{"key": "b"}', subagent="researcher"),
        ]
        assert format_deleted_notes(calls) is None
        assert format_deleted_notes([]) is None


class TestBuildUserPromptReasoning:
    def test_reasoning_and_deletions_sections(self) -> None:
        prompt = _render(
            cycles=[
                CycleCapture(
                    9,
                    "Did things",
                    "More things",
                    reasoning="[seq 0]\nI looked at NVDA.",
                    note_deletions="- stale_thesis",
                )
            ],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "## Agent's Reasoning in Cycle 9\n" in prompt
        assert "[seq 0]\nI looked at NVDA." in prompt
        assert "## Notes Deleted This Cycle\n\n- stale_thesis" in prompt
        assert "Carry every accumulated section forward" in prompt
        assert "event_type='text' (the agent's narration)" not in prompt

    def test_falls_back_to_the_tool_without_reasoning(self) -> None:
        prompt = _render(
            cycles=[CycleCapture(9, "", "")],
            strategy_text="Buy dips",
            current_memory=None,
            now=datetime.now(UTC),
        )
        assert "Agent's Reasoning" not in prompt
        assert "Notes Deleted" not in prompt
        assert "event_type='text' (the agent's narration)" in prompt
        assert "Carry every accumulated section forward" in prompt


class TestBuildUserPromptBacklog:
    def _prompt(self) -> str:
        return _render(
            cycles=[
                CycleCapture(4, "Sold KO", "Rebuy KO", reasoning="[seq 1]\nKO fills at the bid."),
                CycleCapture(5, "Held", "Wait", operator_messages="Trim TSLA."),
                CycleCapture(7, "Bought PEP", "Watch PEP", note_deletions="- KO_PLAN"),
            ],
            strategy_text="Buy dips",
            current_memory="Existing memory.",
            now=datetime.now(UTC),
        )

    def test_every_cycle_summary_but_only_the_newest_plan(self) -> None:
        prompt = self._prompt()
        assert "Latest completed cycle: 7" in prompt
        assert "## Cycle Outputs" in prompt
        assert "### Cycle 4\n\n**Summary:** Sold KO" in prompt
        assert "### Cycle 5\n\n**Summary:** Held" in prompt
        assert "**Plan for next cycle:** Watch PEP" in prompt
        assert "Rebuy KO" not in prompt
        assert "## Latest Cycle Output" not in prompt

    def test_sections_label_their_cycle(self) -> None:
        prompt = self._prompt()
        assert "## Agent's Reasoning in Cycles 4\u20137" in prompt
        assert "### Cycle 4\n\n[seq 1]\nKO fills at the bid." in prompt
        assert "## Notes Deleted in These Cycles\n\n### Cycle 7\n\n- KO_PLAN" in prompt
        assert "## Messages Received in These Cycles" in prompt
        assert "### Cycle 5\n\nTrim TSLA." in prompt

    def test_instruction_spans_the_backlog(self) -> None:
        prompt = self._prompt()
        assert "Capture what the agent learned in cycles 4\u20137" in prompt
        assert "fit the one ~10,000-character budget" in prompt
        assert "keep only the correction, wherever the claim appears" in prompt
        assert "Carry every accumulated section forward" in prompt

    def test_needs_a_cycle(self) -> None:
        with pytest.raises(ValueError):
            _render(cycles=[], strategy_text="Buy dips", current_memory=None, now=datetime.now(UTC))


class TestFormatBacklogReasoning:
    def test_single_cycle_gets_the_whole_budget(self) -> None:
        blocks = [_block(0, "text", "a" * 900), _block(1, "text", "b" * 900, parent="t1")]
        assert format_backlog_reasoning([(3, blocks)], max_chars=1500) == [
            format_reasoning(blocks, cycle_number=3, max_chars=1500)
        ]

    def test_light_cycle_leaves_its_share_to_the_heavy_one(self) -> None:
        light = [_block(0, "text", "short note")]
        heavy = [_block(0, "text", "own words"), _block(1, "text", "x" * 7000, parent="t1")]
        shown = format_backlog_reasoning([(8, heavy), (9, light)], max_chars=8000)
        assert shown[1] == "[seq 0]\nshort note"
        assert shown[0] is not None
        assert "x" * 7000 in shown[0]  # more than an even 4,000 share
        assert sum(len(t or "") for t in shown) <= 8000

    def test_cycle_without_reasoning_is_none(self) -> None:
        assert format_backlog_reasoning(
            [(1, []), (2, [_block(0, "text", "hi")])], max_chars=1000
        ) == [None, "[seq 0]\nhi"]


def _memory_harness(memory: str = "m") -> AsyncMock:
    harness = harness_mock()
    harness.run.return_value = AgentResult(
        output="o", structured_output=LightDreamResult(memory=memory)
    )
    harness.model = "sonnet"
    harness.effort = "medium"
    return harness


async def _dream(
    store: TrackingStore,
    strategy: Strategy,
    sid: str,
    harness: AsyncMock,
    *,
    settings: Settings | None = None,
    health: SleepAgentHealth | MagicMock | None = None,
) -> None:
    settings = settings or Settings(light_dream_enabled=True)
    await maybe_light_dream(
        make_dream_deps(
            store,
            session_id=sid,
            strategy=strategy,
            settings=settings,
            risk_overrides=settings.risk,
        ),
        harness=harness,
        health=health or make_health(),
    )


async def _session_with_pending_cycle(store: TrackingStore, **report: str) -> tuple[str, str]:
    sid = await store.create_session("s1", "test", "noop", "noop")
    return sid, await seed_report_cycle(store, sid, **report)


class TestMaybeLightDreamGating:
    async def test_noop_harness_returns_early(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        """SCRIPTED parents resolve sleep roles to NOOP — skip rather than run a no-op LLM."""
        sid, _ = await _session_with_pending_cycle(tracking_store)
        harness = _memory_harness()
        harness.harness_type = AgentHarnessType.NOOP
        await _dream(tracking_store, strategy, sid, harness)
        harness.run.assert_not_called()

    async def test_nothing_pending_returns_early(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, cid = await _session_with_pending_cycle(tracking_store)
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="existing memory", cycle_id=cid, cycle_number=1
        )
        harness = _memory_harness()
        await _dream(tracking_store, strategy, sid, harness)
        harness.run.assert_not_called()


# ── maybe_light_dream happy path ─────────────────────────────────────────────


class TestMaybeLightDreamHappyPath:
    async def test_runs_and_persists_memory(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, cid = await _session_with_pending_cycle(tracking_store, summary="Bought AAPL")
        harness = _memory_harness("Agent is building AAPL thesis.")

        await _dream(tracking_store, strategy, sid, harness)

        # Its own cap, not what's left of a sleep.
        assert harness.run.call_args.kwargs["timeout"] == _LIGHT_DREAM_TIMEOUT
        assert await tracking_store.get_running_memory(sid) == "Agent is building AAPL thesis."
        history = await tracking_store.get_running_memory_history(sid)
        assert len(history) == 1
        assert history[0]["cycle_number"] == 1
        assert history[0]["cycle_id"] == cid
        assert history[0]["content"] == "Agent is building AAPL thesis."
        # The list excludes the prompt; fetch the full entry.
        entry = await tracking_store.get_running_memory_entry(history[0]["id"])
        assert entry is not None
        assert entry["prompt"]

    async def test_prompt_carries_reasoning_and_deletions(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, cid = await _session_with_pending_cycle(tracking_store)
        await tracking_store.append_event(
            cid, seq=0, event_type="text", content="Checking the ladder first."
        )
        await tracking_store.append_event(cid, seq=1, event_type="tool_call", content="{}")
        await tracking_store.append_event(
            cid, seq=2, event_type="thinking", content="T346 is the liquid strike."
        )
        await tracking_store.log_tool_call(
            cid, "save_note", '{"key": "BOOK", "content": "eight positions"}', 5
        )
        await tracking_store.log_tool_call(cid, "delete_note", '{"key": "KROGER_PLAYBOOK"}', 5)
        await tracking_store.log_tool_call(
            cid,
            "save_note",
            '{"key": "scratch", "content": "x"}',
            5,
            role=AgentRole.AGENT,
            subagent_name="researcher",
        )
        harness = _memory_harness()

        await _dream(tracking_store, strategy, sid, harness)

        prompt = harness.run.call_args.kwargs["prompt"]
        assert "## Agent's Reasoning in Cycle 1" in prompt
        assert (
            "[seq 0]\nChecking the ladder first.\n\n[seq 2 · thinking]\nT346 is the liquid strike."
            in prompt
        )
        assert "## Notes Deleted This Cycle\n\n- KROGER_PLAYBOOK" in prompt
        assert "- BOOK" not in prompt
        assert "scratch" not in prompt

    async def test_no_result_records_health_failure(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        """An expected API error surfaces as parsed=None — the degraded-health
        counter must see it (it never raises, so _run_sleep_agent can't)."""
        sid, _ = await _session_with_pending_cycle(tracking_store)
        harness = _memory_harness()
        harness.run.return_value = AgentResult(
            output="", exit_code=1, error="api down", metadata={}
        )
        health = MagicMock()

        await _dream(tracking_store, strategy, sid, harness, health=health)

        health.record.assert_called_once()
        assert health.record.call_args.kwargs["ok"] is False

    async def test_oversized_memory_saved_in_full(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        """Memory well over the size target is persisted whole (never truncated,
        never discarded) — losing durable content is worse than an oversized memory."""
        sid, _ = await _session_with_pending_cycle(tracking_store)
        oversized = "x" * (_MAX_MEMORY_CHARS * 2)

        with structlog.testing.capture_logs() as captured:
            await _dream(tracking_store, strategy, sid, _memory_harness(oversized))

        assert await tracking_store.get_running_memory(sid) == oversized
        events = [line["event"] for line in captured]
        assert "light_dream_completed" in events
        assert "light_dream_no_result" not in events

    async def test_prompt_includes_dream_journal_and_operator_messages(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, cid = await _session_with_pending_cycle(tracking_store, summary="Researched NVDA")
        msg_id = await tracking_store.add_operator_message(sid, "Focus on NVDA today")
        await tracking_store.acknowledge_messages(sid, cid, [msg_id])
        review = await seed_dream(tracking_store, sid, cid)
        await complete_seeded_dream(
            tracking_store,
            review,
            status="completed",
            duration_ms=1,
            assessment="Entry timing is solid. Consider tighter stops.",
        )
        harness = _memory_harness()

        await _dream(tracking_store, strategy, sid, harness)

        prompt = harness.run.call_args.kwargs["prompt"]
        assert "Focus on NVDA today" in prompt
        assert "Messages Received This Cycle" in prompt
        assert "Entry timing is solid" in prompt
        assert "Standing Background Review" in prompt

    async def test_prompt_is_the_replay_gather(
        self, tracking_store: TrackingStore, strategy: Strategy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prod runs with exactly the prompt the replay gather builds."""
        sid, _ = await _session_with_pending_cycle(tracking_store, summary="Researched NVDA")
        await tracking_store.save_note(sid, "watchlist", "AAPL, NVDA")
        now = datetime.now(UTC)
        monkeypatch.setattr("printer.agents.sleep.light_dream.datetime", frozen_datetime(now))
        settings = Settings(light_dream_enabled=True)
        gathered = await gather_light_dream(tracking_store, sid, strategy, settings, now=now)
        harness = _memory_harness()

        await _dream(tracking_store, strategy, sid, harness, settings=settings)

        assert gathered is not None
        assert harness.run.call_args.kwargs["prompt"] == gathered.user_prompt

    async def test_prompt_includes_agent_notes(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, _ = await _session_with_pending_cycle(tracking_store)
        await tracking_store.save_note(sid, "watchlist", "AAPL, NVDA")
        harness = _memory_harness()

        await _dream(tracking_store, strategy, sid, harness)

        prompt = harness.run.call_args.kwargs["prompt"]
        assert "Agent's Current Notes" in prompt
        assert "AAPL, NVDA" in prompt

    async def test_harness_failure_leaves_memory_unchanged(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, _ = await _session_with_pending_cycle(tracking_store)
        harness = _memory_harness()
        harness.run.side_effect = RuntimeError("crash")

        await _dream(tracking_store, strategy, sid, harness)

        assert await tracking_store.get_running_memory(sid) is None


class TestMaybeLightDreamBacklog:
    async def test_folds_in_cycles_a_missed_run_left_behind(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        sid, c1 = await _session_with_pending_cycle(tracking_store, summary="Captured already")
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="memo", cycle_id=c1, cycle_number=1
        )
        c2 = await seed_report_cycle(tracking_store, sid, summary="Missed one", plan="Old plan")
        await tracking_store.append_event(c2, seq=0, event_type="text", content="KO fills at bid.")
        failed = await create_test_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(failed, CycleStatus.FAILED, error="boom")
        c4 = await seed_report_cycle(tracking_store, sid, summary="Newest", plan="New plan")
        harness = _memory_harness()

        await _dream(tracking_store, strategy, sid, harness)

        prompt = harness.run.call_args.kwargs["prompt"]
        assert "Captured already" not in prompt
        assert "### Cycle 2\n\n**Summary:** Missed one" in prompt
        assert "### Cycle 4\n\n**Summary:** Newest" in prompt
        assert "**Plan for next cycle:** New plan" in prompt
        assert "Old plan" not in prompt
        assert "### Cycle 2\n\n[seq 0]\nKO fills at bid." in prompt
        history = await tracking_store.get_running_memory_history(sid)
        assert (history[0]["cycle_id"], history[0]["cycle_number"]) == (c4, 4)

        await _dream(tracking_store, strategy, sid, harness)
        harness.run.assert_called_once()

    async def test_a_backlog_over_the_cap_drains_oldest_first(
        self, tracking_store: TrackingStore, strategy: Strategy
    ) -> None:
        """Every pending cycle is captured exactly once: a run takes the oldest
        six and flags the catch-up; the next continues where it stopped."""
        sid, c1 = await _session_with_pending_cycle(tracking_store)
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="memo", cycle_id=c1, cycle_number=1
        )
        newest, last = _MAX_BACKLOG_CYCLES + 1, _MAX_BACKLOG_CYCLES + 2
        for _ in range(2, last + 1):
            await seed_report_cycle(tracking_store, sid)
        harness = _memory_harness()

        with structlog.testing.capture_logs() as captured:
            await _dream(tracking_store, strategy, sid, harness)
            await _dream(tracking_store, strategy, sid, harness)

        first, second = (call.kwargs["prompt"] for call in harness.run.call_args_list)
        assert f"Capture what the agent learned in cycles 2\u2013{newest}," in first
        assert f"The agent has since reached cycle {last};" in first
        assert f"Capture what the agent learned in cycle {last}." in second
        history = await tracking_store.get_running_memory_history(sid)
        assert [h["cycle_number"] for h in history] == [last, newest, 1]
        [warning] = [e for e in captured if e["event"] == "light_dream_catching_up"]
        assert (warning["oldest"], warning["newest"], warning["latest"]) == (2, newest, last)


# ── Store integration ────────────────────────────────────────────────────────


class TestGetMessagesForCycle:
    async def test_returns_messages_for_cycle(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        msg_id = await tracking_store.add_operator_message(sid, "Focus on AAPL")
        await tracking_store.acknowledge_messages(sid, "c1", [msg_id])

        result = await tracking_store.get_messages_for_cycle(sid, "c1")
        assert len(result) == 1
        assert result[0].message == "Focus on AAPL"

    async def test_excludes_other_cycles(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        msg1 = await tracking_store.add_operator_message(sid, "Old message")
        await tracking_store.acknowledge_messages(sid, "c1", [msg1])
        msg2 = await tracking_store.add_operator_message(sid, "New message")
        await tracking_store.acknowledge_messages(sid, "c2", [msg2])

        result = await tracking_store.get_messages_for_cycle(sid, "c2")
        assert len(result) == 1
        assert result[0].message == "New message"

    async def test_returns_empty_when_none(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        result = await tracking_store.get_messages_for_cycle(sid, "c1")
        assert result == []


class TestRunningMemoryStore:
    async def test_get_returns_none_initially(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        result = await tracking_store.get_running_memory(sid)
        assert result is None

    async def test_update_and_get(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Agent is bullish on AAPL.",
            cycle_id="c1",
            cycle_number=1,
        )
        result = await tracking_store.get_running_memory(sid)
        assert result == "Agent is bullish on AAPL."

    async def test_update_overwrites(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="Version 1", cycle_id="c1", cycle_number=1
        )
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="Version 2", cycle_id="c2", cycle_number=2
        )
        result = await tracking_store.get_running_memory(sid)
        assert result == "Version 2"

    async def test_history_appended(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Version 1",
            cycle_id="c1",
            cycle_number=1,
            duration_ms=100,
        )
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Version 2",
            cycle_id="c2",
            cycle_number=2,
            duration_ms=200,
        )
        history = await tracking_store.get_running_memory_history(sid)
        assert len(history) == 2
        # Newest first
        assert history[0]["content"] == "Version 2"
        assert history[0]["cycle_number"] == 2
        assert history[0]["duration_ms"] == 200
        assert history[1]["content"] == "Version 1"
        assert history[1]["cycle_number"] == 1

    async def test_history_count(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        assert await tracking_store.count_running_memory_history(sid) == 0
        await seed_light_dream_entry(
            tracking_store, session_id=sid, content="V1", cycle_id="c1", cycle_number=1
        )
        assert await tracking_store.count_running_memory_history(sid) == 1

    async def test_run_id_used_as_history_id(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        entry_id = await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Content",
            cycle_id="c1",
            cycle_number=1,
            run_id="custom-run-id",
        )
        assert entry_id == "custom-run-id"
        history = await tracking_store.get_running_memory_history(sid)
        assert history[0]["id"] == "custom-run-id"

    async def test_run_id_generated_when_empty(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        entry_id = await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Content",
            cycle_id="c1",
            cycle_number=1,
        )
        assert entry_id  # Non-empty, auto-generated
        history = await tracking_store.get_running_memory_history(sid)
        assert history[0]["id"] == entry_id


# ── Prompt injection ─────────────────────────────────────────────────────────


class TestRunningMemoryPromptInjection:
    def test_no_memory_omits_section(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=_make_account()),
            memory=MemoryContext(notes_budget_chars=NOTES_BUDGET, running_memory=None),
        )
        assert "Running Memory" not in ctx

    def test_with_memory_includes_section(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=_make_account()),
            memory=MemoryContext(
                notes_budget_chars=NOTES_BUDGET,
                running_memory="Agent bought AAPL at $187 on dip thesis.",
            ),
        )
        assert "Running Memory" in ctx
        assert "Agent bought AAPL at $187" in ctx
        assert "cannot edit or delete" in ctx

    def test_memory_before_notes(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=_make_account()),
            memory=MemoryContext(
                notes_budget_chars=NOTES_BUDGET, running_memory="Some memory content"
            ),
        )
        mem_pos = ctx.index("Running Memory")
        notes_pos = ctx.index("Your Notes")
        assert mem_pos < notes_pos


# ── Tool set validation ──────────────────────────────────────────────────────


class TestLightDreamTools:
    def test_includes_cycle_events(self) -> None:
        assert "get_cycle_events" in LIGHT_DREAM_TOOLS

    def test_includes_cycle_prompt(self) -> None:
        assert "get_cycle_prompt" in LIGHT_DREAM_TOOLS

    def test_includes_session_metrics(self) -> None:
        assert "get_session_metrics" in LIGHT_DREAM_TOOLS

    def test_includes_notes(self) -> None:
        assert "get_notes" in LIGHT_DREAM_TOOLS
        assert "get_note" in LIGHT_DREAM_TOOLS

    def test_includes_running_memory(self) -> None:
        assert "get_running_memory" in LIGHT_DREAM_TOOLS

    def test_excludes_write_tools(self) -> None:
        assert "save_note" not in LIGHT_DREAM_TOOLS
        assert "delete_note" not in LIGHT_DREAM_TOOLS
        assert "place_order" not in LIGHT_DREAM_TOOLS


# ── System prompt in _how_you_work ───────────────────────────────────────────


class TestDreamScreenStore:
    async def test_create_and_get(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        screen_id = await seed_dream_screen(
            tracking_store, sid, "c1", approved=False, reason="Not enough activity", duration_ms=500
        )
        screen = await tracking_store.get_dream_screen(screen_id)
        assert screen is not None
        assert screen["approved"] == 0
        assert screen["reason"] == "Not enough activity"
        assert screen["duration_ms"] == 500

    async def test_approved_screen(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        screen_id = await seed_dream_screen(
            tracking_store, sid, "c1", approved=True, reason="Significant trades"
        )
        screen = await tracking_store.get_dream_screen(screen_id)
        assert screen is not None
        assert screen["approved"] == 1

    async def test_list_screens(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        await seed_dream_screen(tracking_store, sid, "c1", approved=False, reason="No")
        await seed_dream_screen(tracking_store, sid, "c2", approved=True, reason="Yes")
        screens = await tracking_store.get_session_dream_screens(sid)
        assert len(screens) == 2
        count = await tracking_store.count_session_dream_screens(sid)
        assert count == 2

    async def test_run_id_used(self, tracking_store: TrackingStore) -> None:
        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        screen_id = await seed_dream_screen(
            tracking_store, sid, "c1", approved=False, run_id="custom-screen-id"
        )
        assert screen_id == "custom-screen-id"
        screen = await tracking_store.get_dream_screen("custom-screen-id")
        assert screen is not None


class TestGetRunningMemoryEntry:
    async def test_returns_entry(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        entry_id = await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Memory content",
            cycle_id="c1",
            cycle_number=3,
            run_id="rm-1",
        )
        entry = await tracking_store.get_running_memory_entry(entry_id)
        assert entry is not None
        assert entry["content"] == "Memory content"
        assert entry["cycle_number"] == 3

    async def test_returns_none_for_missing(self, tracking_store: TrackingStore) -> None:
        entry = await tracking_store.get_running_memory_entry("nonexistent")
        assert entry is None


# ── System prompt ────────────────────────────────────────────────────────────


class TestSystemPrompt:
    def test_running_memory_mentioned_in_system_rules(self) -> None:
        from printer.config import RiskLimits
        from printer.prompts.system_rules import SystemRulesParams, build_system_rules

        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "running memory" in rules.lower()

    def test_skeptical_memory_in_system_rules(self) -> None:
        from printer.config import RiskLimits
        from printer.prompts.system_rules import SystemRulesParams, build_system_rules

        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "hints" in rules.lower()
        assert "stale" in rules.lower()


class TestSleepAgentHealth:
    def _health(self) -> tuple[SleepAgentHealth, AlertManager]:
        am = AlertManager(None)
        am.send_nowait = MagicMock()  # type: ignore[method-assign]
        return SleepAgentHealth(am, session_id="s1", strategy="strat"), am

    def test_alerts_after_three_consecutive_failures(self) -> None:
        health, am = self._health()
        health.record("light_dream", ok=False, error="boom")
        health.record("light_dream", ok=False, error="boom")
        am.send_nowait.assert_not_called()
        health.record("light_dream", ok=False, error="boom again")
        am.send_nowait.assert_called_once()
        event, _title, body = am.send_nowait.call_args.args
        assert event is AlertEvent.SLEEP_AGENT_DEGRADED
        assert "light_dream" in body
        assert "3 consecutive failures" in body
        assert "boom again" in body

    def test_success_resets_counter(self) -> None:
        health, am = self._health()
        health.record("dreamer", ok=False)
        health.record("dreamer", ok=False)
        health.record("dreamer", ok=True)
        health.record("dreamer", ok=False)
        health.record("dreamer", ok=False)
        am.send_nowait.assert_not_called()

    def test_roles_tracked_independently(self) -> None:
        health, am = self._health()
        health.record("dreamer", ok=False)
        health.record("light_dream", ok=False)
        health.record("dreamer", ok=False)
        health.record("light_dream", ok=False)
        am.send_nowait.assert_not_called()
