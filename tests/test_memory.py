"""Tests for the agent memory system (persistent notes across cycles)."""

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import structlog

from printer.config import RiskLimits, effective_notes_budget
from printer.core.cycle import cycle_budgets
from printer.harnesses.models import CycleReport
from printer.mcp.errors import BenignToolError
from printer.mcp.state import PredictionServerState
from printer.mcp.tools.notes import get_notes, save_note
from printer.prompts.builder import (
    LiveCycleState,
    MemoryContext,
    format_notes,
    format_operator_messages,
)
from printer.prompts.system_rules import SystemRulesParams, build_system_rules
from printer.tracking.models import AgentNote, NotesBudgetError, OperatorMessage, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.models import MarketClock, StrategyAccount
from tests.helpers import (
    cycle_prompt,
    make_arrival,
    make_base_state_kwargs,
    make_ctx,
    make_settings,
    make_strategy,
)


def _default_live(**overrides: Any) -> LiveCycleState:
    return LiveCycleState(
        account=StrategyAccount(
            strategy_name="test",
            invested=Decimal("50000"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        ),
        market_clock=MarketClock(
            timestamp=datetime.now(UTC),
            is_open=True,
            next_open=datetime.now(UTC),
            next_close=datetime.now(UTC),
        ),
        **overrides,
    )


def _incrementing_now(start: datetime | None = None) -> object:
    """Return a mock side_effect that returns incrementing UTC datetimes."""
    ts = start or datetime(2026, 1, 1, tzinfo=UTC)
    counter = [ts]

    def _now(tz: object = None) -> datetime:
        current = counter[0]
        counter[0] = current + timedelta(seconds=1)
        return current

    return _now


class TestAgentMemoryStore:
    async def test_save_and_get_notes(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("sess-a", "watchlist", "AAPL, MSFT, GOOG")
        await tracking_store.save_note("sess-a", "regime", "Risk-on, tech leading")

        notes = await tracking_store.get_notes("sess-a")
        assert len(notes) == 2
        keys = {n.key for n in notes}
        assert keys == {"watchlist", "regime"}

    async def test_save_note_upsert(self, tracking_store: TrackingStore) -> None:
        with patch("printer.tracking._helpers.datetime") as mock_dt:
            mock_dt.now = _incrementing_now()
            mock_dt.fromisoformat = datetime.fromisoformat
            await tracking_store.save_note("sess-a", "thesis", "Buy AAPL at $180")
            await tracking_store.save_note("sess-a", "thesis", "Buy AAPL at $175, revised target")

        notes = await tracking_store.get_notes("sess-a")
        assert len(notes) == 1
        assert notes[0].content == "Buy AAPL at $175, revised target"

    async def test_delete_note_existing(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("sess-a", "old", "stale data")
        assert await tracking_store.delete_note("sess-a", "old") is True
        assert await tracking_store.get_notes("sess-a") == []

    async def test_delete_note_missing(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.delete_note("sess-a", "nonexistent") is False

    async def test_notes_scoped_to_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("sess-alpha", "key1", "alpha data")
        await tracking_store.save_note("sess-beta", "key1", "beta data")

        alpha_notes = await tracking_store.get_notes("sess-alpha")
        beta_notes = await tracking_store.get_notes("sess-beta")

        assert len(alpha_notes) == 1
        assert alpha_notes[0].content == "alpha data"
        assert len(beta_notes) == 1
        assert beta_notes[0].content == "beta data"

    async def test_notes_ordered_by_updated_at_desc(self, tracking_store: TrackingStore) -> None:
        with patch("printer.tracking._helpers.datetime") as mock_dt:
            mock_dt.now = _incrementing_now()
            mock_dt.fromisoformat = datetime.fromisoformat
            await tracking_store.save_note("s", "first", "1")
            await tracking_store.save_note("s", "second", "2")
            await tracking_store.save_note("s", "third", "3")

        notes = await tracking_store.get_notes("s")
        assert [n.key for n in notes] == ["third", "second", "first"]

    async def test_empty_notes(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.get_notes("nonexistent-session") == []

    async def test_get_note_single(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("s", "thesis", "Buy AAPL")
        note = await tracking_store.get_note("s", "thesis")
        assert note is not None
        assert note.key == "thesis"
        assert note.content == "Buy AAPL"

    async def test_get_note_not_found(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.get_note("s", "nonexistent") is None


class TestNotesPromptInjection:
    def test_notes_section_rendered(self) -> None:
        notes = [
            AgentNote(session_id="s", key="watchlist", content="AAPL, MSFT"),
            AgentNote(session_id="s", key="regime", content="Risk-on"),
        ]
        result = cycle_prompt(live=_default_live(notes=notes))
        assert "## Your Notes" in result
        assert "### watchlist (0s ago)\n<note>\nAAPL, MSFT\n</note>" in result
        assert "### regime (0s ago)\n<note>\nRisk-on\n</note>" in result

    def test_notes_section_shown_when_empty(self) -> None:
        result = cycle_prompt(live=_default_live(notes=[]))
        assert "## Your Notes" in result
        assert "No notes yet." in result

    def test_notes_section_shown_when_none(self) -> None:
        result = cycle_prompt(live=_default_live())
        assert "## Your Notes" in result
        assert "No notes yet." in result


class TestFormatNotes:
    def test_empty_list(self) -> None:
        assert format_notes([], now=datetime.now(UTC)) == "No notes yet."
        assert format_notes([], budget_chars=100, now=datetime.now(UTC)) == "No notes yet."

    def test_single_note(self) -> None:
        notes = [AgentNote(session_id="s", key="k", content="v")]
        assert format_notes(notes, now=datetime.now(UTC)) == "### k (0s ago)\n<note>\nv\n</note>"

    def test_read_only_render_has_no_header_and_never_warns(self) -> None:
        notes = [
            AgentNote(session_id="s", key="watchlist", content="AAPL, MSFT, GOOG"),
            AgentNote(session_id="s", key="legacy", content="L" * 45_000),
        ]
        with structlog.testing.capture_logs() as logs:
            result = format_notes(notes, now=datetime.now(UTC))
        assert result.startswith("### watchlist (0s ago)\n<note>\nAAPL, MSFT, GOOG\n</note>")
        assert "L" * 45_000 in result
        assert "chars" not in result
        assert not logs

    def test_owner_header_states_usage_against_budget(self) -> None:
        notes = [
            AgentNote(session_id="s", key="watchlist", content="AAPL, MSFT"),
            AgentNote(session_id="s", key="regime", content="Risk-on"),
        ]
        result = format_notes(notes, budget_chars=40_000, now=datetime.now(UTC))
        assert result.startswith("_(2 notes · 17 of 40,000 chars.)_\n\n### watchlist")
        assert "<note>\nRisk-on\n</note>" in result

    def test_header_says_note_singular(self) -> None:
        notes = [AgentNote(session_id="s", key="k", content="v")]
        assert format_notes(notes, budget_chars=1_000, now=datetime.now(UTC)).startswith(
            "_(1 note · 1 of 1,000 chars.)_"
        )

    def test_every_note_renders_in_full_even_over_budget(self) -> None:
        """No trimming, ever — the budget is enforced on save, not on render."""
        big = "B" * 30_000
        notes = [
            AgentNote(session_id="s", key="big", content=big),
            AgentNote(session_id="s", key="small", content="x"),
        ]
        result = format_notes(notes, budget_chars=16_000, now=datetime.now(UTC))
        assert big in result
        assert "<note>\nx\n</note>" in result
        assert "get_note" not in result

    def test_over_budget_header_and_operator_warning(self) -> None:
        notes = [AgentNote(session_id="s", key="legacy", content="L" * 45_000)]
        with structlog.testing.capture_logs() as logs:
            result = format_notes(notes, budget_chars=40_000, now=datetime.now(UTC))
        assert result.startswith(
            "_(1 note · 45,000 of 40,000 chars — over budget: only saves that shrink "
            "the total are accepted until you're under it.)_"
        )
        assert [e for e in logs if e["event"] == "notes_over_budget"] == [
            {
                "event": "notes_over_budget",
                "log_level": "warning",
                "notes": 1,
                "total_chars": 45_000,
                "budget": 40_000,
            }
        ]


async def _total(store: TrackingStore, session_id: str) -> int:
    return sum(len(n.content) for n in await store.get_notes(session_id))


class TestNotesBudgetStore:
    async def test_growth_past_budget_is_refused_and_writes_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        assert await tracking_store.save_note("s", "a", "x" * 30, budget_chars=40) == 30
        with pytest.raises(NotesBudgetError) as exc:
            await tracking_store.save_note("s", "b", "y" * 20, budget_chars=40)
        assert exc.value.total == 50
        assert exc.value.budget == 40
        # Every note, as the store would look with the write applied, largest first
        assert exc.value.sizes == [("a", 30), ("b", 20)]
        assert [n.key for n in await tracking_store.get_notes("s")] == ["a"]
        assert await _total(tracking_store, "s") == 30

    async def test_over_budget_store_ratchets_down_only(
        self, tracking_store: TrackingStore
    ) -> None:
        # Written before the budget applied (or before it was lowered)
        assert await tracking_store.save_note("s", "a", "x" * 50) == 50
        # Shrinking is always accepted, even while still over
        await tracking_store.save_note("s", "a", "x" * 45, budget_chars=40)
        # Same size is not growth — editing in place stays possible
        await tracking_store.save_note("s", "a", "y" * 45, budget_chars=40)
        with pytest.raises(NotesBudgetError):
            await tracking_store.save_note("s", "a", "x" * 46, budget_chars=40)
        with pytest.raises(NotesBudgetError):
            await tracking_store.save_note("s", "b", "z", budget_chars=40)
        assert (await tracking_store.get_note("s", "a")).content == "y" * 45  # type: ignore[union-attr]

    async def test_script_state_is_exempt_uncounted_and_unlisted(
        self, tracking_store: TrackingStore
    ) -> None:
        assert (
            await tracking_store.save_note("s", "__script:state", "s" * 500, budget_chars=40) == 0
        )
        assert await tracking_store.save_note("s", "a", "x" * 30, budget_chars=40) == 30
        assert [n.key for n in await tracking_store.get_notes("s")] == ["a"]
        assert await tracking_store.count_notes("s") == 1
        assert (await tracking_store.get_note("s", "__script:state")).content == "s" * 500  # type: ignore[union-attr]

    async def test_prefix_match_is_literal(self, tracking_store: TrackingStore) -> None:
        """A key that only matches the script prefix under LIKE wildcards counts."""
        assert await tracking_store.save_note("s", "abscript:z", "x" * 35, budget_chars=40) == 35
        with pytest.raises(NotesBudgetError):
            await tracking_store.save_note("s", "b", "y" * 10, budget_chars=40)

    async def test_concurrent_saves_share_one_check(self, tracking_store: TrackingStore) -> None:
        results = await asyncio.gather(
            tracking_store.save_note("s", "a", "x" * 30, budget_chars=40),
            tracking_store.save_note("s", "b", "y" * 30, budget_chars=40),
            return_exceptions=True,
        )
        assert sorted(type(r).__name__ for r in results) == ["NotesBudgetError", "int"]
        assert await _total(tracking_store, "s") == 30


class TestNotesTools:
    async def _ctx(
        self, tracking_store: TrackingStore, budget: int, *, unrestricted: bool = False
    ) -> Any:
        base = await make_base_state_kwargs(
            tracking_store,
            session_id="tool-session",
            settings_factory=lambda **kw: make_settings(max_notes_chars=budget, **kw),
        )
        base["unrestricted"] = unrestricted
        return make_ctx(PredictionServerState(**base, broker=AsyncMock()))

    async def test_save_reports_usage_against_budget(self, tracking_store: TrackingStore) -> None:
        ctx = await self._ctx(tracking_store, 100)
        status = await save_note(key="thesis", content="t" * 30, ctx=ctx)
        assert (status.status, status.key, status.total_chars, status.budget_chars) == (
            "saved",
            "thesis",
            30,
            100,
        )
        listing = await get_notes(ctx=ctx)
        assert (listing.total_chars, listing.budget_chars) == (30, 100)
        assert [(n.key, n.chars) for n in listing.notes] == [("thesis", 30)]

    async def test_refusal_names_every_note_and_the_recovery(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx = await self._ctx(tracking_store, 100)
        await save_note(key="rulebook", content="r" * 60, ctx=ctx)
        await save_note(key="book", content="b" * 30, ctx=ctx)
        with pytest.raises(BenignToolError) as exc:
            await save_note(key="watchlist", content="w" * 20, ctx=ctx)
        assert str(exc.value) == (
            "Not saved: your notes would total 110 of 100 chars (this note: 20). "
            "Shrink or delete a note, then retry — saves that shrink the total always "
            "succeed. Notes by size: rulebook 60 · book 30 · watchlist 20"
        )
        assert (await get_notes(ctx=ctx)).total_chars == 90

    async def test_refusal_points_at_workspace_files_when_available(
        self, tracking_store: TrackingStore
    ) -> None:
        ctx = await self._ctx(tracking_store, 50, unrestricted=True)
        await save_note(key="a", content="a" * 40, ctx=ctx)
        with pytest.raises(BenignToolError) as exc:
            await save_note(key="b", content="b" * 20, ctx=ctx)
        assert (
            "always succeed. Long reference material belongs in a workspace file with a "
            "pointer in notes. Notes by size: a 40 · b 20"
        ) in str(exc.value)


class TestNotesBudgetInPrompt:
    def test_cycle_context_header_and_system_rules_state_the_budget(self) -> None:
        notes = [AgentNote(session_id="s", key="k", content="v" * 10)]
        context = cycle_prompt(
            live=_default_live(notes=notes), memory=MemoryContext(notes_budget_chars=40_000)
        )
        assert "## Your Notes\n_(1 note · 10 of 40,000 chars.)_\n\n### k" in context
        rules = build_system_rules(
            SystemRulesParams(
                strategy_text="mandate", risk_limits=RiskLimits(), notes_budget=40_000
            )
        )
        assert "within a 40,000-char total: a save\n  that would exceed it is refused" in rules


class TestNotesBudgetResolution:
    def test_strategy_overrides_global(self) -> None:
        settings = make_settings(max_notes_chars=30_000)
        assert effective_notes_budget(settings, None) == 30_000
        assert effective_notes_budget(settings, 12_000) == 12_000
        assert cycle_budgets(make_strategy(), settings).notes_chars == 30_000
        assert cycle_budgets(make_strategy(max_notes_chars=12_000), settings).notes_chars == 12_000

    def test_default_budget(self) -> None:
        assert make_settings().max_notes_chars == 40_000


class TestOperatorMessageStore:
    async def test_add_and_get_messages(self, tracking_store: TrackingStore) -> None:
        msg_id = await tracking_store.add_operator_message("s1", "Scale back positions")
        assert msg_id
        messages = await tracking_store.get_operator_messages("s1")
        assert len(messages) == 1
        assert messages[0].message == "Scale back positions"
        assert messages[0].acknowledged_cycle_id is None

    async def test_get_unacknowledged_oldest_first(self, tracking_store: TrackingStore) -> None:
        with patch("printer.tracking._helpers.datetime") as mock_dt:
            mock_dt.now = _incrementing_now()
            mock_dt.fromisoformat = datetime.fromisoformat
            await tracking_store.add_operator_message("s1", "First")
            await tracking_store.add_operator_message("s1", "Second")
            await tracking_store.add_operator_message("s1", "Third")

        unack = await tracking_store.get_unacknowledged_messages("s1")
        assert [m.message for m in unack] == ["First", "Second", "Third"]

    async def test_acknowledge_messages(self, tracking_store: TrackingStore) -> None:
        id1 = await tracking_store.add_operator_message("s1", "Hello agent")
        id2 = await tracking_store.add_operator_message("s1", "Fix your thesis")

        count = await tracking_store.acknowledge_messages("s1", "cycle-123", [id1, id2])
        assert count == 2

        # No more unacknowledged
        unack = await tracking_store.get_unacknowledged_messages("s1")
        assert unack == []

        # All messages still retrievable
        all_msgs = await tracking_store.get_operator_messages("s1")
        assert len(all_msgs) == 2
        assert all(m.acknowledged_cycle_id == "cycle-123" for m in all_msgs)

    async def test_acknowledge_only_specified_ids(self, tracking_store: TrackingStore) -> None:
        """Messages sent during a cycle should not be acknowledged."""
        id1 = await tracking_store.add_operator_message("s1", "Before cycle")
        _id2 = await tracking_store.add_operator_message("s1", "During cycle")

        # Only acknowledge the first message
        count = await tracking_store.acknowledge_messages("s1", "cycle-1", [id1])
        assert count == 1

        unack = await tracking_store.get_unacknowledged_messages("s1")
        assert len(unack) == 1
        assert unack[0].message == "During cycle"

    async def test_messages_scoped_to_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.add_operator_message("s1", "For session 1")
        await tracking_store.add_operator_message("s2", "For session 2")

        s1_msgs = await tracking_store.get_operator_messages("s1")
        s2_msgs = await tracking_store.get_operator_messages("s2")
        assert len(s1_msgs) == 1
        assert s1_msgs[0].message == "For session 1"
        assert len(s2_msgs) == 1
        assert s2_msgs[0].message == "For session 2"

    async def test_count_operator_messages(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_operator_messages("s1") == 0
        await tracking_store.add_operator_message("s1", "msg1")
        await tracking_store.add_operator_message("s1", "msg2")
        assert await tracking_store.count_operator_messages("s1") == 2

    async def test_pagination(self, tracking_store: TrackingStore) -> None:
        with patch("printer.tracking._helpers.datetime") as mock_dt:
            mock_dt.now = _incrementing_now()
            mock_dt.fromisoformat = datetime.fromisoformat
            for i in range(5):
                await tracking_store.add_operator_message("s1", f"msg-{i}")

        # Newest first by default
        page1 = await tracking_store.get_operator_messages("s1", limit=2, offset=0)
        assert len(page1) == 2
        assert page1[0].message == "msg-4"
        assert page1[1].message == "msg-3"

        page2 = await tracking_store.get_operator_messages("s1", limit=2, offset=2)
        assert len(page2) == 2
        assert page2[0].message == "msg-2"

    async def test_delete_session_cascades(self, tracking_store: TrackingStore) -> None:
        sid = "sess-to-delete"
        await tracking_store.create_session(sid, "test-strat", "noop", "noop")
        await tracking_store.add_operator_message(sid, "will be deleted")
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)

        deleted = await tracking_store.delete_session(sid)
        assert deleted is True
        assert await tracking_store.get_operator_messages(sid) == []


class TestOperatorMessagesPromptInjection:
    def test_messages_section_rendered(self) -> None:
        messages = [
            OperatorMessage(id="m1", session_id="s", message="Scale back positions"),
        ]
        result = cycle_prompt(live=_default_live(operator_messages=messages))
        assert "## Messages & Notices" in result
        assert "Scale back positions" in result
        assert "unread messages from your operator" in result

    def test_no_section_when_empty(self) -> None:
        result = cycle_prompt(live=_default_live(operator_messages=[]))
        assert "## Messages & Notices" not in result

    def test_no_section_when_none(self) -> None:
        result = cycle_prompt(live=_default_live())
        assert "## Messages & Notices" not in result

    def test_messages_ordered_chronologically(self) -> None:
        now = datetime.now(UTC)
        messages = [
            OperatorMessage(
                id="m1",
                session_id="s",
                message="First message",
                created_at=now - timedelta(minutes=10),
            ),
            OperatorMessage(
                id="m2",
                session_id="s",
                message="Second message",
                created_at=now - timedelta(minutes=5),
            ),
        ]
        result = format_operator_messages(messages, now=datetime.now(UTC))
        first_pos = result.index("First message")
        second_pos = result.index("Second message")
        assert first_pos < second_pos

    def test_empty_messages_returns_empty(self) -> None:
        assert format_operator_messages([], now=datetime.now(UTC)) == ""

    def test_section_before_previous_output(self) -> None:
        """Operator messages should appear before previous cycle output for salience."""
        messages = [
            OperatorMessage(id="m1", session_id="s", message="Operator directive"),
        ]
        report = CycleReport(summary="Previous cycle did something", wait_seconds=60)
        result = cycle_prompt(
            live=_default_live(operator_messages=messages),
            arrival=make_arrival(previous_report=report),
        )
        msg_pos = result.index("## Messages & Notices")
        prev_pos = result.index("## Previous Cycle Output")
        assert msg_pos < prev_pos
