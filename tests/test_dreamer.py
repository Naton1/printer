"""Tests for the dreamer system — automated trading journal review during sleep."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import pytest
import structlog

import printer.agents.sleep.dream_deps as dream_deps_module
from printer.agents.sleep.dreamer import (
    _DREAM_DELEGATE_SHARE,
    _MIN_SLEEP_SECONDS,
    _REVIEW_STANDING_DAYS,
    DreamGate,
    DreamLearning,
    DreamReport,
    DreamScreen,
    LastReview,
    ScreenOutcome,
    _build_activity_text,
    _build_dream_user_prompt,
    _build_screen_user_prompt,
    _dream_gate,
    _dream_soft_tail,
    format_dream_report,
    gather_review,
    get_dream_journal,
    get_standing_dream_journal,
    maybe_dream,
    parse_learnings_json,
    review_step,
    run_screen,
)
from printer.agents.sleep.light_dream import LightDreamResult, gather_light_dream, run_light_dream
from printer.config import Settings
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentResult
from printer.mcp.responses import PAGE_BUDGET_CHARS, ReviewHistoryList
from printer.mcp.run_context import AgentRunContext, RunContextRegistry
from printer.mcp.tools.common import DREAMER_TOOLS, LIGHT_DREAM_TOOLS, SCREEN_TOOLS
from printer.mcp.tools.introspection import get_previous_reviews
from printer.support.alerts import AlertEvent
from printer.support.credentials import Credential, Credentials
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.support.utils import DATETIME_FORMAT_FULL
from printer.tracking.models import AgentRunStatus, CycleBreakdown, CycleStatus
from printer.tracking.store import TrackingStore
from tests.helpers import (
    backdate_runs,
    complete_seeded_dream,
    frozen_datetime,
    harness_mock,
    make_ctx,
    make_dream_deps,
    make_health,
    seed_dream,
    seed_dream_screen,
    seed_fill_at,
    seed_idle,
    seed_report_cycle,
    seed_review,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

# Sleep window comfortably above the dream gate — derived so floor changes
# don't silently push fixtures below _MIN_SLEEP_SECONDS and vacuous-pass tests.
_SLEEP = _MIN_SLEEP_SECONDS + 300


@pytest.fixture
def settings() -> Settings:
    return Settings(dreamer_enabled=True)


@pytest.fixture
def dream_report() -> DreamReport:
    return DreamReport(
        assessment="Solid research but exit discipline needs improvement",
        learnings=[
            DreamLearning(
                insight=(
                    "You moved your sell target from $190 to $195 when price hit"
                    " $189.50 in cycle 7. Stick to pre-defined exit targets"
                    " unless thesis has changed."
                ),
                evidence="Cycle 7: planned to sell at $190, moved to $195",
            ),
        ],
    )


async def _create_cycles(
    store: TrackingStore,
    session_id: str,
    count: int,
    status: CycleStatus = CycleStatus.COMPLETED,
) -> str:
    """Create N cycles in *status*. Returns last cycle_id."""
    cid = ""
    for _ in range(count):
        cid = await store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="test",
            config_snapshot={},
            prompt="test",
            session_id=session_id,
        )
        await store.complete_cycle(cid, status)
    return cid


async def _seed_idle_session(
    store: TrackingStore,
    session_id: str = "s1",
    *,
    cycles: int = 6,
    idle_days: float = 20,
    cash: str | None = "1000",
    equity: str | None = None,
) -> str:
    """Seed finished cycles gone idle for *idle_days* (see ``seed_idle``).
    Returns the last cycle_id."""
    await store.create_session(session_id, "test", "noop", "noop")
    cid = await _create_cycles(store, session_id, cycles)
    await seed_idle(store, session_id, cid, idle_days=idle_days, cash=cash, equity=equity)
    return cid


async def _seed_completed_review(
    store: TrackingStore, session_id: str, *, days_ago: float, cycles: int = 5
) -> str:
    """Seed cycles plus a completed review backdated *days_ago*. Returns dream_id.

    The cycles are backdated a day earlier still — a never-filled session's
    fill recency anchors to its first cycle start, which must predate the
    review for "no fill since the review" to hold."""
    cid = await _create_cycles(store, session_id, cycles)
    await backdate_runs(store, session_id, datetime.now(UTC) - timedelta(days=days_ago + 1))
    review_at = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()
    dream_id = await seed_dream(store, session_id, cid, started_at=review_at)
    await complete_seeded_dream(store, dream_id, status=AgentRunStatus.COMPLETED, duration_ms=1000)
    return dream_id


async def _seed_reviews(
    store: TrackingStore, session_id: str, *days_ago: float, cycles: int = 5
) -> list[datetime]:
    """Seed cycles once, backdated before the oldest review, then one completed
    review started at each of *days_ago*. Returns each review's completion time."""
    cid = await _create_cycles(store, session_id, cycles)
    await backdate_runs(store, session_id, datetime.now(UTC) - timedelta(days=max(days_ago) + 1))
    return [await seed_review(store, session_id, cid, started_days_ago=d) for d in days_ago]


# ── precondition tests ─────────────────────────────────────────────────────


class TestDreamPreconditions:
    async def test_too_few_cycles_returns_false(self, tracking_store: TrackingStore) -> None:
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is None

    async def test_enough_cycles_approved(self, tracking_store: TrackingStore) -> None:
        """5+ reporting cycles → preconditions pass (screen decides the rest)."""
        await _create_cycles(tracking_store, "s1", 5)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.totals == CycleBreakdown(reported=5)
        assert gate.last_review is None

    async def test_failed_cycles_do_not_make_a_session_eligible(
        self, tracking_store: TrackingStore
    ) -> None:
        """An outage produces nothing to review — only reporting cycles count
        toward eligibility."""
        await _create_cycles(tracking_store, "s1", 4)
        await _create_cycles(tracking_store, "s1", 10, status=CycleStatus.FAILED)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is None

    async def test_measures_unreviewed_window_by_outcome(
        self, tracking_store: TrackingStore
    ) -> None:
        """The gate carries per-outcome counts for the window since the last
        review, so failed attempts read as infrastructure — not idleness —
        and the cycle-number anchor still counts every attempt."""
        session_id = "s1"
        await _create_cycles(tracking_store, session_id, 10)
        await _create_cycles(tracking_store, session_id, 4, status=CycleStatus.RATE_LIMITED)
        last = await _create_cycles(tracking_store, session_id, 1)

        dream_id = await seed_dream(tracking_store, session_id, last)
        await complete_seeded_dream(
            tracking_store, dream_id, status=AgentRunStatus.COMPLETED, duration_ms=1000
        )

        await _create_cycles(tracking_store, session_id, 5)
        await _create_cycles(tracking_store, session_id, 3, status=CycleStatus.FAILED)
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.totals == CycleBreakdown(reported=16, failed=3, rate_limited=4)
        assert gate.last_review is not None
        assert gate.last_review.cycle == 15  # cycle number the review followed
        assert gate.last_review.since == CycleBreakdown(reported=5, failed=3)

    async def test_last_review_carries_completion_time_and_fills_since(
        self, tracking_store: TrackingStore
    ) -> None:
        """Orders filled after the review started count once each, however
        many partial fills they took."""
        session_id = "s1"
        last = await _create_cycles(tracking_store, session_id, 5)
        now = datetime.now(UTC)
        await seed_fill_at(
            tracking_store,
            session_id,
            "before",
            datetime.now(UTC) - timedelta(days=2 / 24),
            side="buy",
        )
        dream_id = await seed_dream(
            tracking_store, session_id, last, started_at=now - timedelta(hours=1)
        )
        completed_at = now - timedelta(minutes=50)
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status=AgentRunStatus.COMPLETED,
            duration_ms=600_000,
            ended_at=completed_at,
        )
        await _create_cycles(tracking_store, session_id, 2)
        for order_id in ("partial", "partial", "whole"):
            await seed_fill_at(
                tracking_store,
                session_id,
                order_id,
                datetime.now(UTC),
                side="buy",
            )

        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.last_review == LastReview(
            cycle=5,
            completed_at=completed_at,
            since=CycleBreakdown(reported=2),
            orders_filled_since=2,
        )

    async def test_not_stalled_without_a_prior_review(self, tracking_store: TrackingStore) -> None:
        await _create_cycles(tracking_store, "s1", 5)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since is None

    async def test_stalled_when_no_fill_since_aged_review(
        self, tracking_store: TrackingStore
    ) -> None:
        """A never-filled session with a review old enough to have converted."""
        session_id = "s1"
        [completed] = await _seed_reviews(tracking_store, session_id, 4)
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since == completed

    async def test_young_review_is_not_stalled(self, tracking_store: TrackingStore) -> None:
        """A day-old review hasn't had a fair conversion window — no escalation."""
        session_id = "s1"
        await _seed_completed_review(tracking_store, session_id, days_ago=1)
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since is None

    async def test_fill_after_review_clears_stalled(self, tracking_store: TrackingStore) -> None:
        session_id = "s1"
        await _seed_completed_review(tracking_store, session_id, days_ago=4)
        await seed_fill_at(
            tracking_store, session_id, "ord1", datetime.now(UTC) - timedelta(days=1), side="buy"
        )
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since is None

    async def test_stall_measured_from_aged_review_despite_newer_reviews(
        self, tracking_store: TrackingStore
    ) -> None:
        """Reviews a day or two apart can't reset the window: the anchor is the
        newest review old enough to have converted."""
        session_id = "s1"
        aged, _, _ = await _seed_reviews(tracking_store, session_id, 4, 2, 1)
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since == aged

    async def test_fill_after_aged_review_clears_stall_despite_newer_reviews(
        self, tracking_store: TrackingStore
    ) -> None:
        session_id = "s1"
        await _seed_reviews(tracking_store, session_id, 4, 2, 1)
        await seed_fill_at(
            tracking_store,
            session_id,
            "ord1",
            datetime.now(UTC) - timedelta(days=2.5),
            side="buy",
        )
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since is None

    async def test_only_young_reviews_not_stalled(self, tracking_store: TrackingStore) -> None:
        session_id = "s1"
        await _seed_reviews(tracking_store, session_id, 2, 1)
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.stalled_since is None


# ── force escalation tests ───────────────────────────────────────────────────


class TestForceEscalation:
    """Deterministic screen bypass in two arms — idle (fill-idle ≥ 7d, cash ≥ 70%,
    no review started in 7d) or expired (the last review stopped standing 7d after
    first delivery) — either way no attempt in 24h."""

    async def test_force_when_idle_flat_and_unreviewed(self, tracking_store: TrackingStore) -> None:
        """Weeks flat, all cash, never reviewed."""
        await _seed_idle_session(tracking_store)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None
        assert "no fills in 20.0 days" in gate.force_reason
        assert "100% of capital in cash" in gate.force_reason
        assert "no review has run for this session yet" in gate.force_reason
        assert "grade the setups" not in gate.force_reason

    async def test_force_when_review_expired_with_fills(
        self, tracking_store: TrackingStore
    ) -> None:
        """An active, mostly-invested session whose review lapsed gets a fresh one."""
        cid = await _seed_idle_session(tracking_store, idle_days=12, cash="400", equity="1000")
        await seed_review(tracking_store, "s1", cid, started_days_ago=9, delivered_days_ago=8)
        await seed_fill_at(
            tracking_store, "s1", "ord1", datetime.now(UTC) - timedelta(days=5), side="buy"
        )
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None
        assert gate.force_reason.startswith("Automatic review: the last review stopped standing")
        assert "stopped standing in the agent's prompt" in gate.force_reason
        assert "1 order filled since it ran" in gate.force_reason

    async def test_force_when_review_expired_without_fills(
        self, tracking_store: TrackingStore
    ) -> None:
        """The holder shape: no fill since the review and too invested for the idle
        arm — the lapsed review still gets replaced."""
        cid = await _seed_idle_session(tracking_store, idle_days=12, cash="400", equity="1000")
        await seed_review(tracking_store, "s1", cid, started_days_ago=9, delivered_days_ago=8)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None
        assert "no order has filled since it ran" in gate.force_reason

    async def test_standing_review_blocks_expired_force(
        self, tracking_store: TrackingStore
    ) -> None:
        cid = await _seed_idle_session(tracking_store, idle_days=12, cash="400", equity="1000")
        await seed_review(tracking_store, "s1", cid, started_days_ago=4, delivered_days_ago=3)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_undelivered_review_blocks_expired_force(
        self, tracking_store: TrackingStore
    ) -> None:
        """The standing clock starts at first delivery — a review the agent hasn't
        seen yet is still to stand, however old."""
        cid = await _seed_idle_session(tracking_store, idle_days=12, cash="400", equity="1000")
        await seed_review(tracking_store, "s1", cid, started_days_ago=10, delivered_days_ago=None)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_expired_force_respects_attempt_spacing(
        self, tracking_store: TrackingStore
    ) -> None:
        cid = await _seed_idle_session(tracking_store, idle_days=12, cash="400", equity="1000")
        await seed_review(tracking_store, "s1", cid, started_days_ago=9, delivered_days_ago=8)
        failed_attempt = await seed_dream(tracking_store, "s1", cid)
        await complete_seeded_dream(
            tracking_store,
            failed_attempt,
            status=AgentRunStatus.FAILED,
            duration_ms=1000,
            error="rate limited",
        )
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

        backdated = (datetime.now(UTC) - timedelta(days=2)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE agent_runs SET started_at = ? WHERE id = ?", (backdated, failed_attempt)
        )
        await tracking_store._conn.commit()
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None
        assert "stopped standing" in gate.force_reason

    async def test_idle_reason_wins_when_both_apply(self, tracking_store: TrackingStore) -> None:
        cid = await _seed_idle_session(tracking_store, idle_days=12)
        await seed_review(tracking_store, "s1", cid, started_days_ago=9, delivered_days_ago=8)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None
        assert "no fills in" in gate.force_reason
        assert "stopped standing" not in gate.force_reason

    async def test_recent_dream_blocks_force(self, tracking_store: TrackingStore) -> None:
        """Long fill-idle and mostly cash, but reviewed days ago — the screen
        stays in charge."""
        cid = await _seed_idle_session(tracking_store, cash="842", equity="1000")
        dream_id = await seed_dream(
            tracking_store,
            "s1",
            cid,
            started_at=datetime.now(UTC) - timedelta(days=2.5),
        )
        await complete_seeded_dream(
            tracking_store, dream_id, status=AgentRunStatus.COMPLETED, duration_ms=1000
        )
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_low_cash_blocks_force(self, tracking_store: TrackingStore) -> None:
        """Fill-idle but deployed capital is a holder standing pat, not a freeze."""
        await _seed_idle_session(tracking_store, cash="500", equity="1000")
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_recent_fill_blocks_force(self, tracking_store: TrackingStore) -> None:
        await _seed_idle_session(tracking_store)
        await seed_fill_at(
            tracking_store, "s1", "ord1", datetime.now(UTC) - timedelta(days=2), side="buy"
        )
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_no_snapshot_blocks_force(self, tracking_store: TrackingStore) -> None:
        await _seed_idle_session(tracking_store, cash=None)
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_recent_attempt_blocks_force_until_spacing_passes(
        self, tracking_store: TrackingStore
    ) -> None:
        """A failed forced dream retries next sleep, but never more than one
        attempt per 24h — a capacity blackout can't burn an attempt per sleep."""
        cid = await _seed_idle_session(tracking_store)
        old_dream = await seed_dream(
            tracking_store,
            "s1",
            cid,
            started_at=datetime.now(UTC) - timedelta(days=8),
        )
        await complete_seeded_dream(
            tracking_store, old_dream, status=AgentRunStatus.COMPLETED, duration_ms=1000
        )

        failed_attempt = await seed_dream(tracking_store, "s1", cid)
        await complete_seeded_dream(
            tracking_store,
            failed_attempt,
            status=AgentRunStatus.FAILED,
            duration_ms=1000,
            error="rate limited",
        )
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

        # Age the failed attempt past the spacing window — force re-arms.
        backdated = (datetime.now(UTC) - timedelta(days=2)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE agent_runs SET started_at = ? WHERE id = ?", (backdated, failed_attempt)
        )
        await tracking_store._conn.commit()
        gate = await _dream_gate(tracking_store, "s1", now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is not None


# ── order-recency context tests ──────────────────────────────────────────────


class TestActivityText:
    async def test_no_finished_cycles_returns_empty(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        assert await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC)) == ""

    async def test_facts_without_snapshot(self, tracking_store: TrackingStore) -> None:
        await _seed_idle_session(tracking_store, cycles=3, idle_days=6, cash=None)
        text = await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC))
        assert text == (
            "Order recency: no orders in the past 6.0 days (3 completed cycles). "
            "No order fills in the past 6.0 days."
        )

    async def test_failed_attempts_named_in_idle_window(
        self, tracking_store: TrackingStore
    ) -> None:
        """An outage inside the no-order window is disclosed, not folded into
        the completed count — the false-premise case."""
        await _seed_idle_session(tracking_store, cycles=3, idle_days=6, cash=None)
        await _create_cycles(tracking_store, "s1", 2, status=CycleStatus.FAILED)
        await _create_cycles(tracking_store, "s1", 1, status=CycleStatus.RATE_LIMITED)
        text = await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC))
        assert (
            "(3 completed cycles; 2 failed attempts and 1 rate-limited attempt in the same window)"
        ) in text

    async def test_facts_with_snapshot(self, tracking_store: TrackingStore) -> None:
        await _seed_idle_session(
            tracking_store, cycles=10, idle_days=6, cash="9600", equity="10000"
        )
        text = await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC))
        assert "no orders in the past 6.0 days (10 completed cycles)" in text
        assert "$10,000.00" in text
        assert "96% cash" in text

    async def test_idle_clock_anchors_to_last_order(self, tracking_store: TrackingStore) -> None:
        """An order resets the order-idle stretch even when older cycles are long
        past — but not the fill clock: a resting order that never fills still
        reports the true idle-capital stretch."""
        await _seed_idle_session(tracking_store, cycles=3, idle_days=6, cash=None)
        await tracking_store.record_session_order(
            order_id="ord1",
            client_order_id="ptr-s1-ord1",
            session_id="s1",
            strategy_name="test",
            symbol="AAPL",
            side="buy",
            qty=Decimal("1"),
        )
        text = await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC))
        assert "no orders in the past 0.0 days (0 completed cycles)" in text
        assert "No order fills in the past 6.0 days." in text

    async def test_fill_resets_fill_clock(self, tracking_store: TrackingStore) -> None:
        await _seed_idle_session(tracking_store, cycles=3, idle_days=6, cash=None)
        await seed_fill_at(
            tracking_store, "s1", "ord1", datetime.now(UTC) - timedelta(days=2), side="buy"
        )
        text = await _build_activity_text(tracking_store, "s1", now=datetime.now(UTC))
        assert "No order fills in the past 2.0 days." in text

    def test_forced_review_prompt_omits_screening_agent(self) -> None:
        reason = "Automatic review: the last review stopped standing in the agent's prompt 2h ago."
        forced = DreamGate(totals=CycleBreakdown(reported=20), force_reason=reason)
        prompt = _build_dream_user_prompt(
            forced, 20, "mandate", screen_reason=reason, now=datetime.now(UTC)
        )
        assert reason in prompt
        assert "A screening agent flagged" not in prompt
        assert "Use this as a starting point" not in prompt
        screened = _build_dream_user_prompt(
            DreamGate(totals=CycleBreakdown(reported=20)),
            20,
            "mandate",
            screen_reason="significant trades",
            now=datetime.now(UTC),
        )
        assert "A screening agent flagged this period for review: significant trades" in screened
        assert "Use this as a starting point" in screened

    def test_prompts_include_activity_only_when_set(self) -> None:
        gate = DreamGate(totals=CycleBreakdown(reported=20))
        facts = "Order recency: no orders in the past 6.0 days (23 completed cycles)."
        assert facts in _build_screen_user_prompt(
            gate, 20, "mandate", activity_text=facts, now=datetime.now(UTC)
        )
        assert "Order recency" not in _build_screen_user_prompt(
            gate, 20, "mandate", now=datetime.now(UTC)
        )
        assert facts in _build_dream_user_prompt(
            gate, 20, "mandate", activity_text=facts, now=datetime.now(UTC)
        )
        assert "Order recency" not in _build_dream_user_prompt(
            gate, 20, "mandate", now=datetime.now(UTC)
        )

    def test_dream_prompt_escalates_only_when_stalled(self) -> None:
        now = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
        stalled = DreamGate(
            totals=CycleBreakdown(reported=20), stalled_since=now - timedelta(days=4, hours=2)
        )
        prompt = _build_dream_user_prompt(stalled, 20, "mandate", now=now)
        assert (
            "No order has filled since your review completed Friday, 2026-10-30 10:00 UTC "
            "(4d 2h ago). Read your reviews since then."
        ) in prompt
        assert "don't restate the diagnosis" in prompt
        assert "operator directive" in prompt
        fresh = _build_dream_user_prompt(
            DreamGate(totals=CycleBreakdown(reported=20)),
            20,
            "mandate",
            now=datetime.now(UTC),
        )
        assert "operator directive" not in fresh

    def test_prompts_disclose_session_attempt_outcomes(self) -> None:
        # Failed attempts folded into "completed cycles" would present an
        # infrastructure outage as deliberate idleness. The headline counts
        # reporting cycles only, with the failed and rate-limited attempts
        # named alongside.
        gate = DreamGate(totals=CycleBreakdown(reported=12, failed=2, rate_limited=1))
        for prompt in (
            _build_screen_user_prompt(gate, 58, "m", now=datetime.now(UTC)),
            _build_dream_user_prompt(gate, 58, "m", now=datetime.now(UTC)),
        ):
            assert "Session has 12 completed cycles" in prompt
            assert "(plus 2 failed attempts and 1 rate-limited attempt)" in prompt

    # The window comes from the prior review's cycle number alone; the per-outcome
    # counts stay a labelled clause, so attempts that never reported read as
    # throttling, not as missing history.
    _REVIEW = LastReview(
        cycle=879,
        completed_at=datetime(2026, 1, 1, tzinfo=UTC),
        since=CycleBreakdown(reported=32, rate_limited=47),
        orders_filled_since=0,
    )
    _GATE = DreamGate(
        totals=CycleBreakdown(reported=800, rate_limited=100),
        last_review=_REVIEW,
    )

    def test_dream_window_anchors_on_prior_review_cycle(self) -> None:
        prompt = _build_dream_user_prompt(self._GATE, 958, "m", now=datetime.now(UTC))
        assert "cycles 880\u2013958" in prompt
        assert "79 cycles since the last review" in prompt
        assert "927" not in prompt
        assert "32 of which produced a report (47 rate-limited attempts)" in prompt

    def test_screen_window_places_prior_review_in_time(self) -> None:
        completed_at = datetime.now(UTC) - timedelta(hours=5, minutes=12, seconds=30)
        gate = replace(self._GATE, last_review=replace(self._REVIEW, completed_at=completed_at))
        prompt = _build_screen_user_prompt(gate, 958, "m", now=datetime.now(UTC))
        assert (
            "Last review completed 5h 12m ago, after cycle 879. Since then: 79 cycles, "
            "32 of which produced a report (47 rate-limited attempts); no fills."
        ) in prompt

    @pytest.mark.parametrize(("orders", "clause"), [(1, "1 order filled"), (3, "3 orders filled")])
    def test_screen_window_counts_fills_since_review(self, orders: int, clause: str) -> None:
        gate = replace(self._GATE, last_review=replace(self._REVIEW, orders_filled_since=orders))
        assert f"; {clause}." in _build_screen_user_prompt(gate, 880, "m", now=datetime.now(UTC))

    def test_first_dream_window_steers_recent_without_hardcoded_cap(self) -> None:
        # First review has no prior-dream boundary: it steers toward recent cycles
        # + trajectory via prose (the soft deadline bounds actual work), not a
        # fabricated cycle-count window that would silently exclude old history.
        prompt = _build_dream_user_prompt(
            DreamGate(totals=CycleBreakdown(reported=200)),
            250,
            "m",
            now=datetime.now(UTC),
        )
        assert "first review" in prompt.lower()
        assert "most recent" in prompt.lower()


class TestDreamSoftDeadline:
    """Deadline enforcement itself lives in DeadlineMiddleware (see
    test_deadline_middleware.py) — this covers the dream-side budget math."""

    def test_tail_floor_binds_on_small_budgets(self) -> None:
        """A pure fraction leaves a coin-flip ~2min tail on the smallest
        admitted budgets — the floor guarantees synthesis + submit time."""
        assert _dream_soft_tail(600) == 180
        assert _dream_soft_tail(1200) == pytest.approx(240)  # fraction governs above 900


# ── save / retrieve tests ────────────────────────────────────────────────────


class TestDreamPersistence:
    async def test_save_and_retrieve(
        self, tracking_store: TrackingStore, dream_report: DreamReport, settings: Settings
    ) -> None:
        session_id = "s1"
        cid = await _create_cycles(tracking_store, session_id, 5)

        # Create a completed dream in the DB (as maybe_dream would)
        import json as _json

        dream_id = await seed_dream(tracking_store, session_id, cid)
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status=AgentRunStatus.COMPLETED,
            duration_ms=5000,
            assessment=dream_report.assessment,
            learnings_json=_json.dumps([lr.model_dump() for lr in dream_report.learnings]),
        )

        # Journal should be retrievable from dreams table
        result = await get_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert result is not None
        returned_id, journal = result
        assert returned_id == dream_id
        assert "sell target" in journal
        assert "New review, completed" in journal
        assert "after cycle 5" in journal

        # Not yet delivered (caller is responsible)
        dream = await tracking_store.get_dream(dream_id)
        assert dream is not None
        assert dream["delivered_at"] is None

        # Caller marks delivered after successful cycle
        await tracking_store.mark_dream_delivered(dream_id, cycle_id="cycle-that-received")
        dream = await tracking_store.get_dream(dream_id)
        assert dream is not None
        assert dream["delivered_at"] is not None
        assert dream["delivered_cycle_id"] == "cycle-that-received"

        # Standing: the delivered review keeps re-showing until superseded or
        # expired, with no dream_id — there is nothing left to mark. The header
        # names its age, anchor cycle, and remaining standing window so the
        # agent can weigh staleness.
        journal2 = await get_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert journal2 is not None
        standing_id, standing_text = journal2
        assert standing_id is None
        assert "sell target" in standing_text
        assert "Standing review, completed" in standing_text
        assert "ago; stands another" in standing_text

    async def test_get_standing_dream_journal(
        self, tracking_store: TrackingStore, dream_report: DreamReport, settings: Settings
    ) -> None:
        """The standing journal is the latest completed review's text — present
        before and after delivery, absent only when no review has completed."""
        import json as _json

        session_id = "s1"
        assert (
            await get_standing_dream_journal(
                tracking_store, session_id, settings, now=datetime.now(UTC)
            )
            is None
        )

        cid = await _create_cycles(tracking_store, session_id, 5)
        dream_id = await seed_dream(tracking_store, session_id, cid)
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status=AgentRunStatus.COMPLETED,
            duration_ms=3000,
            assessment=dream_report.assessment,
            learnings_json=_json.dumps([lr.model_dump() for lr in dream_report.learnings]),
        )

        journal = await get_standing_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert journal is not None
        assert "sell target" in journal

        await tracking_store.mark_dream_delivered(dream_id, cycle_id="cycle-abc")
        still_standing = await get_standing_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert still_standing is not None
        assert "sell target" in still_standing
        reviews_off = Settings(dreamer_enabled=False)
        assert (
            await get_standing_dream_journal(
                tracking_store, session_id, reviews_off, now=datetime.now(UTC)
            )
            is None
        )

    async def test_standing_review_expires_after_window(
        self, tracking_store: TrackingStore, settings: Settings
    ) -> None:
        """A delivered review stops standing _REVIEW_STANDING_DAYS after first
        delivery — the prompt reads as if no review exists, for the main agent
        and the light dream alike."""
        session_id = "s1"
        dream_id = await _seed_completed_review(tracking_store, session_id, days_ago=0)
        await tracking_store.mark_dream_delivered(dream_id, cycle_id="c-recv")
        assert (
            await get_dream_journal(tracking_store, session_id, settings, now=datetime.now(UTC))
            is not None
        )

        backdated = (datetime.now(UTC) - timedelta(days=_REVIEW_STANDING_DAYS, hours=1)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE dreams SET delivered_at = ? WHERE id = ?", (backdated, dream_id)
        )
        await tracking_store._conn.commit()

        assert (
            await get_dream_journal(tracking_store, session_id, settings, now=datetime.now(UTC))
            is None
        )
        assert (
            await get_standing_dream_journal(
                tracking_store, session_id, settings, now=datetime.now(UTC)
            )
            is None
        )

    async def test_latest_completed_dream_started_before(
        self, tracking_store: TrackingStore
    ) -> None:
        session_id = "s1"
        await _seed_reviews(tracking_store, session_id, 4, 1)
        now = datetime.now(UTC)
        newest = await tracking_store.get_latest_completed_dream(session_id)
        aged = await tracking_store.get_latest_completed_dream(
            session_id, started_before=now - timedelta(days=3)
        )
        assert newest is not None and aged is not None
        assert newest["started_at"] > aged["started_at"]
        assert (now - datetime.fromisoformat(aged["started_at"])).days == 4
        assert (
            await tracking_store.get_latest_completed_dream(
                session_id, started_before=now - timedelta(days=5)
            )
            is None
        )

    async def test_undelivered_stale_review_still_delivers_once(
        self, tracking_store: TrackingStore, settings: Settings
    ) -> None:
        """The expiry clock starts at first delivery — a review completed while
        the session was stopped still delivers on resume, however old."""
        session_id = "s1"
        dream_id = await _seed_completed_review(tracking_store, session_id, days_ago=20)

        result = await get_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert result is not None
        returned_id, journal = result
        assert returned_id == dream_id
        assert "New review, completed" in journal
        assert "stands for the next" in journal

    async def test_failed_dream_skipped_previous_returned(
        self, tracking_store: TrackingStore, dream_report: DreamReport, settings: Settings
    ) -> None:
        """A failed dream doesn't hide a previous completed dream's learnings."""
        import json as _json

        session_id = "s1"
        cid = await _create_cycles(tracking_store, session_id, 5)

        # First dream: completed
        d1 = await seed_dream(tracking_store, session_id, cid)
        await complete_seeded_dream(
            tracking_store,
            d1,
            status=AgentRunStatus.COMPLETED,
            duration_ms=5000,
            assessment=dream_report.assessment,
            learnings_json=_json.dumps([lr.model_dump() for lr in dream_report.learnings]),
        )

        # Second dream: failed
        d2 = await seed_dream(tracking_store, session_id, cid)
        await complete_seeded_dream(
            tracking_store, d2, status=AgentRunStatus.FAILED, duration_ms=1000, error="timeout"
        )

        # Should still return the completed dream's learnings
        result = await get_dream_journal(
            tracking_store, session_id, settings, now=datetime.now(UTC)
        )
        assert result is not None
        _id, journal = result
        assert "sell target" in journal


# ── maybe_dream integration tests ────────────────────────────────────────────


class TestMaybeDream:
    @pytest.fixture
    def strategy(self) -> Strategy:
        return Strategy(
            name="test",
            harness=AgentHarnessType.NOOP,
            model="noop",
            strategy="Test strategy",
            markets=[MarketType.STOCKS],
        )

    @pytest.fixture
    def screen_harness_yes(self) -> AsyncMock:
        """Screen harness that approves dreaming."""
        harness = harness_mock(model="haiku", effort="low")
        harness.run.return_value = AgentResult(
            output="screen",
            structured_output=DreamScreen(should_dream=True, reason="significant trades"),
        )
        return harness

    @pytest.fixture
    def screen_harness_no(self) -> AsyncMock:
        """Screen harness that denies dreaming."""
        harness = harness_mock(model="haiku", effort="low")
        harness.run.return_value = AgentResult(
            output="screen",
            structured_output=DreamScreen(should_dream=False, reason="routine activity"),
        )
        return harness

    @pytest.mark.parametrize("light_dream", [True, False])
    async def test_review_points_at_running_memory_only_with_the_light_dream_on(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        dream_report: DreamReport,
        light_dream: bool,
    ) -> None:
        """The reviewer and its validator are told of get_running_memory only while the
        light dream keeps a memory; off, the tool isn't there to call."""
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 6)
        harness = harness_mock(model="opus", effort="high")
        harness.run.return_value = AgentResult(output="review", structured_output=dream_report)

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings.model_copy(update={"light_dream_enabled": light_dream}),
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        kwargs = harness.run.call_args.kwargs
        [validator] = [s for s in kwargs["subagents"] if s.name == "dream_validator"]
        assert ("get_running_memory" in kwargs["system_prompt"]) is light_dream
        assert ("get_running_memory" in validator.prompt) is light_dream

    async def test_review_and_its_validator_are_stamped_when_the_review_starts(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        dream_report: DreamReport,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        start = datetime(2026, 9, 22, 12, 0, 10, tzinfo=UTC)
        clock = "printer.agents.sleep.dreamer.datetime"

        async def slow_screen(*_: object, **__: object) -> AgentResult:
            monkeypatch.setattr(clock, frozen_datetime(start + timedelta(seconds=150)))
            return AgentResult(output="screen", structured_output=DreamScreen(should_dream=True))

        monkeypatch.setattr(clock, frozen_datetime(start))
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 6)
        screen_harness = harness_mock(model="haiku", effort="low")
        screen_harness.run.side_effect = slow_screen
        harness = harness_mock(model="opus", effort="high")
        harness.run.return_value = AgentResult(output="review", structured_output=dream_report)

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert "12:00 UTC" in screen_harness.run.call_args.kwargs["prompt"]
        assert "12:02 UTC" in harness.run.call_args.kwargs["prompt"]
        # The validator is told the time maybe_dream read off the clock for the review.
        [validator] = [
            s for s in harness.run.call_args.kwargs["subagents"] if s.name == "dream_validator"
        ]
        assert validator.prompt.startswith("Current date: Tuesday, 2026-09-22 12:02 UTC\n")

    async def test_screen_prompt_is_the_replay_gather(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_no: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Prod screens with exactly the prompt the replay gather builds."""
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 6)
        now = datetime.now(UTC)
        monkeypatch.setattr("printer.agents.sleep.dreamer.datetime", frozen_datetime(now))
        review = await gather_review(tracking_store, "s1", cid, now=now)
        assert review is not None
        expected = review.screen_prompt(strategy.strategy)

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness_mock(),
            screen_harness=screen_harness_no,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert screen_harness_no.run.call_args.kwargs["prompt"] == expected

    async def test_no_review_where_prod_would_not_screen(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 2)
        assert await gather_review(tracking_store, "s1", cid, now=datetime.now(UTC)) is None

    async def test_gather_review_skips_a_cycle_a_review_already_followed(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "test", "noop", "noop")
        previous = await _create_cycles(tracking_store, "s1", 5)
        cid = await _create_cycles(tracking_store, "s1", 1)
        await seed_review(tracking_store, "s1", previous, started_days_ago=0.1)
        now = datetime.now(UTC)
        assert await gather_review(tracking_store, "s1", cid, now=now) is not None

        await seed_review(tracking_store, "s1", cid, started_days_ago=0.05)

        assert await gather_review(tracking_store, "s1", cid, now=now) is None

    async def test_cancellation_marks_dream_cancelled(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
    ) -> None:
        """When dreamer task is cancelled, dream row gets CANCELLED status."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        harness = harness_mock(model="noop", effort="medium")
        # Simulate cancellation during harness.run
        harness.run.side_effect = asyncio.CancelledError()

        registry = RunContextRegistry()

        with pytest.raises(asyncio.CancelledError):
            await maybe_dream(
                make_dream_deps(
                    tracking_store,
                    session_id=session_id,
                    strategy=strategy,
                    settings=settings,
                    run_context_registry=registry,
                ),
                cycle_id=cid,
                harness=harness,
                screen_harness=screen_harness_yes,
                sleep_seconds=_SLEEP,
                health=make_health(),
            )

        # Dream row should be marked CANCELLED, not stuck in RUNNING
        dream = await tracking_store.get_latest_dream(session_id)
        assert dream is not None
        assert dream["status"] == AgentRunStatus.CANCELLED
        assert dream["error"] == "Cancelled"

        # Session registry should be cleaned up
        assert len(registry) == 0

    async def test_dream_phase_non_expected_exception_captures_error(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
    ) -> None:
        """A non-EXPECTED_AGENT_ERROR in the dream phase must surface in
        dreams.error.  Without the dedicated ``except Exception`` arm the
        ``finally`` block would write ``error=None`` even though the run is
        clearly failed."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        dream_harness = harness_mock(model="noop", effort="medium")
        # ValueError is NOT in EXPECTED_AGENT_ERRORS → propagates past the helper.
        dream_harness.run.side_effect = ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            await maybe_dream(
                make_dream_deps(
                    tracking_store,
                    session_id=session_id,
                    strategy=strategy,
                    settings=settings,
                ),
                cycle_id=cid,
                harness=dream_harness,
                screen_harness=screen_harness_yes,
                sleep_seconds=_SLEEP,
                health=make_health(),
            )

        dream = await tracking_store.get_latest_dream(session_id)
        assert dream is not None
        assert dream["status"] == "failed"
        assert dream["error"] is not None and "boom" in dream["error"]

    async def _run_dream(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness: AsyncMock,
        dream_report: DreamReport,
        session_id: str,
        cycle_id: str,
        alerts: Mock,
    ) -> None:
        harness = harness_mock(model="noop", effort="medium")
        harness.run.return_value = AgentResult(output="review", structured_output=dream_report)
        await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cycle_id,
            harness=harness,
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=make_health(),
            alerts=alerts,
        )

    @pytest.mark.parametrize(
        "prior_days", [(4.0,), (4.0, 1.0), ()], ids=["aged", "aged_then_young", "first_review"]
    )
    async def test_review_stalled_alert_requires_aged_unconverted_review(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        dream_report: DreamReport,
        prior_days: tuple[float, ...],
    ) -> None:
        """The operator ping fires only when a review starts with no fill since
        an aged prior one, however many reviews ran after it — the directive is
        the lever that historically converts. A session's first review has
        nothing to have converted."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        if prior_days:
            completed = await _seed_reviews(tracking_store, session_id, *prior_days, cycles=6)
            cid = await _create_cycles(tracking_store, session_id, 1)
        else:
            cid = await _create_cycles(tracking_store, session_id, 6)
        alerts = Mock()

        await self._run_dream(
            tracking_store,
            settings,
            strategy,
            screen_harness_yes,
            dream_report,
            session_id,
            cid,
            alerts,
        )

        if prior_days:
            alerts.send_nowait.assert_called_once()
            event, title, body = alerts.send_nowait.call_args.args
            assert event == AlertEvent.REVIEW_STALLED
            assert title == "No fills since a review — test"
            anchor = completed[0].strftime(DATETIME_FORMAT_FULL)
            assert f"no order has filled since the review completed {anchor} (" in body
        else:
            alerts.send_nowait.assert_not_called()

    async def test_screen_phase_non_expected_exception_propagates(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
    ) -> None:
        """Non-EXPECTED exception in the SCREEN phase propagates past maybe_dream
        (orchestrator's _run_sleep_agent catches and logs).  No dream_screens
        row is written — a screen that never produced a verdict must not read
        as a judged rejection — and the agent_runs row stays ``failed`` from
        the store's BaseException branch, so the next sleep re-screens."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        screen_harness = harness_mock(
            AgentHarnessType.CLAUDE_AGENT_SDK, model="haiku", effort="low"
        )
        # ValueError is NOT in EXPECTED_AGENT_ERRORS → propagates past the helper.
        screen_harness.run.side_effect = ValueError("screen-boom")

        dream_harness = harness_mock(
            AgentHarnessType.CLAUDE_AGENT_SDK, model="noop", effort="medium"
        )

        with pytest.raises(ValueError, match="screen-boom"):
            await maybe_dream(
                make_dream_deps(
                    tracking_store,
                    session_id=session_id,
                    strategy=strategy,
                    settings=settings,
                ),
                cycle_id=cid,
                harness=dream_harness,
                screen_harness=screen_harness,
                sleep_seconds=_SLEEP,
                health=make_health(),
            )

        assert await tracking_store.get_session_dream_screens(session_id) == []
        assert not await tracking_store.has_dream_screen_for_cycle(session_id, cid)
        cursor = await tracking_store._conn.execute(
            "SELECT status FROM agent_runs WHERE session_id = ? AND agent_type = ?",
            (session_id, "dreamer_screen"),
        )
        run_rows = await cursor.fetchall()
        assert [r["status"] for r in run_rows] == ["failed"]
        # Dream phase never ran.
        assert await tracking_store.get_latest_dream(session_id) is None

    async def test_screen_helper_failure_keeps_failed_status(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
    ) -> None:
        """When the screen harness raises an EXPECTED_AGENT_ERROR the helper
        marks the agent_runs row ``failed`` — the caller must NOT relabel it
        as ``skipped`` just because the synthesized DreamScreen has
        should_dream=False (regression: B2 in the run_role_agent refactor).
        And no dream_screens row is written — a failed screen is not a
        judged rejection."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        screen_harness = harness_mock(model="haiku", effort="low")
        # OSError is in EXPECTED_AGENT_ERRORS → helper catches and marks failed.
        screen_harness.run.side_effect = OSError("screen-broken")

        dream_harness = harness_mock(model="noop", effort="medium")

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=dream_harness,
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert await tracking_store.get_session_dream_screens(session_id) == []
        cursor = await tracking_store._conn.execute(
            "SELECT status FROM agent_runs WHERE session_id = ? AND agent_type = ?",
            (session_id, "dreamer_screen"),
        )
        run_rows = await cursor.fetchall()
        assert [r["status"] for r in run_rows] == ["failed"]
        dream_harness.run.assert_not_called()

    async def test_unparsed_screen_records_health_failure(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
    ) -> None:
        """A screen that produced no verdict is a failed run — health must
        count it toward the degraded-pipeline alert, not read it as a skip."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        screen_harness = harness_mock(model="haiku", effort="low")
        screen_harness.run.return_value = AgentResult(output="garbled", structured_output=None)
        health = Mock()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness_mock(),
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=health,
        )

        assert result is None
        health.record.assert_called_once()
        assert health.record.call_args.args[0] == "dream_screen"
        assert health.record.call_args.kwargs["ok"] is False
        assert health.record.call_args.kwargs["error"]

    async def test_screen_not_warranted_records_health_ok(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_no: AsyncMock,
    ) -> None:
        """A clean "not warranted" verdict is a healthy screen run."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)
        health = Mock()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness_mock(),
            screen_harness=screen_harness_no,
            sleep_seconds=_SLEEP,
            health=health,
        )

        assert result is None
        health.record.assert_called_once_with("dream_screen", ok=True, error="")

    @pytest.mark.parametrize(
        ("review", "recorded"),
        [
            (
                AgentResult(output="", structured_output=DreamReport(assessment="Sound.")),
                call("dreamer", ok=True, error=""),
            ),
            (
                AgentResult(
                    output="",
                    error="died after submit",
                    structured_output=DreamReport(assessment="Sound."),
                ),
                call("dreamer", ok=True, error=""),
            ),
            (
                AgentResult(output="", exit_code=1, error="provider 529"),
                call("dreamer", ok=False, error="provider 529"),
            ),
            (TimeoutError(), call("dreamer", ok=False, error="No structured output produced")),
        ],
        ids=["report", "report then a harness error", "failed run", "error with no message"],
    )
    async def test_review_records_its_health(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        review: AgentResult | Exception,
        recorded: object,
    ) -> None:
        """A review that fails every night must reach the degraded alert with
        its reason; one that delivered its report is healthy however it exited."""
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 6)
        harness = harness_mock(model="opus", effort="high")
        harness.run.side_effect = [review]
        health = Mock()

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=health,
        )

        assert health.record.call_args_list == [
            call("dream_screen", ok=True, error=""),
            recorded,
        ]

    async def test_successful_dream_returns_report(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
    ) -> None:
        """Normal completion: report returned, dream row marked COMPLETED."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)

        report = DreamReport(assessment="Good trading", learnings=[])
        harness = harness_mock(model="noop", effort="medium")
        harness.run.return_value = AgentResult(output="analysis", structured_output=report)

        registry = RunContextRegistry()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
                run_context_registry=registry,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is not None
        assert result.assessment == "Good trading"

        dream = await tracking_store.get_latest_dream(session_id)
        assert dream is not None
        assert dream["status"] == AgentRunStatus.COMPLETED
        assert dream["assessment"] == "Good trading"
        assert dream["prompt"]  # prompt stored for observability
        assert "[SYSTEM]" in dream["prompt"]
        assert "[USER]" in dream["prompt"]
        assert "Test strategy" in dream["prompt"]
        assert dream["reason"] == "significant trades"
        assert "significant trades" in dream["prompt"]
        assert len(registry) == 0

    async def test_forced_dream_bypasses_screen(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
    ) -> None:
        """Objectively-established idleness skips the screen entirely: no
        screen run, no dream_screens row, full budget on the review, and the
        forced reason lands in the dreams row for the review to act on."""
        session_id = "s1"
        cid = await _seed_idle_session(tracking_store, session_id)

        screen_harness = harness_mock()
        report = DreamReport(assessment="Stand-down went stale", learnings=[])
        harness = harness_mock(model="noop", effort="medium")
        harness.run.return_value = AgentResult(output="analysis", structured_output=report)

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is not None
        screen_harness.run.assert_not_called()
        assert await tracking_store.get_session_dream_screens(session_id) == []
        dream = await tracking_store.get_latest_dream(session_id)
        assert dream is not None
        assert dream["status"] == AgentRunStatus.COMPLETED
        assert "no fills in 20.0 days" in dream["reason"]
        prompt = harness.run.call_args.kwargs["prompt"]
        assert "Automatic review:" in prompt
        assert "screening agent" not in prompt
        # A second sleep within the spacing window doesn't re-force.
        gate = await _dream_gate(tracking_store, session_id, now=datetime.now(UTC))
        assert gate is not None
        assert gate.force_reason is None

    async def test_expired_review_forces_dream_without_screen(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
    ) -> None:
        """A lapsed review is replaced without asking the screen."""
        session_id = "s1"
        reviewed = await _seed_idle_session(tracking_store, session_id, cash="400", equity="1000")
        await seed_review(
            tracking_store, session_id, reviewed, started_days_ago=9, delivered_days_ago=8
        )
        cid = await _create_cycles(tracking_store, session_id, 1)

        screen_harness = harness_mock()
        harness = harness_mock(model="noop", effort="medium")
        harness.run.return_value = AgentResult(
            output="analysis", structured_output=DreamReport(assessment="Fresh look", learnings=[])
        )

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is not None
        screen_harness.run.assert_not_called()
        dream = await tracking_store.get_latest_dream(session_id)
        assert dream is not None
        assert dream["reason"].startswith("Automatic review: the last review stopped standing")

    async def test_already_screened_for_cycle_returns_none(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
    ) -> None:
        """When a dream screen already exists for this cycle, skip entirely."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, session_id, 6)
        # Pre-populate a dream screen for this cycle
        await seed_dream_screen(tracking_store, session_id, cid, approved=True, reason="prior")

        harness = harness_mock(model="noop", effort="medium")
        registry = RunContextRegistry()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
                run_context_registry=registry,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is None
        # Neither screen nor dream harness should have been called
        screen_harness_yes.run.assert_not_called()
        harness.run.assert_not_called()

    async def test_short_sleep_skips_before_screen(
        self, tracking_store: TrackingStore, strategy: Strategy, settings: Settings
    ) -> None:
        """A window under _MIN_SLEEP_SECONDS: neither the screen nor the dream
        runs, so short naps burn no compute."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        await _create_cycles(tracking_store, session_id, 6)

        harness = harness_mock(model="noop", effort="medium")
        screen_harness = harness_mock(model="haiku", effort="low")
        registry = RunContextRegistry()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
                run_context_registry=registry,
            ),
            cycle_id="c1",
            harness=harness,
            screen_harness=screen_harness,
            sleep_seconds=_MIN_SLEEP_SECONDS - 1,
            health=make_health(),
        )

        assert result is None
        screen_harness.run.assert_not_called()
        harness.run.assert_not_called()
        assert len(registry) == 0

    async def test_sleep_at_boundary_screens(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_no: AsyncMock,
    ) -> None:
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 5)

        await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness_mock(),
            screen_harness=screen_harness_no,
            sleep_seconds=_MIN_SLEEP_SECONDS,
            health=make_health(),
        )

        screen_harness_no.run.assert_called_once()

    async def test_slow_screen_eating_budget_skips_dream(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Screen approves, but the remaining budget is below the minimum a
        full review needs — it skips instead of starting a run that is
        guaranteed to time out."""
        import printer.agents.sleep.dreamer as dreamer_module

        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        await _create_cycles(tracking_store, session_id, 6)

        harness = harness_mock(model="noop", effort="medium")
        registry = RunContextRegistry()

        # sleep _SLEEP → timeout _SLEEP-60; raising the floor above it stands in
        # for a slow screen eating the budget below _MIN_DREAM_SECONDS. (The
        # sleep-length gate uses the import-time _MIN_SLEEP_SECONDS, so the
        # screen still runs.)
        monkeypatch.setattr(dreamer_module, "_MIN_DREAM_SECONDS", _SLEEP)

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
                run_context_registry=registry,
            ),
            cycle_id="c1",
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is None
        screen_harness_yes.run.assert_called_once()
        harness.run.assert_not_called()
        assert len(registry) == 0

    async def test_screen_denies_skips_dream(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_no: AsyncMock,
    ) -> None:
        """When screen says no, dreamer harness is never called."""
        session_id = "s1"
        await tracking_store.create_session(session_id, "test", "noop", "noop")
        await _create_cycles(tracking_store, session_id, 6)

        harness = harness_mock(model="noop", effort="medium")
        registry = RunContextRegistry()

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=session_id,
                strategy=strategy,
                settings=settings,
                run_context_registry=registry,
            ),
            cycle_id="c1",
            harness=harness,
            screen_harness=screen_harness_no,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is None
        harness.run.assert_not_called()
        assert len(registry) == 0

    @pytest.mark.parametrize("locked", ["screen", "dreamer"])
    @pytest.mark.parametrize("forced", [False, True], ids=["screened", "idle_forced"])
    async def test_unavailable_credentials_skip_review_pipeline(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        locked: str,
        forced: bool,
    ) -> None:
        """A screen or dreamer harness whose sign-in can't serve now skips the whole
        pipeline: no screen probe, no review, nothing recorded on health, and no
        dreams row to charge a due forced review the attempt spacing."""
        session_id = "s1"
        if forced:
            cid = await _seed_idle_session(tracking_store, session_id)
        else:
            await tracking_store.create_session(session_id, "test", "noop", "noop")
            cid = await _create_cycles(tracking_store, session_id, 6)
        cooling = datetime.now(UTC) + timedelta(hours=1)
        credentials = Credentials(Credential(token="t1", label="a", cooldown_until=cooling))
        harness = harness_mock(model="noop", effort="medium")
        (screen_harness_yes if locked == "screen" else harness).credentials = credentials
        health = Mock()

        with structlog.testing.capture_logs() as captured:
            result = await maybe_dream(
                make_dream_deps(
                    tracking_store,
                    session_id=session_id,
                    strategy=strategy,
                    settings=settings,
                ),
                cycle_id=cid,
                harness=harness,
                screen_harness=screen_harness_yes,
                sleep_seconds=_SLEEP,
                health=health,
            )

        assert result is None
        screen_harness_yes.run.assert_not_called()
        harness.run.assert_not_called()
        health.record.assert_not_called()
        assert await tracking_store.get_latest_dream(session_id) is None
        assert await tracking_store.get_session_dream_screens(session_id) == []
        [skip] = [line for line in captured if line["event"] == "dream_skipped_sign_in_unavailable"]
        assert skip["harness"] == locked

    async def test_healthy_credentials_run_review_pipeline(
        self,
        tracking_store: TrackingStore,
        settings: Settings,
        strategy: Strategy,
        screen_harness_yes: AsyncMock,
        dream_report: DreamReport,
    ) -> None:
        """A sign-in able to serve leaves the pipeline running — the usual shape for a
        Claude session."""
        await tracking_store.create_session("s1", "test", "noop", "noop")
        cid = await _create_cycles(tracking_store, "s1", 6)
        credentials = Credentials(Credential(token="t1", label="a"))
        harness = harness_mock(model="noop", effort="medium")
        harness.run.return_value = AgentResult(output="review", structured_output=dream_report)
        harness.credentials = credentials
        screen_harness_yes.credentials = credentials

        result = await maybe_dream(
            make_dream_deps(
                tracking_store,
                strategy=strategy,
                settings=settings,
            ),
            cycle_id=cid,
            harness=harness,
            screen_harness=screen_harness_yes,
            sleep_seconds=_SLEEP,
            health=make_health(),
        )

        assert result is not None
        screen_harness_yes.run.assert_called_once()
        harness.run.assert_called_once()


# ── format tests ─────────────────────────────────────────────────────────────


class TestFormatDreamReport:
    def test_format_includes_all_parts(self, dream_report: DreamReport) -> None:
        text = format_dream_report(dream_report)
        assert "sell target" in text
        assert "exit targets" in text
        # Evidence should NOT appear in formatted output (stored in DB only)
        assert "Evidence:" not in text
        assert "Suggestion:" not in text

    def test_recurrence_count_not_agent_facing(self) -> None:
        """The count feeds the dashboard, never the agent's prompt — a
        certified recurrence tally is alibi material."""
        report = DreamReport(
            assessment="Pattern persists",
            learnings=[
                DreamLearning(
                    insight="Stick to pre-defined exit targets.",
                    evidence="Cycles 5-30",
                    recurrence_count=4,
                )
            ],
        )
        text = format_dream_report(report)
        assert "Stick to pre-defined exit targets." in text
        assert "recurrence" not in text.lower()
        assert "consecutive" not in text.lower()

    def test_format_empty_learnings(self) -> None:
        report = DreamReport(
            assessment="Not enough data to draw conclusions",
            learnings=[],
        )
        text = format_dream_report(report)
        assert "Not enough data" in text


# ── store method tests ───────────────────────────────────────────────────────


# ── dashboard helper tests ───────────────────────────────────────────────────


class TestDashboardHelpers:
    def test_parse_learnings_valid(self) -> None:
        from printer.dashboard.routes._dreamers import parse_learnings

        dream: dict[str, object] = {"learnings_json": '[{"insight": "x", "evidence": "y"}]'}
        result = parse_learnings(dream)  # type: ignore[arg-type]
        assert len(result) == 1
        assert result[0]["insight"] == "x"

    def test_parse_learnings_none(self) -> None:
        from printer.dashboard.routes._dreamers import parse_learnings

        dream: dict[str, object] = {"learnings_json": None}
        result = parse_learnings(dream)  # type: ignore[arg-type]
        assert result == []

    def test_build_dream_rows_numbering(self) -> None:
        from printer.dashboard.routes._dreamers import build_dream_rows

        dreams: list[dict[str, object]] = [
            {
                "id": "d1",
                "cycle_id": "c9",
                "status": "completed",
                "started_at": "2026-01-01T00:00:00Z",
                "duration_ms": 5000,
                "assessment": "Good",
                "learnings_json": "[]",
                "error": None,
            },
            {
                "id": "d2",
                "cycle_id": "c4",
                "status": "failed",
                "started_at": "2026-01-01T01:00:00Z",
                "duration_ms": 1000,
                "assessment": None,
                "learnings_json": None,
                "error": "timeout",
            },
        ]
        rows = build_dream_rows(dreams, total=25, cycle_numbers={"c9": 90, "c4": 40})  # type: ignore[arg-type]
        assert rows[0]["number"] == 25  # most recent = total
        assert rows[1]["number"] == 24
        # after_cycle is the cycle number the review followed, not a dream count
        assert rows[0]["after_cycle"] == 90
        assert rows[1]["after_cycle"] == 40

    def test_dream_header_context_covers_every_header_variable(self) -> None:
        """The header renders standalone on refresh, so a variable missing here
        blanks out rather than failing loudly."""
        from printer.dashboard.routes._dreamers import dream_header_context

        dream: dict[str, object] = {
            "id": "d1",
            "cycle_id": "c9",
            "status": "completed",
            "duration_ms": 5000,
            "learnings_json": "[]",
        }
        ctx = dream_header_context(dream, 90)  # type: ignore[arg-type]
        assert set(ctx) == {
            "dream",
            "dream_after_cycle",
            "dream_duration",
            "dream_learnings",
        }
        assert ctx["dream_after_cycle"] == 90


# ── parse_learnings_json tests ────────────────────────────────────────────


class TestParseLearningsJson:
    def test_valid_json_returns_learnings(self) -> None:
        raw = '[{"insight": "Exit discipline was poor", "evidence": "Moved target in cycle 7"}]'
        result = parse_learnings_json(raw)
        assert len(result) == 1
        assert isinstance(result[0], DreamLearning)
        assert result[0].insight == "Exit discipline was poor"
        assert result[0].evidence == "Moved target in cycle 7"
        # Pre-recurrence_count rows parse with the default
        assert result[0].recurrence_count is None

    def test_multiple_learnings(self) -> None:
        raw = '[{"insight": "First", "evidence": "e1"}, {"insight": "Second", "evidence": "e2"}]'
        result = parse_learnings_json(raw)
        assert len(result) == 2
        assert result[0].insight == "First"
        assert result[1].insight == "Second"

    def test_none_returns_empty(self) -> None:
        assert parse_learnings_json(None) == []

    def test_empty_string_returns_empty(self) -> None:
        assert parse_learnings_json("") == []

    @pytest.mark.parametrize(
        "raw",
        ["not valid json{{{", '[{"finding": "x", "evidence": "y", "suggestion": "z"}]'],
        ids=["malformed", "unknown_fields"],
    )
    def test_unreadable_row_raises(self, raw: str) -> None:
        """A row that doesn't parse is corruption, not a review without findings."""
        with pytest.raises(ValueError):
            parse_learnings_json(raw)


# ── get_previous_reviews page budget ─────────────────────────────────────────


class TestPreviousReviewsPageBudget:
    """The MCP tool bounds each page by serialized size, not just row count."""

    async def _seed_completed_dreams(
        self, store: TrackingStore, session_id: str, count: int, *, insight_chars: int
    ) -> None:
        cid = await _create_cycles(store, session_id, 1)
        base = datetime.now(UTC) - timedelta(hours=count)
        for i in range(count):
            dream_id = await seed_dream(
                store,
                session_id,
                cid,
                started_at=base + timedelta(hours=i),
            )
            await complete_seeded_dream(
                store,
                dream_id,
                status=AgentRunStatus.COMPLETED,
                duration_ms=1000,
                assessment=f"assessment {i}",
                learnings_json=json.dumps(
                    [{"insight": "x" * insight_chars, "evidence": f"evidence {i}"}]
                ),
            )

    async def _fetch(
        self, store: TrackingStore, session_id: str, *, limit: int, offset: int = 0
    ) -> ReviewHistoryList:
        state = SimpleNamespace(
            session_id=session_id,
            tracker=store,
            strategy_name="test",
            cycle_id=None,
            run_id="",
            role=AgentRole.DREAMER,
            subagent_name="",
        )
        result = await get_previous_reviews(limit=limit, offset=offset, ctx=make_ctx(state))
        assert isinstance(result, ReviewHistoryList)
        return result

    async def test_oversized_page_cut_to_budget(self, tracking_store: TrackingStore) -> None:
        await self._seed_completed_dreams(tracking_store, "s1", 10, insight_chars=6000)
        result = await self._fetch(tracking_store, "s1", limit=10)

        assert 0 < len(result.reviews) < 10
        assert result.has_more is True
        assert result.total == 10
        serialized = sum(len(e.model_dump_json()) for e in result.reviews)
        assert serialized <= PAGE_BUDGET_CHARS

    async def test_offset_pages_through_everything(self, tracking_store: TrackingStore) -> None:
        await self._seed_completed_dreams(tracking_store, "s1", 10, insight_chars=6000)
        seen: list[str] = []
        offset = 0
        while True:
            page = await self._fetch(tracking_store, "s1", limit=10, offset=offset)
            assert page.reviews, "each page must make progress"
            seen.extend(e.assessment for e in page.reviews)
            offset += len(page.reviews)
            if not page.has_more:
                break
        assert sorted(seen) == sorted(f"assessment {i}" for i in range(10))

    async def test_single_entry_over_budget_still_returned(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed_completed_dreams(
            tracking_store, "s1", 1, insight_chars=PAGE_BUDGET_CHARS + 1000
        )
        result = await self._fetch(tracking_store, "s1", limit=10)
        assert len(result.reviews) == 1
        assert result.has_more is False

    async def test_small_history_untouched(self, tracking_store: TrackingStore) -> None:
        await self._seed_completed_dreams(tracking_store, "s1", 3, insight_chars=100)
        result = await self._fetch(tracking_store, "s1", limit=10)
        assert len(result.reviews) == 3
        assert result.has_more is False

    async def test_after_cycle_is_the_cycle_number_not_the_finished_count(
        self, tracking_store: TrackingStore
    ) -> None:
        """Reviews are addressed by the same cycle numbers as every other
        introspection tool, so a citation lands on the cycle that was reviewed."""
        await _create_cycles(tracking_store, "s1", 3)
        await _create_cycles(tracking_store, "s1", 4, status=CycleStatus.RATE_LIMITED)
        cid = await _create_cycles(tracking_store, "s1", 1)

        dream_id = await seed_dream(tracking_store, "s1", cid)
        await complete_seeded_dream(
            tracking_store, dream_id, status=AgentRunStatus.COMPLETED, duration_ms=1000
        )

        result = await self._fetch(tracking_store, "s1", limit=10)
        assert [e.after_cycle for e in result.reviews] == [8]


# ── The tool sets each dream role runs on ────────────────────────────────────


@pytest.mark.parametrize(
    ("role", "tools", "delegate_share", "deadline_mode"),
    [
        (AgentRole.DREAMER_SCREEN, SCREEN_TOOLS, 0.4, "warn"),
        (AgentRole.DREAMER, DREAMER_TOOLS, _DREAM_DELEGATE_SHARE, "block"),
        (AgentRole.LIGHT_DREAMER, LIGHT_DREAM_TOOLS, 0.4, "warn"),
    ],
)
async def test_each_dream_role_runs_on_its_own_tools(
    tracking_store: TrackingStore,
    monkeypatch: pytest.MonkeyPatch,
    role: AgentRole,
    tools: tuple[str, ...],
    delegate_share: float,
    deadline_mode: str,
) -> None:
    """The screen, the review and the light dream each register their own fixed,
    read-only tool set; the review alone sets its subagents' share of the budget
    and blocks gathering past its soft deadline."""
    settings = Settings(dreamer_enabled=True, light_dream_enabled=True, subagent_call_share=0.4)
    strategy = Strategy(
        name="test", harness=AgentHarnessType.NOOP, model="noop", strategy="Test strategy"
    )
    await tracking_store.create_session("s1", "test", "noop", "noop")
    cid = ""
    for _ in range(6):
        cid = await seed_report_cycle(tracking_store, "s1")
    registry = RunContextRegistry()
    registered: list[AgentRunContext] = []
    register = registry.register

    def capture(context: AgentRunContext, settings_: Settings) -> str:
        registered.append(context)
        return register(context, settings_)

    monkeypatch.setattr(registry, "register", capture)
    built: list[dict[str, Any]] = []
    build = dream_deps_module.build_sleep_agent_context

    def spy(**kwargs: Any) -> AgentRunContext:
        built.append(kwargs)
        return build(**kwargs)

    monkeypatch.setattr(dream_deps_module, "build_sleep_agent_context", spy)
    deps = make_dream_deps(
        tracking_store, strategy=strategy, settings=settings, run_context_registry=registry
    )
    harness = harness_mock()
    now = datetime.now(UTC)
    match role:
        case AgentRole.DREAMER_SCREEN:
            harness.run.return_value = AgentResult(output="o", structured_output=DreamScreen())
            review = await gather_review(tracking_store, "s1", cid, now=now)
            assert review is not None
            await run_screen(review, deps, harness=harness, cycle_id=cid, timeout=60)
        case AgentRole.DREAMER:
            harness.run.return_value = AgentResult(
                output="o", structured_output=DreamReport(assessment="ok", learnings=[])
            )
            review = await gather_review(tracking_store, "s1", cid, now=now)
            assert review is not None
            outcome = ScreenOutcome(
                review, DreamScreen(should_dream=True, reason="r"), run=None, review_timeout=3600
            )
            await review_step(outcome, deps, cycle_id=cid, harness=harness, now=now)
        case AgentRole.LIGHT_DREAMER:
            harness.run.return_value = AgentResult(
                output="o", structured_output=LightDreamResult(memory="m")
            )
            gathered = await gather_light_dream(tracking_store, "s1", strategy, settings, now=now)
            assert gathered is not None
            await run_light_dream(gathered, deps, harness=harness)
        case _:
            raise ValueError(role)

    [kwargs] = built
    assert (kwargs["role"], kwargs["only_these_tools"]) == (role, tools)
    assert kwargs["delegate_share"] == delegate_share
    # The run's own context registers first; its subagents' follow.
    context = registered[0]
    assert (context.role, context.read_only, context.deadline_mode) == (role, True, deadline_mode)
    assert set(tools) <= set(context.only_these_tools)
