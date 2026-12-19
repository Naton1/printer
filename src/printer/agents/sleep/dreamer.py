"""Dreamer — automated trading journal review during agent sleep.

While the main agent sleeps between cycles, the dreamer investigates the
agent's own logs (thinking, tool calls, decisions, outcomes) to surface
actionable learnings.  It runs as a multi-turn agent with introspection
tools and saves findings for injection into the next cycle's prompt.

A cheap screen agent, on the dreamer's harness, decides each long sleep whether
a review is warranted; a session whose review has lapsed, or that has sat idle
in cash, gets one without asking.

Public API:
    DreamReport           — structured output from a dream session
    DreamScreen           — structured output from the screen gate
    maybe_dream()         — sleep-phase entry: screen → dream
    format_dream_report() — render DreamReport for prompt injection
"""

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from printer.agents.role_run import RoleRunResult, RoleRunSpec, run_role_agent
from printer.agents.sleep.dream_deps import DreamDeps
from printer.config import Settings
from printer.harnesses.base import AgentHarness
from printer.mcp.responses import DreamLearning
from printer.prompts.template import render
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.types import AgentHarnessType, AgentRole
from printer.support.utils import (
    DATETIME_FORMAT_FULL,
    ensure_utc,
    format_age,
    format_duration,
    generate_id,
    pluralize,
)
from printer.tracking.metrics import cash_fraction, compute_alpha, format_alpha
from printer.tracking.models import CycleBreakdown, DreamRow, DreamScreenStatus
from printer.tracking.store import MAX_SNAPSHOTS_PER_SESSION, TrackingStore

if TYPE_CHECKING:
    from printer.agents.sleep.health import SleepAgentHealth


# ── Constants ────────────────────────────────────────────────────────────────

# Minimum completed cycles before dreaming is eligible
_MIN_CYCLES = 5

# Minimum post-screen budget for a full review. Completed reviews take a median
# ~625s and p90 ~882s, and a review cut short is lost whole (there is no partial
# save), so 900 covers ~p90. A blocked short window costs nothing durable: the
# screen dedup is keyed on cycle_id, so the review re-attempts on the next long
# sleep.
_MIN_DREAM_SECONDS = 900

# The end of a sleep kept clear of the screen and review.
PRE_WAKE_BUFFER_SECONDS = 60

# Minimum sleep window: dream budget plus the pre-wake buffer. Shorter sleeps
# skip before any DB query or screen run; reviews concentrate on the long
# (overnight) windows where they actually complete.
_MIN_SLEEP_SECONDS = _MIN_DREAM_SECONDS + PRE_WAKE_BUFFER_SECONDS

# Maximum time (seconds) for the dream screen to decide
_SCREEN_TIMEOUT = 180.0

# Deterministic escalation: a review without asking the screen, in two shapes.
# - Expired: the last review has stopped standing in the prompt (_REVIEW_STANDING_DAYS
#   after first delivery). The standing review is part of the agent's context, so the
#   system refreshes it when it lapses.
# - Idle: this long without a fill, capital mostly in cash, and no review started in
#   the window (covers never-reviewed sessions). The review-age clause is the rate limit.
# Either way, at most one attempt per _FORCE_ATTEMPT_SPACING.
_FORCE_IDLE_DAYS = 7.0
_FORCE_CASH_FRACTION = Decimal("0.70")
# A failed forced dream retries next sleep, but never more than one attempt
# (any outcome) per day — a capacity blackout can't burn an attempt per sleep.
_FORCE_ATTEMPT_SPACING = timedelta(hours=24)

# How long a delivered review stands in cycle prompts; past it the expired arm forces
# a fresh one. The clock starts at first delivery, so a stopped session doesn't burn it.
_REVIEW_STANDING_DAYS = _FORCE_IDLE_DAYS

# A review needs a fair conversion window before "no fill since it ran" reads
# as non-conversion — two reviews a day apart with resting orders is not a
# stall, and the escalation prompt + operator alert must not claim one. The
# anchor is the newest review at least this old, so frequent reviews can't
# reset the window.
_STALL_MIN_REVIEW_AGE = timedelta(days=3)

# Fraction of the dream budget spent gathering history before the read tools cut
# over to "submit now" — the tail is reserved for synthesis so the review is
# delivered instead of hard-killed mid-read when the budget runs out.
_DREAM_SOFT_FRACTION = 0.8
# Floor on that tail: one validator run plus the submit turn. A pure fraction
# leaves ~2 minutes on the smallest admitted budgets, where finishing in time is
# a coin flip.
_DREAM_SOFT_TAIL_MIN_SECONDS = 180.0
# Share of the read budget the validators and other subagents may spend. The
# reviewer's own reads after they stop peaked at ~95k chars, so the rest is its
# reserve; kept apart from subagent_call_share, which is tuned for cycles.
_DREAM_DELEGATE_SHARE = 0.9


def _dream_soft_tail(dream_timeout: float) -> float:
    """Seconds reserved at the end of the dream budget for synthesis + submit."""
    return max(_DREAM_SOFT_TAIL_MIN_SECONDS, dream_timeout * (1 - _DREAM_SOFT_FRACTION))


def _dreamer_system_prompt(*, running_memory: bool) -> str:
    """The reviewer's system prompt; *running_memory* while the light dream keeps one."""
    return render(
        "dreamer_system.jinja",
        standing_days=int(_REVIEW_STANDING_DAYS),
        running_memory=running_memory,
    )


# ── Models ───────────────────────────────────────────────────────────────────


class DreamReport(BaseModel):
    """Your review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment: str = Field(
        description="Overall assessment — what's working, what isn't, key takeaways."
    )
    learnings: list[DreamLearning] = Field(
        default_factory=list,
        description="Specific findings grounded in evidence from the logs.",
    )


# The dream screen's structured output: a cheap gate in front of the full review.
class DreamScreen(BaseModel):
    """Your screening decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    should_dream: bool = Field(
        default=False,
        description="Whether a full journal review should run during this sleep period.",
    )
    reason: str = Field(
        default="",
        description="Brief explanation of why a review is or isn't warranted.",
    )


_DREAM_SCREEN_PROMPT = render("dream_screen_system.jinja")


def parse_learnings_json(raw: str | None) -> list[DreamLearning]:
    """A review row's stored findings; empty when it has none."""
    return [DreamLearning(**lr) for lr in json.loads(raw)] if raw else []


# ── Gating ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LastReview:
    """The last completed review and what has happened since it.

    ``cycle`` is the number of the cycle the review followed — the number the
    tools address by, counting every attempt, so it lives in a different space
    than the breakdowns. ``since`` covers the attempts after that cycle, and
    ``orders_filled_since`` the distinct orders with a fill after the review
    started."""

    cycle: int
    completed_at: datetime
    since: CycleBreakdown
    orders_filled_since: int


@dataclass(frozen=True, slots=True)
class DreamGate:
    """A session's state once it has enough cycles for a review.

    A non-None ``force_reason`` bypasses the screen: the session's review state
    calls for one without the screen (see ``_check_force_escalation``) and the
    reason names the facts.

    ``totals`` covers the whole session; ``last_review`` is None when no
    review has completed."""

    totals: CycleBreakdown
    last_review: LastReview | None = None
    force_reason: str | None = None
    # Completion of the newest review at least _STALL_MIN_REVIEW_AGE old when no
    # order has filled since it started. Drives the escalation note and operator alert.
    stalled_since: datetime | None = None


def _completed_at(dream: DreamRow) -> datetime:
    """When a review finished — its start for rows that never recorded an end."""
    return ensure_utc(dream["ended_at"] or dream["started_at"])


def _review_expires_at(dream: DreamRow) -> datetime | None:
    """When a review stops standing in cycle prompts: _REVIEW_STANDING_DAYS after
    first delivery. None until delivered — an undelivered review is still to stand."""
    delivered_at = dream.get("delivered_at")
    if not delivered_at:
        return None
    return ensure_utc(delivered_at) + timedelta(days=_REVIEW_STANDING_DAYS)


async def _dream_gate(store: TrackingStore, session_id: str, *, now: datetime) -> DreamGate | None:
    """The session's review state as of *now*, or None before it has enough cycles."""
    totals, latest, fill_at, stall_anchor = await asyncio.gather(
        store.count_cycle_outcomes(session_id),
        store.get_latest_completed_dream(session_id),
        store.get_fill_recency(session_id),
        store.get_latest_completed_dream(session_id, started_before=now - _STALL_MIN_REVIEW_AGE),
    )

    if totals.reported < _MIN_CYCLES:
        return None

    # Fill-idle since before the newest review old enough to have converted:
    # nothing filled after it, whatever reviews ran since.
    stalled_since = (
        _completed_at(stall_anchor)
        if stall_anchor is not None
        and fill_at is not None
        and fill_at <= ensure_utc(stall_anchor["started_at"])
        else None
    )
    last_review: LastReview | None = None
    orders_filled = 0
    if latest:
        review_cycle, since_review, fills = await asyncio.gather(
            store.get_cycle_number(session_id, latest["cycle_id"]),
            store.count_cycle_outcomes(session_id, after_cycle_id=latest["cycle_id"]),
            store.get_fill_events_since(session_id, ensure_utc(latest["started_at"])),
        )
        orders_filled = len({f.order_id for f in fills})
        if review_cycle is not None:
            last_review = LastReview(
                cycle=review_cycle,
                completed_at=_completed_at(latest),
                since=since_review,
                orders_filled_since=orders_filled,
            )
    return DreamGate(
        totals=totals,
        last_review=last_review,
        force_reason=await _check_force_escalation(
            store, session_id, latest, fill_at, orders_filled, now=now
        ),
        stalled_since=stalled_since,
    )


async def _check_force_escalation(
    store: TrackingStore,
    session_id: str,
    latest_completed: DreamRow | None,
    fill_idle_since: datetime | None,
    orders_filled_since: int,
    *,
    now: datetime,
) -> str | None:
    """Deterministic screen bypass — a reason string naming the facts, else ``None``.

    Two arms, checked in order (see the ``_FORCE_*`` constants): the session has
    sat idle in cash with no recent review, or its last review has stopped
    standing in the prompt. Either way at most one attempt per
    ``_FORCE_ATTEMPT_SPACING``. *orders_filled_since* counts the distinct orders
    filled since *latest_completed* started.
    """
    reason = await _idle_reason(
        store, session_id, latest_completed, fill_idle_since, now=now
    ) or _expired_review_reason(latest_completed, orders_filled_since, now=now)
    if reason is None:
        return None
    latest_attempt = await store.get_latest_dream(session_id)
    if latest_attempt is not None:
        attempt_age = now - ensure_utc(latest_attempt["started_at"])
        if attempt_age < _FORCE_ATTEMPT_SPACING:
            return None
    return reason


async def _idle_reason(
    store: TrackingStore,
    session_id: str,
    latest_completed: DreamRow | None,
    fill_idle_since: datetime | None,
    *,
    now: datetime,
) -> str | None:
    """The idle arm: no fill for ``_FORCE_IDLE_DAYS``, capital mostly in cash, and
    no review started in that window.

    *fill_idle_since* is fill recency, not order recency: a resting limit
    order that never fills is not deployment, and re-placing one daily must
    not reset the clock.
    """
    dream_age = (
        now - ensure_utc(latest_completed["started_at"]) if latest_completed is not None else None
    )
    if dream_age is not None and dream_age < timedelta(days=_FORCE_IDLE_DAYS):
        return None
    if fill_idle_since is None:
        return None
    idle_days = (now - fill_idle_since).total_seconds() / 86400
    if idle_days < _FORCE_IDLE_DAYS:
        return None
    snapshots = await store.get_portfolio_snapshots(session_id=session_id, limit=1)
    fraction = cash_fraction(snapshots[0]) if snapshots else None
    if fraction is None or fraction < _FORCE_CASH_FRACTION:
        return None
    review_age = (
        f"the last review ran {dream_age.days} days ago"
        if dream_age is not None
        else "no review has run for this session yet"
    )
    return (
        f"Automatic review: no fills in {idle_days:.1f} days with "
        f"{fraction:.0%} of capital in cash; {review_age}."
    )


def _expired_review_reason(
    latest: DreamRow | None, orders_filled_since: int, *, now: datetime
) -> str | None:
    """The expired arm: the last review has stopped standing in the prompt."""
    expires_at = _review_expires_at(latest) if latest is not None else None
    if expires_at is None or now < expires_at:
        return None
    fills = (
        f"{pluralize(orders_filled_since, 'order')} filled since it ran"
        if orders_filled_since
        else "no order has filled since it ran"
    )
    return (
        f"Automatic review: the last review stopped standing in the agent's prompt "
        f"{format_age(expires_at, now)}; {fills}."
    )


def _attempt_note(breakdown: CycleBreakdown) -> str:
    """``"2 failed attempts and 1 rate-limited attempt"`` — empty for a
    clean window."""
    parts = [
        pluralize(n, f"{label} attempt")
        for n, label in ((breakdown.failed, "failed"), (breakdown.rate_limited, "rate-limited"))
        if n
    ]
    return " and ".join(parts)


def _session_summary(totals: CycleBreakdown) -> str:
    """``"12 completed cycles (plus 2 failed attempts)"`` — the session-lifetime
    headline for the review prompts."""
    phrase = pluralize(totals.reported, "completed cycle")
    note = _attempt_note(totals)
    return f"{phrase} (plus {note})" if note else phrase


async def _build_activity_text(store: TrackingStore, session_id: str, *, now: datetime) -> str:
    """Order-recency facts for the review prompts — context the screen and dream
    agents weigh themselves, not a classification. Empty when the session has
    no finished cycles."""
    breakdown, idle_since = await store.get_order_recency(session_id)
    if idle_since is None:
        return ""
    idle_days = (now - idle_since).total_seconds() / 86400
    window = pluralize(breakdown.reported, "completed cycle")
    if note := _attempt_note(breakdown):
        window += f"; {note} in the same window"
    text = f"Order recency: no orders in the past {idle_days:.1f} days ({window})."
    # Fill recency separately — an unfilled resting order must not mask an idle stretch.
    fill_idle_since = await store.get_fill_recency(session_id)
    if fill_idle_since is not None:
        fill_idle_days = (now - fill_idle_since).total_seconds() / 86400
        text += f" No order fills in the past {fill_idle_days:.1f} days."
    snapshots = await store.get_portfolio_snapshots(
        session_id=session_id, limit=MAX_SNAPSHOTS_PER_SESSION
    )
    if snapshots:
        snap = snapshots[0]
        fraction = cash_fraction(snap)
        cash_str = f", {fraction:.0%} cash" if fraction is not None else ""
        text += f" Latest snapshot: equity ${snap.equity:,.2f}{cash_str}."
        alpha = compute_alpha(snapshots)
        if alpha is not None:
            text += f" {format_alpha(alpha)}."
    return text


def _reported_clause(since: CycleBreakdown) -> str:
    """The clause naming each attempt outcome since the last review.

    Cycle numbers advance on every attempt, so the reported count runs below
    the span under failures or throttling — naming the rest keeps the
    difference from reading as deliberate idleness.
    """
    reported = f", {since.reported} of which produced a report"
    if note := _attempt_note(since):
        reported += f" ({note})"
    return reported


def _build_screen_user_prompt(
    gate: DreamGate,
    current_cycle_number: int,
    strategy_text: str,
    activity_text: str = "",
    *,
    now: datetime,
) -> str:
    """Build the user prompt for a dream screen.

    Places the last review in clock time and states what happened since it —
    the session-wide order-recency facts alone can't tell a fresh review from
    a stale one.
    """
    last = gate.last_review
    if last is None:
        review_window = "No previous reviews have been run."
    else:
        cycles_since = current_cycle_number - last.cycle
        fills = (
            f"{pluralize(last.orders_filled_since, 'order')} filled"
            if last.orders_filled_since
            else "no fills"
        )
        review_window = (
            f"Last review completed {format_age(last.completed_at, now)}, after cycle "
            f"{last.cycle}. Since then: {pluralize(cycles_since, 'cycle')}"
            f"{_reported_clause(last.since)}; {fills}."
        )

    return render(
        "dream_screen_user.jinja",
        now=now.strftime(DATETIME_FORMAT_FULL),
        session_summary=_session_summary(gate.totals),
        review_window=review_window,
        strategy_text=strategy_text,
        activity_text=activity_text,
    )


# ── Core ─────────────────────────────────────────────────────────────────────


def _build_dream_user_prompt(
    gate: DreamGate,
    current_cycle_number: int,
    strategy_text: str,
    screen_reason: str = "",
    activity_text: str = "",
    *,
    now: datetime,
) -> str:
    """Build the user prompt for a dream session.

    The review window is stated in cycle numbers — the space the tools address
    by — anchored on the cycle the last review followed. The gate's finished-
    cycle counts never enter the range; they only label how much of it reported.
    """
    last = gate.last_review
    if last is not None:
        cycles_since = current_cycle_number - last.cycle
        review_window = (
            f"Focus on cycles {last.cycle + 1}\u2013{current_cycle_number}"
            f" — the {cycles_since} cycles since the last review"
            f"{_reported_clause(last.since)}. Read earlier "
            f"cycles only when a specific finding needs historical confirmation."
        )
    else:
        review_window = (
            "This is the first review for this session — no prior review to build on. "
            "Weight the most recent cycles and the overall trajectory; go deep where it's "
            "most informative rather than reading every cycle end to end."
        )

    return render(
        "dream_user.jinja",
        now=now.strftime(DATETIME_FORMAT_FULL),
        session_summary=_session_summary(gate.totals),
        review_window=review_window,
        screen_reason=screen_reason,
        forced=gate.force_reason is not None,
        strategy_text=strategy_text,
        activity_text=activity_text,
        stalled_since=(
            gate.stalled_since.strftime(DATETIME_FORMAT_FULL) if gate.stalled_since else None
        ),
        stalled_age=format_age(gate.stalled_since, now) if gate.stalled_since else None,
    )


# ── Formatting ───────────────────────────────────────────────────────────────


def format_dream_report(report: DreamReport) -> str:
    """Format a DreamReport as human-readable text for prompt injection."""
    lines = [report.assessment, ""]
    for i, learning in enumerate(report.learnings, 1):
        lines.append(f"{i}. {learning.insight}")
        lines.append("")
    return "\n".join(lines).strip()


def _format_dream(dream: DreamRow) -> str:
    """Build DreamReport from a dream row and format for prompt injection."""
    learnings = parse_learnings_json(dream.get("learnings_json"))
    report = DreamReport(
        assessment=dream.get("assessment") or "No assessment available.",
        learnings=learnings,
    )
    return format_dream_report(report)


async def get_dream_journal(
    store: TrackingStore, session_id: str, settings: Settings, *, now: datetime
) -> tuple[str | None, str] | None:
    """Retrieve formatted findings from the latest completed dream; none while
    reviews are off.

    The latest review stands in every cycle prompt until the next review
    supersedes it or it expires ``_REVIEW_STANDING_DAYS`` after first
    delivery — the agent's notes are durable, and a corrective that appears
    once then vanishes structurally loses to them; past the window it stops
    standing, and the gate forces a fresh review.

    Returns ``(dream_id, formatted_text)``. ``dream_id`` is set only for a
    review not yet delivered, so the caller can defer ``mark_dream_delivered``
    until the cycle succeeds (findings aren't silently lost if the cycle
    fails); a standing (already-delivered) review returns ``None`` — there is
    nothing to mark.
    """
    if not settings.dreamer_enabled:
        return None
    dream = await store.get_latest_completed_dream(session_id)
    if dream is None:
        return None
    expires_at = _review_expires_at(dream)
    if expires_at is not None and now >= expires_at:
        return None
    completed_at = _completed_at(dream)
    completed = completed_at.strftime(DATETIME_FORMAT_FULL)
    review_cycle = await store.get_cycle_number(session_id, dream["cycle_id"])
    anchor = f" after cycle {review_cycle}" if review_cycle else ""
    body = _format_dream(dream)
    if expires_at is not None:
        age = format_age(completed_at, now)
        remaining = format_duration(int((expires_at - now).total_seconds()))
        return None, (
            f"Standing review, completed {completed}{anchor} "
            f"({age}; stands another {remaining}):\n\n{body}"
        )
    return dream["id"], (
        f"New review, completed {completed}{anchor} "
        f"(stands for the next {int(_REVIEW_STANDING_DAYS)} days):\n\n{body}"
    )


async def get_standing_dream_journal(
    store: TrackingStore, session_id: str, settings: Settings, *, now: datetime
) -> str | None:
    """Formatted findings of the review standing in the agent's prompt at
    *now* — what the light dream should see the agent saw."""
    result = await get_dream_journal(store, session_id, settings, now=now)
    return result[1] if result else None


# ── Screen ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ReviewInput:
    """What the screen and review prompts are built from, at one instant."""

    gate: DreamGate
    activity_text: str
    cycle_number: int
    now: datetime

    def screen_prompt(self, strategy_text: str) -> str:
        return _build_screen_user_prompt(
            self.gate, self.cycle_number, strategy_text, self.activity_text, now=self.now
        )

    def review_prompt(self, strategy_text: str, screen_reason: str, *, now: datetime) -> str:
        """The review's prompt, stamped with the review's own start *now* — a
        screen can run minutes between the gather and the review."""
        return _build_dream_user_prompt(
            self.gate,
            self.cycle_number,
            strategy_text,
            screen_reason=screen_reason,
            activity_text=self.activity_text,
            now=now,
        )


async def gather_review(
    store: TrackingStore, session_id: str, cycle_id: str, *, now: datetime
) -> ReviewInput | None:
    """The review's inputs after cycle *cycle_id* at *now*, or None when the
    session's state doesn't call for one: too few cycles, or a review already
    followed this cycle. A forced review skips the screen."""
    gate = await _dream_gate(store, session_id, now=now)
    if gate is None:
        return None
    cycle_number = await store.get_cycle_number(session_id, cycle_id) or gate.totals.attempts
    # A restart re-enters the sleep of the cycle it interrupted.
    if gate.last_review is not None and gate.last_review.cycle >= cycle_number:
        return None
    activity_text = await _build_activity_text(store, session_id, now=now)
    return ReviewInput(gate, activity_text, cycle_number, now)


async def run_screen(
    review: ReviewInput,
    deps: DreamDeps,
    *,
    harness: AgentHarness,
    cycle_id: str,
    timeout: float,
) -> RoleRunResult[DreamScreen]:
    """One screen run on *review* after cycle *cycle_id*, recording its verdict.

    A screen that produced no verdict stays out of dream_screens — "the
    reviewer never ran" must not read as "the reviewer said no". The
    agent_runs row already records the failure, and the next sleep period
    re-screens cleanly.
    """
    log, store = deps.log.bind(component="dream_screen"), deps.store
    result = await run_role_agent(
        spec=RoleRunSpec(
            role=AgentRole.DREAMER_SCREEN,
            harness=harness,
            user_prompt=review.screen_prompt(deps.strategy.strategy),
            system_prompt=_DREAM_SCREEN_PROMPT,
            output_model=DreamScreen,
            timeout=timeout,
        ),
        session_id=deps.session_id,
        cycle_id=cycle_id,
        settings=deps.settings,
        store=store,
        log=log,
        tools=deps.tools_for(AgentRole.DREAMER_SCREEN, harness, cycle_id=cycle_id),
        strategy=deps.strategy,
        stop_requested=deps.stop_requested,
    )
    screen = result.parsed
    if screen is None:
        return result
    log.info("dream_screen_result", should_dream=screen.should_dream, reason=screen.reason[:200])
    try:
        await store.save_dream_screen_extras(
            result.run_id, approved=screen.should_dream, reason=screen.reason
        )
        # Restore the per-outcome chip on agent_runs.  Leave helper-marked
        # "failed"/"cancelled" alone so genuine failures stay visible.
        await store.update_agent_run(
            result.run_id,
            status=DreamScreenStatus.APPROVED if screen.should_dream else DreamScreenStatus.SKIPPED,
        )
    except Exception:
        log.error("dream_screen_persist_failed", exc_info=True)
    return result


# ── Sleep-phase entry points ─────────────────────────────────────────────────


def _credentials_unavailable(harness: AgentHarness) -> bool:
    """The harness runs on a sign-in that can't serve now."""
    return harness.credentials is not None and not harness.credentials.can_serve()


@dataclass(frozen=True, slots=True)
class ScreenOutcome:
    """What the screen step decided for one sleep. ``run`` is None when the gate
    forced a review, so no screen ran; ``review_timeout`` is what the sleep leaves
    for the review."""

    review: ReviewInput
    screen: DreamScreen
    run: RoleRunResult[DreamScreen] | None
    review_timeout: float


async def screen_step(
    deps: DreamDeps,
    *,
    cycle_id: str,
    screen_harness: AgentHarness,
    sleep_seconds: float,
    now: datetime,
) -> ScreenOutcome | None:
    """Decide whether the sleep after cycle *cycle_id* should hold a review: None
    when the sleep is too short or the session doesn't call for one, else the
    gate's forced decision or the screen's."""
    if sleep_seconds < _MIN_SLEEP_SECONDS:
        return None
    review = await gather_review(deps.store, deps.session_id, cycle_id, now=now)
    if review is None:
        return None
    gate = review.gate
    if gate.force_reason is None and await deps.store.has_dream_screen_for_cycle(
        deps.session_id, cycle_id
    ):
        deps.log.debug("dream_skipped_already_screened", cycle_id=cycle_id)
        return None

    # _MIN_SLEEP_SECONDS guarantees timeout >= _MIN_DREAM_SECONDS here.
    timeout = sleep_seconds - PRE_WAKE_BUFFER_SECONDS

    if gate.force_reason is not None:
        # Re-run dedup comes from the forced attempt itself: it writes a
        # dreams row, which re-arms the attempt-spacing clause of the force check.
        deps.log.info("dream_forced", reason=gate.force_reason[:200])
        return ScreenOutcome(
            review,
            DreamScreen(should_dream=True, reason=gate.force_reason),
            run=None,
            review_timeout=timeout,
        )
    screen_start = time.monotonic()
    result = await run_screen(
        review,
        deps,
        harness=screen_harness,
        cycle_id=cycle_id,
        timeout=min(_SCREEN_TIMEOUT, timeout),
    )
    return ScreenOutcome(
        review,
        result.parsed or DreamScreen(),
        run=result,
        review_timeout=timeout - (time.monotonic() - screen_start),
    )


async def review_step(
    outcome: ScreenOutcome,
    deps: DreamDeps,
    *,
    cycle_id: str,
    harness: AgentHarness,
    now: datetime,
    alerts: AlertManager = NOOP_ALERTS,
) -> RoleRunResult[DreamReport] | None:
    """Run the review *outcome* calls for after cycle *cycle_id* and save what it
    found: None when the screen declined or the sleep leaves too little time,
    else the run. *now* stamps the prompt and is the date its subagents are told."""
    if not outcome.screen.should_dream:
        return None
    log, store, strategy = deps.log, deps.store, deps.strategy
    dream_timeout = outcome.review_timeout
    if dream_timeout < _MIN_DREAM_SECONDS:
        log.info("dream_skipped_after_screen", reason="insufficient_time")
        return None
    review, screen, gate = outcome.review, outcome.screen, outcome.review.gate

    last = gate.last_review
    log.info(
        "dreamer_starting",
        last_review_cycle=last.cycle if last else None,
        reported_since_review=last.since.reported if last else None,
        failed_since_review=last.since.failed if last else None,
        stalled_since=gate.stalled_since.isoformat() if gate.stalled_since else None,
    )
    if gate.stalled_since is not None:
        # Recurrence-after-flag: the review channel alone hasn't moved the
        # agent, and historically an operator directive is what does. Cooldown
        # keeps this to one ping per (event, session) window.
        stalled_at = gate.stalled_since.strftime(DATETIME_FORMAT_FULL)
        stalled_age = format_age(gate.stalled_since)
        alerts.send_nowait(
            AlertEvent.REVIEW_STALLED,
            f"No fills since a review — {strategy.name}",
            f"A new review is starting and no order has filled since the review "
            f"completed {stalled_at} ({stalled_age}). If the reviews since then asked "
            f"for a change, an operator directive is the lever that has historically "
            f"broken this pattern.",
            session_id=deps.session_id,
            strategy=strategy.name,
        )

    user_prompt = review.review_prompt(strategy.strategy, screen.reason, now=now)
    tools = deps.tools_for(
        AgentRole.DREAMER,
        harness,
        cycle_id=cycle_id,
        delegate_share=_DREAM_DELEGATE_SHARE,
        # On the real clock, whatever instant the prompt is stamped with.
        soft_deadline=datetime.now(UTC)
        + timedelta(seconds=dream_timeout - _dream_soft_tail(dream_timeout)),
        deadline_mode="block",
        read_budget_chars=deps.settings.dream_read_budget_chars or None,
    )
    dream_run_id = generate_id()
    result: RoleRunResult[DreamReport] | None = None
    error: str | None = None
    try:
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.DREAMER,
                harness=harness,
                user_prompt=user_prompt,
                system_prompt=_dreamer_system_prompt(
                    running_memory=deps.settings.light_dream_enabled
                ),
                output_model=DreamReport,
                timeout=dream_timeout,
            ),
            session_id=deps.session_id,
            cycle_id=cycle_id,
            settings=deps.settings,
            store=store,
            log=log,
            tools=tools,
            strategy=strategy,
            run_id=dream_run_id,
            stop_requested=deps.stop_requested,
            now=now,
        )
        if result.parsed is None:
            error = result.error or "No structured output produced"
    except asyncio.CancelledError:
        error = "Cancelled"
        raise
    except Exception as e:
        # Capture the message so the dreams row carries it (helper already
        # marked agent_runs failed before re-raising).
        error = str(e)
        raise
    finally:
        report = result.parsed if result is not None else None
        assessment = report.assessment if report is not None else None
        learnings_json = (
            json.dumps([lr.model_dump() for lr in report.learnings]) if report is not None else None
        )
        try:
            await store.save_dream_extras(
                dream_run_id,
                reason=screen.reason,
                assessment=assessment,
                learnings_json=learnings_json,
                error=error,
            )
        except Exception:
            # Logged not raised — letting a persistence error propagate from inside
            # ``finally`` would clobber the original exception (esp. CancelledError),
            # breaking asyncio cancellation semantics.
            log.error("save_dream_extras_failed", exc_info=True)
    return result


async def maybe_dream(
    deps: DreamDeps,
    *,
    cycle_id: str,
    harness: AgentHarness,
    screen_harness: AgentHarness,
    sleep_seconds: float,
    health: SleepAgentHealth,
    alerts: AlertManager = NOOP_ALERTS,
) -> DreamReport | None:
    """Check preconditions, run dream screen, and execute dream if warranted, in
    the sleep after cycle *cycle_id*.

    Called by the sleep phase. The screen agent (cheap model)
    decides whether a full dream is worth running based on recent activity —
    unless the gate forced the review (lapsed review or established idleness),
    in which case the screen is skipped and the whole budget goes to the review.
    Screen and dream runs each record their outcome on *health* so a
    persistently broken pipeline alerts instead of rotting; precondition
    skips record nothing, including a screen or dreamer harness whose sign-in
    can't serve now.
    """
    if screen_harness.harness_type == AgentHarnessType.NOOP:
        # SCRIPTED strategies get NOOP here via _substitute_scripted
        # (support/model_config.py). The screen would produce no parsed result,
        # leaving a "failed" dream_screens row every cycle. Skip cleanly instead.
        return None
    if sleep_seconds < _MIN_SLEEP_SECONDS:
        return None
    for which, candidate in (("screen", screen_harness), ("dreamer", harness)):
        if _credentials_unavailable(candidate):
            deps.log.info("dream_skipped_sign_in_unavailable", harness=which)
            return None
    outcome = await screen_step(
        deps,
        cycle_id=cycle_id,
        screen_harness=screen_harness,
        sleep_seconds=sleep_seconds,
        now=datetime.now(UTC),
    )
    if outcome is None:
        return None
    if outcome.run is not None:
        health.record(
            "dream_screen", ok=outcome.run.parsed is not None, error=outcome.run.error or ""
        )
    result = await review_step(
        outcome,
        deps,
        cycle_id=cycle_id,
        harness=harness,
        now=datetime.now(UTC),
        alerts=alerts,
    )
    if result is None:
        return None
    ok = result.parsed is not None
    health.record(
        "dreamer", ok=ok, error="" if ok else result.error or "No structured output produced"
    )
    return result.parsed
