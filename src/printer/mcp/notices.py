"""Per-bearer notice policy — what to passively tell a running agent, and when.

Notices are context injected into a live run without the agent asking: a
periodic status line (wall-clock now — the cycle-start ``Now:`` anchor goes
stale over a long run — plus time and capacity remaining), the soft-deadline
wrap-up warning, and research-capacity warnings as the run tree consumes its
shared tool budget. The numbers are there because enforcement alone left agents
learning a budget existed from a refusal minutes after it was gone.

One :class:`RunNotices` board exists per registered bearer token — created in
``RunContextRegistry.register`` and closed at deregistration — and it owns both
the policy (what is due *now*) and the delivery gates (rate intervals,
once-per-level), so each notice is delivered at most once per gate no matter
which carrier asks.

Two carriers drain a board:

- ``NoticeMiddleware`` stamps due notices into MCP tool results — the universal
  carrier that reaches every harness, including CLI subprocesses. Tool-specific
  exclusions (``submit_output``, the clock tools) live there: tool identity
  belongs to the carrier that has one.
- A harness that owns its agent loop (the custom harness) can take the board and
  inject due notices directly into the conversation at turn boundaries. Such a
  carrier sets ``native_delivery``, and the middleware then skips the bearer
  entirely: one consumer per bearer, so a notice can never ride a tool result
  the model won't see (oversized results reach the model truncated) or race a
  concurrent same-bearer consumer.

All notice types are recomputable from state (clock, deadline, shared budget
ledger), so ``due()`` is pull-only — there is no queue to coordinate.

Gating semantics:

- Scripted strategies get no notices at all: they ``json.loads`` result text,
  and an injected block would corrupt the parse. (Budget *enforcement* for
  scripted runs is separately bypassed in ``ToolBudgetMiddleware`` —
  deterministic code's call volume is by construction.)
- The status line's *clock* goes only to roles that act on wall-clock-now
  (trading agent, watcher, their subagents); review/background roles work over
  historical state, where live time is noise. Its *time left* needs a run long
  enough to pace (``STATUS_TIME_LEFT_MIN_WINDOW_S``) — a 300s watcher check has
  no plan to adjust.
- Acting roles get *time left* and *capacity* only once that limit is 60% used
  (window elapsed; this bearer's own ceiling consumed): their limits rarely
  bind, and a countdown from minute one read as scarcity and cut research the
  run had room for. Review roles get both all run — their char budget binds,
  and nothing else tells them. The deadline and budget notices have **no** role
  gate: a review role runs out of budget exactly like a cycle does.
- The status clock is seeded at construction (the run-start anchor is fresh);
  the deadline warning fires immediately once the deadline passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from printer.support.types import AgentHarnessType
from printer.support.utils import format_duration, pluralize
from printer.trading.sessions import ET

if TYPE_CHECKING:
    from printer.mcp.run_context import AgentRunContext, ToolBudget

STATUS_MIN_INTERVAL_S = 90.0
"""Minimum run wall-clock between status lines. Below this, the last one is close enough."""

STATUS_TIME_LEFT_MIN_WINDOW_S = 3 * STATUS_MIN_INTERVAL_S
"""Shortest run window that gets a time-left readout. A run needs a few status
ticks for pacing to mean anything; below it (watcher checks, advisor calls) the
wrap-up warning stays the only time signal."""

DEADLINE_NOTICE_MIN_INTERVAL_S = 60.0
"""Minimum run wall-clock between wrap-up warnings — one nudge per minute keeps it
present without drowning the transcript."""

WRAP_UP_TEXT = (
    "Your time budget for this run is nearly spent — finish your current "
    "step and deliver your final output now."
)

DELEGATE_RESERVE_TEXT = "Research capacity is down to your reserve — subagents refuse from here."

# Budget warn stages, strongest first: (consumed fraction, notice). The stage
# index from the end is the level recorded per bearer, so crossing straight to
# a higher stage still notifies. The 1.0 stage lands on exempt/write calls
# after exhaustion — a bearer that first acts past the limit (e.g. a
# late-spawned subagent) is told capacity is gone, not "nearly" gone (and has
# no remainder to report).
_WARN_STAGES: tuple[tuple[float, str], ...] = (
    (
        1.0,
        (
            "Research capacity for this run is spent — gathering tools now refuse. "
            "Act on what you have and deliver your output."
        ),
    ),
    (
        0.85,
        (
            "Research capacity for this run is down to about {left}, and further gathering "
            "(including web search) is unlikely to change the outcome. Wrap up now — "
            "finish with what you have and deliver your output."
        ),
    ),
    (
        0.6,
        (
            "Research capacity for this run is down to about {left} — prioritize synthesis "
            "and decisions over further gathering."
        ),
    ),
)

# Share of a limit an acting role uses before its status line reports what's
# left of it — the first warn stage, where the capacity warning opens too.
_ACTING_READOUT_FROM = _WARN_STAGES[-1][0]


class NoticeTag(StrEnum):
    """What a notice is; names it on both carriers."""

    RESEARCH_CAPACITY = "research_capacity"
    SUBAGENT_CAPACITY = "subagent_capacity"
    TIME_REMAINING = "time_remaining"
    RUN_STATUS = "run_status"


def wrap_notice(tag: NoticeTag, text: str) -> str:
    """The on-the-wire notice shape — identical on both carriers, so the agent
    sees one format whether a notice rides a tool result or a user turn."""
    return f"<{tag}>{text}</{tag}>"


def notice_key(tag: NoticeTag) -> str:
    """The structuredContent key a notice rides under."""
    return f"__{tag}__"


def _warn_stage(fraction: float) -> tuple[int, str] | None:
    """``(level, notice)`` for the strongest stage *fraction* has crossed."""
    for i, (threshold, notice) in enumerate(_WARN_STAGES):
        if fraction >= threshold:
            return len(_WARN_STAGES) - i, notice
    return None


def _clock_text(now: datetime) -> str:
    """The wall-clock part, e.g. ``2026-06-25T18:47:03Z · Thu 14:47 EDT``."""
    utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    eastern = now.astimezone(ET).strftime("%a %H:%M %Z")
    return f"{utc} · {eastern}"


def _capacity_parts(budget: ToolBudget, delegated: bool) -> list[str]:
    """Remaining-capacity parts, e.g. ``["316 tool calls"]``. Remaining rather
    than consumed: it's the quantity the agent acts on, and it keeps the
    ceiling itself out of a line that repeats all run."""
    calls, chars = budget.remaining_for(delegated)
    parts = []
    if calls is not None:
        parts.append(pluralize(calls, "tool call"))
    if chars is not None:
        parts.append(f"{chars // 1000}k chars" if chars >= 1000 else f"{chars} chars")
    return parts


@dataclass
class RunNotices:
    """One bearer's notice policy, delivery gates, and enforcement escalation state.

    Not *purely* notices: the refusal-escalation counter for every enforcement
    gate lives here too — it is per-bearer messaging state with the same
    lifetime.
    """

    # Snapshot of the frozen run context's deadline — enforcement
    # (DeadlineMiddleware) reads the context directly; the two can't drift
    # because the context is frozen before registration.
    soft_deadline: datetime | None
    tool_budget: ToolBudget
    # Which ceiling in the shared ledger binds this bearer (see ToolBudget).
    delegated: bool
    # Status-line parts. The clock is role-gated; time left starts at
    # ``time_left_from`` (None: the run is too short to pace); capacity once the
    # ledger reaches ``capacity_from`` of this bearer's ceiling.
    clock: bool
    time_left_from: datetime | None
    capacity_from: float
    # False for scripted strategies: no notices of any kind.
    deliver: bool
    # Seeded at construction so the first status interval is quiet.
    last_status_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_deadline_notice_at: datetime | None = None
    budget_notice_level: int = 0
    delegate_reserve_notified: bool = False
    refusals: int = 0
    # Set by a harness that injects notices into the conversation itself; the
    # middleware then skips this bearer so each bearer has exactly one carrier.
    native_delivery: bool = False
    # Opt-in (set by run_cycle on cycle boards): lets a native carrier
    # interrupt a stream at the soft deadline. Off for short role runs, whose
    # single turn usually IS the deliverable — boundary delivery only.
    arm_stream_interrupt: bool = False
    # Flipped at deregistration — a carrier holding a stale reference goes quiet.
    closed: bool = False

    @classmethod
    def for_context(cls, run_context: AgentRunContext) -> RunNotices:
        acting = run_context.role.acts_on_current_time
        readout_from = _ACTING_READOUT_FROM if acting else 0.0
        soft_deadline = run_context.soft_deadline
        time_left_from = None
        if soft_deadline is not None:
            now = datetime.now(UTC)
            window = soft_deadline - now
            if window.total_seconds() >= STATUS_TIME_LEFT_MIN_WINDOW_S:
                time_left_from = now + window * readout_from
        return cls(
            soft_deadline=soft_deadline,
            tool_budget=run_context.tool_budget,
            delegated=run_context.delegated,
            clock=acting,
            time_left_from=time_left_from,
            capacity_from=readout_from,
            deliver=run_context.harness != AgentHarnessType.SCRIPTED,
        )

    @property
    def deadline_delivered(self) -> bool:
        """The wrap-up warning has reached the agent at least once."""
        return self.last_deadline_notice_at is not None

    @property
    def _status_applies(self) -> bool:
        """Whether a status line can ever have content on this board. All three
        inputs are fixed for the run's lifetime — the limits don't move."""
        return self.clock or self.time_left_from is not None or self.tool_budget.enforced

    def due(
        self, now: datetime, suppress: frozenset[str] = frozenset()
    ) -> list[tuple[NoticeTag, str]]:
        """Consume and return the ``(tag, text)`` notices due at *now*.

        *suppress* names status parts the carrier excludes from this drain
        (e.g. no clock on a tool that returns the time). A suppressed part is
        simply left out; the rest of the line still goes, and the whole line is
        skipped when nothing is left to say. Order is budget → deadline →
        status.
        """
        if self.closed or not self.deliver:
            return []
        out: list[tuple[NoticeTag, str]] = []
        capacity_warned = False
        if self.tool_budget.enforced:
            stage = _warn_stage(self.tool_budget.consumed_fraction_for(self.delegated))
            if stage is not None:
                level, notice = stage
                if level > self.budget_notice_level:
                    self.budget_notice_level = level
                    capacity_warned = True
                    left = " and ".join(_capacity_parts(self.tool_budget, self.delegated))
                    out.append((NoticeTag.RESEARCH_CAPACITY, notice.format(left=left)))
            # The run's own bearer is told once when the shared pool is down to
            # the slice only it can spend — the signal that delegating more is
            # over, whoever spent it. Its own tag, not the stage's: the two can
            # cross on one drain, and the structuredContent channel (the only
            # one the Claude harness reads) keys by tag, so sharing one would
            # drop a notice.
            if (
                not self.delegated
                and not self.delegate_reserve_notified
                and self.tool_budget.exhausted_for(True)
                and not self.tool_budget.exhausted_for(False)
            ):
                self.delegate_reserve_notified = True
                out.append((NoticeTag.SUBAGENT_CAPACITY, DELEGATE_RESERVE_TEXT))
        if self.soft_deadline is not None and now >= self.soft_deadline:
            last = self.last_deadline_notice_at
            if last is None or (now - last).total_seconds() >= DEADLINE_NOTICE_MIN_INTERVAL_S:
                self.last_deadline_notice_at = now
                out.append((NoticeTag.TIME_REMAINING, WRAP_UP_TEXT))
        # The disjunction first: a board with no part to report (a role call with
        # no clock, deadline, or budget) would otherwise compose an empty line on
        # every drain forever, since an unemitted line never advances the gate.
        if self._status_applies and (now - self.last_status_at).total_seconds() >= (
            STATUS_MIN_INTERVAL_S
        ):
            # Capacity is omitted when a stage warning just carried the same
            # number — one drain shouldn't say it twice in two voices.
            status = self._status_text(now, suppress=suppress, capacity=not capacity_warned)
            if status is not None:
                self.last_status_at = now
                out.append((NoticeTag.RUN_STATUS, status))
        return out

    def _status_text(
        self, now: datetime, *, suppress: frozenset[str], capacity: bool
    ) -> str | None:
        """The status line for *now*, or None when no part applies."""
        parts: list[str] = []
        if self.clock and "clock" not in suppress:
            parts.append(_clock_text(now))
        if (
            self.time_left_from is not None
            and self.soft_deadline is not None
            and self.time_left_from <= now < self.soft_deadline
        ):
            remaining = (self.soft_deadline - now).total_seconds()
            parts.append(f"{format_duration(int(remaining))} left")
        if (
            capacity
            and self.tool_budget.enforced
            and self.tool_budget.consumed_fraction_for(self.delegated) >= self.capacity_from
        ):
            parts.extend(
                f"{part} left" for part in _capacity_parts(self.tool_budget, self.delegated)
            )
        return " · ".join(parts) if parts else None

    def next_refusal(self) -> int:
        """Increment and return this bearer's refusal count across all
        enforcement gates — lets the refusal message escalate so a thrashing
        run is told, with increasing force, to finalize."""
        self.refusals += 1
        return self.refusals
