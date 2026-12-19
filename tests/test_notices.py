"""Tests for ``RunNotices`` — per-bearer notice policy, gates, and lifecycle."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from printer.agents.subagents.spec import SubagentSpec
from printer.config import Settings
from printer.mcp.notices import (
    DEADLINE_NOTICE_MIN_INTERVAL_S,
    DELEGATE_RESERVE_TEXT,
    STATUS_MIN_INTERVAL_S,
    WRAP_UP_TEXT,
    RunNotices,
    _clock_text,
    wrap_notice,
)
from printer.mcp.run_context import (
    RunContextRegistry,
    ToolBudget,
    ToolMeta,
    resolve_subagent_contexts,
)
from printer.support.types import AgentHarnessType, AgentRole
from tests.helpers import make_notice_board, make_run_context

_NOW: datetime


@pytest.fixture(autouse=True)
def _now_at_test_time() -> None:
    """Boards size their windows against the real clock when built, so _NOW is
    taken per test rather than at collection."""
    global _NOW
    _NOW = datetime.now(UTC)


_board = make_notice_board


def _tags(notices: list[tuple[str, str]]) -> list[str]:
    return [tag for tag, _ in notices]


def _text(notices: list[tuple[str, str]], tag: str) -> str:
    return next(text for t, text in notices if t == tag)


def _status_at(board: RunNotices, now: datetime) -> str:
    """The status line a drain at *now* carries, with the interval gate open."""
    board.last_status_at = now - timedelta(seconds=200)
    return _text(board.due(now), "run_status")


def _hear_first_stage(board: RunNotices) -> None:
    """Drain the 60% stage warning, which carries the count itself and so
    keeps it off the status line of the same drain."""
    assert _tags(board.due(_NOW)) == ["research_capacity"]


# ── status gating ────────────────────────────────────────────────────────────


def test_status_seeded_quiet_then_due_then_regated() -> None:
    board = _board()
    t0 = board.last_status_at

    assert board.due(t0 + timedelta(seconds=30)) == []
    assert _tags(board.due(t0 + timedelta(seconds=STATUS_MIN_INTERVAL_S))) == ["run_status"]
    # Soon after a hit: the recorded status is too recent.
    assert board.due(t0 + timedelta(seconds=120)) == []
    assert _tags(board.due(t0 + timedelta(seconds=181))) == ["run_status"]


def test_status_clock_is_absolute_utc_and_eastern() -> None:
    board = _board()
    [(tag, text)] = board.due(board.last_status_at + timedelta(seconds=91))
    assert tag == "run_status"
    assert "Z" in text and "·" in text


def test_suppressed_clock_drops_only_that_part() -> None:
    # The tool-result carrier suppresses the clock on tools that already return
    # the time. The rest of the line — the numbers the agent paces on — stays.
    board = _board(tool_budget=ToolBudget(call_limit=100, calls=70))
    _hear_first_stage(board)
    board.last_status_at = _NOW - timedelta(seconds=200)

    [(_, text)] = board.due(_NOW, suppress=frozenset({"clock"}))
    assert text == "30 tool calls left"


def test_status_skipped_when_no_part_applies() -> None:
    # A dashboard tool-test context: review role, no deadline, no budget. There
    # is nothing to say, so nothing is stamped.
    board = _board(role=AgentRole.DREAMER)
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert board.due(_NOW) == []


@pytest.mark.parametrize("role", [AgentRole.AGENT, AgentRole.WATCHER])
def test_acting_roles_get_the_clock(role: AgentRole) -> None:
    board = _board(role=role)
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert "Z" in _text(board.due(_NOW), "run_status")


@pytest.mark.parametrize(
    "role",
    [
        AgentRole.ADVISOR,
        AgentRole.OPTIMIZER,
        AgentRole.DREAMER,
        AgentRole.LIGHT_DREAMER,
        AgentRole.OPS_MONITOR,
    ],
)
def test_background_roles_get_capacity_without_the_clock(role: AgentRole) -> None:
    """Live time is noise for roles working over historical state, but running
    out of budget is not — 39 deep dreams died mid-read in one month."""
    board = _board(role=role, tool_budget=ToolBudget(char_limit=1_000_000, chars=400_000))
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert _text(board.due(_NOW), "run_status") == "600k chars left"


def test_background_roles_still_get_deadline_and_budget_notices() -> None:
    board = _board(
        role=AgentRole.DREAMER,
        soft_deadline=_NOW - timedelta(seconds=5),
        tool_budget=ToolBudget(call_limit=10, calls=9),
    )
    assert _tags(board.due(_NOW)) == ["research_capacity", "time_remaining"]


# ── time left ────────────────────────────────────────────────────────────────


def test_time_left_counts_down_to_the_wrap_up_point() -> None:
    board = _board(soft_deadline=_NOW + timedelta(minutes=30))
    assert "left" not in _status_at(board, _NOW + timedelta(minutes=3))
    assert _status_at(board, _NOW + timedelta(minutes=20)).endswith(" · 10m left")


def test_acting_time_left_starts_at_60_percent_of_the_window() -> None:
    board = _board(soft_deadline=_NOW + timedelta(minutes=30))
    early = _NOW + timedelta(minutes=17, seconds=59)
    assert _status_at(board, early) == _clock_text(early)
    assert _status_at(board, _NOW + timedelta(minutes=18, seconds=1)).endswith(" · 11m left")
    # Inclusive at the exact point.
    start = board.time_left_from
    assert start is not None
    assert "left" not in _status_at(board, start - timedelta(microseconds=1))
    assert _status_at(board, start).endswith("m left")


@pytest.mark.parametrize(("delegated", "ceiling"), [(False, 100), (True, 75)])
def test_acting_capacity_starts_at_60_percent_of_the_bearers_ceiling(
    delegated: bool, ceiling: int
) -> None:
    """A delegate measures against its own ceiling — the wall that stops it."""
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = int(ceiling * 0.6) - 1
    board = _board(tool_budget=budget, delegated=delegated)
    assert _status_at(board, _NOW) == _clock_text(_NOW)

    budget.calls += 1
    _hear_first_stage(board)
    left = ceiling - budget.calls
    assert _status_at(board, _NOW).endswith(f" · {left} tool calls left")


@pytest.mark.parametrize(
    ("role", "delegated"),
    [
        (AgentRole.DREAMER, False),
        (AgentRole.DREAMER, True),  # its validators inherit the role
    ],
)
def test_review_roles_get_time_and_capacity_all_run(role: AgentRole, delegated: bool) -> None:
    budget = ToolBudget.for_run(char_limit=1_000_000, delegate_share=0.9)
    budget.chars = 100_000
    board = _board(
        role=role,
        delegated=delegated,
        soft_deadline=_NOW + timedelta(minutes=30),
        tool_budget=budget,
    )
    left = "800k" if delegated else "900k"
    assert _status_at(board, _NOW + timedelta(minutes=3)) == f"27m left · {left} chars left"


def test_short_runs_get_no_time_left() -> None:
    """A 300s watcher check (255s window) has no multi-step plan to pace; the
    wrap-up warning stays its only time signal."""
    board = _board(soft_deadline=_NOW + timedelta(seconds=255))
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert "left" not in _text(board.due(_NOW), "run_status")


def test_time_left_drops_once_the_deadline_passes() -> None:
    # Past the wrap-up point the warning carries the message; a "0m left"
    # readout beside it would only muddle a stop signal.
    board = _board(soft_deadline=_NOW + timedelta(minutes=30))
    board.last_status_at = _NOW - timedelta(seconds=200)
    notices = board.due(_NOW + timedelta(minutes=31))
    assert _tags(notices) == ["time_remaining", "run_status"]
    assert "left" not in _text(notices, "run_status")


# ── deadline gating ──────────────────────────────────────────────────────────


def test_deadline_first_fire_immediate_then_regated() -> None:
    board = _board(soft_deadline=_NOW)

    # Unlike the status line (seeded at construction), the first post-deadline
    # drain fires immediately — the run must hear about the deadline at once.
    assert _tags(board.due(_NOW)) == ["time_remaining"]
    assert board.due(_NOW + timedelta(seconds=30)) == []
    assert _tags(board.due(_NOW + timedelta(seconds=DEADLINE_NOTICE_MIN_INTERVAL_S + 1))) == [
        "time_remaining"
    ]


def test_no_deadline_notice_before_deadline() -> None:
    board = _board(soft_deadline=_NOW + timedelta(hours=1))
    assert board.due(_NOW) == []
    assert not board.deadline_delivered


def test_deadline_delivered_property() -> None:
    board = _board(soft_deadline=_NOW)
    assert not board.deadline_delivered
    board.due(_NOW)
    assert board.deadline_delivered
    assert board.due(_NOW) == []  # gate consumed


def test_deadline_notice_survives_clock_suppression() -> None:
    # Suppression is per status part: dropping the clock must not hold back the
    # wrap-up warning (prod evidence: clock tools were its only carrier once).
    board = _board(soft_deadline=_NOW - timedelta(seconds=1))
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert _tags(board.due(_NOW, suppress=frozenset({"clock"}))) == ["time_remaining"]


# ── budget stage gating ──────────────────────────────────────────────────────


def test_budget_stage_once_per_level() -> None:
    budget = ToolBudget(call_limit=10, calls=6)
    board = _board(tool_budget=budget)
    assert _tags(board.due(_NOW)) == ["research_capacity"]
    assert board.due(_NOW) == []  # same level never re-fires


def test_budget_stage_carries_the_remaining_count() -> None:
    board = _board(tool_budget=ToolBudget(call_limit=100, calls=60))
    assert "down to about 40 tool calls" in _text(board.due(_NOW), "research_capacity")


def test_budget_stage_escalates_and_skips_lower_levels() -> None:
    budget = ToolBudget(call_limit=10)
    board = _board(tool_budget=budget)

    budget.calls = 9  # crossed straight past 60% to 85%
    [(_, text)] = board.due(_NOW)
    assert "down to about 1 tool call," in text  # singular, not "1 tool calls"

    budget.calls = 10  # exhaustion — nothing left to report a count for
    [(_, text)] = board.due(_NOW)
    assert "gathering tools now refuse" in text

    assert board.due(_NOW) == []


def test_status_omits_capacity_when_a_stage_carried_it() -> None:
    board = _board(tool_budget=ToolBudget(call_limit=100, calls=60))
    board.last_status_at = _NOW - timedelta(seconds=200)
    notices = board.due(_NOW)
    assert _tags(notices) == ["research_capacity", "run_status"]
    assert "tool calls" not in _text(notices, "run_status")
    # The next status, with no stage firing, carries the number again.
    assert "40 tool calls left" in _text(board.due(_NOW + timedelta(seconds=200)), "run_status")


def test_unenforced_budget_never_notifies() -> None:
    board = _board(tool_budget=ToolBudget())
    assert board.due(_NOW) == []


# ── delegate ceilings ────────────────────────────────────────────────────────


def test_delegate_sees_its_own_ceiling() -> None:
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = 50
    board = _board(tool_budget=budget, delegated=True)
    _hear_first_stage(board)
    # 25 of its 75 left, not 50 of 100 — the ceiling that will actually stop it.
    assert "25 tool calls left" in _status_at(board, _NOW)


def test_delegate_stages_fire_against_the_delegate_ceiling() -> None:
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = 45  # 45% of the run, 60% of the delegate share
    assert _board(tool_budget=budget, delegated=True).due(_NOW)
    assert _board(tool_budget=budget).due(_NOW) == []


def test_reserve_notice_fires_once_for_the_runs_own_bearer() -> None:
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = 75
    board = _board(tool_budget=budget)

    assert _text(board.due(_NOW), "subagent_capacity") == DELEGATE_RESERVE_TEXT
    assert "subagent_capacity" not in _tags(board.due(_NOW))


def test_reserve_and_stage_crossed_together_keep_separate_tags() -> None:
    """A burst can cross both between drains. They must not share a tag: the
    structuredContent channel keys by tag, so one would silently overwrite the
    other on the Claude harnesses that read only that channel."""
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = 75  # 75% of the run (stage 0.6) and the delegate ceiling
    assert _tags(_board(tool_budget=budget).due(_NOW)) == [
        "research_capacity",
        "subagent_capacity",
    ]


def test_reserve_notice_never_goes_to_a_delegate() -> None:
    budget = ToolBudget.for_run(call_limit=100, delegate_share=0.75)
    budget.calls = 75
    board = _board(tool_budget=budget, delegated=True)
    assert DELEGATE_RESERVE_TEXT not in [text for _, text in board.due(_NOW)]


def test_no_reserve_notice_without_a_reserve() -> None:
    # share=1.0 disables the reserve: the run's own exhaustion is the only wall,
    # and it has its own notice.
    budget = ToolBudget.for_run(call_limit=100, delegate_share=1.0)
    budget.calls = 100
    board = _board(tool_budget=budget)
    assert DELEGATE_RESERVE_TEXT not in [text for _, text in board.due(_NOW)]


# ── ordering / lifecycle ─────────────────────────────────────────────────────


def _everything_due() -> RunNotices:
    board = _board(
        soft_deadline=_NOW - timedelta(seconds=5),
        tool_budget=ToolBudget(call_limit=10, calls=10),
    )
    board.last_status_at = _NOW - timedelta(seconds=200)
    return board


def test_drain_order_budget_deadline_status() -> None:
    # Matches the pre-board middleware stamp order (innermost-first unwind).
    assert _tags(_everything_due().due(_NOW)) == [
        "research_capacity",
        "time_remaining",
        "run_status",
    ]


def test_scripted_harness_gets_no_notices() -> None:
    board = _board(
        harness=AgentHarnessType.SCRIPTED,
        soft_deadline=_NOW - timedelta(seconds=5),
        tool_budget=ToolBudget(call_limit=10, calls=10),
    )
    board.last_status_at = _NOW - timedelta(seconds=200)
    assert board.due(_NOW) == []


def test_closed_board_goes_quiet() -> None:
    board = _everything_due()
    board.closed = True
    assert board.due(_NOW) == []


def test_wrap_up_text_delivered_verbatim() -> None:
    board = _board(soft_deadline=_NOW)
    [(_, text)] = board.due(_NOW)
    assert text == WRAP_UP_TEXT


def test_wrap_notice_shape() -> None:
    assert wrap_notice("time_remaining", "hurry") == "<time_remaining>hurry</time_remaining>"


def test_refusal_counter_escalates_per_board() -> None:
    b1, b2 = _board(), _board()
    assert b1.next_refusal() == 1
    assert b1.next_refusal() == 2
    assert b2.next_refusal() == 1  # independent per bearer


# ── registry lifecycle ───────────────────────────────────────────────────────


def test_register_creates_board_and_deregister_closes_it() -> None:
    registry = RunContextRegistry()
    token = registry.register(make_run_context(soft_deadline=_NOW), Settings())
    board = registry.notices(token)
    assert board is not None

    registry.deregister(token)
    assert registry.notices(token) is None
    assert len(registry) == 0
    # A carrier holding the stale reference gets nothing.
    assert board.closed
    assert board.due(_NOW) == []


def test_subagent_board_paces_on_the_parents_window() -> None:
    """A cycle's subagent is registered with it at run start and inherits its
    soft deadline, so its time readout opens when the parent's does — and,
    inheriting the role, it is gated like an acting run."""
    registry = RunContextRegistry()
    registry.set_tool_catalog(
        {"get_quote": ToolMeta(tags=frozenset({"readonly"}), read_only_hint=True)}
    )
    parent = make_run_context(
        soft_deadline=_NOW + timedelta(minutes=30),
        tool_budget=ToolBudget.for_run(call_limit=100, delegate_share=0.75),
    )
    parent_board = registry.notices(registry.register(parent, Settings()))
    spec = SubagentSpec(name="r", description="R", prompt="R.", only_these_tools=("get_quote",))
    [sub], _ = resolve_subagent_contexts(registry, parent, [spec], settings=Settings())
    sub_board = registry.notices(sub.mcp_token)
    assert parent_board is not None and sub_board is not None
    assert parent_board.time_left_from is not None and sub_board.time_left_from is not None

    assert abs(sub_board.time_left_from - parent_board.time_left_from) < timedelta(seconds=1)
    early = _NOW + timedelta(minutes=17)
    assert _status_at(sub_board, early) == _clock_text(early)


def test_unknown_token_has_no_board() -> None:
    assert RunContextRegistry().notices("nope") is None


def test_each_bearer_gets_its_own_board() -> None:
    registry = RunContextRegistry()
    ctx = make_run_context(soft_deadline=_NOW - timedelta(seconds=5))
    t1 = registry.register(ctx, Settings())
    t2 = registry.register(ctx, Settings())
    b1, b2 = registry.notices(t1), registry.notices(t2)
    assert b1 is not None and b2 is not None and b1 is not b2

    # Each bearer hears the deadline independently (per-bearer gates).
    assert _tags(b1.due(_NOW)) == ["time_remaining"]
    assert _tags(b2.due(_NOW)) == ["time_remaining"]
