"""Every dashboard page and fragment renders against a store holding every kind of row.

The templates run under ``StrictUndefined``, so a context key a builder stopped
supplying fails here instead of rendering blank. ``seed_dashboard`` fills one
store with sessions in every state and the rows their pages show;
``route_requests`` names a request for every template-rendering route, in each
state that takes a different branch.
"""

import csv
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastmcp import FastMCP
from httpx import ASGITransport, AsyncClient, Response
from pydantic import SecretStr
from starlette.routing import compile_path

from printer.agents.sleep.numeric_triggers import OptimizedWatcher, PriceTrigger
from printer.agents.sleep.watcher_spec import WatcherSpec
from printer.brokers import BrokerName
from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.dashboard.deps import (
    dashboard_state,
    get_mcp_host,
)
from printer.dashboard.formatters import cents, fmt_decimal, fmt_pnl
from printer.dashboard.routes import exports
from printer.dashboard.routes.exports import FILL_COLUMNS, _cell, fill_rows
from printer.dashboard.web import create_app
from printer.support.types import AgentRole, MarketType, TradingMode
from printer.tracking._runs import TokenMetrics
from printer.tracking.models import (
    AgentRunStatus,
    CycleStatus,
    MessageSource,
    OperatorOutcome,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import MarketClock, OrderSide
from printer.trading.prediction import MarketResult
from tests.conftest import BROWSER_HEADERS, SeededDemo, dashboard_client, demo_app, read_rows
from tests.helpers import (
    app_over_credentials,
    claude_sign_in,
    complete_seeded_dream,
    complete_seeded_ops_run,
    make_snapshot,
    mock_session_brokers,
    money,
    override_services,
    record_agent_run,
    seed_dream,
    seed_dream_screen,
    seed_light_dream_entry,
    seed_ops_finding,
    seed_ops_run,
    seed_snapshot_at,
    seed_watcher_check,
    summary_tiles,
    tool_mcp_host,
)

_REPORT = {
    "summary": "Trimmed AAPL into strength; NVDA limit resting below the open.",
    "next_cycle_plan": "Check the NVDA fill after the open and size the MSFT re-entry.",
    "wait_seconds": 1800,
}


@dataclass(frozen=True)
class Seeded:
    """Ids of the rows ``seed_dashboard`` wrote, one per state a page renders differently."""

    running: str
    sleeping: str
    stopping: str
    stopped: str
    crashed: str
    kalshi: str
    empty: str
    unknown_strategy: str
    cycle_completed: str
    cycle_failed: str
    cycle_rate_limited: str
    cycle_degraded: str
    cycle_running: str
    cycle_woken: str
    cycle_bare: str
    watcher_active: str
    watcher_triggered: str
    watcher_expired: str
    check_ok: str
    check_triggered: str
    check_error: str
    dream_completed: str
    dream_failed: str
    dream_running: str
    screen_approved: str
    screen_skipped: str
    light_dream_first: str
    light_dream_second: str
    ops_run_completed: str
    ops_run_failed: str
    ops_run_running: str
    finding_open: str
    finding_resolved: str
    finding_dismissed: str
    optimizer_run: str
    advisor_run: str
    note_key: str
    deleted_note_key: str


_WATCHER = WatcherSpec(
    prompt="Wake if SPY drops below 590 or my NVDA limit fills.",
    symbols=["SPY", "NVDA"],
    poll_seconds=120,
    baseline="SPY 598.10, NVDA 131.40",
)


_TRIGGERS = OptimizedWatcher(
    price_triggers=[
        PriceTrigger(
            market=MarketType.STOCKS,
            symbol="SPY",
            price_side="mid",
            direction="below",
            threshold=Decimal("590"),
        )
    ]
).model_dump_json()


async def _order(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    symbol: str,
    side: OrderSide,
    qty: str,
    *,
    fill: str | None = None,
    status: str = "filled",
    order_type: str = "market",
    limit_price: str | None = None,
    thesis: str | None = None,
) -> str:
    """Record an order through the book, filled at *fill* unless it rests or was cancelled."""
    order_id = f"{session_id[:6]}-{symbol}-{side.value}-{qty}".replace(":", "-")
    await store.virtual_book.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{order_id}",
        session_id=session_id,
        strategy_name="example-stock-trader",
        symbol=symbol,
        side=side,
        qty=Decimal(qty),
        order_type=order_type,
        limit_price=limit_price,
        cycle_id=cycle_id,
        thesis=thesis,
        invalidation="Closes below the 20-day low" if thesis else None,
    )
    if fill is not None:
        await store.virtual_book.record_fill(order_id, Decimal(qty), Decimal(fill), Decimal("0.35"))
    if status != "submitted":
        await store.virtual_book.record_order_status(order_id, status)
    return order_id


async def _cycle(
    store: TrackingStore,
    session_id: str,
    strategy: str,
    *,
    status: CycleStatus | None,
    report: dict[str, Any] | None = None,
    error: str | None = None,
    wake_reason: str | None = None,
    output: bool = True,
    tokens: TokenMetrics | None = None,
) -> str:
    """A main-agent cycle with a short log; left running when *status* is None."""
    cid = await store.create_cycle(
        session_id=session_id,
        harness="claude_agent_sdk",
        model="claude-opus-5-5",
        agent_role=AgentRole.AGENT,
        strategy_name=strategy,
        config_snapshot={"trading_mode": "paper"},
        prompt="## Account\nEquity $100,000\n\n## Task\nTrade the plan.",
        wake_reason=wake_reason,
        effort="high",
    )
    if output:
        events = [
            ("thinking", "The open is strong; AAPL is extended above its 20-day."),
            ("tool_call", json.dumps({"symbol": "AAPL"})),
            ("tool_result", json.dumps({"symbol": "AAPL", "price": "231.40"})),
            ("text", "Trimmed **AAPL** and set a limit on NVDA."),
        ]
        for seq, (event_type, content) in enumerate(events):
            await store.append_event(
                cid,
                seq=seq,
                event_type=event_type,
                content=content,
                tool_name="get_quote" if event_type.startswith("tool") else None,
                tool_call_id="call-1" if event_type.startswith("tool") else None,
            )
    if status is not None:
        await store.complete_cycle(
            cid,
            status,
            structured_output=json.dumps(report) if report else None,
            token_metrics=tokens,
            error=error,
        )
    return cid


async def _log(store: TrackingStore, run_id: str, role: AgentRole) -> None:
    """A short agent log for a background run."""
    await store.append_event(
        run_id, seq=0, event_type="thinking", content="Reading the cycles.", role=role
    )
    await store.append_event(
        run_id, seq=1, event_type="text", content="Done: **two** findings.", role=role
    )


async def _tool_calls(store: TrackingStore, cycle_id: str) -> None:
    """One call of each outcome the tool tables style differently."""
    await store.log_tool_call(
        cycle_id, "get_quote", '{"symbol": "AAPL"}', 120, result_text="231.40"
    )
    await store.log_tool_call(
        cycle_id, "place_stock_order", '{"symbol": "NVDA"}', 340, error="Risk check failed"
    )
    await store.log_tool_call(
        cycle_id, "place_stock_order", '{"symbol": "GME"}', 15, error="Blocked symbol", refused=True
    )
    await store.log_tool_call(
        cycle_id, "get_order", '{"order_id": "x"}', 40, error="Order not found", benign=True
    )
    await store.log_tool_call(
        cycle_id,
        "web_search",
        '{"query": "NVDA"}',
        2200,
        result_text="...",
        subagent_name="researcher",
    )
    await store.log_tool_call(
        cycle_id, "get_bars", '{"symbol": "SPY"}', 90, result_text="[]", from_script=True
    )


async def _running_session(store: TrackingStore, now: datetime) -> dict[str, str]:
    """The busiest session: every tab has rows."""
    sid = "run0000000000001"
    strategy = "example-stock-trader"
    await store.create_session(sid, strategy, "claude_agent_sdk", "claude-opus-5-5")
    await store.mark_session_running(sid)

    completed = await _cycle(
        store,
        sid,
        strategy,
        status=CycleStatus.COMPLETED,
        report={**_REPORT, "watcher": {"prompt": _WATCHER.prompt}},
        tokens=TokenMetrics(input_tokens=48_000, output_tokens=3_100, cost_usd=Decimal("0.42")),
    )
    await _tool_calls(store, completed)
    await store.update_agent_run(completed, exposed_tools=["get_quote", "place_stock_order"])
    failed = await _cycle(
        store, sid, strategy, status=CycleStatus.FAILED, error="Agent timed out after 900s"
    )
    rate_limited = await _cycle(
        store, sid, strategy, status=CycleStatus.RATE_LIMITED, error="429 from the model API"
    )
    degraded = await _cycle(store, sid, strategy, status=CycleStatus.DEGRADED, report=_REPORT)
    woken = await _cycle(
        store,
        sid,
        strategy,
        status=CycleStatus.COMPLETED,
        report={**_REPORT, "wake_at": (now + timedelta(hours=2)).isoformat()},
        wake_reason="SPY crossed below 590",
        tokens=TokenMetrics(input_tokens=9_000, cost_usd=Decimal("0.08"), billed=True),
    )
    await store.update_agent_run(woken, exposed_tools=[])

    await _order(
        store, sid, completed, "AAPL", OrderSide.BUY, "20", fill="225.10", thesis="Breakout"
    )
    await _order(store, sid, completed, "MSFT", OrderSide.BUY, "10", fill="410.00")
    await _order(store, sid, woken, "MSFT", OrderSide.SELL, "10", fill="418.50")
    await _order(store, sid, woken, "AAPL", OrderSide.SELL, "5", fill="231.40")
    await _order(
        store,
        sid,
        woken,
        "NVDA",
        OrderSide.BUY,
        "15",
        status="submitted",
        order_type="limit",
        limit_price="128.00",
    )
    await _order(
        store,
        sid,
        completed,
        "TSLA",
        OrderSide.BUY,
        "3",
        status="canceled",
        order_type="limit",
        limit_price="240.00",
    )

    watcher_active = await store.create_watcher(sid, woken, _WATCHER, triggers_json=_TRIGGERS)
    check_ok = await seed_watcher_check(
        store,
        watcher_active,
        1,
        False,
        "SPY 597.80, NVDA 131.10: no trigger",
        4200,
        prompt="Check the watch conditions.",
    )
    check_triggered = await seed_watcher_check(
        store,
        watcher_active,
        2,
        True,
        "SPY 589.70 crossed below 590",
        3900,
        reason="SPY below 590",
    )
    check_error = await seed_watcher_check(
        store, watcher_active, 3, False, "", 800, error="Quote feed timed out"
    )
    await _log(store, check_ok, AgentRole.WATCHER)
    advisor_run = "advisor000000001"
    await record_agent_run(
        store,
        run_id=advisor_run,
        agent_type=AgentRole.ADVISOR,
        session_id=sid,
        cycle_id=woken,
        started_at=now.isoformat(),
        ended_at=now.isoformat(),
        duration_ms=2500,
        status=AgentRunStatus.COMPLETED.value,
        prompt="Should the agent wake?",
        result_json=json.dumps(
            {"agree": True, "reason": "A real break", "suggested_action": "Wake now"}
        ),
        parent_run_id=check_triggered,
    )
    optimizer_run = "optimizer0000001"
    await record_agent_run(
        store,
        run_id=optimizer_run,
        agent_type=AgentRole.OPTIMIZER,
        session_id=sid,
        cycle_id=woken,
        started_at=now.isoformat(),
        ended_at=now.isoformat(),
        duration_ms=1800,
        status=AgentRunStatus.COMPLETED.value,
        prompt="Extract triggers.",
        result_json=_TRIGGERS,
    )
    watcher_triggered = await store.create_watcher(
        sid, completed, _WATCHER, triggers_json=_TRIGGERS
    )
    await store.trigger_watcher(watcher_triggered, "SPY crossed below 590")

    await store.save_note(sid, "thesis", "Long quality tech into earnings.")
    await store.save_note(sid, "thesis", "Long quality tech; trim into strength.")
    await store.save_note(sid, "risk", "Keep NVDA under 10% of equity.")
    await store.save_note(sid, "scratch", "Temporary")
    await store.delete_note(sid, "scratch")

    await store.add_operator_message(sid, "Keep cash above 20% into CPI.")
    await store.add_operator_message(
        sid, "Your AAPL position was adjusted.", source=MessageSource.SYSTEM
    )
    await store.add_feedback(sid, completed, strategy, "issue", "get_bars timed out")
    suggestion = await store.add_feedback(sid, completed, strategy, "suggestion", "Add VWAP")
    await store.add_feedback(sid, completed, strategy, "observation", "Fills were quick")
    await store.set_feedback_outcome(suggestion, OperatorOutcome.RESOLVED, note="Added")

    first = await seed_light_dream_entry(
        store,
        session_id=sid,
        content="- AAPL trends after gap-ups\n- Spreads widen at the open",
        cycle_id=completed,
        cycle_number=1,
        duration_ms=6000,
        prompt="Update memory.",
        started_at=(now - timedelta(hours=3)).isoformat(),
    )
    await _log(store, first, AgentRole.LIGHT_DREAMER)
    second = await seed_light_dream_entry(
        store,
        session_id=sid,
        content="- AAPL trends after gap-ups\n- NVDA fills below the open\n",
        cycle_id=woken,
        cycle_number=5,
        duration_ms=5000,
        prompt="Update memory.",
        started_at=(now - timedelta(hours=1)).isoformat(),
    )

    dream_completed = await seed_dream(store, sid, completed, prompt="Review.", reason="Daily")
    await complete_seeded_dream(
        store,
        dream_completed,
        status=AgentRunStatus.COMPLETED,
        duration_ms=600_000,
        assessment="Entries are good; exits are early.",
        learnings_json=json.dumps(
            [
                {
                    "insight": "Exits came early on trend days.",
                    "evidence": "Cycles 1-5",
                    "recurrence_count": 2,
                }
            ]
        ),
    )
    await _log(store, dream_completed, AgentRole.DREAMER)
    await store.mark_dream_delivered(dream_completed, cycle_id=woken)
    dream_failed = await seed_dream(store, sid, failed, reason="Daily")
    await complete_seeded_dream(
        store, dream_failed, status=AgentRunStatus.FAILED, duration_ms=1000, error="Timed out"
    )
    dream_running = await seed_dream(store, sid, woken, reason="Daily")
    screen_approved = await seed_dream_screen(
        store, sid, completed, approved=True, reason="Enough new trades", duration_ms=2000
    )
    await _log(store, screen_approved, AgentRole.DREAMER_SCREEN)
    screen_skipped = await seed_dream_screen(
        store, sid, failed, approved=False, reason="Nothing new", duration_ms=1500
    )

    running = await _cycle(store, sid, strategy, status=None)
    for days in range(6, 0, -1):
        await seed_snapshot_at(
            store,
            sid,
            now - timedelta(days=days),
            Decimal(days * 37 - 90),
            capital_allocation=Decimal("10000"),
        )
    await store.log_portfolio_snapshot(
        completed,
        equity=Decimal("101250"),
        buying_power=Decimal("40000"),
        total_pnl=Decimal("1250"),
        session_id=sid,
        cash=Decimal("40000"),
        benchmark_symbol="SPY",
        benchmark_price=Decimal("598.10"),
    )
    return {
        "running": sid,
        "cycle_completed": completed,
        "cycle_failed": failed,
        "cycle_rate_limited": rate_limited,
        "cycle_degraded": degraded,
        "cycle_woken": woken,
        "cycle_running": running,
        "watcher_active": watcher_active,
        "watcher_triggered": watcher_triggered,
        "check_ok": check_ok,
        "check_triggered": check_triggered,
        "check_error": check_error,
        "advisor_run": advisor_run,
        "optimizer_run": optimizer_run,
        "dream_completed": dream_completed,
        "dream_failed": dream_failed,
        "dream_running": dream_running,
        "screen_approved": screen_approved,
        "screen_skipped": screen_skipped,
        "light_dream_first": first,
        "light_dream_second": second,
    }


async def seed_dashboard(store: TrackingStore) -> Seeded:
    """Fill *store* with sessions in every state and the rows their pages show. Their
    strategies are the repository's own (examples and _test), plus one retired strategy
    no file names."""
    now = datetime.now(UTC)
    busy = await _running_session(store, now)

    sleeping = "sleep00000000001"
    await store.create_session(sleeping, "example-etf-portfolio", "codex", "gpt-6.3")
    await store.mark_session_running(sleeping)
    slept = await _cycle(
        store, sleeping, "example-etf-portfolio", status=CycleStatus.COMPLETED, report=_REPORT
    )
    await store.set_next_wake_at(sleeping, slept, now + timedelta(minutes=25))
    watcher_expired = await store.create_watcher(sleeping, slept, _WATCHER, triggers_json=_TRIGGERS)
    await store.expire_session_watchers(sleeping)
    # The session page shows a live watcher and a dream only beside a finished cycle.
    sleeper_watcher = await store.create_watcher(sleeping, slept, _WATCHER, triggers_json="")
    await seed_watcher_check(store, sleeper_watcher, 1, False, "SPY 598.40: no trigger", 3000)
    await seed_watcher_check(store, sleeper_watcher, 2, False, "", 700, error="Feed timed out")
    reviewed = await seed_dream(store, sleeping, slept, reason="Daily")
    await complete_seeded_dream(
        store,
        reviewed,
        status=AgentRunStatus.COMPLETED,
        duration_ms=240_000,
        assessment="Patient entries paid off.",
        learnings_json=json.dumps(
            [{"insight": "Waiting for the pullback worked.", "evidence": "1"}]
        ),
    )

    stopping = "stop00000000001x"
    await store.create_session(
        stopping,
        "example-options-trader",
        "claude_agent_sdk",
        "claude-opus-5-5",
        market=frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
    )
    await store.mark_session_running(stopping)
    await _cycle(
        store, stopping, "example-options-trader", status=CycleStatus.COMPLETED, report=_REPORT
    )
    await store.mark_session_stopping(stopping)

    stopped = "stopped000000001"
    await store.create_session(stopped, "example-dollar-cost-average", "scripted", "")
    await store.mark_session_running(stopped)
    held = await _cycle(
        store, stopped, "example-dollar-cost-average", status=CycleStatus.COMPLETED, report=_REPORT
    )
    await _order(store, stopped, held, "AMD", OrderSide.BUY, "12", fill="150.25")
    await store.complete_session(stopped, SessionStatus.STOPPED, reason=StopReason.GRACEFUL)

    crashed = "crashed000000001"
    await store.create_session(crashed, "dry-run-codex", "codex", "gpt-6.3")
    await store.mark_session_running(crashed)
    await _cycle(
        store, crashed, "dry-run-codex", status=CycleStatus.FAILED, error="Harness crashed"
    )
    await store.complete_session(
        crashed, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_FAILURES
    )

    kalshi = "kalshi0000000001"
    await store.create_session(
        kalshi,
        "example-prediction-trader",
        "claude_agent_sdk",
        "claude-opus-5-5",
        market=MarketType.PREDICTION,
    )
    await store.mark_session_running(kalshi)
    bet = await _cycle(
        store, kalshi, "example-prediction-trader", status=CycleStatus.COMPLETED, report=_REPORT
    )
    await _order(store, kalshi, bet, "KXCPI-26DEC-T3.0:yes", OrderSide.BUY, "40", fill="0.42")
    await _order(store, kalshi, bet, "KXFED-26DEC-H0:no", OrderSide.BUY, "25", fill="0.61")
    await store.virtual_book.record_settlement(
        kalshi, "KXCPI-26DEC-T3.0:yes", Decimal("1"), MarketResult.YES
    )

    empty = "empty00000000001"
    await store.create_session(empty, "noop", "noop", "")
    await store.mark_session_running(empty)

    unknown = "unknown000000001"
    await store.create_session(unknown, "retired-strategy", "old_harness", "old-model")
    await store.mark_session_running(unknown)
    bare = await _cycle(
        store, unknown, "retired-strategy", status=CycleStatus.COMPLETED, output=False
    )
    await store.complete_session(unknown, SessionStatus.STOPPED, reason=StopReason.FORCE_STOP)

    reviewed_run, failed_run, running_run = (
        "opsrun0000000001",
        "opsrun0000000002",
        "opsrun0000000003",
    )
    flagged, resolved, dismissed = "finding000000001", "finding000000002", "finding000000003"
    started = (now - timedelta(hours=6)).isoformat()
    await seed_ops_run(store, reviewed_run, started, status="running")
    await _log(store, reviewed_run, AgentRole.OPS_MONITOR)
    await complete_seeded_ops_run(
        store,
        reviewed_run,
        status=AgentRunStatus.COMPLETED.value,
        assessment="Two sessions need attention; the rest are healthy.",
        duration_ms=420_000,
        prompt="Review the fleet.",
    )
    await seed_ops_finding(
        store,
        flagged,
        run_id=reviewed_run,
        severity="critical",
        category="broker",
        strategy_name="example-stock-trader",
        finding="Orders rejected for insufficient buying power",
        session_id=busy["running"],
        evidence="3 rejects in cycle 4",
        suggested_action="Lower position sizes",
    )
    await seed_ops_finding(
        store,
        resolved,
        run_id=reviewed_run,
        severity="warning",
        category="agent",
        finding="Agent repeats the same search",
    )
    await seed_ops_finding(
        store,
        dismissed,
        run_id=reviewed_run,
        severity="warning",
        category="infra",
        finding="Disk at 61%",
    )
    await store.set_ops_finding_outcome(
        resolved, OperatorOutcome.RESOLVED, note="Cached the search"
    )
    await store.set_ops_finding_outcome(dismissed, OperatorOutcome.DISMISSED, note=None)
    await seed_ops_run(store, failed_run, (now - timedelta(hours=3)).isoformat())
    await complete_seeded_ops_run(
        store,
        failed_run,
        status=AgentRunStatus.FAILED.value,
        assessment=None,
        duration_ms=30_000,
        prompt="Review the fleet.",
        error="Model API returned 500",
    )
    await seed_ops_run(store, running_run, now.isoformat())

    return Seeded(
        **busy,
        sleeping=sleeping,
        stopping=stopping,
        stopped=stopped,
        crashed=crashed,
        kalshi=kalshi,
        empty=empty,
        unknown_strategy=unknown,
        cycle_bare=bare,
        watcher_expired=watcher_expired,
        ops_run_completed=reviewed_run,
        ops_run_failed=failed_run,
        ops_run_running=running_run,
        finding_open=flagged,
        finding_resolved=resolved,
        finding_dismissed=dismissed,
        note_key="thesis",
        deleted_note_key="scratch",
    )


def demo_seeded(db: Path) -> Seeded:
    """The demo's rows in the harness's slots. A state the demo never shows (a
    running cycle, a failed dream) borrows a row of the same kind."""

    def ids(sql: str) -> list[str]:
        return [row[0] for row in read_rows(db, sql)]

    def session(strategy: str) -> str:
        return ids(f"SELECT id FROM sessions WHERE strategy_name = '{strategy}'")[0]

    stock, crypto = session("example-stock-trader"), session("example-crypto-trader")
    custom = session("example-stock-trader-custom-openai")
    prediction = session("example-prediction-trader")
    latest = ids(
        f"SELECT id FROM cycles_full WHERE session_id = '{stock}' ORDER BY started_at DESC"
    )
    failed = ids("SELECT id FROM cycles_full WHERE status = 'failed'")[0]
    woken = ids("SELECT id FROM cycles_full WHERE wake_reason IS NOT NULL")[0]
    watchers = {
        status: ids(f"SELECT id FROM watchers WHERE status = '{status}'")[0]
        for status in ("active", "triggered", "expired")
    }
    checks = ids("SELECT id FROM watcher_checks ORDER BY triggered DESC")
    dream = ids("SELECT id FROM dreams")[0]
    screens = ids("SELECT id FROM dream_screens ORDER BY approved DESC")
    memory = ids("SELECT id FROM running_memory_history")
    ops_runs = ids("SELECT id FROM ops_runs")
    findings = ids("SELECT id FROM ops_findings ORDER BY outcome IS NULL DESC")
    role = "SELECT id FROM agent_runs WHERE agent_type = '{}'"
    return Seeded(
        running=stock,
        sleeping=crypto,
        stopping=prediction,
        stopped=custom,
        crashed=custom,
        kalshi=prediction,
        empty=custom,
        unknown_strategy=custom,
        cycle_completed=latest[0],
        cycle_failed=failed,
        cycle_rate_limited=latest[1],
        cycle_degraded=latest[2],
        cycle_running=latest[3],
        cycle_woken=woken,
        cycle_bare=latest[4],
        watcher_active=watchers["active"],
        watcher_triggered=watchers["triggered"],
        watcher_expired=watchers["expired"],
        check_ok=checks[1],
        check_triggered=checks[0],
        check_error=checks[2],
        dream_completed=dream,
        dream_failed=dream,
        dream_running=dream,
        screen_approved=screens[0],
        screen_skipped=screens[-1],
        light_dream_first=memory[0],
        light_dream_second=memory[1],
        ops_run_completed=ops_runs[0],
        ops_run_failed=ops_runs[1],
        ops_run_running=ops_runs[2],
        finding_open=findings[0],
        finding_resolved=findings[1],
        finding_dismissed=findings[1],
        optimizer_run=ids(role.format(AgentRole.OPTIMIZER))[0],
        advisor_run=ids(role.format(AgentRole.ADVISOR))[0],
        note_key="playbook",
        deleted_note_key="positions",
    )


_CSVS = ("fills", "trades")


@dataclass(frozen=True)
class RouteRequest:
    """One request the dashboard answers with a rendered template (or a stated failure)."""

    path: str
    status: int = 200
    method: str = "GET"
    form: dict[str, str] | None = None
    # A browser navigation rather than an htmx request: a missing page renders error.html.
    browser: bool = False


def route_requests(s: Seeded) -> list[RouteRequest]:
    """A request for every template route, once per state that renders differently."""
    sessions = [
        s.running,
        s.sleeping,
        s.stopping,
        s.stopped,
        s.crashed,
        s.kalshi,
        s.empty,
        s.unknown_strategy,
    ]
    cycles = [
        s.cycle_completed,
        s.cycle_failed,
        s.cycle_rate_limited,
        s.cycle_degraded,
        s.cycle_running,
        s.cycle_woken,
        s.cycle_bare,
    ]
    runs = [
        *cycles,
        s.check_ok,
        s.check_error,
        s.advisor_run,
        s.optimizer_run,
        s.dream_completed,
        s.dream_running,
        s.screen_approved,
        s.light_dream_first,
        s.ops_run_completed,
        s.ops_run_running,
    ]
    session_fragments = [
        "header",
        "cycles",
        "orders",
        "fills",
        "settlements",
        "trades",
        "forecasts",
        "calendar",
        "positions",
        "notes",
        "messages",
        "feedback",
        "dreams",
        "dream-screens",
        "memory",
        "risk",
        "output",
    ]
    return [
        RouteRequest("/"),
        RouteRequest("/portfolio"),
        RouteRequest("/activity"),
        RouteRequest("/tools"),
        RouteRequest("/tools?tab=recent&tool_name=place_stock_order&status=error"),
        RouteRequest("/tools?tab=subagents"),
        RouteRequest("/logs"),
        RouteRequest("/logs?level=warning&strategy=example-stock-trader"),
        RouteRequest("/runs"),
        RouteRequest(f"/runs?agent_type=watcher&session_id={s.running}"),
        RouteRequest("/ops"),
        RouteRequest("/ops?show=all"),
        RouteRequest("/login"),
        RouteRequest("/manifest.webmanifest"),
        *(RouteRequest(f"/sessions/{sid}") for sid in sessions),
        *(RouteRequest(f"/cycles/{cid}") for cid in cycles),
        *(RouteRequest(f"/runs/{rid}") for rid in runs),
        *(
            RouteRequest(f"/dreams/{d}")
            for d in (s.dream_completed, s.dream_failed, s.dream_running)
        ),
        RouteRequest(f"/light-dreams/{s.light_dream_first}"),
        RouteRequest(f"/light-dreams/{s.light_dream_second}"),
        RouteRequest(f"/dream-screens/{s.screen_approved}"),
        RouteRequest(f"/dream-screens/{s.screen_skipped}"),
        *(
            RouteRequest(f"/watchers/{w}")
            for w in (s.watcher_active, s.watcher_triggered, s.watcher_expired)
        ),
        *(
            RouteRequest(f"/watcher-checks/{c}")
            for c in (s.check_ok, s.check_triggered, s.check_error)
        ),
        *(
            RouteRequest(f"/ops/{r}")
            for r in (s.ops_run_completed, s.ops_run_failed, s.ops_run_running)
        ),
        *(
            RouteRequest(f"/ops/findings/{f}")
            for f in (s.finding_open, s.finding_resolved, s.finding_dismissed)
        ),
        # Missing rows: pages answer the error page, fragments an empty body or an empty
        # state.
        *(
            RouteRequest(path, status=404, browser=True)
            for path in (
                "/no/such/page",
                "/sessions/nope",
                "/cycles/nope",
                "/runs/nope",
                "/dreams/nope",
                "/light-dreams/nope",
                "/dream-screens/nope",
                "/watchers/nope",
                "/watcher-checks/nope",
                "/ops/nope",
                "/ops/findings/nope",
            )
        ),
        # Fragments
        RouteRequest("/partials/summary-bar"),
        RouteRequest("/partials/attention"),
        RouteRequest("/partials/ops-badge"),
        RouteRequest("/partials/sessions-active"),
        RouteRequest("/partials/sessions-table"),
        RouteRequest("/partials/sessions-table?per_page=3&page=2"),
        RouteRequest("/partials/portfolio"),
        RouteRequest("/partials/portfolio/calendar"),
        RouteRequest(f"/partials/portfolio/calendar?sid={s.running}"),
        RouteRequest("/partials/activity/orders"),
        RouteRequest("/partials/activity/orders?per_page=2&page=2"),
        RouteRequest("/partials/activity/fills"),
        RouteRequest("/partials/activity/fills?per_page=2&page=2"),
        RouteRequest("/partials/tools/recent"),
        RouteRequest("/partials/tools/recent?status=refused&per_page=1"),
        RouteRequest("/partials/tools/catalog"),
        RouteRequest("/partials/tools/subagents"),
        RouteRequest("/partials/runs"),
        RouteRequest("/partials/runs?per_page=5&page=2&agent_type=agent"),
        RouteRequest("/partials/ops/runs"),
        RouteRequest("/partials/ops/accounts"),
        RouteRequest("/partials/ops/findings"),
        RouteRequest("/partials/ops/findings?show=all"),
        RouteRequest("/partials/ops/feedback"),
        RouteRequest("/partials/ops/feedback?show=all"),
        *(
            RouteRequest(f"/partials/ops/findings/{f}")
            for f in (s.finding_open, s.finding_resolved, "nope")
        ),
        *(
            RouteRequest(f"/partials/ops/{r}/{part}")
            for r in (s.ops_run_completed, s.ops_run_failed, s.ops_run_running, "nope")
            for part in ("header", "output")
        ),
        *(
            RouteRequest(f"/partials/sessions/{sid}/{part}")
            for sid in [*sessions, "nope"]
            for part in session_fragments
        ),
        RouteRequest(f"/partials/sessions/{s.running}/cycles?per_page=2&page=2"),
        RouteRequest(f"/partials/sessions/{s.running}/orders?per_page=2&page=2"),
        RouteRequest(f"/partials/sessions/{s.running}/output?have={s.cycle_running}"),
        RouteRequest(f"/partials/sessions/{s.sleeping}/output?have=nope"),
        RouteRequest(f"/partials/sessions/{s.running}/note-history?key={s.note_key}"),
        RouteRequest(f"/partials/sessions/{s.running}/note-history?key={s.deleted_note_key}"),
        RouteRequest(f"/partials/sessions/{s.running}/note-history?key=never"),
        RouteRequest(f"/partials/sessions/{s.running}/calendar?month=2026-11"),
        *(
            RouteRequest(f"/partials/cycles/{cid}/{part}")
            for cid in [*cycles, "nope"]
            for part in ("header", "orders", "tool-calls", "structured", "output")
        ),
        RouteRequest(f"/partials/cycles/{s.cycle_completed}/tool-calls?per_page=2&page=2"),
        # CSV downloads
        RouteRequest("/activity/fills.csv"),
        RouteRequest("/activity/trades.csv"),
        *(RouteRequest(f"/sessions/{sid}/{kind}.csv") for sid in sessions for kind in _CSVS),
        *(RouteRequest(f"/sessions/nope/{kind}.csv", status=404, browser=True) for kind in _CSVS),
        *(
            RouteRequest(f"/partials/runs/{rid}/{part}")
            for rid in [*runs, "nope"]
            for part in ("header", "tool-calls")
        ),
        *(
            RouteRequest(f"/partials/dreams/{d}/{part}")
            for d in (s.dream_completed, s.dream_failed, s.dream_running, "nope")
            for part in ("header", "output")
        ),
        *(
            RouteRequest(f"/partials/watchers/{w}/{part}")
            for w in (s.watcher_active, s.watcher_triggered, s.watcher_expired, "nope")
            for part in ("header", "checks")
        ),
        *(
            RouteRequest(f"/partials/watcher-checks/{c}/{part}")
            for c in (s.check_ok, s.check_triggered, s.check_error, "nope")
            for part in ("header", "tool-calls")
        ),
        # Five wrong passwords, then the throttle: last, so nothing after it is throttled.
        *(
            RouteRequest("/login", status=status, method="POST", form={"password": "wrong"})
            for status in (401, 401, 401, 401, 401, 429)
        ),
    ]


def harness_brokers() -> tuple[AsyncMock, AsyncMock]:
    """An Alpaca mock with a clock and account, and a Kalshi mock that prices positions."""
    alpaca = AsyncMock()
    alpaca.name = BrokerName.ALPACA
    opened = datetime(2026, 12, 16, 14, 30, tzinfo=UTC)
    alpaca.get_clock.return_value = MarketClock(
        timestamp=opened,
        is_open=True,
        next_open=opened + timedelta(days=1),
        next_close=opened + timedelta(hours=6, minutes=30),
    )
    alpaca.get_account_summary.return_value = (
        Decimal("100000"),
        Decimal("40000"),
        Decimal("40000"),
    )
    kalshi = AsyncMock()
    kalshi.name = BrokerName.KALSHI
    kalshi.enrich_positions.side_effect = lambda positions: positions
    return alpaca, kalshi


def harness_market_data() -> MagicMock:
    """Stock quotes for every symbol asked, priced the same on every run."""
    prices = {
        "AAPL": "233.10",
        "NVDA": "131.40",
        "MSFT": "418.50",
        "AMD": "148.00",
        "SPY": "598.10",
    }
    quotes = MagicMock()
    quotes.get_snapshots = AsyncMock(
        side_effect=lambda symbols: [
            make_snapshot(sym, price=Decimal(prices.get(sym, "100"))) for sym in symbols
        ]
    )
    return quotes


def harness_mcp_host() -> MagicMock:
    """An MCP host serving a few tools, named like the ones the seeded calls used."""
    mcp = FastMCP("harness")

    @mcp.tool(tags={"market_data"}, annotations={"readOnlyHint": True})
    def get_quote(symbol: str) -> str:
        """Latest quote for a symbol."""
        return symbol

    @mcp.tool(tags={"trading"})
    def place_stock_order(symbol: str, qty: float, limit_price: float | None = None) -> str:
        """Submit a stock order through the risk checks."""
        return symbol

    @mcp.tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the web."""
        return query

    return tool_mcp_host(mcp)


def wire_harness(app: FastAPI) -> None:
    """Point *app*'s broker, market-data and MCP dependencies at the harness fakes."""
    alpaca, kalshi = harness_brokers()
    quotes = harness_market_data()
    host = harness_mcp_host()
    override_services(
        app,
        brokers=mock_session_brokers(alpaca=alpaca, kalshi=kalshi),
        market_data={MarketType.STOCKS: quotes},
    )
    app.dependency_overrides[get_mcp_host] = lambda: host


# The ops finding page has no title of its own yet.
_UNTITLED_PAGES = ("/ops/findings/",)


def structure_problems(path: str, page: str) -> list[str]:
    """What a full page lacks for a keyboard or screen-reader user: one h1 as its
    title, a name on every icon-only menu button and every select, and a title
    and button label for every confirm, whose body states rather than asks."""
    problems = []
    if not path.startswith(_UNTITLED_PAGES) and page.count("<h1") != 1:
        problems.append(f"{page.count('<h1')} h1")
    for tag in re.findall(r"<button\b[^>]*>\s*&#8942;</button>", page):
        if "aria-label=" not in tag:
            problems.append(f"unlabelled menu button {tag}")
    for tag in re.findall(r"<select\b[^>]*>", page):
        if "aria-label=" not in tag:
            problems.append(f"unlabelled select {tag}")
    for tag in re.findall(r"<(?:button|form)\b[^>]*\bhx-confirm=[^>]*>", page):
        if "data-confirm-title=" not in tag or "data-confirm-ok=" not in tag:
            problems.append(f"unnamed confirm {tag}")
        # The title asks; the body says what happens.
        body = re.search(r'hx-confirm="([^"]*)"', tag)
        if body and "?" in body.group(1):
            problems.append(f"a confirm body that asks again: {body.group(1)}")
    return problems


def _get_api_paths(app: FastAPI, strategies: list[str]) -> list[str]:
    """Every GET API path, with each strategy name filled in where a path takes one."""
    paths = []
    for pattern, operations in app.openapi()["paths"].items():
        if "get" not in operations or not pattern.startswith("/api/"):
            continue
        if pattern.endswith("/strategies/{name}"):
            paths += [pattern.replace("{name}", name) for name in strategies]
        elif "{" not in pattern:
            paths.append(pattern)
    return paths


async def demo_responses(
    seeded_demo: SeededDemo,
) -> tuple[list[tuple[RouteRequest, Response]], dict[str, Response]]:
    """The demo app's answers over *seeded_demo*'s rows: to each GET request
    ``route_requests`` names but /login, and to each GET API path, with the demo's own
    strategies filled in."""
    db = seeded_demo.files.db
    strategies = [row[0] for row in read_rows(db, "SELECT DISTINCT strategy_name FROM sessions")]
    pages: list[tuple[RouteRequest, Response]] = []
    api: dict[str, Response] = {}
    async with (
        demo_app(seeded_demo.files) as app,
        dashboard_client(app, loopback=True) as htmx,
        dashboard_client(app, browser=True, loopback=True) as browser,
    ):
        for req in route_requests(demo_seeded(db)):
            if req.method != "GET" or req.path == "/login":
                continue
            client = browser if req.browser else htmx
            pages.append((req, await client.get(req.path)))
        for path in _get_api_paths(app, strategies):
            api[path] = await htmx.get(path)
    return pages, api


def _html_routes(app: FastAPI) -> set[str]:
    """Path patterns of every GET route that answers with HTML."""
    return {
        path
        for path, operations in app.openapi()["paths"].items()
        if "get" in operations and "text/html" in operations["get"]["responses"]["200"]["content"]
    }


class TestEveryRouteRenders:
    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_every_request_answers_its_status(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], mode: TradingMode
    ):
        """In each trading mode: live mode takes branches of its own (confirms, cues)."""
        seeded = await seed_dashboard(tracking_store)
        app = app_over_credentials(make_app, claude_sign_in("refused", datetime.now(UTC)))
        wire_harness(app)
        state = dashboard_state(app)
        state.settings = state.settings.model_copy(update={"trading_mode": mode})
        failures: dict[str, int] = {}
        unstructured: dict[str, list[str]] = {}
        async with dashboard_client(app) as htmx, dashboard_client(app, browser=True) as browser:
            for req in route_requests(seeded):
                client = browser if req.browser else htmx
                resp = await client.request(req.method, req.path, data=req.form)
                if resp.status_code != req.status:
                    failures[f"{req.method} {req.path}"] = resp.status_code
                full_page = "<!DOCTYPE html>" in resp.text
                if full_page and (problems := structure_problems(req.path, resp.text)):
                    unstructured[req.path] = problems
        assert failures == {}
        assert unstructured == {}

    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_first_run_renders_its_setup(
        self, make_app: Callable[..., FastAPI], mode: TradingMode
    ):
        """No sessions, no broker and no model sign-in: home is the setup card."""
        app = make_app(
            settings={
                "trading_mode": mode,
                "alpaca_api_key": SecretStr(""),
                "alpaca_secret_key": SecretStr(""),
            },
            confined=True,
        )
        async with dashboard_client(app) as client:
            home = await client.get("/")
            line = await client.get("/partials/attention")
        assert home.status_code == line.status_code == 200
        assert 'id="setup"' in home.text
        assert "Setup needed: no broker or model sign-in" in line.text
        assert structure_problems("/", home.text) == []

    async def test_totals_reconcile_across_pages(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The figures of one name agree wherever they show, on the harness's world:
        sessions in every state, a stopped one still holding, a settled contract."""
        await seed_dashboard(tracking_store)
        sessions = await tracking_store.list_sessions(limit=None)
        ids = [s.id for s in sessions]
        # Every session with an equity, so the sums below compare figures, not "—".
        snapped = await tracking_store.get_latest_portfolio_snapshots_bulk(ids)
        for sid in set(ids) - set(snapped):
            await tracking_store.log_portfolio_snapshot(
                None, Decimal("2500.25"), Decimal("2500.25"), Decimal("0"), session_id=sid
            )
        realized = await tracking_store.get_realized_pnl_rows_bulk(ids)
        app = make_app()
        wire_harness(app)
        async with dashboard_client(app) as client:
            home = (await client.get("/")).text
            listed = (await client.get("/partials/sessions-active")).text
            listed += (await client.get("/partials/sessions-table")).text
            portfolio = (await client.get("/portfolio")).text
        # Realized is every row's, each to the cent; the line under it is the open rows',
        # so the tile is the closed table's total plus the line.
        every_row = sum((cents(r) for rows in realized.values() for r in rows), Decimal(0))
        tile, _, line = summary_tiles(portfolio)["Realized P&L"].partition(" incl. ")
        assert tile == fmt_pnl(every_row)["value"]
        closed = portfolio[portfolio.index('id="closed-positions"') :]
        closed = closed[: closed.index("</details>")]
        shown = re.findall(r'<td class="num"><span class="[^"]*">([^<]+)</span>', closed)
        open_part = money(line.removesuffix(" on open positions")) if line else Decimal(0)
        assert money(tile) == sum(map(money, shown), Decimal(0)) + open_part
        # Total Equity is the Active rows' Equity added up; the line under it, the Stopped
        # rows' that hold a position. Row cells: Equity, Exposure, Orders, Positions.
        rows = [
            (status, [" ".join(re.sub(r"<[^>]+>", "", c).split()) for c in cells])
            for status, body in re.findall(r'<tr data-status="(\w+)">(.*?)</tr>', listed, re.S)
            for cells in [re.findall(r'<td class="num">(.*?)</td>', body, re.S)]
        ]
        assert len(rows) == len(sessions)
        active = sum((money(c[0]) for st, c in rows if st != "stopped"), Decimal(0))
        holding = [money(c[0]) for st, c in rows if st == "stopped" and c[-1] != "0"]
        assert holding, "the harness has a stopped session holding a position"
        assert summary_tiles(home)["Total Equity"] == (
            f"{fmt_decimal(active)} active sessions "
            f"+{fmt_decimal(sum(holding, Decimal(0)))} in stopped sessions"
        )
        # Exposure is market value on both pages, an unpriced position at its cost basis,
        # with the same count marked at cost; home's line names the Stopped rows' part.
        held, _, stopped_part = summary_tiles(home)["Open Positions"].partition(" incl. ")
        stopped_held = sum(int(c[-1]) for st, c in rows if st == "stopped")
        stopped_exposure = sum(
            (money(c[1].split(" ")[0]) for st, c in rows if st == "stopped" and c[1] != "—"),
            Decimal(0),
        )
        assert stopped_held, "the harness has a stopped session holding a position"
        assert stopped_part == (
            f"{stopped_held} ({fmt_decimal(stopped_exposure)}) in stopped sessions"
        )
        home_tile = re.fullmatch(r"(\d+) \((\$[\d,.]+)(?:, (\d+) at cost)?\)", held)
        portfolio_tile = re.fullmatch(
            r"(\$[\d,.]+)(?: \((\d+) at cost\))?", summary_tiles(portfolio)["Total Exposure"]
        )
        assert home_tile and portfolio_tile
        assert home_tile.groups() == (
            summary_tiles(portfolio)["Open Positions"],
            *portfolio_tile.groups(),
        )

    async def test_every_request_renders_over_the_demo(self, seeded_demo: SeededDemo):
        """The demo's app, with its own lifespan, answers every page and fragment over
        its seeded rows, and every GET API route without a server error; every full
        page says it is the demo. It refuses every write (tests/test_demo.py), and with
        no password /login only redirects home."""
        pages, api = await demo_responses(seeded_demo)
        failures = {path: resp.status_code for path, resp in api.items() if resp.status_code >= 500}
        unstructured: dict[str, list[str]] = {}
        unmarked: list[str] = []
        for req, resp in pages:
            if resp.status_code != req.status:
                failures[req.path] = resp.status_code
            if "<!DOCTYPE html>" not in resp.text:
                continue
            if problems := structure_problems(req.path, resp.text):
                unstructured[req.path] = problems
            if "<title>DEMO · " not in resp.text or "mode-demo" not in resp.text:
                unmarked.append(req.path)
        assert failures == {}
        assert unstructured == {}
        assert unmarked == []

    def test_requests_cover_every_html_route(self):
        seeded = Seeded(**dict.fromkeys(Seeded.__dataclass_fields__, "x"))
        paths = [r.path.partition("?")[0] for r in route_requests(seeded)]
        app = create_app(manager=MagicMock(spec=StrategyManager), settings=Settings())
        uncovered = {
            pattern
            for pattern in _html_routes(app)
            if not any(compile_path(pattern)[0].match(path) for path in paths)
        }
        assert uncovered == set()


def _csv(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


class TestCsvDownloads:
    async def test_the_pages_link_downloads_that_answer_csv(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        seeded = await seed_dashboard(tracking_store)
        app = make_app()
        wire_harness(app)
        async with dashboard_client(app, browser=True) as client:
            links = []
            for page in ("/activity", f"/sessions/{seeded.running}"):
                html = (await client.get(page)).text
                links += re.findall(r'href="([^"]+\.csv)"[^>]*\bdownload\b', html)
            assert links == [
                "/activity/fills.csv",
                "/activity/trades.csv",
                f"/sessions/{seeded.running}/fills.csv",
                f"/sessions/{seeded.running}/trades.csv",
            ]
            day = f"{datetime.now(UTC):%Y-%m-%d}"
            names = []
            for link in links:
                resp = await client.get(link)
                assert resp.status_code == 200
                assert resp.headers["content-type"] == "text/csv; charset=utf-8"
                names.append(re.findall(r'filename="(.+)"', resp.headers["content-disposition"]))
        assert names == [
            [f"printer-paper-fills-{day}.csv"],
            [f"printer-paper-trades-{day}.csv"],
            [f"example-stock-trader-run00000-paper-fills-{day}.csv"],
            [f"example-stock-trader-run00000-paper-trades-{day}.csv"],
        ]

    @pytest.mark.parametrize(("mode", "mark"), [("paper", "paper-"), ("live", "")])
    async def test_paper_export_filename_says_paper(
        self, make_app: Callable[..., FastAPI], mode: str, mark: str
    ):
        async with dashboard_client(make_app(settings={"trading_mode": mode})) as client:
            resp = await client.get("/activity/fills.csv")
        name = f'filename="printer-{mark}fills-{datetime.now(UTC):%Y-%m-%d}.csv"'
        assert name in resp.headers["content-disposition"]

    async def test_a_sessions_fills(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        seeded = await seed_dashboard(tracking_store)
        async with dashboard_client(make_app(), browser=True) as client:
            resp = await client.get(f"/sessions/{seeded.running}/fills.csv")
        assert resp.text.splitlines()[0] == ",".join(FILL_COLUMNS)
        rows = _csv(resp.text)
        assert [(r["symbol"], r["side"], r["quantity"]) for r in rows] == [
            ("AAPL", "buy", "20"),
            ("MSFT", "buy", "10"),
            ("MSFT", "sell", "10"),
            ("AAPL", "sell", "5"),
        ]
        first = rows[0]
        assert datetime.fromisoformat(first["booked_at_utc"]).utcoffset() == timedelta(0)
        assert {k: v for k, v in first.items() if k != "booked_at_utc"} == {
            "session_id": seeded.running,
            "strategy": "example-stock-trader",
            "broker": "alpaca",
            "market": "stocks",
            "symbol": "AAPL",
            "side": "buy",
            "quantity": "20",
            "price": "225.1",
            "multiplier": "1",
            "value": "4502",
            "fee": "0.35",
            "fee_in_base_asset": "0",
            "order_id": "run000-AAPL-buy-20",
        }
        # The thesis the agent wrote stays out.
        assert "Breakout" not in resp.text

    async def test_a_sessions_trades_come_from_the_replay(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        seeded = await seed_dashboard(tracking_store)
        async with dashboard_client(make_app(), browser=True) as client:
            stocks = _csv((await client.get(f"/sessions/{seeded.running}/trades.csv")).text)
            kalshi = _csv((await client.get(f"/sessions/{seeded.kalshi}/trades.csv")).text)
        journal = await load_trade_journal(tracking_store, seeded.running)
        replayed = replay_trades(journal).round_trips
        assert [r["realized_pnl"] for r in stocks] == [str(rt.pnl.normalize()) for rt in replayed]
        msft = next(r for r in stocks if r["symbol"] == "MSFT")
        buy = next(f for f in journal.fills if f.order_id == "run000-MSFT-buy-10")
        assert msft["entry_booked_at_utc"] == buy.timestamp.isoformat()
        assert {k: v for k, v in msft.items() if not k.endswith("_at_utc")} == {
            "session_id": seeded.running,
            "strategy": "example-stock-trader",
            "broker": "alpaca",
            "market": "stocks",
            "symbol": "MSFT",
            "direction": "long",
            "quantity": "10",
            "entry_price": "410",
            "exit_price": "418.5",
            "multiplier": "1",
            "entry_value": "4100",
            "exit_value": "4185",
            "realized_pnl": "84.3",
            "closed_by": "order",
            "entry_order_id": "run000-MSFT-buy-10",
            "exit_order_id": "run000-MSFT-sell-10",
        }
        assert [
            (r["broker"], r["market"], r["symbol"], r["realized_pnl"], r["closed_by"])
            for r in kalshi
        ] == [("kalshi", "prediction", "KXCPI-26DEC-T3.0:yes", "22.85", "settlement")]
        assert kalshi[0]["exit_order_id"] == ""

    async def test_every_sessions_fills_in_one_file(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        seeded = await seed_dashboard(tracking_store)
        async with dashboard_client(make_app(), browser=True) as client:
            rows = _csv((await client.get("/activity/fills.csv")).text)
        assert len(rows) == await tracking_store.count_all_fill_events()
        assert {r["session_id"] for r in rows} == {seeded.running, seeded.stopped, seeded.kalshi}

    async def test_option_prices_are_per_share_with_their_multiplier(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """As the Fills tab and a broker confirmation quote them: value is
        quantity x price x multiplier."""
        sid = "options000000001"
        call = "AAPL250117C00200000"
        await tracking_store.create_session(
            sid, "options", "claude_agent_sdk", "claude-opus-5-5", market=MarketType.OPTIONS
        )
        cycle = await _cycle(tracking_store, sid, "options", status=CycleStatus.COMPLETED)
        await _order(tracking_store, sid, cycle, call, OrderSide.BUY, "2", fill="3.40")
        await _order(tracking_store, sid, cycle, call, OrderSide.SELL, "2", fill="3.90")
        async with dashboard_client(make_app(), browser=True) as client:
            fills = _csv((await client.get(f"/sessions/{sid}/fills.csv")).text)
            (trade,) = _csv((await client.get(f"/sessions/{sid}/trades.csv")).text)
        assert [(f["market"], f["price"], f["multiplier"], f["value"]) for f in fills] == [
            ("options", "3.4", "100", "680"),
            ("options", "3.9", "100", "780"),
        ]
        prices = ("entry_price", "exit_price", "multiplier", "entry_value", "exit_value")
        assert [trade[k] for k in prices] == ["3.4", "3.9", "100", "680", "780"]
        assert trade["realized_pnl"] == "99.3"

    async def test_cells_a_spreadsheet_would_run_are_neutralised(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = "formula000000001"
        await tracking_store.create_session(sid, "=cmd()", "claude_agent_sdk", "claude-opus-5-5")
        cycle = await _cycle(tracking_store, sid, "=cmd()", status=CycleStatus.COMPLETED)
        await _order(tracking_store, sid, cycle, "@SUM", OrderSide.BUY, "2", fill="10")
        await _order(tracking_store, sid, cycle, "@SUM", OrderSide.SELL, "2", fill="9")
        async with dashboard_client(make_app(), browser=True) as client:
            (fill, _) = _csv((await client.get(f"/sessions/{sid}/fills.csv")).text)
            (trade,) = _csv((await client.get(f"/sessions/{sid}/trades.csv")).text)
        assert (fill["strategy"], fill["symbol"]) == ("'=cmd()", "'@SUM")
        # A loss is still a number.
        assert trade["realized_pnl"] == "-2.7"

    @pytest.mark.parametrize(
        ("value", "cell"),
        [
            ("+1", "'+1"),
            ("-1+2", "'-1+2"),
            ("\t=1", "'\t=1"),
            ("AAPL", "AAPL"),
            (Decimal("-12.50"), "-12.5"),
            (Decimal("1E+3"), "1000"),
            (None, ""),
        ],
    )
    def test_cell(self, value: Decimal | str | None, cell: str):
        assert _cell(value) == cell

    async def test_large_files_stream_in_chunks(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ):
        seeded = await seed_dashboard(tracking_store)
        monkeypatch.setattr(exports, "_CHUNK_ROWS", 1)
        session = await tracking_store.get_session(seeded.running)
        assert session is not None
        chunks = [
            c async for c in exports._csv_chunks(tracking_store, [session], FILL_COLUMNS, fill_rows)
        ]
        assert len(chunks) == 4  # one per row, the header riding with the first

    async def test_downloads_need_the_dashboards_sign_in(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        seeded = await seed_dashboard(tracking_store)
        app = make_app()
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=BROWSER_HEADERS
        ) as anonymous:
            page = await anonymous.get("/activity")
            downloads = [
                await anonymous.get(path)
                for path in ("/activity/fills.csv", f"/sessions/{seeded.running}/trades.csv")
            ]
        assert page.status_code in (302, 303, 307)
        assert [(r.status_code, r.headers.get("location")) for r in downloads] == [
            (page.status_code, page.headers.get("location"))
        ] * 2
