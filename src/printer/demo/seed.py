"""Write the demo's story into a fresh database, through the store's own write
paths, as the running system would have written it.

The store stamps each row with the time of the write. A :class:`_StoryClock`
records which moment of the story each write belonged to, and once the story is
written every timestamp the store wrote is moved onto it, so a few seconds of
seeding read as weeks of trading.
"""

from __future__ import annotations

import json
import random
import uuid
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial

import aiosqlite
import structlog

from printer.agents.sleep.numeric_triggers import OptimizedWatcher, PriceTrigger
from printer.agents.sleep.watcher_spec import WatcherSpec
from printer.brokers import classify_symbol
from printer.config import effective_risk_limits
from printer.core.cycle import resolve_cycle_risk
from printer.core.snapshot import resolved_benchmark
from printer.core.strategy import Strategy, load_strategy
from printer.demo.settings import DemoSettings
from printer.demo.story import (
    FILL_DELAY,
    NATIVE_TOOLS,
    SEED,
    Call,
    Cycle,
    Memory,
    OpsRun,
    Order,
    Refusal,
    Review,
    Screen,
    SessionStory,
    Settlement,
    Story,
    Tokens,
    Watch,
)
from printer.harnesses.claude_common import estimate_claude_cost
from printer.harnesses.models import CycleReport
from printer.harnesses.openai_common import estimate_openai_cost
from printer.mcp.tools.market.execution import RISK_REJECTION_AUDIT_TOOL
from printer.support.logging import console_renderer
from printer.support.model_config import resolve_role
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.support.utils import (
    AGGREGATE_SESSION_ID,
    generate_id,
    is_crypto_symbol,
    position_unit_price,
)
from printer.tracking._runs import TokenMetrics
from printer.tracking.models import (
    TRADING_MODE_SNAPSHOT_KEY,
    AgentRunStatus,
    AggregateEquity,
    CycleStatus,
    DreamScreenStatus,
    OperatorOutcome,
    RunModel,
    RunStatus,
    SessionStatus,
    StopReason,
    WatcherCheckStatus,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    Position,
    StrategyAccount,
    build_strategy_account,
    enrich_position,
)

type _Step = Callable[[], Awaitable[None]]

_log = structlog.get_logger().bind(component="demo_seed")

_TIMED_WAKE = timedelta(hours=6)

# A session's last snapshot lands this long before now (or its stop), plus up to 50 s
# of jitter: after prices settle (story.SETTLE) and before the last account-wide
# snapshot, so both read what the live marks do.
_SNAPSHOT_LEAD = timedelta(minutes=3)
_AGGREGATE_LEAD = timedelta(minutes=2)

# Story times stay this far clear of the seeding window, so no explicit time a
# story row carries can be mistaken for a stamp to move.
_WINDOW_MARGIN = timedelta(minutes=5)


@dataclass(frozen=True)
class LogLine:
    """One line of the demo's log, in the server log's format."""

    at: datetime
    level: str
    event: str
    fields: dict[str, object]


class _StoryClock:
    """Which moment of the story each store write belongs to."""

    def __init__(self) -> None:
        self._real: list[datetime] = []
        self._story: list[datetime] = []

    def at(self, story_time: datetime) -> None:
        """Every store write from now until the next call happens at *story_time*."""
        written = datetime.now(UTC)
        while (now := datetime.now(UTC)) <= written:
            pass
        self._real.append(now)
        self._story.append(story_time)

    def _story_times(self, stamps: set[datetime]) -> dict[datetime, datetime]:
        """Each stamp's story time: the time of the ``at`` it was written under, plus a
        millisecond for each earlier write at that time, so writes keep their order
        and none of the seeding's own timing survives."""
        written: dict[datetime, int] = defaultdict(int)
        story = {}
        for stamp in sorted(stamps):
            at = self._story[bisect_right(self._real, stamp) - 1]
            story[stamp] = at + timedelta(milliseconds=written[at])
            written[at] += 1
        return story

    async def restamp(self, conn: aiosqlite.Connection) -> None:
        """Move every timestamp written since the first ``at`` onto the story's time,
        in every table, and recompute run durations from the moved stamps."""
        start, end = self._real[0], datetime.now(UTC)
        if end - start > _WINDOW_MARGIN:
            raise RuntimeError("Seeding outlasted the story clock's window")
        if any(start <= t <= end for t in self._story):
            raise RuntimeError("A story time fell inside the seeding window")
        low, high = start.isoformat(), end.isoformat()
        cursor = await conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'")
        tables = list(await cursor.fetchall())
        virtual = [name for name, sql in tables if sql.upper().startswith("CREATE VIRTUAL")]
        found: dict[tuple[str, str], list[tuple[int, datetime]]] = defaultdict(list)
        for name, _ in tables:
            if name.startswith(("sqlite_", *(f"{v}_" for v in virtual))):
                continue
            cursor = await conn.execute(f'PRAGMA table_info("{name}")')
            for column in [row[1] for row in await cursor.fetchall()]:
                cursor = await conn.execute(
                    f'SELECT rowid, "{column}" FROM "{name}" '
                    f'WHERE typeof("{column}") = \'text\' AND "{column}" BETWEEN ? AND ?',
                    (low, high),
                )
                for rowid, value in await cursor.fetchall():
                    if (stamp := _parse(value)) is not None:
                        found[name, column].append((rowid, stamp))
        story = self._story_times({stamp for rows in found.values() for _, stamp in rows})
        for (name, column), rows in found.items():
            await conn.executemany(
                f'UPDATE "{name}" SET "{column}" = ? WHERE rowid = ?',
                [(story[stamp].isoformat(), rowid) for rowid, stamp in rows],
            )
        await conn.execute(
            "UPDATE agent_runs SET duration_ms = "
            "CAST(ROUND((julianday(ended_at) - julianday(started_at)) * 86400000) AS INTEGER) "
            "WHERE ended_at IS NOT NULL"
        )
        await conn.commit()


def _parse(value: str) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else None


def _tool_id() -> str:
    """A tool-use id shaped like the model API's."""
    return f"toolu_01{generate_id()}{generate_id()[:10]}"


@dataclass
class _Session:
    """A session's story with what seeding it needs: its strategy, the model its
    agent runs on, and what its next cycle picks up."""

    story: SessionStory
    strategy: Strategy
    agent: RunModel
    benchmark: str | None
    cycle_ids: list[tuple[datetime, str]] = field(default_factory=list)
    # Operator messages and a finished review, for the next cycle to receive.
    messages: list[str] = field(default_factory=list)
    reviews: list[str] = field(default_factory=list)
    # Its positions and realized P&L as last read; None once a fill or settlement lands.
    book: tuple[list[Position], Decimal] | None = None

    def role(self, role: AgentRole) -> RunModel:
        return RunModel(
            *resolve_role(role, self.strategy.harness, strategy_roles=self.strategy.roles)
        )

    def cycle_before(self, t: datetime) -> str | None:
        """The id of the latest cycle started at or before *t*."""
        ids = [cid for at, cid in self.cycle_ids if at <= t]
        return ids[-1] if ids else None


def _metrics(run: RunModel, tokens: Tokens) -> TokenMetrics:
    """Token counts with their list-price cost, as the harness reports them."""
    if run.harness == AgentHarnessType.CUSTOM_OPENAI:
        cost = estimate_openai_cost(
            run.model,
            input_tokens=tokens.input + tokens.cache_read + tokens.cache_write,
            output_tokens=tokens.output,
            cached_input_tokens=tokens.cache_read,
        )
    else:
        cost = estimate_claude_cost(
            run.model,
            input_tokens=tokens.input,
            output_tokens=tokens.output,
            cache_read_tokens=tokens.cache_read,
            cache_creation_tokens=tokens.cache_write,
        )
    return TokenMetrics(
        input_tokens=tokens.input,
        output_tokens=tokens.output,
        cache_read_input_tokens=tokens.cache_read,
        cache_creation_input_tokens=tokens.cache_write,
        peak_context_tokens=min(190_000, 40_000 + tokens.cache_write // 2),
        cost_usd=cost,
    )


def _small(scale: int) -> Tokens:
    """A background role's usage, *scale* tenths of a light cycle's."""
    return Tokens(
        input=600 * scale,
        output=900 * scale,
        cache_read=60_000 * scale,
        cache_write=8_000 * scale,
    )


class _Seeder:
    """Writes one story into one store."""

    def __init__(self, store: TrackingStore, story: Story) -> None:
        self.store = store
        self.story = story
        self.clock = _StoryClock()
        self.settings = DemoSettings()
        self.log: list[LogLine] = []
        # Limit orders still working, by order id.
        self._resting: dict[str, Order] = {}
        # Seconds past the minute: no run of a real system starts on the dot.
        self._rng = random.Random(SEED)
        # Each session's snapshots so far: (time, equity, total P&L).
        self._snapshots: dict[str, list[tuple[datetime, Decimal, Decimal]]] = {}

    def _jitter(self, t: datetime, seconds: float) -> datetime:
        return t + timedelta(seconds=self._rng.uniform(0, seconds))

    def note(
        self,
        at: datetime,
        event: str,
        component: str,
        *,
        level: str = "info",
        session: _Session | None = None,
        **fields: object,
    ) -> None:
        """A line of the demo's log; one about a session names it and its strategy."""
        if session is not None:
            story = session.story
            fields = {"session_id": story.id[:8], "strategy": story.strategy, **fields}
        self.log.append(LogLine(at, level, event, {"component": component, **fields}))

    async def seed(self) -> None:
        sessions = [self._prepare(s) for s in self.story.sessions]
        # One transaction: a commit per write would be half the seeding's time.
        async with self.store._transaction():
            for session in sessions:
                await self._session(session)
            for run in self.story.ops_runs:
                await self._ops_run(run)
            await self._aggregate(sessions)
        await self.clock.restamp(self.store._conn)

    async def _aggregate(self, sessions: list[_Session]) -> None:
        """The hourly account-wide snapshot: every session's latest P&L, and the
        capital of those not yet stopped, as the snapshot loop sums them."""
        first = min(s.story.started for s in sessions)
        ticks = [self.story.now - _AGGREGATE_LEAD]
        while (t := ticks[-1] - timedelta(hours=1)) > first:
            ticks.append(t)
        for t in reversed(ticks):
            rows = [
                (session, history[-1])
                for session in sessions
                if (history := [r for r in self._snapshots[session.story.id] if r[0] <= t])
            ]
            if not rows:
                continue
            aggregate = AggregateEquity(
                total_pnl=sum((pnl for _, (_, _, pnl) in rows), Decimal(0)),
                live_capital=sum(
                    (
                        equity - pnl
                        for session, (_, equity, pnl) in rows
                        if session.story.stopped is None or session.story.stopped > t
                    ),
                    Decimal(0),
                ),
            )
            self.clock.at(t)
            await self.store.log_portfolio_snapshot(
                None,
                equity=aggregate.equity,
                buying_power=Decimal(0),
                cash=Decimal(0),
                total_pnl=aggregate.total_pnl,
                session_id=AGGREGATE_SESSION_ID,
            )

    @staticmethod
    def _prepare(story: SessionStory) -> _Session:
        strategy = load_strategy(story.strategy, trading_mode=TradingMode.PAPER)
        if strategy.capital_allocation != story.allocation:
            raise ValueError(
                f"The demo's {story.strategy} is written for {story.allocation} of capital, "
                f"and its strategy file sets {strategy.capital_allocation}"
            )
        agent = RunModel(
            *resolve_role(AgentRole.AGENT, strategy.harness, strategy_roles=strategy.roles)
        )
        return _Session(story, strategy, agent, benchmark=resolved_benchmark(strategy))

    # ── A session ──────────────────────────────────────────────────────────

    async def _session(self, session: _Session) -> None:
        story = session.story
        self.clock.at(story.started)
        await self.store.create_session(
            story.id,
            story.strategy,
            session.agent.harness,
            session.agent.model,
            market=session.strategy.market_types,
        )
        self.note(story.started, "strategy_started", "manager", session=session)
        for _, step in sorted(self._steps(session), key=lambda step: step[0]):
            await step()

    def _steps(self, session: _Session) -> Iterator[tuple[datetime, _Step]]:
        """Each write of the session's story with the story time it happens at."""
        story = session.story
        for i, cycle in enumerate(story.cycles):
            nxt = story.cycles[i + 1].at if i + 1 < len(story.cycles) else None
            yield cycle.at, partial(self._cycle, session, cycle, i + 1, nxt)
        for at, text in story.messages:
            yield at, partial(self._message, session, at, text)
        for memory in story.memories:
            yield memory.at, partial(self._light_dream, session, memory)
        for screen in story.screens:
            yield screen.at, partial(self._screen, session, screen)
        if story.review is not None:
            yield story.review.at, partial(self._review, session, story.review)
        for settlement in story.settlements:
            yield settlement.at, partial(self._settle, session, settlement)
        for at in self._snapshot_times(story):
            yield at, partial(self._snapshot, session, self._jitter(at, 50), None)
        if story.stopped is not None:
            yield story.stopped, partial(self._stop, session, story.stopped)

    def _snapshot_times(self, story: SessionStory) -> Iterator[datetime]:
        """The periodic snapshots: every interval round the clock while the session
        runs, the latest just before it stops or now, never during a cycle."""
        end = story.stopped or self.story.now
        spans = [(c.at, c.ended) for c in story.cycles]
        times: list[datetime] = []
        t = end - _SNAPSHOT_LEAD
        while t > story.started:
            if not any(a <= t <= b for a, b in spans):
                times.append(t)
            t -= story.snapshot_every
        return reversed(times)

    async def _cycle(
        self, session: _Session, c: Cycle, number: int, next_at: datetime | None
    ) -> None:
        story, store, clock = session.story, self.store, self.clock
        shift = self._jitter(c.at, 19) - c.at
        watch = c.watch and replace(
            c.watch, checks=tuple(replace(k, at=k.at + shift) for k in c.watch.checks)
        )
        c = replace(c, at=c.at + shift, watch=watch)
        clock.at(c.at)
        await store.expire_session_watchers(story.id)
        await store.mark_session_running(story.id)
        limits, pct_sources = resolve_cycle_risk(
            effective_risk_limits(self.settings, session.strategy),
            session.strategy,
            await self._account(session, c.at, priced=False),
            _log,
        )
        snapshot: dict[str, object] = {
            "risk_limits": limits.model_dump(mode="json"),
            TRADING_MODE_SNAPSHOT_KEY: self.settings.trading_mode.value,
        }
        if pct_sources:
            snapshot["risk_limits_pct_sources"] = {k: str(v) for k, v in pct_sources.items()}
        cid = await store.create_cycle(
            session.agent.harness,
            session.agent.model,
            AgentRole.AGENT,
            strategy_name=story.strategy,
            config_snapshot=snapshot,
            prompt=self._prompt(session, c, number),
            session_id=story.id,
            wake_reason=c.wake_reason,
            effort=session.agent.effort,
        )
        session.cycle_ids.append((c.at, cid))
        self.note(c.at, "cycle_created", "tracking_store", session=session, cycle_id=cid[:4])
        if session.messages:
            await store.acknowledge_messages(story.id, cid, session.messages)
            session.messages = []
        if session.reviews:
            await store.mark_dream_delivered(session.reviews.pop(), cycle_id=cid)

        await store.append_event(cid, seq=0, event_type="thinking", content=c.thinking)
        span = timedelta(seconds=(c.minutes * 60 - 50) / (len(c.calls) + 1))
        seq = await self._calls(
            cid, cid, AgentRole.AGENT, c.calls, c.at + timedelta(seconds=20), span, session
        )
        for k, order in enumerate(c.orders):
            await self._order(session, cid, c.at + FILL_DELAY + timedelta(seconds=20 * k), order)
        for order_id, order in list(self._resting.items()):
            if order.canceled_at is not None and c.at <= order.canceled_at <= c.ended:
                await self._cancel(session, order_id, order.canceled_at)
        clock.at(c.ended - timedelta(seconds=40))
        for key, content in c.notes:
            await store.save_note(story.id, key, content)
        if c.feedback is not None:
            category, message = c.feedback
            await store.add_feedback(story.id, cid, story.strategy, category, message)

        clock.at(c.ended)
        metrics = _metrics(session.agent, c.tokens)
        if c.error is not None:
            await store.complete_cycle(
                cid, CycleStatus.FAILED, token_metrics=metrics, error=c.error
            )
            self.note(c.ended, "agent_timeout", "orchestrator", level="warning", session=session)
            self.note(
                c.ended, "cycle_completed", "tracking_store", cycle_id=cid[:4], status="failed"
            )
            return
        await store.append_event(cid, seq=seq, event_type="text", content=c.summary)
        # A sleep past a few hours targets its wake time, as agents do for an open.
        wait = c.wake - c.ended
        report = CycleReport(
            summary=c.summary,
            next_cycle_plan=c.plan,
            wait_seconds=round(wait.total_seconds()) if wait <= _TIMED_WAKE else None,
            wake_at=c.wake.strftime("%Y-%m-%dT%H:%M:%SZ") if wait > _TIMED_WAKE else "",
            watcher=self._watcher_spec(c.watch) if c.watch else None,
        )
        await store.complete_cycle(
            cid,
            CycleStatus.COMPLETED,
            structured_output=report.model_dump_json(),
            token_metrics=metrics,
        )
        self.note(
            c.ended,
            "cycle_completed",
            "tracking_store",
            cycle_id=cid[:4],
            status="completed",
            cost_usd=f"{metrics.cost_usd:.2f}",
        )
        await self._snapshot(session, c.ended, cid)
        await store.set_next_wake_at(story.id, cid, c.wake)
        self.note(
            c.ended,
            "sleeping",
            "orchestrator",
            session=session,
            wake_at=c.wake.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        if c.watch is not None:
            await self._watcher(session, cid, c.watch, c.ended, next_at)

    def _prompt(self, session: _Session, c: Cycle, number: int) -> str:
        previous = [x for x in session.story.cycles if x.ended <= c.at and not x.error]
        last = previous[-1].summary if previous else "This is the session's first cycle."
        return (
            f"# {session.story.strategy}: cycle {number}\n\n"
            f"## Your strategy\n{session.strategy.strategy.strip()}\n\n"
            f"## Previous cycle\n{last}\n\n"
            "## Account, positions, notes and running memory\n(live state, as of this "
            "cycle's start)\n\n## Task\nReview, act if the strategy calls for it, and "
            "report."
        )

    @staticmethod
    def _watcher_spec(w: Watch) -> WatcherSpec:
        return WatcherSpec(
            prompt=w.prompt,
            symbols=list(w.symbols),
            poll_seconds=w.poll_seconds,
            baseline=w.baseline,
        )

    # ── Orders, fills, snapshots ───────────────────────────────────────────

    async def _order(self, session: _Session, cid: str, at: datetime, order: Order) -> None:
        story, book = session.story, self.store.virtual_book
        self.clock.at(at)
        order_id = order.id or str(uuid.uuid4())
        await book.record_order(
            order_id=order_id,
            client_order_id=book.generate_client_order_id(story.id),
            session_id=story.id,
            strategy_name=story.strategy,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            order_type=order.order_type,
            limit_price=order.limit,
            time_in_force="gtc" if order.limit is not None else "day",
            cycle_id=cid,
            status="new",
            thesis=order.thesis,
            invalidation=order.invalidation,
        )
        fields = {"order_id": order_id[:8], "symbol": order.symbol, "side": order.side.value}
        self.note(
            at, "order_recorded", "virtual_book", session=session, qty=str(order.qty), **fields
        )
        if order.fill is None:
            self._resting[order_id] = order
            return
        await book.record_fill(order_id, order.qty, order.fill, order.fee)
        prediction = classify_symbol(order.symbol) is MarketType.PREDICTION
        await book.record_order_status(order_id, "executed" if prediction else "filled")
        session.book = None
        self.note(
            at, "fill_recorded", "virtual_book", session=session, delta=str(order.qty), **fields
        )

    async def _cancel(self, session: _Session, order_id: str, at: datetime) -> None:
        self.clock.at(at)
        order = self._resting.pop(order_id)
        await self.store.virtual_book.record_order_status(order_id, "canceled")
        self.note(
            at,
            "order_canceled",
            "trading",
            session=session,
            order_id=order_id[:8],
            symbol=order.symbol,
        )

    async def _settle(self, session: _Session, s: Settlement) -> None:
        self.clock.at(s.at)
        await self.store.virtual_book.record_settlement(
            session.story.id, s.symbol, s.price, s.result
        )
        session.book = None
        self.note(
            s.at,
            "settlement_recorded",
            "virtual_book",
            session=session,
            symbol=s.symbol,
            result=s.result.value,
        )

    async def _account(
        self, session: _Session, at: datetime, *, priced: bool = True
    ) -> StrategyAccount:
        """The session's book at *at*, priced on the story's paths unless not *priced*:
        a cycle resolves its percentage limits on the book at cost. The book is read
        again only after a fill or a settlement has changed it."""
        story, vbook = session.story, self.store.virtual_book
        if session.book is None:
            session.book = (
                await vbook.get_positions(story.id),
                await vbook.get_total_realized_pnl(story.id),
            )
        positions, realized = session.book
        if priced:
            positions = [
                enrich_position(p, position_unit_price(p.symbol, story.paths[p.symbol].at(at)))
                for p in positions
            ]
        return build_strategy_account(
            story.strategy, positions, realized, session.strategy.capital_allocation
        )

    async def _snapshot(self, session: _Session, at: datetime, cid: str | None) -> None:
        """The session's account at *at*, as the snapshot loop records it."""
        story = session.story
        self.clock.at(at)
        account = await self._account(session, at)
        if account.equity is None:
            raise ValueError(f"{story.strategy} has no capital allocation")
        buying_power = account.buying_power or Decimal(0)
        bench = session.benchmark
        await self.store.log_portfolio_snapshot(
            cid,
            equity=account.equity,
            buying_power=buying_power,
            total_pnl=account.total_pnl,
            session_id=story.id,
            cash=buying_power,
            capital_allocation=account.capital_allocation,
            benchmark_symbol=bench,
            benchmark_price=story.paths[bench].at(at) if bench else None,
        )
        self._snapshots.setdefault(story.id, []).append((at, account.equity, account.total_pnl))
        if cid is not None:
            self.note(
                at,
                "portfolio_snapshot",
                "snapshot",
                cycle_id=cid[:4],
                equity=f"{account.equity:.2f}",
            )

    # ── Runs: watchers, dreams, ops reviews ────────────────────────────────

    async def _calls(
        self,
        run_id: str,
        cid: str | None,
        role: AgentRole,
        calls: Sequence[Call],
        start: datetime,
        spacing: timedelta,
        session: _Session | None = None,
    ) -> int:
        """Each call's request and result (or refusal) in the run's log, then what the
        agent wrote next, and its row among the tool calls, *spacing* apart from
        *start*; a call with neither never returned. Returns the log's next sequence
        number."""
        seq = 1
        for k, call in enumerate(calls):
            at = start + spacing * k
            self.clock.at(at)
            call_id, args = _tool_id(), json.dumps(call.args)
            error = call.refused.message if call.refused else None
            outcome = ("tool_error", error) if error else ("tool_result", call.result)
            events = (("tool_call", args), outcome, ("text", call.then))
            for event_type, content in events:
                if not content:
                    break
                await self.store.append_event(
                    run_id,
                    seq=seq,
                    event_type=event_type,
                    content=content,
                    role=role,
                    tool_name=None if event_type == "text" else call.tool,
                    tool_call_id=None if event_type == "text" else call_id,
                )
                seq += 1
            if not (call.result or error) or call.tool in NATIVE_TOOLS:
                continue
            run = "" if role is AgentRole.AGENT else run_id
            if call.refused is not None:
                await self._risk_rejection(session, cid, role, run, at, call.refused)
            await self.store.log_tool_call(
                cid,
                call.tool,
                args,
                45 if error else 300 + 900 * (k % 3) + 3 * len(call.result),
                error=error,
                result_text=call.result or None,
                role=role,
                run_id=run,
                subagent_name=call.subagent,
            )
        return seq

    async def _risk_rejection(
        self,
        session: _Session | None,
        cid: str | None,
        role: AgentRole,
        run_id: str,
        at: datetime,
        refusal: Refusal,
    ) -> None:
        """What the order tool leaves for an order the risk check refused: its
        warnings in the log and its audit row among the tool calls."""
        request, verdict = refusal.request, refusal.verdict
        self.note(
            at,
            "risk_check_failed",
            "risk_manager",
            level="warning",
            session=session,
            symbol=request.symbol,
            reason=verdict.reason,
        )
        self.note(
            at,
            "order_rejected",
            "order",
            session=session,
            symbol=request.symbol,
            reason=verdict.reason,
            kind=verdict.rejection_kind,
            qty=str(request.qty),
            side=request.side.value,
        )
        payload: dict[str, object] = {"order": request.model_dump(mode="json")}
        if verdict.rejection_kind is not None:
            payload["rejection_kind"] = verdict.rejection_kind
        await self.store.log_tool_call(
            cid,
            RISK_REJECTION_AUDIT_TOOL,
            json.dumps(payload, default=str),
            0,
            error=verdict.reason,
            role=role,
            run_id=run_id,
        )

    async def _run(
        self,
        session_id: str | None,
        run: RunModel,
        role: AgentRole,
        cid: str | None,
        at: datetime,
        duration: timedelta,
        status: RunStatus,
        *,
        prompt: str,
        thinking: str,
        tokens: Tokens,
        calls: Sequence[Call] = (),
        text: str | None = None,
        result_json: str | None = None,
        parent: str | None = None,
    ) -> str:
        """A run of *role* from *at* for *duration*, with its log and tool calls
        spread across it. Returns the run's id."""
        run_id, store = generate_id(), self.store
        self.clock.at(at)
        await store.start_agent_run(
            run_id=run_id,
            agent_type=role,
            session_id=session_id,
            cycle_id=cid,
            started_at=at,
            prompt=prompt,
            parent_run_id=parent,
            run_model=run,
        )
        await store.append_event(run_id, seq=0, event_type="thinking", role=role, content=thinking)
        spacing = duration / (len(calls) + 1)
        seq = await self._calls(run_id, cid, role, calls, at + spacing, spacing)
        end = at + duration
        self.clock.at(end)
        if text is not None:
            await store.append_event(run_id, seq=seq, event_type="text", role=role, content=text)
        await store.complete_agent_run(
            run_id,
            status=status,
            ended_at=end,
            duration_ms=int(duration.total_seconds() * 1000),
            result_json=result_json,
            token_metrics=_metrics(run, tokens),
        )
        return run_id

    async def _watcher(
        self, session: _Session, cid: str, watch: Watch, ended: datetime, next_at: datetime | None
    ) -> None:
        story, store = session.story, self.store
        armed = ended + timedelta(seconds=20)
        triggers = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market=MarketType.CRYPTO if is_crypto_symbol(sym) else MarketType.STOCKS,
                    symbol=sym,
                    price_side="mid",
                    direction=direction,
                    threshold=level,
                )
                for sym, direction, level in watch.triggers
            ]
        ).model_dump_json()
        optimizer = await self._run(
            story.id,
            session.role(AgentRole.OPTIMIZER),
            AgentRole.OPTIMIZER,
            cid,
            armed,
            timedelta(seconds=3),
            AgentRunStatus.COMPLETED,
            prompt=watch.prompt,
            thinking="Extract the price levels the prompt names.",
            tokens=_small(1),
            result_json=triggers,
        )
        wid = await store.create_watcher(
            story.id,
            cid,
            self._watcher_spec(watch),
            triggers_json=triggers,
            optimizer_run_id=optimizer,
        )
        self.note(
            armed, "watcher_armed", "watcher", session=session, poll_seconds=watch.poll_seconds
        )
        quotes = "get_crypto_quotes" if is_crypto_symbol(watch.symbols[0]) else "get_stock_quotes"
        for n, check in enumerate(watch.checks, start=1):
            if next_at is not None and check.at >= next_at:
                break
            result = {
                "triggered": bool(check.fired),
                "summary": check.summary,
                "reason": check.fired or "",
                "error": None,
            }
            run_id = await self._run(
                story.id,
                session.role(AgentRole.WATCHER),
                AgentRole.WATCHER,
                cid,
                check.at,
                timedelta(seconds=9),
                WatcherCheckStatus.TRIGGERED if check.fired else WatcherCheckStatus.OK,
                prompt=f"{watch.prompt}\n\nBaseline: {watch.baseline}",
                thinking="Checking the conditions against live data.",
                tokens=_small(1),
                calls=(
                    Call(quotes, {"symbols": ",".join(watch.symbols)}, check.summary.split(":")[0]),
                ),
                result_json=json.dumps(result),
            )
            await store.save_watcher_check_extras(
                run_id,
                watcher_id=wid,
                check_number=n,
                triggered=bool(check.fired),
                summary=check.summary,
                reason=check.fired or "",
            )
            self.note(
                check.at, "watcher_check", "watcher", session=session, triggered=bool(check.fired)
            )
            if check.fired:
                verdict = {
                    "agree": True,
                    "reason": f"{check.fired}; a real break, not a quote flicker",
                    "suggested_action": "Wake now",
                }
                await self._run(
                    story.id,
                    session.role(AgentRole.ADVISOR),
                    AgentRole.ADVISOR,
                    cid,
                    check.at + timedelta(seconds=12),
                    timedelta(seconds=6),
                    AgentRunStatus.COMPLETED,
                    prompt=f"The watcher proposes waking the agent: {check.fired}. Verify.",
                    thinking="Is the break real, or a flicker in the quote?",
                    tokens=_small(2),
                    result_json=json.dumps(verdict),
                    parent=run_id,
                )
                await store.trigger_watcher(wid, check.fired)
                self.note(
                    check.at, "watcher_triggered", "watcher", session=session, reason=check.fired
                )

    async def _light_dream(self, session: _Session, memory: Memory) -> None:
        at = self._jitter(memory.at, 15)
        run_id = await self._run(
            session.story.id,
            session.role(AgentRole.LIGHT_DREAMER),
            AgentRole.LIGHT_DREAMER,
            session.cycle_before(at),
            at,
            timedelta(seconds=48),
            AgentRunStatus.COMPLETED,
            prompt="Update the running memory with what the last cycle learned.",
            thinking="What did this cycle learn that the memory doesn't hold yet?",
            tokens=_small(4),
            text="Running memory updated.",
        )
        await self.store.save_running_memory_content(
            run_id=run_id, cycle_number=len(session.cycle_ids), content=memory.content
        )
        self.note(at, "light_dream_completed", "dreamer", session=session)

    async def _screen(self, session: _Session, screen: Screen) -> None:
        at = self._jitter(screen.at, 40)
        run_id = await self._run(
            session.story.id,
            session.role(AgentRole.DREAMER_SCREEN),
            AgentRole.DREAMER_SCREEN,
            session.cycle_before(at),
            at,
            timedelta(seconds=7),
            DreamScreenStatus.APPROVED if screen.approved else DreamScreenStatus.SKIPPED,
            prompt="Does recent activity warrant a journal review now?",
            thinking="How much has happened since the last review?",
            tokens=_small(1),
            text=screen.reason,
        )
        await self.store.save_dream_screen_extras(
            run_id, approved=screen.approved, reason=screen.reason
        )

    async def _review(self, session: _Session, review: Review) -> None:
        at = self._jitter(review.at, 40)
        run_id = await self._run(
            session.story.id,
            session.role(AgentRole.DREAMER),
            AgentRole.DREAMER,
            session.cycle_before(at),
            at,
            timedelta(minutes=review.minutes),
            AgentRunStatus.COMPLETED,
            prompt="Review the trading journal since the session began.",
            thinking="Start from the round trips, then read the cycles around each entry and exit.",
            tokens=Tokens(24_000, 52_000, 5_400_000, 260_000),
            calls=(
                Call("get_cycle_history", {"limit": 20}, "20 cycles"),
                Call("get_cycle_history", {"limit": 20, "offset": 20}, "20 cycles"),
                Call("get_trade_history", {}, "4 round trips"),
                Call("get_fill_history", {"limit": 50}, "9 fills"),
                Call("get_notes", {}, "3 notes"),
            ),
            text=review.assessment,
        )
        await self.store.save_dream_extras(
            run_id,
            reason=review.reason,
            assessment=review.assessment,
            learnings_json=json.dumps(review.learnings),
        )
        session.reviews.append(run_id)
        end = at + timedelta(minutes=review.minutes)
        self.note(
            end, "dream_completed", "dreamer", session=session, learnings=len(review.learnings)
        )

    async def _message(self, session: _Session, at: datetime, text: str) -> None:
        self.clock.at(at)
        session.messages.append(await self.store.add_operator_message(session.story.id, text))
        self.note(at, "operator_message_queued", "dashboard", session=session)

    async def _stop(self, session: _Session, at: datetime) -> None:
        self.clock.at(at)
        await self.store.expire_session_watchers(session.story.id)
        await self.store.complete_session(
            session.story.id, SessionStatus.STOPPED, reason=StopReason.GRACEFUL
        )
        self.note(at, "session_stopped", "manager", session=session, reason="graceful")

    async def _ops_run(self, run: OpsRun) -> None:
        at = self._jitter(run.at, 50)
        query = "query_database"
        run_id = await self._run(
            None,
            RunModel(*resolve_role(AgentRole.OPS_MONITOR, AgentHarnessType.CLAUDE_AGENT_SDK)),
            AgentRole.OPS_MONITOR,
            None,
            at,
            timedelta(minutes=run.minutes),
            AgentRunStatus.COMPLETED,
            prompt="Review every session's activity since the last review.",
            thinking="Cadence and errors per session first, then tool use.",
            tokens=Tokens(18_000, 21_000, 2_600_000, 140_000),
            calls=(
                Call(
                    query,
                    {
                        "sql": "SELECT strategy_name, status, COUNT(*) FROM cycles_full "
                        "WHERE started_at > datetime('now', '-1 day') GROUP BY 1, 2"
                    },
                    "rows returned",
                ),
                Call(
                    query,
                    {
                        "sql": "SELECT tool_name, COUNT(*), SUM(error IS NOT NULL) "
                        "FROM tool_calls WHERE timestamp > datetime('now', '-1 day') GROUP BY 1"
                    },
                    "rows returned",
                ),
            ),
            text=run.assessment,
        )
        end = at + timedelta(minutes=run.minutes)
        await self.store.save_ops_run_extras(run_id, assessment=run.assessment)
        findings = [(generate_id(), f) for f in run.findings]
        if findings:
            await self.store.create_ops_findings_batch(
                [
                    {
                        "id": fid,
                        "ops_run_id": run_id,
                        "severity": f.severity,
                        "category": f.category,
                        "session_id": f.session.id,
                        "strategy_name": f.session.strategy,
                        "finding": f.finding,
                        "evidence": f.evidence,
                        "recommendation": f.recommendation,
                    }
                    for fid, f in findings
                ]
            )
        self.note(end, "ops_review_completed", "ops_monitor", findings=len(findings))
        for fid, f in findings:
            if f.outcome is not None:
                outcome, note = f.outcome
                self.clock.at(end + timedelta(hours=7))
                await self.store.set_ops_finding_outcome(fid, OperatorOutcome(outcome), note=note)


async def seed(store: TrackingStore, story: Story) -> list[LogLine]:
    """Mark *store*, an empty database, as the demo's, then write *story* into it.
    Returns the server log the story would have left."""
    await store.claim_for_demo()
    seeder = _Seeder(store, story)
    await seeder.seed()
    return seeder.log


def render_log(lines: list[LogLine]) -> str:
    """*lines* in time order, rendered as the server's log file renders them."""
    renderer = console_renderer(colors=False)
    rendered = [
        renderer(
            None,
            line.level,
            {
                "timestamp": line.at.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "level": line.level,
                "event": line.event,
                **line.fields,
            },
        )
        for line in sorted(lines, key=lambda line: line.at)
    ]
    return "\n".join(str(r) for r in rendered) + "\n"
