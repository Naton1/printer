"""Data fetching, computation, and context assembly for route handlers."""

import asyncio
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import islice
from typing import TYPE_CHECKING, Annotated, Any, cast

import structlog
from fastapi.templating import Jinja2Templates
from fastmcp import FastMCP
from pydantic import AfterValidator
from starlette.requests import Request

from printer.brokers import SessionBrokers, classify_symbol
from printer.config import RiskLimits, Settings, effective_risk_limits
from printer.core.snapshot import with_recorded_basis
from printer.core.strategy import StrategyFileError, StrategyNotFoundError, load_strategy
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.dashboard.deps import DashboardServices, dashboard_state
from printer.dashboard.formatters import (
    cents,
    fmt_decimal,
    fmt_duration,
    fmt_pnl,
    fmt_pnl_pct,
    group_orders_by_cycle,
)
from printer.dashboard.output_formatter import format_events
from printer.dashboard.routes._formatting import (
    DATETIME_FMT,
    LinkedText,
    _fmt_order_count,
    build_cycle_rows,
    build_risk_limits_table,
    build_risk_utilization,
    cycle_realized_pnl,
    cycle_summary,
    portfolio_closed_position_to_row,
    portfolio_position_to_row,
    position_to_row,
    session_labels,
    session_status_note,
)
from printer.support.text import truncate
from printer.support.types import AgentRole, MarketType
from printer.support.utils import (
    ZERO,
    clamp,
    ensure_utc,
    format_age,
    format_duration,
    pluralize,
)
from printer.tracking.metrics import (
    cash_fraction,
    session_equity,
    session_total_pnl,
)
from printer.tracking.models import (
    Cycle,
    CycleBreakdown,
    CycleStatus,
    LastReport,
    LifecycleEvent,
    PortfolioSnapshot,
    PositionRow,
    Session,
    SessionLifecycleEvent,
    SessionStatus,
    WatcherStatus,
    row_to_position,
)
from printer.tracking.store import TrackingStore
from printer.trading.enrichment import enrich_positions_by_broker
from printer.trading.models import (
    Position,
    build_strategy_account,
)
from printer.trading.sessions import trading_day_anchor

logger = structlog.get_logger()

DEFAULT_PAGE_SIZE = 20
# Clamped where the query string is parsed, so a route only ever holds the size its pager shows.
PerPage = Annotated[int, AfterValidator(lambda n: clamp(n, lo=1, hi=200))]
CATALOG_STATS_WINDOW_DAYS = 7

# Display-only heuristic for the sessions-table idle warning. Review judgment
# lives with the dream screen, which sees the raw order-recency facts instead
# of a classification — this rule only decides when the table shows a hint.
_IDLE_BADGE_MIN_CYCLES = 10
_IDLE_BADGE_MIN_IDLE = timedelta(days=5)
_IDLE_BADGE_MIN_CASH_FRACTION = Decimal("0.5")

#: Below this a pause is deploy-scale, not an operator decision worth surfacing.
_MIN_SHOWN_PAUSE_SECONDS = 900
#: Home's teaser of each live session's newest report.
_HEADLINE_CHARS = 140
#: After this a pause no longer explains anything on the page.
_PAUSE_SHOWN_FOR = timedelta(days=7)

if TYPE_CHECKING:
    from printer.core.strategy import Strategy


def _idle_badge_detail(
    recency: CycleBreakdown,
    idle_since: datetime | None,
    snap: PortfolioSnapshot | None,
    now: datetime,
) -> str:
    """Tooltip text for the idle warning, or empty when the hint shouldn't show.

    Gates on cycles that produced a report — failed and rate-limited attempts
    are infrastructure, not idleness, and must not trip the badge.
    """
    if (
        idle_since is None
        or snap is None
        or recency.reported < _IDLE_BADGE_MIN_CYCLES
        or now - idle_since < _IDLE_BADGE_MIN_IDLE
    ):
        return ""
    fraction = cash_fraction(snap)
    if fraction is None or fraction < _IDLE_BADGE_MIN_CASH_FRACTION:
        return ""
    return (
        f"No orders in {(now - idle_since).days}d ({recency.reported} cycles), {fraction:.0%} cash"
    )


def _pause_item(events: list[SessionLifecycleEvent], now: datetime) -> LinkedText | None:
    """The most recent operator pause, while it still explains a cycle gap — without
    it the gap reads as a missed wake."""
    for event in events:
        if event.event is not LifecycleEvent.RESUMED:
            continue
        pause_seconds = event.details.pause_seconds
        if (
            pause_seconds is None
            or pause_seconds < _MIN_SHOWN_PAUSE_SECONDS
            or now - event.created_at > _PAUSE_SHOWN_FOR
        ):
            return None
        return LinkedText(
            f"paused {format_duration(pause_seconds)}, resumed {format_age(event.created_at, now)}",
            title=f"Resumed {event.created_at.strftime(DATETIME_FMT)}",
        )
    return None


async def _watcher_item(store: TrackingStore, session: Session, now: datetime) -> LinkedText | None:
    """Whether a watcher guards the sleeping session, with its checks so far (a
    script-only watch runs none)."""
    if session.status is not SessionStatus.SLEEPING:
        return None
    active = await store.get_active_watchers(session.id)
    if not active:
        return None
    watcher = active[0]
    watcher_id = str(watcher["id"])
    if not watcher["prompt"].strip():
        return LinkedText("watching", f"/watchers/{watcher_id}")
    stats, check = await asyncio.gather(
        store.get_watcher_check_stats([watcher_id]), store.get_latest_watcher_check(watcher_id)
    )
    counts = stats.get(watcher_id)
    text = f"watching · {pluralize(counts['check_count'] if counts else 0, 'check')}"
    if check is not None:
        text += f", last {format_age(ensure_utc(check['timestamp']), now)}"
    if counts and counts["error_count"]:
        text += f" ({counts['error_count']} failed)"
    title = f"Every {format_duration(watcher['poll_seconds'])}: {watcher['prompt']}"
    return LinkedText(text, f"/watchers/{watcher_id}", title)


async def session_header_meta(
    store: TrackingStore, session: Session, now: datetime
) -> dict[str, Any]:
    """Template context for the session header's meta line: the status note, then
    next wake, watcher, last cycle and a recent operator pause, in relative times."""
    events, last_cycle_info, watching = await asyncio.gather(
        store.get_session_lifecycle_events(session.id, exclude_deploy_churn=True, limit=10),
        store.get_last_cycle_info([session.id]),
        _watcher_item(store, session, now),
    )
    wake: LinkedText | None = None
    if session.status is SessionStatus.SLEEPING and (when := session.next_wake_at):
        text = "wake due" if when <= now else f"wakes in {fmt_duration(now, when)}"
        wake = LinkedText(text, title=when.strftime(DATETIME_FMT))
    last_cycle: LinkedText | None = None
    if last := last_cycle_info.get(session.id):
        ended = last[0]
        last_cycle = LinkedText(
            f"last cycle {format_age(ended, now)}", title=ended.strftime(DATETIME_FMT)
        )
    items = (wake, watching, last_cycle, _pause_item(events, now))
    return {
        "session_note": session_status_note(session, events[0] if events else None, now),
        "meta_items": [item for item in items if item is not None],
    }


@dataclass
class PageInfo:
    """Pagination metadata for template rendering."""

    page: int
    per_page: int
    total: int

    @classmethod
    def validated(cls, page: int, per_page: int, total: int) -> PageInfo:
        """Build with ``page`` clamped to the pages ``total`` fills."""
        info = cls(page=1, per_page=per_page, total=total)
        info.page = clamp(page, lo=1, hi=info.total_pages)
        return info

    @property
    def total_pages(self) -> int:
        return max(1, -(-self.total // self.per_page))  # ceiling division

    @property
    def has_prev(self) -> bool:
        return self.page > 1

    @property
    def has_next(self) -> bool:
        return self.page < self.total_pages

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.per_page

    @property
    def showing_start(self) -> int:
        return self.offset + 1 if self.total > 0 else 0

    @property
    def showing_end(self) -> int:
        return min(self.offset + self.per_page, self.total)


def get_templates(request: Request) -> Jinja2Templates:
    return dashboard_state(request.app).templates


def parse_structured(raw: str | None) -> dict[str, Any]:
    """Parse structured output JSON, returning empty dict on failure."""
    if not raw:
        return {}
    try:
        result = json.loads(raw)
        if isinstance(result, dict):
            return cast(dict[str, Any], result)
    except json.JSONDecodeError, TypeError:
        logger.debug("structured_output_parse_failed", raw_len=len(raw))
    return {}


@dataclass
class RenderedOutput:
    """Result of rendering a cycle's output.

    Running cycles stream live over SSE (``html`` empty, ``running_id`` set);
    completed cycles are rendered statically (``html`` populated, no id).
    """

    html: str
    running_id: str | None


# ── Position / account helpers ───────────────────────────────────────────────


async def enrich_for_markets(
    positions: list[Position],
    markets: frozenset[MarketType],
    *,
    clients: DashboardServices,
) -> list[Position]:
    """Enrich positions with live prices across *markets*, one request per market,
    the markets in parallel; errors propagate."""

    by_market: dict[MarketType, list[int]] = defaultdict(list)
    for i, p in enumerate(positions):
        if (market := classify_symbol(p.symbol)) in markets:
            by_market[market].append(i)
    priced = await asyncio.gather(
        *(
            enrich_positions_by_broker(
                mt,
                [positions[i] for i in idx],
                market_data=clients.market_data.get(mt),
                prediction_broker=clients.brokers.prediction,
            )
            for mt, idx in by_market.items()
        )
    )
    out = list(positions)
    for idx, group in zip(by_market.values(), priced, strict=True):
        for i, p in zip(idx, group, strict=True):
            out[i] = p
    return out


async def fetch_enriched_positions(
    store: TrackingStore,
    session_id: str,
    market: MarketType | frozenset[MarketType],
    *,
    clients: DashboardServices,
) -> list[Position]:
    """Fetch and enrich positions for a session."""
    positions = await store.virtual_book.get_positions(session_id)
    markets = market if isinstance(market, frozenset) else frozenset({market})
    return await enrich_for_markets(positions, markets, clients=clients)


async def fetch_enriched_position_rows(
    store: TrackingStore,
    session_id: str,
    market: MarketType | frozenset[MarketType],
    *,
    clients: DashboardServices,
) -> list[dict[str, Any]]:
    """Fetch, enrich, and format position rows for a session."""
    try:
        positions = await fetch_enriched_positions(
            store,
            session_id,
            market,
            clients=clients,
        )
        return [position_to_row(p) for p in positions]
    except Exception:
        logger.warning("session_positions_fetch_failed", exc_info=True)
        return []


async def load_strategy_if_present(strategy_name: str, settings: Settings) -> Strategy | None:
    """The session's strategy, or None when its YAML file, or one it extends, is gone,
    unreadable or refused by the schema — old sessions outlive their strategy files,
    and dashboard reads fall back to global defaults for them."""

    try:
        return await asyncio.to_thread(
            load_strategy, strategy_name, trading_mode=settings.trading_mode
        )
    except StrategyNotFoundError, StrategyFileError:
        return None


async def format_account_data(
    store: TrackingStore,
    session: Session,
    settings: Settings,
    *,
    clients: DashboardServices,
    positions: list[Position] | None = None,
) -> dict[str, Any]:
    """Build virtual account data for a session. Returns empty dict on failure.

    A stopped session is valued on the allocation it last recorded. When
    *positions* is provided, skips the position fetch+enrich step (useful when
    the caller already has enriched positions, e.g. from a shared fetch).
    """
    try:
        if positions is None:
            positions = await fetch_enriched_positions(
                store, session.id, session.market_types, clients=clients
            )

        realized_rows = (await store.get_realized_pnl_rows_bulk([session.id])).get(session.id, [])
        realized_pnl = sum(realized_rows, ZERO)

        allocation: Decimal | None = None
        max_exposure = settings.risk.max_exposure
        if strategy := await load_strategy_if_present(session.strategy_name, settings):
            if session.status is SessionStatus.STOPPED:
                strategy = await with_recorded_basis(store, strategy, session.id)
            allocation = strategy.capital_allocation
            max_exposure = effective_risk_limits(settings, strategy).max_exposure
        acct = build_strategy_account(
            session.strategy_name, positions, realized_pnl, allocation, max_exposure=max_exposure
        )
        # As the home row shows it, to the cent; unknown, not $0 unrealized, while a
        # position has no quote.
        total_pnl = session_live_pnl(realized_rows, positions)
        # The part of it held symbols keep from earlier trades, which no position table
        # lists as realized; said only beside a known P&L.
        open_realized = shown_realized(p.realized_pnl for p in positions)
        open_realized_pnl = _part(open_realized, of=None) if total_pnl is not None else None

        # When no virtual allocation, fall back to real broker account
        if acct.equity is None:
            # Dedup by broker — Alpaca covers STOCKS + CRYPTO; query each once.
            seen_brokers: set[int] = set()
            total_equity: Decimal | None = None
            total_buying_power: Decimal | None = None
            for mt in session.market_types:
                broker = clients.brokers.by_market.get(mt)
                if broker is None or id(broker) in seen_brokers:
                    continue
                seen_brokers.add(id(broker))
                try:
                    eq, bp, _cash = await broker.get_account_summary()
                except Exception:
                    logger.warning("broker_balance_fetch_failed", market=mt.value, exc_info=True)
                    continue
                if eq is not None:
                    total_equity = (total_equity or ZERO) + eq
                if bp is not None:
                    total_buying_power = (total_buying_power or ZERO) + bp
            if total_equity is not None:
                return {
                    "equity": fmt_decimal(total_equity),
                    "buying_power": (
                        fmt_decimal(total_buying_power) if total_buying_power is not None else "—"
                    ),
                    "total_pnl": fmt_pnl(total_pnl),
                    "total_pnl_pct": fmt_pnl_pct(_return_on(total_pnl, total_equity)),
                    "open_realized_pnl": open_realized_pnl,
                }

        return {
            "equity": (
                fmt_decimal(allocation + total_pnl)
                if allocation is not None and total_pnl is not None
                else "—"
            ),
            "buying_power": (
                fmt_decimal(acct.buying_power) if acct.buying_power is not None else "—"
            ),
            "total_pnl": fmt_pnl(total_pnl),
            "total_pnl_pct": fmt_pnl_pct(_return_on(total_pnl, acct.capital_allocation)),
            "open_realized_pnl": open_realized_pnl,
        }
    except Exception:
        logger.warning("account_fetch_failed", strategy_name=session.strategy_name, exc_info=True)
        return {}


def _return_on(pnl: Decimal | None, base: Decimal | None) -> Decimal | None:
    """*pnl* as a fraction of *base*: zero without a positive base, None while *pnl*
    is unknown."""
    if pnl is None:
        return None
    return pnl / base if base is not None and base > 0 else ZERO


# ── Cycle output rendering ──────────────────────────────────────────────────


async def render_run_log(store: TrackingStore, run_id: str, *, empty: str = "") -> str:
    """A run's event log as HTML, or *empty* when it logged nothing."""
    event_rows, _ = await store.get_event_blocks(run_id)
    return format_events(event_rows) if event_rows else empty


async def render_cycle_output(store: TrackingStore, cycle: Cycle) -> RenderedOutput:
    """Render cycle output — streamed live for running cycles, static for completed."""
    if cycle.status == CycleStatus.RUNNING:
        # Live cycles stream over SSE from scratch into an empty container, so
        # there's no static pre-render and no cursor handoff to keep in sync.
        return RenderedOutput(html="", running_id=cycle.id)
    return RenderedOutput(
        html=await render_run_log(store, cycle.id, empty="No output"), running_id=None
    )


def cycle_when(cycle: Cycle, now: datetime) -> dict[str, str]:
    """Template context for when a cycle started: a readable UTC time, its exact
    stamp for hover, and how long ago."""
    started = cycle.started_at
    year = f" {started.year}" if started.year != now.year else ""
    return {
        "started_label": f"{started:%a %b} {started.day}{year}, {started:%H:%M} UTC",
        "started_title": started.strftime(DATETIME_FMT),
        "started_ago": format_age(started, now),
    }


async def cycle_identity(store: TrackingStore, cycle: Cycle) -> dict[str, Any]:
    """Template context naming a cycle: its number and neighbors in the session, and
    the watcher check (or watcher) that woke it early."""
    context: dict[str, Any] = {
        "cycle_label": f"Cycle {cycle.id[:12]}",
        "cycle_num": None,
        "prev_cycle_id": None,
        "next_cycle_id": None,
        "wake_href": "",
    }
    if not cycle.session_id:
        return context
    num, (prev_id, next_id) = await asyncio.gather(
        store.get_cycle_number(cycle.session_id, cycle.id),
        store.get_adjacent_cycle_ids(cycle.session_id, cycle.started_at),
    )
    context |= {"cycle_num": num, "prev_cycle_id": prev_id, "next_cycle_id": next_id}
    if num is not None:
        context["cycle_label"] = f"Cycle #{num}"
    # A watcher armed by the previous cycle is what wakes this one early.
    if cycle.wake_reason and prev_id is not None:
        watcher = await store.get_cycle_watcher(prev_id)
        if watcher is not None and watcher["status"] == WatcherStatus.TRIGGERED:
            check_id = await store.get_firing_check_id(watcher["id"])
            context["wake_href"] = (
                f"/watcher-checks/{check_id}" if check_id else f"/watchers/{watcher['id']}"
            )
    return context


async def fetch_cycle_realized_pnl(store: TrackingStore, cycle: Cycle) -> Decimal:
    """Realized P&L of the session's round trips that closed in this cycle's window."""
    if not cycle.session_id:
        return ZERO
    journal, next_start = await asyncio.gather(
        load_trade_journal(store, cycle.session_id),
        store.get_next_cycle_start(cycle.session_id, cycle.started_at),
    )
    return cycle_realized_pnl(replay_trades(journal).round_trips, cycle.started_at, next_start)


# ── Shared position enrichment ───────────────────────────────────────────────


def priced_unrealized(positions: list[Position]) -> Decimal | None:
    """Summed unrealized P&L, or None while a position has no price: a failed or
    missing quote would otherwise count as zero."""
    if any(p.current_price is None for p in positions):
        return None
    return sum((p.unrealized_pnl or ZERO for p in positions), ZERO)


def shown_unrealized(positions: list[Position]) -> Decimal | None:
    """``priced_unrealized`` as the position rows show it: each to the cent, added up,
    so a total over sessions or positions comes out the same."""
    if priced_unrealized(positions) is None:
        return None
    return sum((cents(p.unrealized_pnl or ZERO) for p in positions), ZERO)


def shown_realized(rows: Iterable[Decimal]) -> Decimal:
    """Realized P&L as the position rows show it: each row to the cent, added up."""
    return sum(map(cents, rows), ZERO)


def session_live_pnl(realized: Iterable[Decimal], positions: list[Position]) -> Decimal | None:
    """A session's lifetime P&L at live prices, as every page shows it: each position
    row's realized P&L (*realized*) and each open position's unrealized, each to the
    cent, then added. None while a position has no quote."""
    unrealized = shown_unrealized(positions)
    return None if unrealized is None else shown_realized(realized) + unrealized


def _bulk_rows_to_positions(
    positions_bulk: dict[str, list[PositionRow]],
    session_ids: list[str],
) -> dict[str, list[Position]]:
    """Convert bulk PositionRow dicts → Position lists per session."""
    return {sid: [row_to_position(r) for r in positions_bulk.get(sid, [])] for sid in session_ids}


async def _enrich_session_positions(
    session_positions: dict[str, list[Position]],
    session_map: dict[str, Session],
    clients: DashboardServices,
) -> dict[str, list[Position]]:
    """Price every session's positions in one pass, however many sessions hold them.
    When pricing fails, every position comes back unpriced, as a missing quote leaves
    one: its P&L unknown, its exposure its cost basis."""
    sids = [sid for sid in session_positions if session_positions[sid] and sid in session_map]
    markets = frozenset().union(*(session_map[sid].market_types for sid in sids))
    try:
        priced = await enrich_for_markets(
            [p for sid in sids for p in session_positions[sid]], markets, clients=clients
        )
    except Exception:
        logger.warning("position_pricing_failed", sessions=len(sids), exc_info=True)
        return {sid: session_positions[sid] for sid in sids}
    rest = iter(priced)
    return {sid: list(islice(rest, len(session_positions[sid]))) for sid in sids}


# ── Session rows ─────────────────────────────────────────────────────────────


@dataclass
class LiveSessionMetrics:
    """Live, current-price metrics per session, computed from enriched positions."""

    pnl: dict[str, Decimal]  # session_id -> realized + unrealized
    exposure: dict[str, Decimal]  # session_id -> Σ notional exposure
    # session_id -> positions with no quote, in its exposure at cost basis
    at_cost: dict[str, int] = field(default_factory=dict)


async def fetch_live_metrics_batch(
    store: TrackingStore,
    sessions: list[Session],
    clients: DashboardServices,
) -> LiveSessionMetrics:
    """Fetch live P&L and exposure for multiple sessions using current market prices.

    Exposure sums each open position's absolute market value, or its cost basis while
    it has no quote (counted in ``at_cost``). On failure returns empty dicts so callers
    can fall back to snapshot-based P&L.
    """
    if not sessions:
        return LiveSessionMetrics({}, {})
    try:
        session_ids = [s.id for s in sessions]
        positions_bulk, realized_rows = await asyncio.gather(
            store.get_positions_bulk(session_ids),
            store.get_realized_pnl_rows_bulk(session_ids),
        )

        session_positions = _bulk_rows_to_positions(positions_bulk, session_ids)
        session_map = {s.id: s for s in sessions}
        enriched = await _enrich_session_positions(session_positions, session_map, clients)

        pnl: dict[str, Decimal] = {}
        exposure: dict[str, Decimal] = {}
        at_cost: dict[str, int] = {}
        # Rounded to the cent at the position row and then added, so a session's
        # figures and Portfolio's position totals agree.
        for sid, positions in enriched.items():
            exposure[sid] = sum((cents(p.exposure) for p in positions), ZERO)
            if unpriced := sum(p.no_quote for p in positions):
                at_cost[sid] = unpriced
            # An unpriced book keeps its snapshot P&L instead.
            if (live := session_live_pnl(realized_rows.get(sid, []), positions)) is not None:
                pnl[sid] = live

        # Sessions with no positions — P&L is just realized, exposure is zero
        for sid in session_ids:
            if sid not in pnl and not session_positions.get(sid):
                rows = realized_rows.get(sid, [])
                if sum(rows, ZERO) != ZERO:
                    pnl[sid] = shown_realized(rows)

        return LiveSessionMetrics(pnl, exposure, at_cost)
    except Exception:
        logger.warning("live_metrics_batch_failed", exc_info=True)
        return LiveSessionMetrics({}, {})


@dataclass(frozen=True, slots=True)
class SessionFigures:
    """A session's figures as its home row shows them: Total and Today P&L to the
    cent (``session_pnl_shown``), equity, exposure and positions held. The summary
    tiles add these up, so they equal the rows by construction."""

    total_pnl: Decimal
    today_pnl: Decimal
    equity: Decimal | None
    exposure: Decimal | None
    at_cost: int
    positions: int
    latest: PortfolioSnapshot | None


@dataclass(frozen=True, slots=True)
class HomeFigures:
    """Each session's figures, as of today's market-date boundary (*anchor*)."""

    anchor: datetime
    sessions: dict[str, SessionFigures]


async def home_figures(
    store: TrackingStore, sessions: list[Session], metrics: LiveSessionMetrics
) -> HomeFigures:
    """*sessions*' figures, on the live basis *metrics* gives where it priced them."""
    ids = [s.id for s in sessions]
    anchor = trading_day_anchor(datetime.now(UTC))
    latest, day_open, positions = await asyncio.gather(
        store.get_latest_portfolio_snapshots_bulk(ids),
        store.get_baseline_pnl(ids, anchor),
        store.get_position_counts_by_session(ids),
    )
    figures = {}
    for s in sessions:
        live = metrics.pnl.get(s.id)
        total, today = session_pnl_shown(latest.get(s.id), live, day_open.get(s.id))
        figures[s.id] = SessionFigures(
            total_pnl=total,
            today_pnl=today,
            equity=session_equity(latest.get(s.id), live),
            exposure=metrics.exposure.get(s.id),
            at_cost=metrics.at_cost.get(s.id, 0),
            positions=positions.get(s.id, 0),
            latest=latest.get(s.id),
        )
    return HomeFigures(anchor, figures)


async def build_session_rows(
    store: TrackingStore,
    sessions: list[Session],
    figures: HomeFigures,
    *,
    resume_confirms: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build template-friendly session row dicts, their figures from *figures*.

    ``resume_confirms`` is what a session's Resume asks first, by session id.
    """
    # Bulk fetch all supplementary data concurrently
    session_ids = [s.id for s in sessions]
    (
        order_counts,
        pending_counts,
        last_cycle_info,
    ) = await asyncio.gather(
        store.get_order_counts_by_session(session_ids),
        store.get_pending_order_counts_by_session(session_ids),
        store.get_last_cycle_info(session_ids),
    )
    stopped = [s.id for s in sessions if s.status is SessionStatus.STOPPED]
    live = [s.id for s in sessions if s.status is not SessionStatus.STOPPED]
    watched_sessions, order_recency, last_events, reports = await asyncio.gather(
        store.has_active_watcher_by_session(session_ids),
        store.get_order_recency_bulk(session_ids),
        store.get_latest_lifecycle_events(stopped),
        store.get_last_reports(live),
    )

    rows = []
    now = datetime.now(UTC)
    labels = session_labels(sessions)
    for s in sessions:
        shown = figures.sessions[s.id]

        last_cycle_time = None
        last_cycle_failed = False
        if s.id in last_cycle_info:
            last_cycle_time, last_status = last_cycle_info[s.id]
            # A stopped session's old failure isn't a live problem to flag
            last_cycle_failed = (
                last_status is CycleStatus.FAILED and s.status != SessionStatus.STOPPED
            )
        if last_cycle_time and s.cycle_count:
            ago = fmt_duration(last_cycle_time, None, compact=True)
            last_cycle_str = f"{ago} ago (#{s.cycle_count})"
        elif s.cycle_count:
            last_cycle_str = f"running (#{s.cycle_count})"
        else:
            last_cycle_str = "—"

        watching = s.id in watched_sessions
        if s.status == SessionStatus.SLEEPING and s.next_wake_at:
            if s.next_wake_at <= now:
                next_wake = "now"
            else:
                next_wake = f"in {fmt_duration(now, s.next_wake_at, compact=True)}"
            if watching:
                next_wake += " (watching)"
        else:
            next_wake = "—"

        recency, idle_since = order_recency.get(s.id, (CycleBreakdown(), None))
        idle_detail = ""
        if s.status != SessionStatus.STOPPED:
            idle_detail = _idle_badge_detail(recency, idle_since, shown.latest, now)

        rows.append(
            {
                "id": s.id,
                "strategy": labels[s.id],
                "status_note": session_status_note(s, last_events.get(s.id), now),
                "status_raw": s.status.value,
                "equity": fmt_decimal(shown.equity) if shown.equity is not None else "—",
                "exposure": fmt_decimal(shown.exposure) if shown.exposure is not None else "—",
                "exposure_at_cost": shown.at_cost,
                "pnl": fmt_pnl(shown.total_pnl),
                "today_pnl": fmt_pnl(shown.today_pnl),
                "orders": _fmt_order_count(order_counts.get(s.id, 0), pending_counts.get(s.id, 0)),
                "positions": shown.positions,
                "open_orders": pending_counts.get(s.id, 0),
                "last_cycle": last_cycle_str,
                "last_cycle_failed": last_cycle_failed,
                "next_wake": next_wake,
                "idle_detail": idle_detail,
                "headline": _report_headline(reports.get(s.id), now),
                "resume_confirm": (resume_confirms or {}).get(s.id),
            }
        )
    return rows


def split_sessions(
    sessions: list[Session], page: int, per_page: int
) -> tuple[list[Session], list[Session], PageInfo]:
    """*sessions*, in table order, as the sessions table groups them: every live one,
    and page *page* of the stopped ones, with that group's pagination."""
    live = [s for s in sessions if s.status is not SessionStatus.STOPPED]
    stopped = [s for s in sessions if s.status is SessionStatus.STOPPED]
    page_info = PageInfo.validated(page, per_page, len(stopped))
    return live, stopped[page_info.offset : page_info.offset + page_info.per_page], page_info


def _report_headline(report: LastReport | None, now: datetime) -> dict[str, str] | None:
    """A teaser of the session's newest report, linking to its cycle."""
    summary = " ".join(cycle_summary(report.structured_output).split()) if report else ""
    if report is None or not summary:
        return None
    return {
        "cycle_id": report.cycle_id,
        "text": truncate(summary, _HEADLINE_CHARS),
        "title": f"Last report, {format_age(report.ended_at, now)}" if report.ended_at else "",
    }


def session_pnl_shown(
    latest: PortfolioSnapshot | None, live_pnl: Decimal | None, day_open: Decimal | None
) -> tuple[Decimal, Decimal]:
    """A session's Total and Today P&L as its row shows them: its cumulative P&L
    (``session_total_pnl``, zero at its birth) to the cent, and that less its
    cumulative at today's open, *day_open* (zero for a session born today), to the
    cent. Its calendar's days, rounded the same way, add up to both."""
    total = cents(session_total_pnl(latest, live_pnl))
    return total, total - cents(day_open if day_open is not None else ZERO)


def trade_prediction(sessions: Iterable[Session]) -> bool:
    """Whether any of *sessions* trades prediction markets."""
    return any(MarketType.PREDICTION in s.market_types for s in sessions)


async def list_summary_sessions(store: TrackingStore) -> list[Session]:
    """Every session, in the table's order: what the home summary tiles total."""
    return await store.list_sessions(limit=None)


async def build_summary(
    store: TrackingStore, sessions: list[Session], figures: HomeFigures
) -> dict[str, Any]:
    """Build summary bar data: *sessions*' rows (*figures*) added up as they show.

    Total P&L sums every row's P&L, stopped sessions' included, and Today P&L every
    row's day; ``stopped_total_pnl`` and ``stopped_today_pnl`` name the stopped part,
    None when it is zero or the whole. Total Equity sums the active rows' equity,
    unknown while one of them has none or no session is active; ``stopped_equity``
    sums the stopped rows' that hold positions and show an equity, None when none
    does. A zero total exposure hides the figure.
    """
    order_counts = await store.get_order_counts_by_session(
        [s.id for s in sessions], since=figures.anchor
    )
    rows = [figures.sessions[s.id] for s in sessions]
    active = [figures.sessions[s.id] for s in sessions if s.status is not SessionStatus.STOPPED]
    stopped = [figures.sessions[s.id] for s in sessions if s.status is SessionStatus.STOPPED]
    total_pnl = sum((f.total_pnl for f in rows), ZERO)
    today_pnl = sum((f.today_pnl for f in rows), ZERO)
    # A stopped holder with no equity shows "—", which no one can add: leave it out.
    holding = [f.equity for f in stopped if f.positions and f.equity is not None]
    open_positions = sum(f.positions for f in rows)
    stopped_held = sum(f.positions for f in stopped)
    total_exposure = sum((cents(f.exposure) for f in rows if f.exposure is not None), ZERO)
    stopped_exposure = sum((cents(f.exposure) for f in stopped if f.exposure is not None), ZERO)

    return {
        "total_pnl": fmt_pnl(total_pnl),
        "stopped_total_pnl": _part(sum((f.total_pnl for f in stopped), ZERO), of=total_pnl),
        "total_equity": _total([f.equity for f in active]),
        "stopped_equity": _total(holding) if holding else None,
        "today_pnl": fmt_pnl(today_pnl),
        "stopped_today_pnl": _part(sum((f.today_pnl for f in stopped), ZERO), of=today_pnl),
        "today_orders": sum(order_counts.values()),
        "open_positions": open_positions,
        "total_exposure": fmt_decimal(total_exposure) if total_exposure else None,
        "exposure_at_cost": sum(f.at_cost for f in rows),
        # The part of open_positions and total_exposure stopped sessions hold.
        "stopped_positions": (
            {"count": stopped_held, "exposure": fmt_decimal(stopped_exposure)}
            if stopped_held and stopped_held != open_positions
            else None
        ),
    }


def _part(part: Decimal, *, of: Decimal | None) -> dict[str, str] | None:
    """An "incl." line's figure, None when *part* is zero. A line that splits a tile
    (*of*, its total) hides too when the part is the whole, which says nothing more;
    one that explains where the figure sits (*of* None) shows even then."""
    return fmt_pnl(part) if part and (of is None or part != of) else None


def _total(figures: Sequence[Decimal | None]) -> str:
    """*figures* added up as their rows show them, to the cent, or "—" when there are
    none or one is unknown."""
    known = [cents(f) for f in figures if f is not None]
    return fmt_decimal(sum(known, ZERO)) if known and len(known) == len(figures) else "—"


# ── Portfolio data ───────────────────────────────────────────────────────────


@dataclass
class PortfolioData:
    """Portfolio page data."""

    position_rows: list[dict[str, Any]]
    total_unrealized_pnl: Decimal | None
    total_exposure: Decimal
    exposure_at_cost: int  # open positions with no quote, in total_exposure at cost basis
    closed_position_rows: list[dict[str, Any]]
    total_realized_pnl: Decimal
    # The part of total_realized_pnl on rows still open, which the closed table omits
    open_realized_pnl: Decimal
    shows_prediction: bool


async def fetch_portfolio_data(
    store: TrackingStore,
    *,
    clients: DashboardServices,
) -> PortfolioData:
    """Fetch all open and closed positions across sessions with live price enrichment."""

    session_ids, all_closed = await asyncio.gather(
        store.get_sessions_with_open_positions(),
        store.get_all_closed_positions(),
    )

    # Label over every session on the page so the open and closed tables agree.
    sid_list = list(session_ids)
    sessions_raw = await store.get_sessions_bulk(
        list(session_ids | {r["session_id"] for r in all_closed})
    )
    session_map = {s.id: s for s in sessions_raw}
    labels = session_labels(sessions_raw)
    all_rows: list[dict[str, Any]] = []
    open_positions: list[Position] = []

    if sid_list:
        positions_bulk = await store.get_positions_bulk(sid_list)
        session_positions = _bulk_rows_to_positions(positions_bulk, sid_list)

        enriched_by_sid = await _enrich_session_positions(session_positions, session_map, clients)

        for sid, enriched in enriched_by_sid.items():
            strategy = labels.get(sid, "—")
            all_rows.extend(portfolio_position_to_row(p, strategy, sid) for p in enriched)
            open_positions.extend(enriched)
        # The table's first two columns: the sessions come from a set, so a restart
        # would otherwise reorder it.
        all_rows.sort(key=lambda row: (row["strategy"], row["symbol"]))

    closed_rows = [
        portfolio_closed_position_to_row(r, labels.get(r["session_id"], "—"), r["session_id"])
        for r in all_closed
    ]
    closed_realized = shown_realized(r["realized_pnl"] for r in all_closed)
    open_realized = shown_realized(p.realized_pnl for p in open_positions)

    return PortfolioData(
        position_rows=all_rows,
        # Each tile adds its column's rows as they show, to the cent.
        total_unrealized_pnl=shown_unrealized(open_positions),
        total_exposure=sum((cents(p.exposure) for p in open_positions), ZERO),
        exposure_at_cost=sum(p.no_quote for p in open_positions),
        closed_position_rows=closed_rows,
        # Every row with realized P&L is a closed row or an open one: the closed table
        # plus the realized P&L a held symbol keeps from its earlier trades.
        total_realized_pnl=closed_realized + open_realized,
        open_realized_pnl=open_realized,
        shows_prediction=trade_prediction(sessions_raw),
    )


def portfolio_context(data: PortfolioData) -> dict[str, Any]:
    """The portfolio template's positions and summary tiles."""
    return {
        "position_rows": data.position_rows,
        "total_unrealized_pnl": fmt_pnl(data.total_unrealized_pnl),
        "total_exposure": fmt_decimal(data.total_exposure),
        "exposure_at_cost": data.exposure_at_cost,
        "closed_position_rows": data.closed_position_rows,
        "total_realized_pnl": fmt_pnl(data.total_realized_pnl),
        "open_realized_pnl": _part(data.open_realized_pnl, of=None),
        "shows_prediction": data.shows_prediction,
    }


# ── Activity data ───────────────────────────────────────────────────────────


# ── Tool usage data ──────────────────────────────────────────────────────────


async def build_cycle_context_map(
    store: TrackingStore, cycle_ids: list[str]
) -> dict[str, tuple[str, str]]:
    """Build cycle_id → (strategy_name, session_id) mapping for tool call attribution."""
    unique_ids = list(set(cycle_ids))
    if not unique_ids:
        return {}
    cycles = await store.get_cycles_bulk(unique_ids)
    return {c.id: (c.strategy_name or "—", c.session_id) for c in cycles}


# ── Risk data ────────────────────────────────────────────────────────────────


def _parse_risk_limits(config_snapshot: dict[str, object]) -> RiskLimits:
    """Parse RiskLimits from a cycle's config_snapshot, falling back to empty."""
    raw = config_snapshot.get("risk_limits")
    if isinstance(raw, dict):
        return RiskLimits(**raw)
    return RiskLimits()


def _parse_pct_sources(config_snapshot: dict[str, object]) -> dict[str, Decimal]:
    """Parse pct-source map from a cycle's config_snapshot.

    Returns ``{abs_field: pct_value}`` for limits resolved from percentages,
    or an empty dict (older cycles without the key, or no pct limits).
    """
    raw = config_snapshot.get("risk_limits_pct_sources")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Decimal] = {}
    for k, v in raw.items():
        if isinstance(k, str) and v is not None:
            try:
                out[k] = Decimal(str(v))
            except TypeError, ValueError, ArithmeticError:
                continue
    return out


async def next_cycle_limits(
    store: TrackingStore, session: Session, settings: Settings, brokers: SessionBrokers
) -> tuple[RiskLimits, dict[str, Decimal]] | None:
    """The limits *session*'s next cycle runs under, and the percentage behind each,
    resolved as a cycle resolves them (``cycle_risk_limits`` on its strategy file and
    its virtual account). None when its strategy can't be loaded or its percentage
    limits can't be resolved, which would fail that cycle too."""
    from printer.core.cycle import cycle_risk_limits
    from printer.core.cycle_inputs import build_virtual_account
    from printer.dashboard.routes._setup import loadable_strategy

    strategy = await loadable_strategy(session.strategy_name, settings)
    if strategy is None:
        return None
    effective = effective_risk_limits(settings, strategy)
    _, account = await build_virtual_account(
        store,
        session.id,
        strategy,
        session_brokers=brokers.for_markets(strategy.market_types),
        max_exposure=effective.max_exposure,
    )
    try:
        return cycle_risk_limits(effective, strategy, account)
    except ValueError:
        return None


async def prepare_risk_data(
    store: TrackingStore,
    session_id: str,
    cycles: list[Cycle],
    positions: list[Position],
    *,
    next_cycle: tuple[RiskLimits, dict[str, Decimal]] | None,
    restricted_symbols: list[str],
) -> dict[str, Any]:
    """Prepare all risk tab template data: the limits the next cycle enforces
    (*next_cycle*), else the ones the last cycle recorded."""
    limits = RiskLimits()
    pct_sources: dict[str, Decimal] = {}
    if next_cycle is not None:
        limits, pct_sources = next_cycle
    elif cycles:
        snapshot = cycles[-1].config_snapshot
        limits = _parse_risk_limits(snapshot)
        pct_sources = _parse_pct_sources(snapshot)

    realized_pnl_val, current_drawdown = await asyncio.gather(
        store.virtual_book.get_total_realized_pnl(session_id),
        store.get_current_drawdown(session_id),
    )

    return {
        "risk_utilization": build_risk_utilization(
            limits, positions, realized_pnl_val, current_drawdown
        ),
        "risk_limits_table": build_risk_limits_table(
            limits, pct_sources, restricted_symbols=restricted_symbols
        ),
        "max_loss_breached": limits.max_loss_breached(realized_pnl_val),
        "max_drawdown_breached": limits.max_drawdown_breached(current_drawdown),
    }


# ── Session detail data fetching ──────────────────────────────────────────────


@dataclass
class CyclesPage:
    """One page of formatted cycle rows plus pagination info."""

    cycle_rows: list[dict[str, Any]]
    page_info: PageInfo
    cycles: list[Cycle]


async def fetch_cycles_page(
    store: TrackingStore,
    session_id: str,
    *,
    page: int = 1,
    per_page: int = DEFAULT_PAGE_SIZE,
) -> CyclesPage:
    """Fetch one page of cycles (oldest-first) and build its table rows."""
    total = await store.count_cycles(session_id=session_id)
    page_info = PageInfo.validated(page, per_page, total)
    cycles = await store.list_cycles(
        limit=page_info.per_page, offset=page_info.offset, session_id=session_id
    )
    cycles.sort(key=lambda c: c.started_at)

    # Seed the first row's PnL delta from the chronologically preceding cycle.
    # list_cycles returns DESC, so the older neighbor is at offset + len(cycles).
    preceding_id: str | None = None
    preceding_offset = page_info.offset + len(cycles)
    if preceding_offset < total:
        preceding = await store.list_cycles(limit=1, offset=preceding_offset, session_id=session_id)
        if preceding:
            preceding_id = preceding[0].id

    cycle_ids = [c.id for c in cycles]
    snapshot_ids = [*cycle_ids, preceding_id] if preceding_id else cycle_ids
    page_orders, snapshots_by_cycle, tool_call_counts = await asyncio.gather(
        store.get_session_orders(session_id, cycle_ids=cycle_ids),
        store.get_portfolio_snapshots_by_cycles(snapshot_ids),
        store.count_tool_calls_by_cycles(cycle_ids, role=AgentRole.AGENT),
    )

    prev_total_pnl: Decimal | None = None
    if preceding_id:
        prev_snaps = snapshots_by_cycle.get(preceding_id, [])
        if prev_snaps:
            prev_total_pnl = prev_snaps[0].total_pnl
    orders_by_cycle = group_orders_by_cycle(page_orders)
    cycle_rows = build_cycle_rows(
        cycles,
        orders_by_cycle,
        snapshots_by_cycle,
        tool_call_counts,
        num_offset=max(total - page_info.offset - len(cycles), 0),
        prev_total_pnl=prev_total_pnl,
    )
    return CyclesPage(cycle_rows=cycle_rows, page_info=page_info, cycles=cycles)


@dataclass
class SessionTabCounts:
    """Cheap per-tab totals backing the session page's tab labels."""

    notes: int
    operator_messages: int
    feedback: int
    dreams: int
    memory_history: int
    closed_positions: int


async def fetch_session_tab_counts(store: TrackingStore, session_id: str) -> SessionTabCounts:
    """Count-only queries for the lazy tabs' labels."""
    (
        notes,
        operator_messages,
        feedback,
        dreams,
        memory_history,
        closed_positions,
    ) = await asyncio.gather(
        store.count_notes(session_id),
        store.count_operator_messages(session_id),
        store.count_feedback(session_id),
        store.count_session_dreams(session_id),
        store.count_running_memory_history(session_id),
        store.count_closed_positions(session_id),
    )
    return SessionTabCounts(
        notes=notes,
        operator_messages=operator_messages,
        feedback=feedback,
        dreams=dreams,
        memory_history=memory_history,
        closed_positions=closed_positions,
    )


# ── MCP tool helpers ─────────────────────────────────────────────────────────


async def list_all_tools(server: FastMCP | None) -> list[dict[str, Any]]:
    """The tool schemas *server* registers."""
    if server is None:
        return []
    tools: list[dict[str, Any]] = []
    for t in await server.list_tools():
        d = t.to_mcp_tool().model_dump(by_alias=True, exclude_none=True)
        if t.tags:
            d["tags"] = sorted(t.tags)
        tools.append(d)
    return tools
