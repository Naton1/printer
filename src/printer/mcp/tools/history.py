"""Session performance and history tools — metrics, round trips, snapshots, cycles."""

import asyncio
from typing import Annotated, Literal

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.mcp.auth import CORE_TAG, LOCAL_READ, tool_spec
from printer.mcp.responses import (
    PAGE_BUDGET_CHARS,
    CycleEntry,
    CycleHistory,
    CycleOrderSummary,
    ExitType,
    HistoryMatch,
    HistorySearchResults,
    OmittedCycle,
    RoundTripPage,
    RoundTripSummary,
    SessionMetrics,
    SnapshotEntry,
    SnapshotList,
    take_within_budget,
)
from printer.mcp.state import BaseServerState, get_state
from printer.support.utils import ZERO, percent, pnl_pct, symbols_list
from printer.tracking._search import fts_match_query
from printer.tracking.metrics import (
    RoundTrip,
    compute_alpha,
    compute_portfolio_metrics,
    expectancy,
    profit_factor,
    win_rate,
)
from printer.tracking.models import HistorySource, OrderLog
from printer.tracking.store import MAX_SNAPSHOTS_PER_SESSION, TrackingStore


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_session_metrics(ctx: Context) -> SessionMetrics:
    """Get your performance metrics for this session.

    Returns session-cumulative total P&L, win rate, profit factor, expectancy,
    order count, and return vs the session's benchmark (alpha) over the labeled
    window. Use this to evaluate your performance and adjust approach.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot compute metrics")
    snapshots, baseline, journal = await asyncio.gather(
        state.tracker.get_portfolio_snapshots(
            session_id=state.session_id, limit=MAX_SNAPSHOTS_PER_SESSION
        ),
        state.tracker.get_first_portfolio_snapshot(state.session_id),
        load_trade_journal(state.tracker, state.session_id),
    )
    if not snapshots and not journal.orders:
        raise ToolError("No data in this session yet")
    # Baseline anchors total_pnl to session start (the windowed fetch drops it
    # past the row cap); alpha stays windowed and labels its window start.
    metrics = compute_portfolio_metrics(snapshots, baseline=baseline)
    alpha = compute_alpha(snapshots)

    rts = replay_trades(journal).round_trips
    wins = win_rate(rts)
    return SessionMetrics(
        total_pnl=metrics.total_pnl,
        return_pct=percent(metrics.total_return),
        order_count=len(journal.orders),
        win_rate_pct=percent(wins) if wins is not None else None,
        profit_factor=profit_factor(rts) if rts else None,
        expectancy=expectancy(rts) if rts else None,
        benchmark_symbol=alpha.benchmark_symbol if alpha else None,
        benchmark_return_pct=percent(alpha.benchmark_return) if alpha else None,
        alpha_pct=percent(alpha.alpha) if alpha else None,
        alpha_window_start=alpha.window_start.date().isoformat() if alpha else None,
    )


SYMBOL_FILTER_DESCRIPTION = (
    "Filter to this symbol (e.g. 'AAPL', or 'KXBTC-26MAR:yes' for one contract book), "
    "or several comma-separated; a bare prediction ticker covers both books, a series "
    "or event ticker its markets"
)


async def fetch_round_trips(
    tracker: TrackingStore, session_id: str, symbols: list[str]
) -> tuple[list[tuple[RoundTrip, ExitType]], list[OrderLog]]:
    """Replay the session's round trips, each tagged with how it closed, plus its orders."""
    journal = await load_trade_journal(tracker, session_id, symbols=symbols)
    tagged = [
        (rt, ExitType.SETTLEMENT if rt.settled else ExitType.TRADE)
        for rt in replay_trades(journal).round_trips
    ]
    return tagged, journal.orders


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_trade_history(
    symbol: Annotated[
        str | None,
        Field(description=SYMBOL_FILTER_DESCRIPTION),
    ] = None,
    limit: Annotated[int, Field(description="Max round trips to return", ge=1, le=100)] = 20,
    offset: Annotated[int, Field(description="Number of round trips to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> RoundTripPage:
    """Get your completed round-trip trades with per-trade P&L.

    A round trip is a matched entry/exit pair (e.g. buy then sell, or buy
    then market settlement). Shows which trades won or lost, at what prices,
    and by how much. Use this to evaluate which symbols and entries worked best.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot get trade history")
    merged, _orders = await fetch_round_trips(state.tracker, state.session_id, symbols_list(symbol))
    merged.sort(key=lambda pair: pair[0].closed_at, reverse=True)  # most recent first

    total = len(merged)
    total_pnl = sum((rt.pnl for rt, _ in merged), ZERO)
    page = merged[offset : offset + limit]

    summaries = [
        RoundTripSummary(
            symbol=rt.symbol,
            qty=rt.qty,
            entry_price=rt.entry_price,
            exit_price=rt.exit_price,
            pnl=rt.pnl,
            pnl_pct=pnl_pct(rt.pnl, rt.qty, rt.entry_price),
            exit_type=exit_type,
        )
        for rt, exit_type in page
    ]

    return RoundTripPage(
        round_trips=summaries,
        total=total,
        offset=offset,
        has_more=offset + limit < total,
        total_pnl=total_pnl,
    )


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_portfolio_history(
    limit: Annotated[
        int,
        Field(
            description="Maximum number of snapshots to return (newest first)",
            ge=1,
            le=2000,
        ),
    ] = 50,
    offset: Annotated[
        int, Field(description="Number of newer snapshots to skip for pagination", ge=0)
    ] = 0,
    ctx: Context | None = None,
) -> SnapshotList:
    """Get your portfolio equity curve from historical snapshots.

    Returns snapshots of equity, buying power, cash, and cumulative P&L for
    this session, newest first. Use this to see your performance trajectory
    over time. Responses are size-bounded: a page can hold fewer than `limit`;
    when has_more=true, continue from offset + len(snapshots).
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot get portfolio history")
    # One row past the page shows whether older snapshots remain.
    rows = await state.tracker.get_portfolio_snapshots(
        session_id=state.session_id, limit=limit + 1, offset=offset
    )
    snapshots, _ = take_within_budget(
        (
            SnapshotEntry(
                timestamp=s.timestamp,
                equity=s.equity,
                buying_power=s.buying_power,
                cash=s.cash,
                total_pnl=s.total_pnl,
            )
            for s in rows[:limit]
        ),
        PAGE_BUDGET_CHARS,
    )
    return SnapshotList(snapshots=snapshots, offset=offset, has_more=len(snapshots) < len(rows))


# Tighter than PAGE_BUDGET_CHARS: search is iterative, so refining the query
# has to stay workable inside harness tool-result caps.
_SEARCH_BUDGET_CHARS = 20_000


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def search_history(
    query: Annotated[
        str,
        Field(
            description="Search terms, e.g. 'NVDA thesis stop'. Terms are AND-matched "
            "with stemming; no operators needed.",
            min_length=1,
            max_length=500,
        ),
    ],
    limit: Annotated[int, Field(description="Max matches per source", ge=1, le=10)] = 3,
    ctx: Context | None = None,
) -> HistorySearchResults:
    """Search your session's full history: notes (current and archived
    versions), past cycle reports, running memory revisions, and past
    review findings.

    Use to recall an earlier thesis, what happened with a symbol, or a
    lesson already learned before re-deriving it. Returns dated snippets
    (matched terms marked >>like this<<), newest first, each tagged with
    its source and cycle number where known. Near-identical versions of
    the same note or memory collapse into one match carrying match_count
    and the date range they span. Matches are past observations — what you
    saw or believed at that date, not current state — so weigh them
    against today's conditions. total_matches counts everything that
    matched; has_more means more matched than is shown — raise limit or
    narrow the query. Multi-term queries need every term; when nothing
    contains them all, results broaden to any-term matches and match_mode
    reports "any_term". For full text, follow up with get_note or
    get_cycle_history.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot search history")
    match = fts_match_query(query)
    if match is None:
        raise ToolError("No searchable terms in query — use plain words or symbols.")
    match_mode: Literal["all_terms", "any_term"] = "all_terms"
    result = await state.tracker.search_history(state.session_id, match, limit_per_source=limit)
    if not result["hits"]:
        broadened = fts_match_query(query, any_term=True)
        if broadened is not None and broadened != match:
            match_mode = "any_term"
            result = await state.tracker.search_history(
                state.session_id, broadened, limit_per_source=limit
            )
    entries = [
        HistoryMatch(
            source=hit["source"],
            date=hit["created_at"],
            snippet=hit["snippet"],
            note_key=(
                hit["ref"]
                if hit["source"] in (HistorySource.NOTE, HistorySource.NOTE_HISTORY)
                else None
            ),
            cycle_number=hit["cycle_number"],
            match_count=hit["match_count"],
            earliest_match=hit["earliest_match"],
        )
        for hit in result["hits"]
    ]
    matches, _ = take_within_budget(entries, _SEARCH_BUDGET_CHARS)
    total = sum(result["total_by_source"].values())
    shown = sum(m.match_count for m in matches)
    return HistorySearchResults(
        matches=matches, total_matches=total, has_more=shown < total, match_mode=match_mode
    )


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_cycle_history(
    limit: Annotated[int, Field(description="Number of cycles to return", ge=1, le=20)] = 5,
    offset: Annotated[
        int, Field(description="Number of recent cycles to skip for pagination", ge=0)
    ] = 0,
    ctx: Context | None = None,
) -> CycleHistory:
    """Get your recent cycle history — summaries, plans, and orders.

    Use this to review what you did in previous cycles, check your
    decision history, or understand how your strategy has evolved.

    Returns finished cycles, newest first; a failed one has no report. Cycle
    numbers absent from that list appear in `omitted` with their status —
    cycles that never finished, such as rate-limit aborts or the one running
    now. Nothing is missing from the record. Responses are size-bounded:
    truncated=true means the page was cut below `limit` — continue from
    offset + len(cycles).
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot get cycle history")
    history, omitted = await state.tracker.get_cycle_history(
        state.session_id,
        limit=limit,
        offset=max(0, offset),
    )
    cycles = [
        CycleEntry(
            cycle_number=h["cycle_number"],
            started_at=h["started_at"],
            ended_at=h["ended_at"],
            status=h["status"],
            summary=h["summary"],
            next_cycle_plan=h["next_cycle_plan"],
            orders=[CycleOrderSummary.from_order(o) for o in h["orders"]],
        )
        for h in history
    ]
    cycles, truncated = take_within_budget(cycles, PAGE_BUDGET_CHARS)
    if truncated:
        # The page from offset + len(cycles) owns the omitted cycles below the cut.
        omitted = [o for o in omitted if o["cycle_number"] > cycles[-1].cycle_number]
    return CycleHistory(
        cycles=cycles,
        omitted=[OmittedCycle(**o) for o in omitted],
        truncated=truncated,
    )
