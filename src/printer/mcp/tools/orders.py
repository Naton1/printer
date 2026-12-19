"""Shared order management and portfolio tools."""

import asyncio
from typing import Annotated, Any

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.mcp.auth import CANCEL, CORE_TAG, LOCAL_READ, MARKET_READ, tool_spec
from printer.mcp.responses import (
    PAGE_BUDGET_CHARS,
    CancelAllStatus,
    CancelStatus,
    FillEventSummary,
    FillsPage,
    LinkedOrderStatus,
    OrdersPage,
    OrderSummary,
    PortfolioSummary,
    PositionList,
    take_within_budget,
)
from printer.mcp.state import (
    BaseServerState,
    check_writable,
    get_all_states,
    get_state,
    require_session,
)
from printer.mcp.tools.history import SYMBOL_FILTER_DESCRIPTION
from printer.mcp.tools.market.execution import (
    CancelOutcome,
    build_account_from_vbook,
    cancel_and_record,
    record_broker_readback,
    refresh_linked_orders,
    require_session_order,
    split_mleg_legs,
)
from printer.support.utils import dec_str, error_text, symbols_list
from printer.tracking._orders import MIN_ORDER_ID_PREFIX
from printer.tracking.models import OrderLog
from printer.trading.models import (
    FILLED_ORDER_STATUSES,
    FINAL_ORDER_STATUSES,
    TERMINAL_ORDER_STATUSES,
    Position,
    StrategyAccount,
)

logger = structlog.get_logger()


# ── Shared Order Management Tools ──────────────────────────────────────────


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_orders(
    limit: Annotated[int, Field(description="Max orders to return", ge=1, le=200)] = 50,
    offset: Annotated[int, Field(description="Number of orders to skip for pagination", ge=0)] = 0,
    open_only: Annotated[
        bool, Field(description="If true, only return non-terminal orders")
    ] = False,
    current_cycle_only: Annotated[
        bool, Field(description="If true, only return orders placed this cycle")
    ] = False,
    symbol: Annotated[
        str | None,
        Field(description=SYMBOL_FILTER_DESCRIPTION),
    ] = None,
    ctx: Context | None = None,
) -> OrdersPage:
    """Get orders placed by you this session.

    Returns order details including order type, limit/stop prices,
    time_in_force, expires_at, extended_hours, status, fill info, and
    fees. Bracket/OCO legs appear as their own rows linked via
    parent_order_id; legs inherit the parent's time_in_force and it
    cannot be changed after placement. A trailing stop's stop_price is
    the live trigger, updated as the market moves. Order data is
    refreshed automatically every few seconds by background
    reconciliation. Results are paginated.

    A bracket SL leg sitting at status="held" after the parent fills is
    armed (broker triggers it when stop_price breaches), not inactive.
    Responses are size-bounded: fewer than `limit` orders with
    has_more=true means the page was cut short — continue from
    offset + len(orders).
    """
    state: BaseServerState = get_state(ctx)
    _, session_id = require_session(state)

    resolved_cycle_id = state.cycle_id if current_cycle_only else None
    symbols = symbols_list(symbol)

    rows = await state.virtual_book.get_session_orders(
        session_id,
        open_only=open_only,
        cycle_id=resolved_cycle_id,
        symbols=symbols,
        limit=limit,
        offset=offset,
    )
    total = await state.virtual_book.count_session_orders(
        session_id, open_only=open_only, cycle_id=resolved_cycle_id, symbols=symbols
    )

    orders = [OrderSummary.from_order(o) for o in rows]
    orders, _ = take_within_budget(orders, PAGE_BUDGET_CHARS)
    return OrdersPage(
        orders=orders,
        total=total,
        offset=offset,
        # Against the returned page, not the requested limit — a budget-cut
        # page must still report more remaining.
        has_more=offset + len(orders) < total,
    )


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_order(
    order_id: Annotated[
        str,
        Field(
            description="Broker order ID, as returned by an order tool or shown "
            "on a get_orders row — the full ID (a unique "
            f"{MIN_ORDER_ID_PREFIX}+ character prefix also resolves), not a "
            "symbol name or a label you compose. To look up an order by "
            "symbol, use get_orders with the symbol filter."
        ),
    ],
    ctx: Context,
) -> OrderSummary:
    """Get the status of a specific order by its ID.

    Returns order details including order type, limit/stop prices,
    time_in_force, expires_at, extended_hours, fill status, quantity,
    and fees. Order data is refreshed automatically every few seconds
    by background reconciliation. To find an order by symbol rather
    than ID, use get_orders with the symbol filter.

    A bracket SL leg sitting at status="held" after the parent fills is
    armed (broker triggers it when stop_price breaches), not inactive.
    """
    state: BaseServerState = get_state(ctx)
    order = await require_session_order(state, order_id)
    return OrderSummary.from_order(order)


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_fill_history(
    symbol: Annotated[
        str | None,
        Field(description=SYMBOL_FILTER_DESCRIPTION),
    ] = None,
    order_id: Annotated[str | None, Field(description="Filter fills to this order ID")] = None,
    limit: Annotated[int, Field(description="Max fills to return", ge=1, le=200)] = 50,
    offset: Annotated[int, Field(description="Number of fills to skip for pagination", ge=0)] = 0,
    ctx: Context | None = None,
) -> FillsPage:
    """Get fill event history — the fill-by-fill execution log for your orders.

    Each fill event represents an incremental fill delta (partial or full).
    Use this to inspect execution quality, slippage, and partial fill patterns.
    Results are newest-first and paginated.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot get fill history")
    if order_id:
        order_id = (await require_session_order(state, order_id)).order_id
    fills = await state.tracker.get_fill_events(
        state.session_id,
        symbols=symbols_list(symbol),
        order_id=order_id,
        limit=limit + 1,  # fetch one extra to determine has_more
        offset=offset,
    )
    has_more = len(fills) > limit
    fills = fills[:limit]
    return FillsPage(
        fills=[FillEventSummary.from_fill(f) for f in fills],
        offset=offset,
        has_more=has_more,
    )


@tool_spec(CANCEL, tags=CORE_TAG)
async def cancel_order(
    order_id: Annotated[str, Field(description="The order ID to cancel")],
    ctx: Context,
) -> CancelStatus:
    """Cancel a specific order by its ID.

    Returns the order's post-cancel status — normally 'canceled'. A non-final
    status, or a fill that landed before the cancel, comes with a warning. Canceling one leg of
    a bracket/OCO group cancels the others at the broker; linked_orders lists
    them with the status read back after this cancel — one still showing open
    hasn't finalized yet.
    """
    check_writable(ctx)
    state: BaseServerState = get_state(ctx)
    order = await require_session_order(state, order_id)
    order_id = order.order_id

    try:
        outcome, cancel_sent = await _cancel_unless_final(state, order)
    except state.broker_errors as e:
        reason = state.format_broker_error(e)
        logger.warning("order_cancel_failed", order_id=order_id, error=reason)
        raise ToolError(f"Failed to cancel order: {reason}") from None

    if outcome.status in FILLED_ORDER_STATUSES:
        linked = (
            await refresh_linked_orders(state, order_id, logger)
            if order.is_exit_group_entry
            else []
        )
        raise ToolError(_filled_cancel_error(order, cancel_sent, linked))
    warning: str | None
    if outcome.status not in TERMINAL_ORDER_STATUSES:
        warning = (
            "The broker accepted the cancel but has not finalized it — the order "
            "is still live, still reserves its shares/buying power, and cannot be "
            "replaced. Re-check with get_order before placing a replacement."
        )
        logger.warning("order_cancel_not_final", order_id=order_id, status=outcome.status)
    else:
        warning = _partial_fill_warning(order, outcome, cancel_sent)
    linked = await refresh_linked_orders(state, order_id, logger)
    return CancelStatus(
        status=outcome.status, order_id=order_id, warning=warning, linked_orders=linked
    )


async def _cancel_unless_final(
    state: BaseServerState, order: OrderLog
) -> tuple[CancelOutcome, bool]:
    """Cancel ``order``; returns the outcome and whether a cancel was sent.

    A bracket/OTO entry is read back first and never sent a cancel once the
    broker shows it final — the mirror can lag its fill. A failed read raises.
    """
    if order.is_exit_group_entry:
        current = await record_broker_readback(state, order)
        if current.status in FINAL_ORDER_STATUSES:
            return current, False
    return await cancel_and_record(state, order, logger), True


def _filled_cancel_error(
    order: OrderLog, cancel_sent: bool, linked: list[LinkedOrderStatus]
) -> str:
    """The refusal for canceling a filled order — for a bracket/OTO entry, with
    where its exit orders stand."""
    error = (
        f"Order {order.order_id} was already filled and cannot be canceled. "
        "The fill stands — do not place a replacement order."
    )
    if not order.is_exit_group_entry:
        return error
    exits = ", ".join(f"{leg.order_id} {leg.status}" for leg in linked)
    if not cancel_sent:
        return f"{error} Its exit orders: {exits}." if exits else error
    now = f" (now: {exits})" if exits else ""
    return (
        f"{error} The cancel reached the broker as the order filled, which can cancel "
        f"its exit orders — confirm them with get_order before relying on them{now}."
    )


def _partial_fill_warning(order: OrderLog, outcome: CancelOutcome, cancel_sent: bool) -> str | None:
    """The warning for an order that ended with part of it filled, else None."""
    if not outcome.filled_before_cancel:
        return None
    filled = f"{dec_str(outcome.filled_before_cancel)} of {dec_str(order.qty)} filled"
    stands = "that fill stands" + (
        " and posts to your position shortly" if outcome.fill_pending else ""
    )
    if not cancel_sent:
        return f"The order was already {outcome.status}, with {filled} — {stands}."
    warning = f"{filled} before the cancel landed — {stands}."
    if order.is_exit_group_entry:
        warning += " Its exit orders were canceled with it, so those shares have no exits."
    return warning


@tool_spec(CANCEL, tags=CORE_TAG)
async def cancel_all_orders(ctx: Context) -> CancelAllStatus:
    """Cancel all of your open orders.

    Returns status 'canceled' when everything canceled, 'partial' otherwise.
    count = orders canceled; failed_order_ids = cancels the broker rejected;
    not_final_order_ids = cancels accepted but still finalizing — those orders
    are still live; filled_order_ids = orders that filled before the cancel
    landed (the fills stand); skipped_spread_order_ids = multi-leg spread
    legs, which can't be canceled individually and are left open (day
    time-in-force — they expire at market close).
    """
    check_writable(ctx)
    state: BaseServerState = get_state(ctx)
    strategy, session_id = require_session(state)
    log = logger.bind(component="cancel_all_orders", strategy=strategy)

    open_orders = await state.virtual_book.get_session_orders(session_id, open_only=True)
    if not open_orders:
        return CancelAllStatus(status="canceled", count=0)
    cancellable, skipped_legs = split_mleg_legs(open_orders)
    skipped = [o.order_id for o in skipped_legs]
    if skipped:
        log.warning("cancel_all_skipped_mleg_legs", count=len(skipped), order_ids=skipped)

    async def _cancel_one(order: OrderLog) -> CancelOutcome | None:
        try:
            return await cancel_and_record(state, order, log)
        except state.broker_errors as e:
            reason = state.format_broker_error(e)
            log.warning("cancel_failed", order_id=order.order_id, error=reason)
            return None
        except Exception as e:
            log.warning("cancel_failed", order_id=order.order_id, error=error_text(e))
            return None

    results = await asyncio.gather(*[_cancel_one(o) for o in cancellable])
    failed: list[str] = []
    not_final: list[str] = []
    filled: list[str] = []
    canceled = 0
    for order, outcome in zip(cancellable, results, strict=True):
        if outcome is None:
            failed.append(order.order_id)
        elif outcome.status in FILLED_ORDER_STATUSES or outcome.filled_before_cancel:
            filled.append(order.order_id)
        elif outcome.status in TERMINAL_ORDER_STATUSES:
            canceled += 1
        else:
            not_final.append(order.order_id)
    if not_final:
        log.warning("cancel_all_not_final", order_ids=not_final)
    clean = not (failed or not_final or filled or skipped)
    return CancelAllStatus(
        status="canceled" if clean else "partial",
        count=canceled,
        failed_order_ids=failed,
        not_final_order_ids=not_final,
        filled_order_ids=filled,
        skipped_spread_order_ids=skipped,
    )


# ── Shared portfolio tools ────────────────────────────────────────────────


async def multi_enrich_positions(
    ctx: Any,
    positions: list[Position],
) -> list[Position]:
    """Enrich positions in parallel across all available market-data sources.

    Each state's ``enrich_positions`` filters by ``self.market`` and passes
    other-market positions through unchanged (same identity), so per-state
    calls are independent. Merge picks the enriched version per index.
    """
    states = list(get_all_states(ctx).values())
    if not states:
        return positions
    results = await asyncio.gather(*(s.enrich_positions(positions) for s in states))
    return [next((r[i] for r in results if r[i] is not p), p) for i, p in enumerate(positions)]


async def build_strategy_account_from_state(
    state: BaseServerState,
    positions: list[Position],
) -> StrategyAccount:
    """Build a StrategyAccount from server state and open positions."""
    strategy, session_id = require_session(state)
    return await build_account_from_vbook(
        state.virtual_book,
        strategy,
        session_id,
        positions,
        state.capital_allocation,
        max_exposure=state.risk.limits.max_exposure,
    )


@tool_spec(MARKET_READ, tags=CORE_TAG)
async def get_positions(ctx: Context) -> PositionList:
    """Get all your current open positions.

    Each position includes current market price, market value, cost basis,
    and unrealized P&L.
    """
    state: BaseServerState = get_state(ctx)
    _, session_id = require_session(state)
    positions = await state.virtual_book.get_positions(session_id)
    positions = await multi_enrich_positions(ctx, positions)
    return PositionList(positions=positions)


@tool_spec(MARKET_READ, tags=CORE_TAG)
async def get_portfolio(ctx: Context) -> PortfolioSummary:
    """Get your account and all open positions.

    Returns account (equity, buying power, P&L; invested is the summed cost
    basis of open positions, with option spreads at their max loss, not market
    value) and positions (with current prices and unrealized P&L).
    """
    state: BaseServerState = get_state(ctx)
    _, session_id = require_session(state)
    vbook = state.virtual_book

    positions = await vbook.get_positions(session_id)
    positions = await multi_enrich_positions(ctx, positions)
    account = await build_strategy_account_from_state(state, positions)
    return PortfolioSummary(
        account=account,
        positions=positions,
    )
