"""Operator-initiated position teardown shared by session delete and liquidate.

Both flows close a session's positions and cancel its other orders via the
symbol-routed broker (risk checks bypassed — this is operator action, not an
agent trade), but a working close is left in place (``working_closes``), and a long
option beside a short of its side is sold only once the book shows that short bought
back (``longs_covering_shorts``).

Each close is recorded in the virtual book from the broker's receipt, with any
fill it came back with, as an agent's order is. Its session-prefixed
``client_order_id`` lets reconciliation adopt a close whose save failed. Delete
runs the same teardown and only wipes the rows once the book actually reads flat.

Each helper returns the symbols that failed rather than raising, so callers can
report a partial teardown without one unroutable symbol short-circuiting the
rest.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import structlog

from printer.brokers import BrokerName, broker_for_market, classify_symbol
from printer.core.order_recording import record_vbook_order_and_fill
from printer.support.retry import ORDER_GONE_STATUSES, BrokerAPIError, outcome_unknown
from printer.support.utils import ZERO, gather_bounded, is_options_symbol
from printer.trading.models import (
    FINAL_ORDER_STATUSES,
    OrderClass,
    OrderSide,
    OrderStatus,
    OrderType,
    option_side_legs,
)

if TYPE_CHECKING:
    from decimal import Decimal

    from printer.brokers.base import Broker
    from printer.core.virtual_book import VirtualBook
    from printer.support.alerts import AlertManager
    from printer.tracking.models import OrderLog, Session
    from printer.trading.models import Position

logger = structlog.get_logger()


def broker_for_symbol(
    symbol: str,
    brokers: Mapping[BrokerName, Broker],
) -> Broker | None:
    """Resolve the broker for a symbol, or ``None`` if unrouted."""
    market = classify_symbol(symbol)
    if market is None:
        return None
    spec = broker_for_market(market)
    return brokers.get(spec.name)


async def cancel_session_orders(
    orders: list[OrderLog],
    brokers: Mapping[BrokerName, Broker],
    vbook: VirtualBook,
) -> list[str]:
    """Cancel open orders via the symbol-routed broker.

    Pulls resting orders (e.g. limit orders) before positions are closed so they
    can't oversell.  ``404``/``422`` responses (already filled/expired) are
    swallowed.  An order is marked terminal here only when the venue confirmed
    the cancel and its fills are already booked; otherwise it stays pending so
    reconciliation records its real outcome, including a fill that raced the
    cancel.  A spread is cancelled once, by its parent order: the broker refuses
    a leg's id.  Returns the symbols whose cancel failed for another reason.
    """
    failed: list[str] = []
    by_cancel_id = {o.spread_group_id or o.order_id: o for o in orders}

    async def _cancel(cancel_id: str, order: OrderLog) -> None:
        broker = broker_for_symbol(order.symbol, brokers)
        if broker is None:
            logger.warning("order_cancel_no_broker", order_id=order.order_id, symbol=order.symbol)
            failed.append(order.symbol)
            return
        try:
            canceled = await broker.cancel_order(cancel_id, symbol=order.symbol)
        except broker.error_types as e:
            status = broker.error_status_code(e)
            if status in ORDER_GONE_STATUSES:
                logger.debug("order_already_gone", order_id=order.order_id, status=status)
                return
            logger.warning(
                "order_cancel_failed", order_id=order.order_id, symbol=order.symbol, exc_info=True
            )
            failed.append(order.symbol)
            return
        if canceled is not None:
            await vbook.record_confirmed_cancel(order, canceled)

    await gather_bounded(_cancel(cancel_id, o) for cancel_id, o in by_cancel_id.items())
    return failed


def longs_covering_shorts(positions: Iterable[Position]) -> set[str]:
    """The long options in *positions* held beside a short option of the same
    underlying, expiry and type (``option_side_legs``): a teardown sells them
    only once that side holds no short."""
    held = {p.symbol: p.qty for p in positions}
    return {
        symbol
        for symbol, qty in held.items()
        if qty > ZERO
        and is_options_symbol(symbol)
        and any(q < ZERO for q in option_side_legs(symbol, held).values())
    }


# An order the broker is cancelling or replacing is about to stop working.
_LEAVING = frozenset({OrderStatus.PENDING_CANCEL, OrderStatus.PENDING_REPLACE})


def _closing_side(qty: Decimal) -> OrderSide:
    return OrderSide.SELL if qty > ZERO else OrderSide.BUY


def working_closes(orders: Iterable[OrderLog], positions: Iterable[Position]) -> set[str]:
    """The ids of *orders* that already close a position of *positions* whole: simple
    market orders on its closing side, none with a cancel or replace pending, whose
    unfilled quantity adds up to exactly the position. A long option's sale is never
    among them: a short of its side may be booked before it fills."""
    held = {p.symbol: p.qty for p in positions}
    closes: dict[str, list[OrderLog]] = {}
    for order in orders:
        qty = held.get(order.symbol)
        if (
            qty
            and not (qty > ZERO and is_options_symbol(order.symbol))
            and order.status not in _LEAVING
            and order.order_type == OrderType.MARKET
            and order.order_class == OrderClass.SIMPLE
            and order.side == _closing_side(qty)
        ):
            closes.setdefault(order.symbol, []).append(order)
    return {
        order.order_id
        for symbol, group in closes.items()
        if sum(o.unfilled_qty for o in group) == abs(held[symbol])
        for order in group
    }


def symbols_closing(orders: Iterable[OrderLog], positions: Mapping[str, Decimal]) -> list[str]:
    """The symbols of *positions*, sorted, with an order of *orders* on the closing side
    and no cancel or replace pending."""
    return sorted(
        {
            o.symbol
            for o in orders
            if o.symbol in positions
            and o.status not in _LEAVING
            and o.side == _closing_side(positions[o.symbol])
        }
    )


async def close_session_positions(
    session: Session,
    positions: list[Position],
    brokers: Mapping[BrokerName, Broker],
    vbook: VirtualBook,
    alert_manager: AlertManager,
) -> dict[str, str | None]:
    """Close open positions via the symbol-routed broker.

    Submits sized close orders (not account-level close) so only this session's
    portion is unwound, and records each from its receipt
    (``record_vbook_order_and_fill``), so the book shows the close and any fill
    the moment the broker accepts it.

    Returns the symbols whose close raised (see ``Broker.close_position``) or came
    back final with nothing filled, each with the broker's reason when it refused the
    close, None when the broker may have taken it all the same (``outcome_unknown``), and
    '' otherwise. Any other close may still not fill, so callers that need the book
    actually flat must re-read it.
    """
    failed: dict[str, str | None] = {}

    async def _close(pos: Position) -> None:
        broker = broker_for_symbol(pos.symbol, brokers)
        if broker is None:
            logger.warning("position_close_no_broker", symbol=pos.symbol, session_id=session.id)
            failed[pos.symbol] = ""
            return
        coid = vbook.generate_client_order_id(session.id)
        try:
            receipt = await broker.close_position(
                pos.symbol, abs(pos.qty), is_long=pos.qty > 0, client_order_id=coid
            )
        except ValueError:
            # malformed symbol (e.g. prediction vbook symbol shape violation)
            logger.warning("malformed_symbol", symbol=pos.symbol, session_id=session.id)
            failed[pos.symbol] = ""
            return
        except Exception as e:
            logger.warning("position_close_failed", symbol=pos.symbol, exc_info=True)
            if outcome_unknown(e):
                failed[pos.symbol] = None
            else:
                failed[pos.symbol] = e.reason if isinstance(e, BrokerAPIError) else ""
            return
        await record_vbook_order_and_fill(
            vbook,
            broker,
            alert_manager,
            logger,
            cycle_id=None,
            order_id=receipt.order_id,
            client_order_id=coid,
            session_id=session.id,
            strategy_name=session.strategy_name,
            symbol=receipt.symbol,
            side=receipt.side,
            qty=receipt.qty,
            filled_qty=receipt.filled_qty,
            filled_avg_price=receipt.filled_avg_price,
            fee=receipt.total_fees or ZERO,
            order_type=receipt.order_type,
            limit_price=receipt.limit_price,
            stop_price=receipt.stop_price,
            trail_percent=receipt.trail_percent,
            time_in_force=receipt.time_in_force,
            expires_at=receipt.expires_at,
            extended_hours=receipt.extended_hours,
            order_class=receipt.order_class,
            status=receipt.status,
            risk_price=None,
        )
        if receipt.status in FINAL_ORDER_STATUSES and receipt.filled_qty == ZERO:
            logger.warning(
                "position_close_unfilled",
                symbol=pos.symbol,
                order_id=receipt.order_id,
                status=receipt.status,
            )
            failed[pos.symbol] = ""

    await gather_bounded(_close(p) for p in positions)
    return failed
