"""Record a position the operator closed outside Printer, at the broker.

A close made on the broker's own site never reaches the book: no Printer order
carries it, so reconciliation only reports the gap as drift. Recording it books
the close through the settlement journal at the operator's price, so the book
reads what the account holds, the ledger's replay check holds, and a later
expiry or market resolution finds nothing left to settle. Nothing is sent to a
broker.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

import structlog

from printer.brokers import classify_symbol
from printer.support.types import MarketType
from printer.support.utils import ONE, ZERO, dec_str, position_unit_price
from printer.tracking.models import SettlementSource
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()


class RefusalKind(StrEnum):
    """Why a close wasn't recorded: what was named doesn't exist, the session's
    state rules it out for now, or the input can't be right."""

    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    INVALID = "invalid"


class CloseNotRecordedError(Exception):
    """A close refused before anything was written; the message is the one-line reason."""

    def __init__(self, reason: str, kind: RefusalKind) -> None:
        super().__init__(reason)
        self.kind = kind


@dataclass(frozen=True, slots=True)
class PlannedClose:
    """What recording a close books: *closed* of the *held* quantity, both signed,
    realizing *pnl* net of the fee."""

    symbol: str
    held: Decimal
    closed: Decimal
    pnl: Decimal
    realized: Decimal  # what the position had realized before it


@dataclass(frozen=True, slots=True)
class RecordedClose:
    """A recorded close: the signed qty taken off the book, at the price given."""

    symbol: str
    closed: Decimal
    price: Decimal
    pnl: Decimal
    remaining: Decimal


def book_symbol(symbol: str) -> str:
    """*symbol* as a session's book keys it: tickers upper-case, a contract
    book keeps its lower-case side (TICKER:no)."""
    return symbol if classify_symbol(symbol) is MarketType.PREDICTION else symbol.upper()


def close_notice(close: RecordedClose, held: Decimal) -> str:
    """The agent's notice of the close: what was closed, at what price, and that
    its own orders didn't do it."""
    kind, verb = ("position", "closed") if held > ZERO else ("short", "covered")
    whole = f"{close.symbol} {kind} of {dec_str(abs(held))}"
    at = f"was {verb} at ${dec_str(close.price)}, outside your own orders"
    if close.remaining == ZERO:
        return f"Your {whole} {at}."
    return (
        f"{dec_str(abs(close.closed))} of your {whole} {at}; "
        f"{dec_str(abs(close.remaining))} remains."
    )


async def plan_external_close(
    store: TrackingStore,
    session_id: str,
    symbol: str,
    price: Decimal,
    *,
    qty: Decimal | None = None,
    fee: Decimal = ZERO,
) -> PlannedClose:
    """What :func:`record_external_close` would book, writing nothing. Raises
    :class:`CloseNotRecordedError` when the position isn't held, an order of the session
    in it is still working, *qty* is more than held, or a contract price is above $1."""
    row = await store.get_session_position(session_id, symbol)
    if row is None or row["qty"] == ZERO:
        msg = f"No open {symbol} position in this session"
        positions = await store.virtual_book.get_positions(session_id)
        if books := [p.symbol for p in positions if p.symbol.startswith(f"{symbol}:")]:
            msg += f"; it holds {', '.join(books)}"
        raise CloseNotRecordedError(msg, RefusalKind.NOT_FOUND)
    held = row["qty"]
    working = await store.virtual_book.get_open_symbol_orders(session_id, symbol)
    if working:
        orders = "order" if len(working) == 1 else "orders"
        it = "it has" if len(working) == 1 else "they have"
        msg = (
            f"{symbol} has {len(working)} working {orders} in this session: record the "
            f"close once {it} ended, or a late fill would count twice"
        )
        raise CloseNotRecordedError(msg, RefusalKind.CONFLICT)
    if classify_symbol(symbol) is MarketType.PREDICTION and price > ONE:
        msg = f"A contract's price is at most $1, not ${dec_str(price)}"
        raise CloseNotRecordedError(msg, RefusalKind.INVALID)
    if qty is not None and qty > abs(held):
        msg = f"Can't record closing {qty} of {symbol}: the session holds {dec_str(abs(held))}"
        raise CloseNotRecordedError(msg, RefusalKind.INVALID)

    closed = held if qty is None else (qty if held > ZERO else -qty)
    return PlannedClose(
        symbol=symbol,
        held=held,
        closed=closed,
        pnl=closed * (position_unit_price(symbol, price) - row["avg_entry_price"]) - fee,
        realized=row["realized_pnl"],
    )


async def record_external_close(
    store: TrackingStore,
    session_id: str,
    symbol: str,
    price: Decimal,
    *,
    qty: Decimal | None = None,
    fee: Decimal = ZERO,
    note: str | None = None,
) -> RecordedClose:
    """Close the session's *symbol* position at *price*, or *qty* of it.

    *price* is the fill price as the broker shows it: per share for an option,
    the held contract's price for a prediction contract. *fee*, what the broker
    charged for the close, is folded into the booked price, so realized P&L
    comes out as Printer's own close books it. The session must not
    be trading (the caller holds that gate). Raises :class:`CloseNotRecordedError`,
    writing nothing, when :func:`plan_external_close` refuses it or the position
    changes before the write.
    """
    plan = await plan_external_close(store, session_id, symbol, price, qty=qty, fee=fee)
    unit_price = position_unit_price(symbol, price) - fee / plan.closed
    if not await store.virtual_book.record_settlement(
        session_id, symbol, unit_price, qty=plan.closed, source=SettlementSource.OPERATOR, note=note
    ):
        msg = (
            f"The {symbol} position changed while recording, so nothing was recorded — "
            "check it and retry"
        )
        raise CloseNotRecordedError(msg, RefusalKind.CONFLICT)
    after = await store.get_session_position(session_id, symbol)
    if after is None:
        raise RuntimeError(f"{symbol} position vanished while recording its close")
    close = RecordedClose(
        symbol=symbol,
        closed=plan.closed,
        price=price,
        pnl=after["realized_pnl"] - plan.realized,
        remaining=after["qty"],
    )
    await store.add_system_notice(session_id, close_notice(close, plan.held))
    logger.info(
        "external_close_recorded",
        source="operator",
        session_id=session_id,
        symbol=symbol,
        qty=str(close.closed),
        price=str(price),
        pnl=str(close.pnl),
        remaining=str(close.remaining),
        note=note,
    )
    return close
