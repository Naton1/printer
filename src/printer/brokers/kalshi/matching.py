"""How simulated Kalshi orders match the live exchange's public order book and trades.

Pure functions over Decimal. Everything is priced in dollars per contract of the order's
own ``outcome``. A market's YES and NO are worth $1 together, so a bid of b for one is an
offer of the other at 1 - b, and an order fills against the bids for the other contract.
"""

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from typing import NamedTuple

from printer.support.utils import ONE, ZERO
from printer.tracking.models import SimFill, SimOrder, SimTaken
from printer.trading.prediction import (
    ContractSide,
    ContractTimeInForce,
    Orderbook,
    Series,
    Trade,
)

type Level = tuple[Decimal, Decimal]

_TAKER_FEE_RATE = Decimal("0.07")
# By fee type; any other charges makers nothing.
_MAKER_FEE_RATES = {
    "quadratic_with_maker_fees": Decimal("0.0175"),
    "quadratic_with_combo_maker_fees": Decimal("0.035"),
}
_FEE_STEP = Decimal("0.0001")


class Look(NamedTuple):
    """A market's order book, and the instance's orders in it once matched against it."""

    book: Orderbook
    at: datetime
    # What simulated orders hold taken from the book.
    taken: SimTaken
    # The orders still working, oldest first.
    working: list[SimOrder]


def fee(series: Series, price: Decimal, count: Decimal, *, maker: bool) -> Decimal:
    """Kalshi's published trade fee, rounded up to the hundredth of a cent it keeps
    balances in. A maker pays none unless the series charges maker fees."""
    rate = _MAKER_FEE_RATES.get(series.fee_type, ZERO) if maker else _TAKER_FEE_RATE
    charge = series.fee_multiplier * rate * count * price * (ONE - price)
    return charge.quantize(_FEE_STEP, rounding=ROUND_CEILING)


def displayed_bids(book: Orderbook, side: ContractSide) -> list[Level]:
    """The bids for *side*, best first."""
    return book.yes_bids if side is ContractSide.YES else book.no_bids


def untaken(book: Orderbook, taken: SimTaken, side: ContractSide) -> list[Level]:
    """The bids for *side*, best first, less what simulated orders took from them."""
    bids = ((p, size - taken.get((side, p), ZERO)) for p, size in displayed_bids(book, side))
    return [(price, size) for price, size in bids if size > ZERO]


def clamp_taken(taken: SimTaken, book: Orderbook) -> SimTaken:
    """*taken*, never more than *book* now displays at each price: what has left the book
    since can't be holding back what replaced it."""
    shown = {(side, p): size for side in ContractSide for p, size in displayed_bids(book, side)}
    return {level: min(count, shown[level]) for level, count in taken.items() if level in shown}


def add_taken(taken: SimTaken, side: ContractSide, levels: Sequence[Level]) -> SimTaken:
    """*taken* with the bids for *side* in *levels* taken too."""
    return taken | {
        (side, price): taken.get((side, price), ZERO) + count for price, count in levels
    }


def take(
    book: Orderbook,
    taken: SimTaken,
    *,
    outcome: ContractSide,
    limit: Decimal,
    count: Decimal,
) -> list[Level]:
    """The bids an order acquiring *outcome* at up to *limit* fills against, as (bid,
    contracts), best first: displayed size less what's taken, and never more."""
    levels: list[Level] = []
    left = count
    for bid, size in untaken(book, taken, outcome.opposite):
        if left == ZERO or ONE - bid > limit:
            break
        filled = min(size, left)
        levels.append((bid, filled))
        left -= filled
    return levels


def size_ahead(book: Orderbook, outcome: ContractSide, price: Decimal) -> Decimal:
    """Contracts displayed at *price* that an order coming to rest there waits behind."""
    return dict(displayed_bids(book, outcome)).get(price, ZERO)


def apply_prints(
    orders: Sequence[SimOrder], prints: Sequence[Trade], series: Series
) -> list[SimOrder]:
    """*orders*, given oldest first, after the public trades in *prints*.

    Only a trade later than an order's ``tape_at`` counts for it, and ``tape_at`` moves to
    the last one, so the same prints applied again change nothing. A taker of the other
    contract gives first to a better-priced or older order, and what is left reaches an
    order whole by trading through its price, or at its price once the size ahead has
    traded. The order fills at its own price, as maker.
    """
    after = {o.order_id: o for o in orders}
    priority = sorted(orders, key=lambda o: -o.price)
    tape = sorted(prints, key=_printed_at)
    for trade in tape:
        given = ZERO
        for placed in priority:
            order = after[placed.order_id]
            if _printed_at(trade) <= placed.tape_at or trade.taker_side is order.outcome:
                continue
            price = trade.yes_price if order.outcome is ContractSide.YES else ONE - trade.yes_price
            if price > order.price:
                # What a better order of ours took there leaves as many bids standing ahead.
                after[order.order_id] = replace(order, queue_ahead=order.queue_ahead + given)
                continue
            left = trade.count - given
            ahead = min(order.queue_ahead, left) if price == order.price else ZERO
            order = replace(order, queue_ahead=order.queue_ahead - ahead)
            count = min(order.remaining, left - ahead)
            if count > ZERO:
                order = order.with_fill(_maker_fill(order, count, _printed_at(trade), series))
                given += count
            after[order.order_id] = order
    if not tape:
        return list(orders)
    read_to = _printed_at(tape[-1])
    return [replace(o, tape_at=max(o.tape_at, read_to)) for o in after.values()]


def cross(
    orders: Sequence[SimOrder], book: Orderbook, taken: SimTaken, series: Series, at: datetime
) -> tuple[list[SimOrder], SimTaken]:
    """*orders*, given oldest first, after the offers in *book* that reach their prices,
    and *taken* with those offers added. Each fills at its own price, as maker: the
    offer came to the book after it."""
    after = {o.order_id: o for o in orders}
    for order in sorted(orders, key=lambda o: -o.price):
        levels = take(book, taken, outcome=order.outcome, limit=order.price, count=order.remaining)
        if levels:
            count = sum((size for _, size in levels), ZERO)
            after[order.order_id] = order.with_fill(_maker_fill(order, count, at, series))
            taken = add_taken(taken, order.outcome.opposite, levels)
    return list(after.values()), taken


def arrive(
    order: SimOrder, tif: ContractTimeInForce, look: Look, series: Series
) -> tuple[SimOrder, SimTaken]:
    """A new *order* once it has taken what it can of the book, at the prices displayed,
    and what's taken with that added. A good-till-canceled remainder keeps working,
    unless the order met one of the account's own, where the exchange stops it."""
    own = max((o.price for o in look.working if o.outcome is not order.outcome), default=ZERO)
    levels = [
        (bid, count)
        for bid, count in take(
            look.book, look.taken, outcome=order.outcome, limit=order.price, count=order.count
        )
        # Not the bids at our own price either: some may wait behind ours.
        if bid > own
    ]
    for bid, count in levels:
        price = ONE - bid
        charge = fee(series, price, count, maker=False)
        order = order.with_fill(
            SimFill(price=price, count=count, fee=charge, maker=False, filled_at=look.at)
        )
    if own + order.price >= ONE or tif is not ContractTimeInForce.GTC:
        order = order.canceled()
    return order, add_taken(look.taken, order.outcome.opposite, levels)


def _maker_fill(order: SimOrder, count: Decimal, at: datetime, series: Series) -> SimFill:
    return SimFill(
        price=order.price,
        count=count,
        fee=fee(series, order.price, count, maker=True),
        maker=True,
        filled_at=at,
    )


def _printed_at(trade: Trade) -> datetime:
    if trade.created_time is None:
        raise ValueError(f"Public trade {trade.trade_id} has no time")
    return trade.created_time
