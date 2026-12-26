"""Opt-in webhook messages for booked fills (``ALERT_ON_FILLS``).

The virtual book hands each fill here as it books it. Fills booked within a few
seconds of the first share one message, so a burst (a liquidation, a busy
minute of day trading) arrives as one alert; one order's pieces in a message
merge into one line, and a spread's legs sit under one line naming it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from decimal import Decimal

from printer.core.virtual_book import BookedFill
from printer.prompts.order_lines import price_text
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import KalshiVenue
from printer.support.utils import (
    ZERO,
    dec_str,
    is_options_symbol,
    parse_occ,
    share_price,
    underlying_symbol,
)
from printer.trading.models import OrderSide
from printer.trading.prediction import is_prediction_vbook_symbol, parse_vbook_symbol

# How long the first fill of a message waits for others to join it.
_BATCH_SECONDS = 5.0
# Entries per message, the rest counted: a full message stays inside Discord's
# 2,000 characters.
_MAX_ENTRIES = 15
# Below a cent, cents would read $0.00: such a price shows four significant digits.
_CENT = Decimal("0.01")


class FillAlerts:
    """Collects booked fills and posts them in batches through an AlertManager, with
    Kalshi's marked when they are simulated: a message has no page around it."""

    def __init__(self, alerts: AlertManager, kalshi_venue: KalshiVenue) -> None:
        self._alerts = alerts
        self._simulated = kalshi_venue is KalshiVenue.SIMULATED
        self._pending: list[BookedFill] = []
        self._timer: asyncio.TimerHandle | None = None

    def add(self, fill: BookedFill) -> None:
        """Queue *fill*; the first of a batch schedules its message."""
        self._pending.append(fill)
        if self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(_BATCH_SECONDS, self.flush)

    def flush(self) -> None:
        """Send what's queued now, as one message."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        fills, self._pending = self._pending, []
        if not fills:
            return
        sessions = {f.session_id for f in fills}
        strategies = {f.strategy for f in fills}
        only = next(iter(sessions)) if len(sessions) == 1 else None
        title, body = format_fills(fills, simulated_kalshi=self._simulated)
        self._alerts.send_nowait(
            AlertEvent.ORDER_FILLED,
            title,
            body,
            severity="info",
            session_id=only,
            strategy=next(iter(strategies)) if len(strategies) == 1 else None,
            skip_cooldown=True,
            link_path=f"/sessions/{only}#tab-fills" if only else "/activity#tab-fills",
        )


def format_fills(fills: Sequence[BookedFill], *, simulated_kalshi: bool = False) -> tuple[str, str]:
    """The (title, body) of one message for *fills*, in booking order."""
    orders: dict[str, BookedFill] = {}
    for f in fills:
        if (o := orders.get(f.order_id)) is None:
            orders[f.order_id] = f
            continue
        qty = o.qty + f.qty
        orders[f.order_id] = o._replace(qty=qty, price=(o.qty * o.price + f.qty * f.price) / qty)

    # A spread's group id is its parent order's, which is never booked itself.
    groups: dict[str, list[BookedFill]] = {}
    for o in orders.values():
        groups.setdefault(o.spread_group_id or o.order_id, []).append(o)
    entries = [
        f"{group[0].strategy} {_line(group[0], simulated_kalshi)}"
        if len(group) == 1
        else _spread(group)
        for group in groups.values()
    ]

    lines = entries[:_MAX_ENTRIES]
    if hidden := entries[_MAX_ENTRIES:]:
        lines.append(f"and {len(hidden)} more: see the dashboard")
    return "Fill" if len(orders) == 1 else f"{len(orders)} fills", "\n".join(lines)


def _spread(legs: list[BookedFill]) -> str:
    """A spread's legs under one line naming the spread and its net."""
    net = sum(
        (o.qty * o.price if o.side == OrderSide.BUY else -o.qty * o.price for o in legs), ZERO
    )
    kind = " debit" if net > 0 else " credit" if net < 0 else ""
    head = (
        f"{legs[0].strategy} traded a {len(legs)}-leg {underlying_symbol(legs[0].symbol)} "
        f"spread for a net ${abs(net):,.2f}{kind}:"
    )
    return "\n".join([head, *(f"  {_line(o)}" for o in legs)])


def _line(o: BookedFill, simulated_kalshi: bool = False) -> str:
    """'bought 10 AAPL at $201.34 ($2,013.40)'."""
    mark = ""
    verb = "bought" if o.side == OrderSide.BUY else "sold"
    contracts = "contract" if o.qty == 1 else "contracts"
    if is_prediction_vbook_symbol(o.symbol):
        ticker, side = parse_vbook_symbol(o.symbol)
        what = f"{dec_str(o.qty)} {side.value.upper()} {contracts} on {ticker}"
        mark = " (simulated)" if simulated_kalshi else ""
    elif is_options_symbol(o.symbol):
        underlying, expiry, kind, strike = parse_occ(o.symbol)
        what = (
            f"{dec_str(o.qty)} {underlying} {expiry:%Y-%m-%d} ${dec_str(strike)} {kind} {contracts}"
        )
    else:
        what = f"{dec_str(o.qty)} {o.symbol}"
    quoted = share_price(o.symbol, o.price)
    if ZERO < quoted < _CENT and not is_prediction_vbook_symbol(o.symbol):
        price = f"${dec_str(quoted.quantize(Decimal(1).scaleb(quoted.adjusted() - 3)))}"
    else:
        price = price_text(o.symbol, quoted)
    return f"{verb} {what} at {price} (${o.qty * o.price:,.2f}){mark}"
