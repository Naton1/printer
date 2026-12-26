"""Simulated exchange mixin — the simulated Kalshi venue's orders, fills and account."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from decimal import Decimal

import aiosqlite

from printer.support.utils import ONE, ZERO
from printer.tracking._base import TrackingStoreBase
from printer.tracking._helpers import _now, _parse_dt, _ts
from printer.tracking.models import SimFill, SimOrder, SimPosition, SimTaken
from printer.trading.prediction import ContractAction, ContractOrderStatus, ContractSide


def _row_to_sim_fill(row: aiosqlite.Row) -> SimFill:
    return SimFill(
        price=Decimal(row["price"]),
        count=Decimal(row["count"]),
        fee=Decimal(row["fee"]),
        maker=bool(row["maker"]),
        filled_at=_parse_dt(row["filled_at"]),
    )


def _row_to_sim_order(row: aiosqlite.Row, fills: Sequence[SimFill]) -> SimOrder:
    return SimOrder(
        order_id=row["order_id"],
        client_order_id=row["client_order_id"],
        ticker=row["ticker"],
        action=ContractAction(row["action"]),
        side=ContractSide(row["side"]),
        yes_price=Decimal(row["yes_price"]),
        count=Decimal(row["count"]),
        status=ContractOrderStatus(row["status"]),
        queue_ahead=Decimal(row["queue_ahead"]),
        tape_at=_parse_dt(row["tape_at"]),
        created_at=_parse_dt(row["created_at"]),
        fills=tuple(fills),
    )


def _position(ticker: str, moved: Iterable[aiosqlite.Row]) -> SimPosition:
    """The position on *ticker* that its fills and settlements in *moved* add up to."""
    net = average = ZERO
    for row in moved:
        held, price = net, Decimal(row["price"])
        net += Decimal(row["position"])
        if held * net < ZERO:  # sold through to the other contract
            average = price
        elif abs(net) > abs(held):
            average = (average * abs(held) + price * abs(net - held)) / abs(net)
    return SimPosition(ticker, net, average)


class SimExchangeMixin(TrackingStoreBase):
    """What an exchange would keep for the simulated Kalshi account."""

    async def save_sim_orders(
        self, ticker: str, orders: Sequence[SimOrder], taken: SimTaken | None = None
    ) -> None:
        """Save *orders* on *ticker* as they stand, adding the fills not saved yet to the
        account, and what simulated orders have *taken* from its book when given, in one
        transaction."""
        async with self._transaction():
            for order in orders:
                await self._save_sim_order(order)
            if taken is not None:
                await self._write("DELETE FROM sim_taken WHERE ticker = ?", (ticker,))
                await self._writemany(
                    "INSERT INTO sim_taken (ticker, book_side, price, count) VALUES (?, ?, ?, ?)",
                    [(ticker, s.value, str(price), str(n)) for (s, price), n in taken.items()],
                )

    async def _save_sim_order(self, order: SimOrder) -> None:
        await self._write(
            "INSERT INTO sim_orders (order_id, client_order_id, ticker, action, side, yes_price, "
            "count, status, queue_ahead, tape_at, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(order_id) DO UPDATE SET status = excluded.status, "
            "queue_ahead = excluded.queue_ahead, tape_at = excluded.tape_at",
            (
                order.order_id,
                order.client_order_id,
                order.ticker,
                order.action.value,
                order.side.value,
                str(order.yes_price),
                str(order.count),
                order.status.value,
                str(order.queue_ahead),
                _ts(order.tape_at),
                _ts(order.created_at),
            ),
        )
        saved = await self._count(
            "SELECT COUNT(*) FROM sim_fills WHERE order_id = ?", (order.order_id,)
        )
        sign = ONE if order.outcome is ContractSide.YES else -ONE
        for fill in order.fills[saved:]:
            held = (await self._sim_position(order.ticker)).net
            # A contract bought against one held of the other side pairs off with it, and
            # the exchange pays the pair's $1 at once.
            paired = min(fill.count, max(ZERO, -sign * held))
            await self._add_sim_fill(
                order.ticker,
                order.order_id,
                fill,
                cash=paired - fill.price * fill.count - fill.fee,
                position=sign * fill.count,
            )

    async def _add_sim_fill(
        self, ticker: str, order_id: str | None, fill: SimFill, *, cash: Decimal, position: Decimal
    ) -> None:
        await self._write(
            "INSERT INTO sim_fills (ticker, order_id, price, count, fee, maker, filled_at, cash, "
            "position) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticker,
                order_id,
                str(fill.price),
                str(fill.count),
                str(fill.fee),
                fill.maker,
                _ts(fill.filled_at),
                str(cash),
                str(position),
            ),
        )

    async def get_sim_order(self, order_id: str) -> SimOrder | None:
        """One order, or None when the simulated venue never had it."""
        orders = await self._sim_orders("order_id = ?", (order_id,))
        return orders[0] if orders else None

    async def get_sim_orders(self, *, since: datetime) -> list[SimOrder]:
        """Every order placed from *since* on, oldest first."""
        return await self._sim_orders("created_at >= ?", (_ts(since),))

    async def get_working_sim_orders(self, ticker: str | None = None) -> list[SimOrder]:
        """The orders still working, on *ticker* when given, oldest first."""
        if ticker is None:
            return await self._sim_orders("status = 'resting'", ())
        return await self._sim_orders("status = 'resting' AND ticker = ?", (ticker,))

    async def _sim_orders(self, where: str, params: tuple[object, ...]) -> list[SimOrder]:
        # In a transaction, which waits for a save under way: the connection is shared, so
        # an order could otherwise read as executed before its last fill is written.
        async with self._transaction():
            cursor = await self._conn.execute(
                f"SELECT * FROM sim_fills WHERE order_id IN (SELECT order_id FROM sim_orders "
                f"WHERE {where}) ORDER BY id",
                params,
            )
            fills: defaultdict[str, list[SimFill]] = defaultdict(list)
            for row in await cursor.fetchall():
                fills[row["order_id"]].append(_row_to_sim_fill(row))
            cursor = await self._conn.execute(
                f"SELECT * FROM sim_orders WHERE {where} ORDER BY rowid", params
            )
            return [_row_to_sim_order(r, fills[r["order_id"]]) for r in await cursor.fetchall()]

    async def get_sim_taken(self, ticker: str) -> SimTaken:
        """What simulated orders have taken from *ticker*'s order book."""
        cursor = await self._conn.execute(
            "SELECT book_side, price, count FROM sim_taken WHERE ticker = ?", (ticker,)
        )
        return {
            (ContractSide(r["book_side"]), Decimal(r["price"])): Decimal(r["count"])
            for r in await cursor.fetchall()
        }

    async def get_sim_account(self) -> tuple[Decimal, list[SimPosition]]:
        """The dollars trading and settlements have added to the account (negative when
        they took more), and its open positions."""
        cursor = await self._conn.execute(
            "SELECT ticker, price, cash, position FROM sim_fills ORDER BY id"
        )
        rows = list(await cursor.fetchall())
        by_ticker: defaultdict[str, list[aiosqlite.Row]] = defaultdict(list)
        for row in rows:
            by_ticker[row["ticker"]].append(row)
        positions = [_position(ticker, moved) for ticker, moved in by_ticker.items()]
        cash = sum((Decimal(row["cash"]) for row in rows), ZERO)
        return cash, [p for p in positions if p.net != ZERO]

    async def _sim_position(self, ticker: str) -> SimPosition:
        cursor = await self._conn.execute(
            "SELECT price, position FROM sim_fills WHERE ticker = ? ORDER BY id", (ticker,)
        )
        return _position(ticker, await cursor.fetchall())

    async def settle_sim_position(self, ticker: str, yes_payout: Decimal) -> bool:
        """Close the open position on *ticker*, paying *yes_payout* a YES contract and the
        rest of the $1 a NO one. False, writing nothing, when none is open."""
        async with self._transaction():
            position = await self._sim_position(ticker)
            price = yes_payout if position.net > ZERO else ONE - yes_payout
            return await self._close_sim_position(position, price)

    async def refund_sim_position(self, ticker: str) -> bool:
        """Close the open position on *ticker* at the average price paid for it, as a void
        market does. False, writing nothing, when none is open."""
        async with self._transaction():
            position = await self._sim_position(ticker)
            return await self._close_sim_position(position, position.average_price)

    async def _close_sim_position(self, position: SimPosition, price: Decimal) -> bool:
        held = abs(position.net)
        if held == ZERO:
            return False
        settlement = SimFill(price=price, count=held, fee=ZERO, maker=False, filled_at=_now())
        await self._add_sim_fill(
            position.ticker, None, settlement, cash=held * price, position=-position.net
        )
        return True
