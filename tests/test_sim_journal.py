"""The simulated Kalshi venue's journal: its orders, and the account its rows add up to."""

import asyncio
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest

from printer.tracking.models import SimFill, SimOrder, SimPosition
from printer.tracking.store import TrackingStore
from printer.trading.prediction import ContractAction, ContractOrderStatus, ContractSide
from tests.helpers import SIM_ORDER_AT, make_sim_order

D = Decimal
T0 = SIM_ORDER_AT
TICKER = "KXEXAMPLE-A"
YES, NO = ContractSide.YES, ContractSide.NO
BUY, SELL = ContractAction.BUY, ContractAction.SELL


def _order(
    order_id: str,
    *fills: tuple[str, str, str],
    action: ContractAction = BUY,
    side: ContractSide = YES,
    ticker: str = TICKER,
) -> SimOrder:
    """An order for 100 contracts with *fills* as (own price, count, fee)."""
    order = make_sim_order(
        order_id,
        client_order_id=f"client-{order_id}",
        ticker=ticker,
        action=action,
        side=side,
        count=D("100"),
        queue_ahead=D("12.5"),
    )
    return _filled(order, *fills)


def _filled(order: SimOrder, *fills: tuple[str, str, str]) -> SimOrder:
    for price, count, fee in fills:
        order = order.with_fill(
            SimFill(price=D(price), count=D(count), fee=D(fee), maker=True, filled_at=T0)
        )
    return order


async def test_an_order_reads_back_as_saved_and_updates_in_place(
    tracking_store: TrackingStore,
) -> None:
    order = _order("a", ("0.40", "3.25", "0.01"))
    await tracking_store.save_sim_orders(TICKER, [order, _order("b", ticker=TICKER)])
    assert await tracking_store.get_sim_order("a") == order

    moved = _filled(
        replace(order, queue_ahead=D("0"), tape_at=T0 + timedelta(seconds=9)),
        ("0.40", "96.75", "0"),
    )
    await tracking_store.save_sim_orders(TICKER, [moved])

    assert await tracking_store.get_sim_order("a") == moved
    assert moved.status is ContractOrderStatus.EXECUTED
    assert [o.order_id for o in await tracking_store.get_working_sim_orders()] == ["b"]
    assert await tracking_store.get_working_sim_orders("KXEXAMPLE-B") == []
    assert [o.order_id for o in await tracking_store.get_sim_orders(since=T0)] == ["a", "b"]
    assert await tracking_store.get_sim_orders(since=T0 + timedelta(seconds=1)) == []
    assert await tracking_store.get_sim_order("nope") is None


async def test_an_order_never_reads_half_saved(tracking_store: TrackingStore) -> None:
    """A reader that starts between an order's row and its fill waits for both. Read as
    executed and unfilled, it would be booked as that for good."""
    order = _order("a")
    await tracking_store.save_sim_orders(TICKER, [order])
    filled = _filled(order, ("0.40", "100", "0"))
    row_written, go_on = asyncio.Event(), asyncio.Event()
    add_fill = tracking_store._add_sim_fill

    async def paused_add(*args: Any, **kwargs: Any) -> None:
        row_written.set()
        await go_on.wait()
        await add_fill(*args, **kwargs)

    with patch.object(tracking_store, "_add_sim_fill", paused_add):
        save = asyncio.create_task(tracking_store.save_sim_orders(TICKER, [filled]))
        await row_written.wait()
        read = asyncio.create_task(tracking_store.get_sim_order("a"))
        await asyncio.sleep(0.02)
        go_on.set()
        await save
    assert await read == filled


async def test_cash_and_net_position_derive_from_rows(tracking_store: TrackingStore) -> None:
    """Buying costs the price and the fee, and selling what's held pays the price."""
    bought = _order("buy", ("0.40", "10", "0.168"))
    await tracking_store.save_sim_orders(TICKER, [bought])
    assert await tracking_store.get_sim_account() == (
        D("-4.168"),
        [SimPosition(TICKER, D("10"), D("0.40"))],
    )

    # Selling YES at 0.55 acquires NO at 0.45, which pairs off for $1.
    sold = _order("sell", ("0.45", "4", "0.0693"), action=SELL)
    await tracking_store.save_sim_orders(TICKER, [bought, sold])
    cash, positions = await tracking_store.get_sim_account()
    assert cash == D("-4.168") + D("4") * D("0.55") - D("0.0693")
    assert [(p.ticker, p.net) for p in positions] == [(TICKER, D("6"))]


async def test_the_two_contracts_of_a_market_net(tracking_store: TrackingStore) -> None:
    """A buy of NO past what's held of YES pairs off that much and opens the rest."""
    await tracking_store.save_sim_orders(TICKER, [_order("yes", ("0.40", "10", "0"))])
    await tracking_store.save_sim_orders(TICKER, [_order("no", ("0.65", "15", "0"), side=NO)])
    cash, [position] = await tracking_store.get_sim_account()
    assert cash == D("-4") - D("9.75") + D("10")
    assert position.net == D("-5")


async def test_a_part_sale_leaves_the_average_price(tracking_store: TrackingStore) -> None:
    """The profit on what was sold is cash, not a cheaper remainder."""
    await tracking_store.save_sim_orders(
        TICKER,
        [
            _order("in", ("0.30", "8", "0")),
            _order("more", ("0.40", "2", "0")),
            _order("out", ("0.10", "9", "0"), action=SELL),
        ],
    )
    _, positions = await tracking_store.get_sim_account()
    assert positions == [SimPosition(TICKER, D("1"), D("0.32"))]


async def test_a_sale_past_what_is_held_starts_at_its_own_price(
    tracking_store: TrackingStore,
) -> None:
    await tracking_store.save_sim_orders(
        TICKER,
        [_order("yes", ("0.40", "2", "0")), _order("no", ("0.65", "5", "0"), side=NO)],
    )
    _, positions = await tracking_store.get_sim_account()
    assert positions == [SimPosition(TICKER, D("-3"), D("0.65"))]


async def test_a_flat_market_starts_its_average_again(tracking_store: TrackingStore) -> None:
    await tracking_store.save_sim_orders(
        TICKER,
        [
            _order("in", ("0.40", "10", "0")),
            _order("out", ("0.40", "10", "0"), action=SELL),
            _order("again", ("0.50", "10", "0")),
        ],
    )
    _, positions = await tracking_store.get_sim_account()
    assert positions == [SimPosition(TICKER, D("10"), D("0.50"))]


@pytest.mark.parametrize(
    ("side", "yes_payout", "paid"),
    [(YES, "1", "10"), (YES, "0", "0"), (NO, "0", "10"), (NO, "0.27", "7.3"), (YES, None, "4")],
    ids=["yes wins", "yes loses", "no wins", "scalar", "void pays back the price"],
)
async def test_settlement_closes_the_net_position_once(
    tracking_store: TrackingStore, side: ContractSide, yes_payout: str | None, paid: str
) -> None:
    async def settle() -> bool:
        if yes_payout is None:
            return await tracking_store.refund_sim_position(TICKER)
        return await tracking_store.settle_sim_position(TICKER, D(yes_payout))

    await tracking_store.save_sim_orders(TICKER, [_order("a", ("0.40", "10", "0.5"), side=side)])

    assert await settle()
    assert await tracking_store.get_sim_account() == (D("-4.5") + D(paid), [])
    # A second reader pays nothing more, and a fill booked late settles on its own.
    assert not await settle()
    await tracking_store.save_sim_orders(TICKER, [_order("late", ("0.40", "2", "0"), side=side)])
    assert await settle()
    assert (await tracking_store.get_sim_account())[1] == []


async def test_taken_is_replaced_whole_for_its_market(tracking_store: TrackingStore) -> None:
    taken = {(NO, D("0.60")): D("4"), (YES, D("0.3")): D("0.25")}
    await tracking_store.save_sim_orders(TICKER, [], taken)
    await tracking_store.save_sim_orders("KXEXAMPLE-B", [], {(NO, D("0.60")): D("9")})
    assert await tracking_store.get_sim_taken(TICKER) == taken

    await tracking_store.save_sim_orders(TICKER, [], {(NO, D("0.60")): D("1")})
    # Saved without it, what's taken stays.
    await tracking_store.save_sim_orders(TICKER, [_order("a")])
    assert await tracking_store.get_sim_taken(TICKER) == {(NO, D("0.60")): D("1")}
    assert await tracking_store.get_sim_taken("KXEXAMPLE-B") == {(NO, D("0.60")): D("9")}
