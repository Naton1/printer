"""Round trips and position-effect labels replayed from the fill journal.

Every scenario books through the real write path — ``VirtualBook.record_order``
/ ``record_fill`` / ``record_settlement`` / ``record_position_adjustments`` —
so the replay reads exactly the journal the ledger was built from.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock

import pytest

from printer.brokers.base import Broker
from printer.core.trade_replay import (
    TradeJournal,
    TradeReplay,
    load_trade_journal,
    replay_trades,
)
from printer.core.virtual_book import AdjustmentPlan, VirtualBook
from printer.dashboard.routes._data import fetch_cycle_realized_pnl
from printer.support.types import AgentRole, MarketType
from printer.support.utils import ZERO
from printer.tracking.metrics import RoundTrip
from printer.tracking.models import FeeCorrection, FillEvent, OrderLog
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide
from tests.helpers import store_clock

_SID = "sess-replay"
_TOL = Decimal("0.0001")
BUY, SELL = OrderSide.BUY, OrderSide.SELL


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


async def _order(
    vbook: VirtualBook,
    order_id: str,
    symbol: str,
    side: OrderSide,
    qty: str,
    *,
    order_class: str = "simple",
    parent_order_id: str | None = None,
    replaces_order_id: str | None = None,
    spread_group_id: str | None = None,
    thesis: str | None = None,
) -> None:
    await vbook.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{order_id}",
        session_id=_SID,
        strategy_name="strat",
        symbol=symbol,
        side=side,
        qty=Decimal(qty),
        order_class=order_class,
        parent_order_id=parent_order_id,
        replaces_order_id=replaces_order_id,
        spread_group_id=spread_group_id,
        thesis=thesis,
    )


async def _fill(
    vbook: VirtualBook,
    order_id: str,
    total: str,
    avg: str,
    fee: str = "0",
    *,
    broker: Broker | None = None,
) -> None:
    """Book a fill; *total* and *fee* are the order's cumulative values, as brokers report."""
    await vbook.record_fill(order_id, Decimal(total), Decimal(avg), Decimal(fee), broker=broker)


async def _trade(
    vbook: VirtualBook, order_id: str, symbol: str, side: OrderSide, qty: str, price: str
) -> None:
    await _order(vbook, order_id, symbol, side, qty)
    await _fill(vbook, order_id, qty, price)


async def _replace(
    vbook: VirtualBook,
    order_id: str,
    new_order_id: str,
    qty: str,
    *,
    filled: str,
    avg: str,
    fees: str = "0",
) -> None:
    """Replace *order_id*; the new order opens at the fills the broker reports it carried."""
    original = await vbook.store.get_session_order(order_id)
    assert original is not None
    await vbook.record_replacement(
        original, new_order_id, f"ptr-{new_order_id}", qty=Decimal(qty), order_type="limit",
        limit_price=None, stop_price=None, trail_percent=None, time_in_force="day",
        expires_at=None, extended_hours=False, cycle_id=None, risk_price=None,
        filled_qty=Decimal(filled), filled_avg_price=Decimal(avg), total_fees=Decimal(fees),
    )  # fmt: skip


async def _replay(store: TrackingStore) -> TradeReplay:
    return replay_trades(await load_trade_journal(store, _SID))


async def _ledger(store: TrackingStore, symbol: str) -> tuple[Decimal, Decimal, Decimal]:
    """(qty, avg entry, realized) of the ledger row."""
    row = await store.get_session_position(_SID, symbol)
    assert row is not None
    return Decimal(row["qty"]), Decimal(row["avg_entry_price"]), Decimal(row["realized_pnl"])


def _pnl(rts: list[RoundTrip], symbol: str | None = None) -> Decimal:
    return sum((rt.pnl for rt in rts if symbol is None or rt.symbol == symbol), Decimal(0))


async def _fill_time(store: TrackingStore, order_id: str) -> datetime:
    fills = await store.get_fill_events(_SID, order_id=order_id)
    return max(f.timestamp for f in fills)


def _split(symbol: str, old: str, new: str, qty: str, avg: str, ca: str) -> AdjustmentPlan:
    return AdjustmentPlan(
        session_id=_SID,
        symbol=symbol,
        kind="forward_split" if Decimal(new) > Decimal(old) else "reverse_split",
        old_rate=Decimal(old),
        new_rate=Decimal(new),
        expected_qty=Decimal(qty),
        expected_avg=Decimal(avg),
        source="alpaca_announcement",
        corporate_action_id=ca,
    )


class TestFillOrder:
    async def test_replaced_bracket_leg_filling_after_replacement_is_long(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """The old bracket's stop leg was placed before the replacement entry but
        filled after it — the trip is a long, entered by the replacement."""
        await _order(vbook, "old-entry", "ORCL", BUY, "10", order_class="bracket")
        await _order(vbook, "stop", "ORCL", SELL, "10", parent_order_id="old-entry")
        await vbook.record_order_status("old-entry", "canceled")
        await _order(
            vbook, "new-entry", "ORCL", BUY, "10", replaces_order_id="old-entry", thesis="t"
        )
        await _fill(vbook, "new-entry", "10", "120")
        await _fill(vbook, "stop", "10", "115")

        replay = await _replay(tracking_store)
        [rt] = replay.round_trips
        assert (rt.direction, rt.entry_order_id, rt.exit_order_id) == ("long", "new-entry", "stop")
        assert rt.closed_at == await _fill_time(tracking_store, "stop")
        assert replay.actions == {"old-entry": "buy", "stop": "sell", "new-entry": "buy"}

    async def test_resting_entries_pair_fifo_in_fill_order(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _order(vbook, "first-placed", "AAPL", BUY, "10")
        await _order(vbook, "second-placed", "AAPL", BUY, "10")
        await _fill(vbook, "second-placed", "10", "90")
        await _fill(vbook, "first-placed", "10", "100")
        await _trade(vbook, "exit", "AAPL", SELL, "10", "110")

        [rt] = (await _replay(tracking_store)).round_trips
        assert rt.entry_order_id == "second-placed"
        assert rt.pnl == Decimal("200")

    async def test_opposite_fill_between_partials_of_one_order(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """The exit's partials interleave the entry's: still one long trip of 30."""
        await _order(vbook, "exit", "AAPL", SELL, "30")
        await _order(vbook, "entry", "AAPL", BUY, "30")
        await _fill(vbook, "entry", "10", "100")
        await _fill(vbook, "exit", "10", "110")
        await _fill(vbook, "entry", "30", "100")
        await _fill(vbook, "exit", "30", "110")

        replay = await _replay(tracking_store)
        [rt] = replay.round_trips
        assert (rt.direction, rt.qty, rt.pnl) == ("long", Decimal("30"), Decimal("300"))
        assert replay.actions == {"entry": "buy", "exit": "sell"}

    async def test_interleaved_flip_labels_by_majority(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A buys 5, B sells 10, A buys 5 more: neither order mostly flipped."""
        await _order(vbook, "A", "AAPL", BUY, "10")
        await _order(vbook, "B", "AAPL", SELL, "10")
        await _fill(vbook, "A", "5", "100")
        await _fill(vbook, "B", "10", "110")
        await _fill(vbook, "A", "10", "100")

        replay = await _replay(tracking_store)
        assert replay.actions == {"A": "buy", "B": "sell"}
        assert [(rt.direction, rt.entry_order_id, rt.qty) for rt in replay.round_trips] == [
            ("long", "A", Decimal("5")),
            ("short", "B", Decimal("5")),
        ]

    async def test_same_timestamp_fills_follow_journal_order(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _order(vbook, "a-buy", "AAPL", BUY, "10")
        await _order(vbook, "z-sell", "AAPL", SELL, "10")
        with store_clock(datetime(2026, 10, 1, 15, tzinfo=UTC)):
            await _fill(vbook, "z-sell", "10", "110")
            await _fill(vbook, "a-buy", "10", "100")

        replay = await _replay(tracking_store)
        [rt] = replay.round_trips
        assert (rt.direction, rt.entry_order_id, rt.exit_order_id) == ("short", "z-sell", "a-buy")
        assert replay.actions == {"z-sell": "short", "a-buy": "cover"}

    async def test_a_replacement_is_labelled_by_the_fills_it_took(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Its filled_qty counts the 6 it carried over; its own 4 all cover."""
        await _trade(vbook, "short", "AAPL", SELL, "10", "100")
        await _order(vbook, "c1", "AAPL", BUY, "10")
        await _fill(vbook, "c1", "6", "95")
        await _replace(vbook, "c1", "c2", "10", filled="6", avg="95")
        await _fill(vbook, "c2", "10", "94.60")

        assert (await _replay(tracking_store)).actions == {
            "short": "short",
            "c1": "cover",
            "c2": "cover",
        }

    async def test_partial_fill_then_cancel_counts_filled_only(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _order(vbook, "entry", "AAPL", BUY, "100")
        await _fill(vbook, "entry", "30", "50")
        await vbook.record_order_status("entry", "canceled")
        await _trade(vbook, "exit", "AAPL", SELL, "30", "55")

        [rt] = (await _replay(tracking_store)).round_trips
        assert (rt.qty, rt.pnl) == (Decimal("30"), Decimal("150"))

    async def test_exit_partials_price_each_entry_at_its_fill(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """An exit whose partials close different entries prices each at its own fill."""
        await _trade(vbook, "e1", "AAPL", BUY, "10", "100")
        await _trade(vbook, "e2", "AAPL", BUY, "10", "105")
        await _order(vbook, "exit", "AAPL", SELL, "20")
        await _fill(vbook, "exit", "10", "110")
        await _fill(vbook, "exit", "20", "115")  # cumulative avg: the second fill is at 120

        rts = (await _replay(tracking_store)).round_trips
        assert [(rt.entry_order_id, rt.exit_price) for rt in rts] == [
            ("e1", Decimal("110")),
            ("e2", Decimal("120")),
        ]

    def test_unjournaled_fill_order_raises(self) -> None:
        fill = FillEvent(
            id="f1",
            session_id=_SID,
            order_id="ghost",
            symbol="AAPL",
            side=BUY,
            fill_qty=Decimal("1"),
            fill_price=Decimal("100"),
            total_filled_qty=Decimal("1"),
            total_qty=Decimal("1"),
        )
        with pytest.raises(KeyError):
            replay_trades(TradeJournal([], [fill], [], [], [], []))


class TestSplits:
    async def test_forward_split_scales_open_lots(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _trade(vbook, "entry", "ACME", BUY, "3", "150")
        await vbook.record_position_adjustments([_split("ACME", "1", "2", "3", "150", "ca1")])
        await _trade(vbook, "exit", "ACME", SELL, "6", "90")

        [rt] = (await _replay(tracking_store)).round_trips
        assert (rt.qty, rt.entry_price) == (Decimal("6"), Decimal("75"))
        assert rt.pnl == (await _ledger(tracking_store, "ACME"))[2] == Decimal("90")

    async def test_reverse_split_leaves_no_dust_lot(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        for i, price in enumerate(("10", "11", "12")):
            await _trade(vbook, f"e{i}", "XYZ", BUY, "1", price)
        await vbook.record_position_adjustments([_split("XYZ", "3", "1", "3", "11", "ca1")])
        await _trade(vbook, "exit", "XYZ", SELL, "1", "40")
        await _trade(vbook, "short", "XYZ", SELL, "1", "40")

        rts = (await _replay(tracking_store)).round_trips
        assert sum((rt.qty for rt in rts), Decimal(0)) == Decimal("1")
        assert {rt.exit_order_id for rt in rts} == {"exit"}  # the next sell opened a short
        assert abs(_pnl(rts) - (await _ledger(tracking_store, "XYZ"))[2]) <= _TOL


class TestSettlements:
    async def test_settlement_closes_each_entry_lot_net_of_entry_fees(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """One trip per (entry order, settlement), each net of its own entry fees."""
        book = "KXTEST-26MAR:yes"
        await _order(vbook, "k1", book, BUY, "10")
        await _fill(vbook, "k1", "10", "0.40", "0.17")
        await _order(vbook, "k2", book, BUY, "5")
        await _fill(vbook, "k2", "5", "0.60", "0.09")
        await vbook.record_settlement(_SID, book, Decimal("1"))

        rts = (await _replay(tracking_store)).round_trips
        assert [(rt.entry_order_id, rt.qty, rt.pnl, rt.settled) for rt in rts] == [
            ("k1", Decimal("10"), Decimal("5.83"), True),
            ("k2", Decimal("5"), Decimal("1.91"), True),
        ]
        assert all(rt.exit_order_id is None for rt in rts)
        # The ledger settles at its 8-dp average entry; FIFO lots at their own.
        assert abs(_pnl(rts) - (await _ledger(tracking_store, book))[2]) <= _TOL

    async def test_expired_short_leg_merges_into_spread(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """The expired short leg settles into its spread, and the spread still
        reads as traded out though the settled leg's trip came first."""
        long_leg, short_leg = "SPY260116P00600000", "SPY260116P00590000"
        await _order(vbook, "long-entry", long_leg, BUY, "1", spread_group_id="sg1")
        await _order(vbook, "short-entry", short_leg, SELL, "1", spread_group_id="sg1")
        await _fill(vbook, "long-entry", "1", "2.00")
        await _fill(vbook, "short-entry", "1", "1.00")
        await vbook.record_settlement(_SID, short_leg, Decimal("0"))
        await _trade(vbook, "long-exit", long_leg, SELL, "1", "3.00")

        [rt] = (await _replay(tracking_store)).round_trips
        assert (rt.symbol, rt.direction) == ("SPY spread (2 legs)", "spread")
        assert rt.pnl == Decimal("200")  # +100 per contract on each leg
        assert rt.exit_order_id == "long-exit"
        assert rt.settled is False

    async def test_part_settlement_closes_only_its_qty(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A settlement of 4 of 10 closes 4 FIFO; a later sale closes the rest."""
        await _trade(vbook, "entry", "AAPL", BUY, "10", "100")
        await vbook.record_settlement(_SID, "AAPL", Decimal("110"), qty=Decimal("4"))
        await _trade(vbook, "exit", "AAPL", SELL, "6", "120")

        rts = (await _replay(tracking_store)).round_trips
        assert [(rt.qty, rt.exit_price, rt.settled) for rt in rts] == [
            (Decimal("4"), Decimal("110"), True),
            (Decimal("6"), Decimal("120"), False),
        ]
        assert abs(_pnl(rts) - (await _ledger(tracking_store, "AAPL"))[2]) <= _TOL

    async def test_long_decimal_basis_shows_book_8dp(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        book = "KXTEST-26MAR:no"
        await _trade(vbook, "k1", book, BUY, "11", "0.6363636363636363636363636364")
        await vbook.record_settlement(_SID, book, Decimal("1"))

        [rt] = (await _replay(tracking_store)).round_trips
        assert str(rt.entry_price) == "0.63636364"


class TestBookBasis:
    async def test_crypto_base_fee_lot_uses_book_basis(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        broker = Mock(estimate_fee_in_base=Mock(return_value=Decimal("0.0025")))
        await _order(vbook, "entry", "BTC/USD", BUY, "1")
        await _fill(vbook, "entry", "1", "60000", broker=broker)
        qty, avg, _ = await _ledger(tracking_store, "BTC/USD")
        await _trade(vbook, "exit", "BTC/USD", SELL, str(qty), "61000")

        [rt] = (await _replay(tracking_store)).round_trips
        assert (rt.qty, rt.entry_price) == (qty, avg)
        assert avg == Decimal("60150.37593985")
        ledger_qty, _, realized = await _ledger(tracking_store, "BTC/USD")
        assert ledger_qty == 0
        assert abs(rt.pnl - realized) <= _TOL

    async def test_closed_symbol_pnl_equals_ledger_realized(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Partial fills, a flip through zero, a split and a fee true-up all
        leave each flat symbol's trips summing to its realized P&L."""
        await _order(vbook, "a1", "AAPL", BUY, "10")
        await _fill(vbook, "a1", "4", "100", "0.02")
        await _fill(vbook, "a1", "10", "101", "0.05")
        await _order(vbook, "a2", "AAPL", SELL, "15")
        await _fill(vbook, "a2", "15", "110", "0.04")  # closes 10, opens a 5 short
        await _order(vbook, "a3", "AAPL", BUY, "5")
        await _fill(vbook, "a3", "5", "105", "0.01")
        await vbook.correct_fill_fee("a2", Decimal("0.11"))
        await _trade(vbook, "m1", "MSFT", BUY, "3", "300")
        await vbook.record_position_adjustments([_split("MSFT", "1", "2", "3", "300", "ca1")])
        await _trade(vbook, "m2", "MSFT", SELL, "6", "155")

        rts = (await _replay(tracking_store)).round_trips
        for symbol in ("AAPL", "MSFT"):
            qty, _, realized = await _ledger(tracking_store, symbol)
            assert qty == 0
            assert abs(_pnl(rts, symbol) - realized) <= _TOL, symbol

    async def test_a_replacement_part_at_another_rate_sums_to_realized(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A sell's 0.04 fills at the taker rate and it is replaced; the
        replacement's own 0.06 rests and the broker charges it the maker rate,
        3.78 against the 6.30 estimated."""
        await _trade(vbook, "b", "BTC/USD", BUY, "0.1", "40000")
        await _order(vbook, "s", "BTC/USD", SELL, "0.1")
        await _fill(vbook, "s", "0.04", "41000", "4.10")
        await _replace(vbook, "s", "s2", "0.1", filled="0.04", avg="41000", fees="4.10")
        await _fill(vbook, "s2", "0.1", "41600", "10.40")
        await vbook.record_order_status("s2", "filled")
        assert await vbook.correct_fill_fee("s2", Decimal("3.78"))

        rts = (await _replay(tracking_store)).round_trips
        qty, _, realized = await _ledger(tracking_store, "BTC/USD")
        # 0.04 x 1,000 + 0.06 x 2,000, less 4.10 + 3.78.
        assert (qty, realized) == (ZERO, Decimal("152.12"))
        assert [(rt.exit_order_id, rt.pnl) for rt in rts] == [
            ("s", Decimal("35.90")),
            ("s2", Decimal("116.22")),
        ]

    async def test_open_lots_reconcile_with_ledger_at_mark(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """At each checkpoint, closing the open position at a mark in memory makes
        the trips sum to the ledger's realized plus its unrealized at that mark."""
        mark = Decimal("123.45")

        async def check(symbol: str) -> None:
            journal = await load_trade_journal(tracking_store, _SID)
            qty, avg, realized = await _ledger(tracking_store, symbol)
            side = SELL if qty > 0 else BUY
            close = OrderLog(
                order_id="mark",
                session_id=_SID,
                symbol=symbol,
                side=side,
                qty=abs(qty),
                filled_qty=abs(qty),
                filled_avg_price=mark,
                total_fees=Decimal(0),
                status="filled",
            )
            fill = FillEvent(
                id="mark-fill",
                session_id=_SID,
                order_id="mark",
                symbol=symbol,
                side=side,
                fill_qty=abs(qty),
                fill_price=mark,
                total_filled_qty=abs(qty),
                total_qty=abs(qty),
                timestamp=datetime.now(UTC) + timedelta(seconds=1),
                fee=Decimal(0),
                fee_in_base=Decimal(0),
            )
            marked = journal._replace(orders=[close, *journal.orders], fills=[*journal.fills, fill])
            rts = replay_trades(marked).round_trips
            expected = realized + qty * (mark - avg)
            assert abs(_pnl(rts, symbol) - expected) <= _TOL, symbol

        await _order(vbook, "a1", "AAPL", BUY, "10")
        await _fill(vbook, "a1", "10", "100", "0.05")
        await check("AAPL")
        await _order(vbook, "a2", "AAPL", SELL, "4")
        await _fill(vbook, "a2", "4", "110", "0.02")  # partial exit
        await check("AAPL")
        await _order(vbook, "a3", "AAPL", BUY, "6")
        await _fill(vbook, "a3", "6", "104", "0.03")  # scale-in
        await check("AAPL")
        await vbook.record_position_adjustments([_split("AAPL", "1", "3", "12", "102", "ca1")])
        await check("AAPL")
        broker = Mock(estimate_fee_in_base=Mock(return_value=Decimal("0.0025")))
        await _order(vbook, "b1", "BTC/USD", BUY, "1")
        await _fill(vbook, "b1", "1", "120", broker=broker)
        await check("BTC/USD")
        await _order(vbook, "t1", "TSLA", SELL, "7")
        await _fill(vbook, "t1", "7", "130", "0.07")  # short
        await check("TSLA")


class TestCoinFeeCorrections:
    """A crypto buy's coin fee true-up moves its open lots at kept cost, as it
    moves the book. Each fill books 0.000025 of coin fee; lots open one per fill."""

    @pytest.fixture
    def broker(self) -> Mock:
        return Mock(estimate_fee_in_base=Mock(return_value=Decimal("0.000025")))

    @staticmethod
    async def _buys(
        store: TrackingStore, vbook: VirtualBook, broker: Mock, *buys: tuple[str, str, str]
    ) -> None:
        """Filled buys of (order, cumulative qty per fill, price), booked minutes ago
        in a session now asleep."""
        await store.create_session(_SID, "strat", "t", "m", MarketType.CRYPTO)
        await store.mark_session_sleeping(_SID)
        with store_clock(datetime.now(UTC) - timedelta(minutes=10)):
            for order_id, fills, price in buys:
                cumulative = fills.split(",")
                await _order(vbook, order_id, "BTC/USD", BUY, cumulative[-1])
                for total in cumulative:
                    await _fill(vbook, order_id, total, price, broker=broker)
                await vbook.record_order_status(order_id, "filled")

    async def test_an_addition_goes_to_its_orders_newest_lot(
        self, tracking_store: TrackingStore, vbook: VirtualBook, broker: Mock
    ) -> None:
        await self._buys(
            tracking_store, vbook, broker, ("b1", "0.01,0.02", "100"), ("b2", "0.01", "110")
        )
        assert await vbook.correct_coin_fee("b1", Decimal("0.00003"))
        for exit_id, sold in (("s1", "0.009975"), ("s2", "0.009995"), ("s3", "0.009975")):
            await _trade(vbook, exit_id, "BTC/USD", SELL, sold, "120")

        rts = (await _replay(tracking_store)).round_trips
        assert [(rt.entry_order_id, rt.exit_order_id, rt.qty) for rt in rts] == [
            ("b1", "s1", Decimal("0.009975")),
            ("b1", "s2", Decimal("0.009995")),
            ("b2", "s3", Decimal("0.009975")),
        ]
        qty, _, realized = await _ledger(tracking_store, "BTC/USD")
        assert qty == ZERO
        assert abs(_pnl(rts) - realized) <= _TOL

    async def test_a_removal_spills_to_the_newest_lots_dropping_the_one_it_empties(
        self, tracking_store: TrackingStore, vbook: VirtualBook, broker: Mock
    ) -> None:
        """A sale leaves b1 a billionth; its records take two billionths more."""
        await self._buys(
            tracking_store,
            vbook,
            broker,
            ("b1", "0.01", "100"),
            ("b2", "0.01", "105"),
            ("b3", "0.01", "110"),
        )
        await _trade(vbook, "s1", "BTC/USD", SELL, "0.009974999", "120")
        assert await vbook.correct_coin_fee("b1", Decimal("0.000025002"))
        await _trade(vbook, "s2", "BTC/USD", SELL, "0.019949999", "120")

        rts = (await _replay(tracking_store)).round_trips
        assert [(rt.entry_order_id, rt.exit_order_id, rt.qty) for rt in rts] == [
            ("b1", "s1", Decimal("0.009974999")),
            ("b2", "s2", Decimal("0.009975")),
            ("b3", "s2", Decimal("0.009974999")),
        ]
        qty, _, realized = await _ledger(tracking_store, "BTC/USD")
        assert qty == ZERO
        assert abs(_pnl(rts) - realized) <= _TOL

    async def test_a_correction_past_the_open_lots_raises(
        self, tracking_store: TrackingStore, vbook: VirtualBook, broker: Mock
    ) -> None:
        """Only a journal that disagrees with itself can hold one."""
        await self._buys(tracking_store, vbook, broker, ("b1", "0.01", "100"))
        await _trade(vbook, "s1", "BTC/USD", SELL, "0.009974999", "120")
        journal = await load_trade_journal(tracking_store, _SID)

        def corrected(booked: str, actual: str) -> TradeJournal:
            correction = FeeCorrection(
                id="c1",
                session_id=_SID,
                order_id="b1",
                symbol="BTC/USD",
                fees_before=ZERO,
                fees_after=ZERO,
                fee_in_base_before=Decimal(booked),
                fee_in_base_after=Decimal(actual),
                corrected_at=datetime.now(UTC) + timedelta(seconds=1),
            )
            return journal._replace(corrections=[correction])

        assert len(replay_trades(corrected("0.000025", "0.000025001")).round_trips) == 1
        with pytest.raises(ValueError, match="past its open lots"):
            replay_trades(corrected("0.000025", "0.000025002"))
        await _trade(vbook, "s2", "BTC/USD", SELL, "0.000000001", "120")
        journal = await load_trade_journal(tracking_store, _SID)
        with pytest.raises(ValueError, match="past its open lots"):
            replay_trades(corrected("0.000025", "0.000015"))


class TestLoadTradeJournal:
    async def test_load_trade_journal_symbol_filter(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A bare prediction ticker covers both of its books, and nothing else."""
        await _trade(vbook, "y", "KXTEST-26MAR:yes", BUY, "5", "0.40")
        await _trade(vbook, "n", "KXTEST-26MAR:no", BUY, "5", "0.55")
        await _trade(vbook, "s", "AAPL", BUY, "1", "100")
        await vbook.record_settlement(_SID, "KXTEST-26MAR:yes", Decimal("1"))

        journal = await load_trade_journal(tracking_store, _SID, symbols=["KXTEST-26MAR"])
        assert {o.order_id for o in journal.orders} == {"y", "n"}
        assert {f.order_id for f in journal.fills} == {"y", "n"}
        assert {f.order_id for f in journal.fees} == {"y", "n"}
        assert [s.symbol for s in journal.settlements] == ["KXTEST-26MAR:yes"]

        only_no = await load_trade_journal(tracking_store, _SID, symbols=["KXTEST-26MAR:no"])
        assert ({o.order_id for o in only_no.orders}, only_no.settlements) == ({"n"}, [])

    async def test_fill_booked_mid_load_finds_its_order(
        self,
        tracking_store: TrackingStore,
        vbook: VirtualBook,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Orders are read after the journals, so a fill booked between the
        reads never replays without its order."""
        read_fills = tracking_store.get_fill_events_for_replay

        async def book_then_read(
            session_id: str, *, symbols: list[str] | None = None
        ) -> list[FillEvent]:
            await _trade(vbook, "mid", "AAPL", BUY, "1", "100")
            return await read_fills(session_id, symbols=symbols)

        monkeypatch.setattr(tracking_store, "get_fill_events_for_replay", book_then_read)
        assert (await _replay(tracking_store)).actions["mid"] == "buy"


class TestCyclePnl:
    async def test_cycle_pnl_partitions_session_pnl(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Each trip lands on the cycle whose window — its start to the next
        cycle's — holds its close, so the cycles sum to the session's trips."""
        store = tracking_store
        await store.create_session(_SID, "strat", "noop", "noop")
        t0 = datetime(2026, 10, 1, 14, tzinfo=UTC)

        def at(minutes: int) -> datetime:
            return t0 + timedelta(minutes=minutes)

        cycle_ids = []
        for n in range(4):
            with store_clock(at(60 * n)):
                cycle_ids.append(
                    await store.create_cycle(
                        harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=_SID
                    )
                )

        async def trade_at(
            minutes: int, oid: str, symbol: str, side: OrderSide, price: str
        ) -> None:
            with store_clock(at(minutes)):
                await _trade(vbook, oid, symbol, side, "10", price)

        # Cycle 1 buys a bracket whose stop fills in cycle 3's window: -50 on cycle 3.
        with store_clock(at(5)):
            await _order(vbook, "entry", "AAPL", BUY, "10", order_class="bracket")
            await _order(vbook, "stop", "AAPL", SELL, "10", parent_order_id="entry")
            await _fill(vbook, "entry", "10", "100")
        with store_clock(at(130)):
            await _fill(vbook, "stop", "10", "95")
        # Opened in cycle 2, settled in cycle 4: +6 on cycle 4.
        await trade_at(65, "k1", "KXTEST-26MAR:yes", BUY, "0.40")
        with store_clock(at(185)):
            await vbook.record_settlement(_SID, "KXTEST-26MAR:yes", Decimal("1"))
        # Closed in cycle 2's sleep, before cycle 3 starts: +50 on cycle 2.
        await trade_at(62, "m1", "MSFT", BUY, "200")
        await trade_at(110, "m2", "MSFT", SELL, "205")
        # Closed after the last cycle started: +100 on cycle 4.
        await trade_at(181, "t1", "TSLA", BUY, "300")
        await trade_at(300, "t2", "TSLA", SELL, "310")

        per_cycle = []
        for cycle_id in cycle_ids:
            cycle = await store.get_cycle(cycle_id)
            assert cycle is not None
            per_cycle.append(await fetch_cycle_realized_pnl(store, cycle))
        assert per_cycle == [Decimal("0"), Decimal("50"), Decimal("-50"), Decimal("106")]
        assert sum(per_cycle, Decimal(0)) == _pnl((await _replay(store)).round_trips)
