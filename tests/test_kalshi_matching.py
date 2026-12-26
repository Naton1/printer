"""The simulated Kalshi venue's matching rules, on small hand-built books and prints."""

from datetime import timedelta
from decimal import Decimal

import pytest

from printer.brokers.kalshi.matching import (
    Look,
    add_taken,
    apply_prints,
    arrive,
    clamp_taken,
    cross,
    fee,
    size_ahead,
    take,
    untaken,
)
from printer.support.utils import ZERO
from printer.tracking.models import SimOrder
from printer.trading.prediction import (
    ContractAction,
    ContractOrderStatus,
    ContractSide,
    ContractTimeInForce,
    Orderbook,
    Series,
    Trade,
)
from tests.helpers import SIM_ORDER_AT, make_sim_order

YES, NO = ContractSide.YES, ContractSide.NO
BUY, SELL = ContractAction.BUY, ContractAction.SELL
D = Decimal
T0 = SIM_ORDER_AT
PLAIN = Series(ticker="KXEXAMPLE", fee_type="quadratic")


def _book(*, yes: dict[str, str] | None = None, no: dict[str, str] | None = None) -> Orderbook:
    """Bids by price, given best first."""
    return Orderbook(
        ticker="KXEXAMPLE-A",
        yes_bids=[(D(p), D(q)) for p, q in (yes or {}).items()],
        no_bids=[(D(p), D(q)) for p, q in (no or {}).items()],
    )


def _order(
    order_id: str = "a",
    *,
    yes_price: str = "0.40",
    count: str = "10",
    ahead: str = "0",
    action: ContractAction = BUY,
    side: ContractSide = YES,
) -> SimOrder:
    return make_sim_order(
        order_id,
        action=action,
        side=side,
        yes_price=D(yes_price),
        count=D(count),
        queue_ahead=D(ahead),
    )


def _print(yes_price: str, count: str, *, taker: ContractSide = NO, after: float = 1) -> Trade:
    """A public trade *after* seconds past T0; by default someone selling YES."""
    return Trade(
        ticker="KXEXAMPLE-A",
        taker_side=taker,
        count=D(count),
        yes_price=D(yes_price),
        created_time=T0 + timedelta(seconds=after),
    )


def _filled(orders: list[SimOrder]) -> dict[str, Decimal]:
    return {o.order_id: o.filled for o in orders}


class TestTake:
    def test_take_sweeps_to_limit_and_never_past_displayed_size(self) -> None:
        """Bids of 0.62, 0.60 and 0.55 for NO offer YES at 0.38, 0.40 and 0.45."""
        book = _book(no={"0.62": "5", "0.60": "7.5", "0.55": "100"})

        assert take(book, {}, outcome=YES, limit=D("0.40"), count=D("50")) == [
            (D("0.62"), D("5")),
            (D("0.60"), D("7.5")),
        ]
        assert take(book, {}, outcome=YES, limit=D("0.40"), count=D("6")) == [
            (D("0.62"), D("5")),
            (D("0.60"), D("1")),
        ]
        assert take(book, {}, outcome=YES, limit=D("0.37"), count=D("6")) == []

    def test_take_buys_no_from_the_yes_bids(self) -> None:
        book = _book(yes={"0.30": "4", "0.29": "4"}, no={"0.65": "9"})
        assert take(book, {}, outcome=NO, limit=D("0.70"), count=D("9")) == [(D("0.30"), D("4"))]

    def test_take_skips_taken_and_clamp_releases_only_what_left_the_book(self) -> None:
        book = _book(no={"0.60": "10", "0.58": "10"})
        first = take(book, {}, outcome=YES, limit=D("0.42"), count=D("8"))
        taken = add_taken({}, NO, first)

        assert take(book, taken, outcome=YES, limit=D("0.42"), count=D("8")) == [
            (D("0.60"), D("2")),
            (D("0.58"), D("6")),
        ]
        # Unchanged on the same book, or one that grew.
        assert clamp_taken(taken, book) == taken
        assert clamp_taken(taken, _book(no={"0.60": "15"})) == taken
        # Four left of ten can hold back four; a level that left holds back nothing.
        assert clamp_taken(taken, _book(no={"0.60": "4"})) == {(NO, D("0.60")): D("4")}
        assert clamp_taken(taken, _book(no={"0.58": "10"})) == {}
        # The other side's bids at that price are other people's.
        assert clamp_taken(taken, _book(yes={"0.60": "10"})) == {}

    def test_untaken_leaves_out_a_level_taken_whole(self) -> None:
        book = _book(no={"0.60": "10", "0.58": "10"})
        assert untaken(book, {(NO, D("0.60")): D("10")}, NO) == [(D("0.58"), D("10"))]


class TestPrints:
    def test_print_through_fills_at_own_price_and_print_at_price_waits_for_size_ahead(
        self,
    ) -> None:
        resting = _order(count="10", ahead="6")

        [through] = apply_prints([resting], [_print("0.37", "4")], PLAIN)
        assert [(f.price, f.count, f.maker) for f in through.fills] == [(D("0.40"), D("4"), True)]
        assert through.fills[0].filled_at == T0 + timedelta(seconds=1)

        [waiting] = apply_prints([resting], [_print("0.40", "5")], PLAIN)
        assert (waiting.filled, waiting.queue_ahead) == (ZERO, D("1"))
        [reached] = apply_prints([waiting], [_print("0.40", "5", after=2)], PLAIN)
        assert (reached.filled, reached.queue_ahead) == (D("4"), ZERO)

    def test_a_print_above_the_price_or_by_the_same_side_reaches_nobody(self) -> None:
        orders = [_order()]
        prints = [_print("0.41", "50"), _print("0.40", "50", taker=YES)]
        assert _filled(apply_prints(orders, prints, PLAIN)) == {"a": 0}

    @pytest.mark.parametrize(("action", "side"), [(BUY, NO), (SELL, YES)])
    def test_an_ask_fills_from_takers_paying_its_price_or_more(
        self, action: ContractAction, side: ContractSide
    ) -> None:
        """Both acquire NO, at 0.60 when the YES price is 0.40."""
        ask = _order(action=action, side=side)
        prints = [_print("0.39", "3", taker=YES), _print("0.44", "4", taker=YES, after=2)]
        [after] = apply_prints([ask], prints, PLAIN)
        assert [(f.price, f.count) for f in after.fills] == [(D("0.60"), D("4"))]

    def test_one_print_is_shared_once_across_orders(self) -> None:
        """Best price first, then the oldest, and never more than the print traded."""
        orders = [
            _order("old", yes_price="0.40", count="5"),
            _order("new", yes_price="0.40", count="5"),
            _order("best", yes_price="0.42", count="5"),
        ]
        after = apply_prints(orders, [_print("0.38", "8")], PLAIN)
        assert _filled(after) == {"best": D("5"), "old": D("3"), "new": 0}

    @pytest.mark.parametrize("first_price", ["0.41", "0.40"], ids=["better", "older"])
    def test_what_one_order_took_doesnt_shorten_the_queue_ahead_of_the_next(
        self, first_price: str
    ) -> None:
        """A sale of 100 gives 30 to the first order and so only 70 to the 100 waiting
        ahead of the second; the next 50 give 30 to those and 20 to the second."""
        orders = [
            _order("first", yes_price=first_price, count="30"),
            _order("second", yes_price="0.40", count="50", ahead="100"),
        ]
        sales = [_print("0.40", "100"), _print("0.40", "50", after=2)]
        assert _filled(apply_prints(orders, sales, PLAIN)) == {"first": D("30"), "second": D("20")}

    def test_what_a_better_order_took_above_its_price_waits_ahead_too(self) -> None:
        """The 30 bids at 0.41 that our order stood in for would still be there when the
        sales reach 0.40."""
        orders = [
            _order("first", yes_price="0.41", count="30"),
            _order("second", yes_price="0.40", count="50"),
        ]
        sales = [_print("0.41", "30"), _print("0.40", "40", after=2)]
        assert _filled(apply_prints(orders, sales, PLAIN)) == {"first": D("30"), "second": D("10")}

    def test_a_print_from_before_the_checkpoint_doesnt_move_it_back(self) -> None:
        """Or a trade between the two could fill an order placed after it."""
        before = [_print("0.90", "1", after=-5)]
        [after] = apply_prints([_order()], before, PLAIN)
        assert after.tape_at == T0

    def test_print_not_later_than_checkpoint_does_nothing(self) -> None:
        prints = [_print("0.30", "4", after=-1), _print("0.30", "4", after=0)]
        assert _filled(apply_prints([_order()], prints, PLAIN)) == {"a": 0}

    def test_the_same_prints_again_change_nothing(self) -> None:
        """Trades sharing a time are one taker's sweep: each counts once, and the
        checkpoint passes them for an order none of them reached too."""
        sweep = [_print("0.40", "3"), _print("0.39", "2"), _print("0.38", "1", after=5)]
        orders = [_order(ahead="4"), _order("low", yes_price="0.10")]

        once = apply_prints(orders, sweep, PLAIN)

        assert _filled(once) == {"a": D("3"), "low": 0}
        assert {o.tape_at for o in once} == {T0 + timedelta(seconds=5)}
        assert apply_prints(once, sweep, PLAIN) == once

    def test_a_filled_order_is_executed(self) -> None:
        [after] = apply_prints([_order(count="4")], [_print("0.30", "9")], PLAIN)
        assert after.status is ContractOrderStatus.EXECUTED
        assert (after.filled, after.remaining) == (D("4"), ZERO)


class TestCross:
    def test_crossed_resting_order_fills_at_own_price_as_maker(self) -> None:
        """An offer that comes in under a resting bid meets it at the bid's price."""
        book = _book(no={"0.63": "4", "0.60": "3", "0.55": "9"})
        [after], taken = cross([_order(yes_price="0.40", ahead="50")], book, {}, PLAIN, T0)

        assert [(f.price, f.count, f.maker) for f in after.fills] == [(D("0.40"), D("7"), True)]
        assert taken == {(NO, D("0.63")): D("4"), (NO, D("0.60")): D("3")}
        # What it took is gone for the next look at the same book.
        assert cross([after], book, taken, PLAIN, T0) == ([after], taken)

    def test_two_orders_dont_share_an_offer(self) -> None:
        orders = [_order("low", yes_price="0.41"), _order("best", yes_price="0.42", count="3")]
        after, _ = cross(orders, _book(no={"0.60": "5"}), {}, PLAIN, T0)
        assert _filled(after) == {"best": D("3"), "low": D("2")}

    def test_an_uncrossed_book_fills_nobody(self) -> None:
        book = _book(yes={"0.40": "9"}, no={"0.59": "9"})
        assert _filled(cross([_order()], book, {}, PLAIN, T0)[0]) == {"a": 0}


class TestArrive:
    @pytest.mark.parametrize("limit", ["0.38", "0.40"], ids=["through", "touching"])
    def test_an_order_stops_at_the_best_of_our_own(self, limit: str) -> None:
        """Our bids wait at 0.37 and 0.40, other people's at 0.41 and 0.39. A sale takes
        the three at 0.41, and what meets our 0.40 is canceled, not left to rest."""
        ours = [_order("low", yes_price="0.37"), _order("best", yes_price="0.40")]
        look = Look(_book(yes={"0.41": "3", "0.39": "50"}), T0, {}, ours)
        sale = _order("sale", yes_price=limit, action=SELL)
        sale, _ = arrive(sale, ContractTimeInForce.GTC, look, PLAIN)
        assert (sale.filled, sale.status) == (D(3), ContractOrderStatus.CANCELED)

    def test_an_order_filled_whole_is_executed_whatever_its_time_in_force(self) -> None:
        """Canceling what remains of it changes nothing."""
        look = Look(_book(yes={"0.41": "50"}), T0, {}, [])
        sale = _order("sale", yes_price="0.40", action=SELL)
        sale, _ = arrive(sale, ContractTimeInForce.IOC, look, PLAIN)
        assert (sale.filled, sale.status) == (D(10), ContractOrderStatus.EXECUTED)


class TestQueueAndFee:
    def test_size_ahead_is_what_its_own_side_shows_at_its_price(self) -> None:
        book = _book(yes={"0.40": "12"}, no={"0.60": "30"})
        assert size_ahead(book, YES, D("0.40")) == D("12")
        assert size_ahead(book, NO, D("0.60")) == D("30")
        assert size_ahead(book, YES, D("0.39")) == 0

    def test_fee_is_the_published_formula_to_the_hundredth_of_a_cent(self) -> None:
        """Rounded up: 0.0032089 is charged as 0.0033."""
        assert fee(PLAIN, D("0.40"), D("7"), maker=False) == D("0.1176")
        assert fee(PLAIN, D("0.845"), D("0.35"), maker=False) == D("0.0033")
        half = Series(fee_type="quadratic", fee_multiplier=D("0.5"))
        assert fee(half, D("0.40"), D("7"), maker=False) == D("0.0588")

    def test_a_maker_pays_only_where_the_series_charges_makers(self) -> None:
        assert fee(PLAIN, D("0.40"), D("10"), maker=True) == 0
        assert fee(Series(fee_type="flat"), D("0.40"), D("10"), maker=True) == 0
        charged = Series(fee_type="quadratic_with_maker_fees")
        assert fee(charged, D("0.40"), D("10"), maker=True) == D("0.042")

    def test_combo_makers_pay_half_the_taker_fee(self) -> None:
        """Twice what makers pay on the other series that charge them."""
        combo = Series(fee_type="quadratic_with_combo_maker_fees")
        assert fee(combo, D("0.40"), D("100"), maker=True) == D("0.84")
        assert fee(combo, D("0.40"), D("100"), maker=False) == D("1.68")
