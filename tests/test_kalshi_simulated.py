"""Paper trading on the simulated Kalshi venue, through the real order tools and
reconciliation, over the live exchange's public paths only: ``KalshiRoutes`` raises on any
other, so nothing the simulated venue does here can reach ``/portfolio``."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import structlog
from fastmcp.exceptions import ToolError
from structlog.testing import capture_logs

from printer.brokers import BROKERS, BrokerName
from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.client import KalshiAPIError
from printer.brokers.kalshi.simulated import SimulatedKalshiBroker
from printer.config import Settings
from printer.core.manager import LiquidationResult, StrategyManager
from printer.core.reconciliation import ReconciliationError, run_reconciliation
from printer.mcp.responses import CancelStatus, PredictionOrderResult
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.state import PredictionServerState
from printer.mcp.tools.market.prediction import get_orderbook, place_prediction_order
from printer.mcp.tools.orders import cancel_order
from printer.support.types import MarketType
from printer.support.utils import ZERO
from printer.tracking.models import SessionStatus, SimPosition
from printer.tracking.store import TrackingStore
from printer.trading.prediction import (
    ContractAction,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractSide,
)
from tests.helpers import (
    KalshiRoutes,
    kalshi_broker_over,
    kalshi_test_pem,
    make_base_state_kwargs,
    make_ctx,
    make_kalshi_settings,
    mock_mcp_host,
    mock_response,
    seed_bought,
)

D = Decimal
SESSION = "test-session"
TICKER = "KXEXAMPLE-26-A"
# Recent enough that the tape never continues into Kalshi's archive.
T0 = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=10)


def _settings(**overrides: object) -> Settings:
    """Paper, on the simulated venue, with no Kalshi keys."""
    return make_kalshi_settings(
        kalshi_paper_venue="simulated",
        kalshi_api_key_id="",
        kalshi_private_key="",
        **overrides,
    )


def _print(yes_price: str, count: str, *, taker: str = "no", after: float) -> dict[str, object]:
    """A public trade *after* seconds past T0; by default someone selling YES."""
    return {
        "trade_id": f"t-{after}-{yes_price}",
        "ticker": TICKER,
        "taker_side": taker,
        "count_fp": count,
        "yes_price_dollars": yes_price,
        "no_price_dollars": str(1 - D(yes_price)),
        "created_time": (T0 + timedelta(seconds=after)).isoformat(),
    }


class _Exchange(KalshiRoutes):
    """The live exchange's public API, as one market's tests set it."""

    def __init__(self) -> None:
        super().__init__(
            {
                "/exchange/status": mock_response(json_data={"trading_active": True}),
                "/historical/markets": mock_response(json_data={"markets": []}),
                "/events/KXEXAMPLE-26": mock_response(
                    json_data={"event": {"event_ticker": "KXEXAMPLE-26", "series_ticker": "KXEX"}}
                ),
                "/series/KXEX": mock_response(
                    json_data={"series": {"ticker": "KXEX", "fee_type": "quadratic"}}
                ),
            }
        )
        self.market()
        self.book()
        self.tape()

    def serve(self, path: str, *responses: httpx.Response) -> None:
        self._routes[path] = list(responses)

    def market(self, ticker: str = TICKER, **fields: object) -> None:
        row = {
            "ticker": ticker,
            "event_ticker": "KXEXAMPLE-26",
            "status": "active",
            "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}],
        } | fields
        self.serve("/markets", mock_response(json_data={"markets": [row]}))
        self.serve(f"/markets/{ticker}", mock_response(json_data={"market": row}))

    def book(
        self,
        *,
        yes: dict[str, str] | None = None,
        no: dict[str, str] | None = None,
        at: datetime = T0,
        ticker: str = TICKER,
    ) -> None:
        """Bids by price, as the exchange lists them: worst first."""
        levels = {
            "yes_dollars": sorted((yes or {}).items()),
            "no_dollars": sorted((no or {}).items()),
        }
        response = mock_response(json_data={"orderbook_fp": levels})
        response.headers["Date"] = format_datetime(at, usegmt=True)
        self.serve(f"/markets/{ticker}/orderbook", response)

    def tape(self, *prints: dict[str, object]) -> None:
        """The market's trades, newest first."""
        self.serve("/markets/trades", mock_response(json_data={"trades": prints[::-1]}))


def _broker(exchange: _Exchange, store: TrackingStore, **settings: object) -> SimulatedKalshiBroker:
    broker = SimulatedKalshiBroker(_settings(**settings), store)
    broker._client._http = httpx.AsyncClient(transport=httpx.MockTransport(exchange))
    return broker


@pytest.fixture(autouse=True)
def _advance_on_every_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("printer.brokers.kalshi.simulated._ADVANCE_SECONDS", 0)


@pytest.fixture
def exchange() -> _Exchange:
    return _Exchange()


@pytest.fixture
async def state(exchange: _Exchange, tracking_store: TrackingStore) -> PredictionServerState:
    """A prediction session's tools on the simulated venue."""
    await tracking_store.create_session(SESSION, "test-strategy", "t", "t", MarketType.PREDICTION)
    base = await make_base_state_kwargs(tracking_store, settings_factory=_settings)
    return PredictionServerState(**base, broker=_broker(exchange, tracking_store))


async def _place(
    state: PredictionServerState,
    count: float,
    yes_price: float,
    *,
    action: str = "buy",
    side: str = "yes",
    tif: str = "gtc",
    ticker: str = TICKER,
) -> PredictionOrderResult:
    order: dict[str, Any] = {"action": action, "side": side, "tif": tif}
    return await place_prediction_order(
        ticker=ticker, count=count, yes_price=yes_price, ctx=make_ctx(state), **order
    )


def _buy(
    ticker: str, count: int, yes_price: str, *, side: ContractSide = ContractSide.YES
) -> ContractOrderRequest:
    """A buy as another session's tools would send it."""
    return ContractOrderRequest(
        ticker=ticker,
        action=ContractAction.BUY,
        side=side,
        count=D(count),
        yes_price=D(yes_price),
    )


async def _reconcile(state: PredictionServerState, *, full: bool = True) -> list[Any]:
    """One reconcile pass: its log. Fails on any alert it sends."""
    alerts = MagicMock()
    with capture_logs() as logs:
        await run_reconciliation(
            state.tracker,
            state.settings,
            structlog.get_logger(),
            brokers={BrokerName.KALSHI: state.broker},
            full=full,
            alert_manager=alerts,
        )
    alerts.send_nowait.assert_not_called()
    return logs


async def _held(state: PredictionServerState, side: str = "yes") -> Decimal:
    position = await state.virtual_book.get_position(SESSION, f"{TICKER}:{side}")
    return position.qty if position is not None else D(0)


class TestTaking:
    async def test_taker_order_fills_and_books_through_the_order_tool(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Eight YES at up to 0.42: five offered at 0.40 and three of the ten at 0.42."""
        exchange.book(no={"0.60": "5.00", "0.58": "10.00", "0.55": "90.00"})

        order = await _place(state, 8, 0.42)

        assert (order.status, order.filled_count) == (ContractOrderStatus.EXECUTED, D(8))
        assert order.avg_fill_price == D("0.4075")
        [row] = await state.tracker.get_orders(state.cycle_id or "")
        # 7% of 5 x 0.40 x 0.60, and of 3 x 0.42 x 0.58 rounded up to 0.0512.
        fees = D("0.084") + D("0.0512")
        assert (row.order_id, row.status, row.total_fees) == (order.order_id, "executed", fees)
        position = await state.virtual_book.get_position(SESSION, f"{TICKER}:yes")
        assert position is not None
        assert (position.qty, position.avg_entry_price) == (D(8), D("0.4075"))

        logs = await _reconcile(state)
        assert not [e for e in logs if e["event"] == "position_drift"]
        _, buying_power, cash = await state.broker.get_account_summary()
        # The exchange reads an account in whole cents: 100,000 less 3.26 and 0.1352.
        assert cash == buying_power == D("99996.60")

    async def test_what_an_ioc_cant_fill_is_canceled(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.30": "4.00"})
        order = await _place(state, 9, 0.30, side="no", tif="ioc")
        assert (order.status, order.filled_count, order.remaining_count) == (
            ContractOrderStatus.CANCELED,
            D(4),
            ZERO,
        )
        assert order.avg_fill_price == D("0.70")
        assert await _held(state, "no") == D(4)

    async def test_two_orders_at_once_cannot_take_the_same_contracts(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(no={"0.60": "5.00"})
        request = _buy(TICKER, 4, "0.40")
        orders = await asyncio.gather(*(state.broker.submit_order(request) for _ in range(3)))
        assert sorted(o.filled_count for o in orders) == [0, 1, 4]

    async def test_two_markets_at_once_cannot_spend_the_same_cash(
        self, exchange: _Exchange, tracking_store: TrackingStore
    ) -> None:
        broker = _broker(exchange, tracking_store, kalshi_paper_balance=D(5))
        other = "KXEXAMPLE-26-B"
        exchange.book(ticker=other)
        exchange.market(other)

        # One market row answers for either ticker: only its status and event are read.
        results = await asyncio.gather(
            *(broker.submit_order(_buy(t, 10, "0.40")) for t in (TICKER, other)),
            return_exceptions=True,
        )
        refused = [r for r in results if isinstance(r, KalshiAPIError)]
        assert [r.error_code() for r in refused] == ["insufficient_balance"]

    async def test_a_fill_during_the_balance_check_is_not_missed(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A resting buy that fills in another market while an order's balance is read is
        still held against it: here $4 of the account's $5."""
        broker = _broker(exchange, state.tracker, kalshi_paper_balance=D(5))
        await broker.submit_order(_buy(TICKER, 10, "0.40"))
        read = state.tracker.get_sim_account

        async def read_then_fill() -> tuple[Decimal, list[SimPosition]]:
            account = await read()
            monkeypatch.setattr(state.tracker, "get_sim_account", read)
            exchange.tape(_print("0.30", "10.00", after=20))
            await broker.get_orders()
            return account

        monkeypatch.setattr(state.tracker, "get_sim_account", read_then_fill)
        other = "KXEXAMPLE-26-B"
        exchange.book(ticker=other)
        row = {"ticker": other, "event_ticker": "KXEXAMPLE-26"}
        exchange.serve(f"/markets/{other}", mock_response(json_data={"market": row}))

        with pytest.raises(KalshiAPIError, match="insufficient_balance"):
            await broker.submit_order(_buy(other, 10, "0.40"))
        assert (await broker.get_account_summary())[2] == D(1)

    async def test_a_close_sells_what_is_held(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.35": "50.00"}, no={"0.60": "50.00"})
        await _place(state, 6, 0.40)
        info = await state.broker.close_position(
            f"{TICKER}:yes", D(6), is_long=True, client_order_id="close-1"
        )
        assert (info.status, info.filled_qty, info.filled_avg_price) == (
            "executed",
            D(6),
            D("0.35"),
        )
        assert await state.broker.get_positions() == []


class TestMeetingItsOwnOrder:
    """The exchange stops an order at another resting in the same account and cancels the
    rest of it, as the order tool's description says."""

    async def test_a_sale_is_canceled_at_the_accounts_own_bid(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Nothing fills from others at its bid's price either: they may be behind it."""
        exchange.book(yes={"0.39": "7.00", "0.38": "100.00"}, no={"0.60": "5.00"})
        await _place(state, 5, 0.40)
        exchange.book(yes={"0.39": "7.00", "0.38": "100.00"})
        bid = await _place(state, 10, 0.39)

        sold = await _place(state, 5, 0.38, action="sell")

        assert (sold.status, sold.filled_count, sold.remaining_count) == (
            ContractOrderStatus.CANCELED,
            ZERO,
            ZERO,
        )
        assert await _held(state) == D(5)
        read = await state.broker.get_order(bid.order_id)
        assert (read.status, read.filled_count) == (ContractOrderStatus.RESTING, ZERO)

    async def test_what_is_priced_better_than_its_own_fills_first(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.41": "3.00", "0.38": "100.00"}, no={"0.58": "5.00"})
        await _place(state, 5, 0.42)
        exchange.book(yes={"0.41": "3.00", "0.38": "100.00"})
        await _place(state, 10, 0.39)

        sold = await _place(state, 5, 0.38, action="sell")

        assert (sold.status, sold.filled_count, sold.avg_fill_price) == (
            ContractOrderStatus.CANCELED,
            D(3),
            D("0.41"),
        )

    async def test_an_order_filled_before_it_gets_there_is_executed(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.41": "9.00"}, no={"0.58": "5.00"})
        await _place(state, 5, 0.42)
        exchange.book(yes={"0.41": "9.00"})
        await _place(state, 10, 0.39)
        sold = await _place(state, 5, 0.38, action="sell", tif="fok")
        assert (sold.status, sold.filled_count) == (ContractOrderStatus.EXECUTED, D(5))

    async def test_a_fill_or_kill_it_would_cut_short_is_refused(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.41": "3.00", "0.38": "100.00"}, no={"0.58": "5.00"})
        await _place(state, 5, 0.42)
        exchange.book(yes={"0.41": "3.00", "0.38": "100.00"})
        await _place(state, 10, 0.39)
        with pytest.raises(ToolError, match="fill_or_kill_insufficient_resting_volume"):
            await _place(state, 5, 0.38, action="sell", tif="fok")
        assert await _held(state) == D(5)


class TestResting:
    async def test_resting_order_fills_from_a_later_print(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Behind six contracts at its price, it gets the last two of the eight that trade
        there, at its own price and with no maker fee."""
        exchange.book(yes={"0.40": "6.00"}, no={"0.55": "9.00"})
        order = await _place(state, 10, 0.40)
        assert (order.status, order.remaining_count) == (ContractOrderStatus.RESTING, D(10))

        exchange.tape(_print("0.40", "8.00", after=20))
        await _reconcile(state, full=False)

        [row] = await state.tracker.get_pending_session_orders(SESSION)
        assert (row.status, row.filled_qty, row.filled_avg_price, row.total_fees) == (
            "resting",
            D(2),
            D("0.40"),
            ZERO,
        )
        assert await _held(state) == D(2)

    async def test_restart_resumes_a_partly_filled_order(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        await _place(state, 10, 0.40)
        first = _print("0.39", "4.00", after=20)
        exchange.tape(first)
        await _reconcile(state)
        assert await _held(state) == D(4)

        state.broker = _broker(exchange, state.tracker)
        exchange.tape(first, _print("0.38", "50.00", after=90))
        await _reconcile(state)

        assert await _held(state) == D(10)
        assert await state.tracker.get_pending_session_orders(SESSION) == []
        fills = await state.tracker.get_fill_events_for_replay(SESSION)
        assert [f.fill_qty for f in fills] == [D(4), D(6)]

    async def test_rereading_the_tape_changes_nothing(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """The tape is read from the whole second, so its first prints come again."""
        exchange.book(yes={"0.40": "5.00"})
        await _place(state, 10, 0.40)
        exchange.tape(_print("0.40", "3.00", after=20.2), _print("0.40", "4.00", after=20.7))
        for _ in range(3):
            await _reconcile(state)
        assert await _held(state) == D(2)
        [working] = await state.tracker.get_working_sim_orders(TICKER)
        assert working.queue_ahead == 0

    async def test_long_tape_is_read_whole_before_any_print_applies(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pages come newest first, so stopping early would drop the oldest prints and
        never go back for them. A page that fails leaves everything for the next pass."""
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        await _place(state, 10, 0.40)
        newest = {"trades": [_print("0.39", "3.00", after=60)], "cursor": "older"}
        oldest = {"trades": [_print("0.38", "2.00", after=20)]}
        down = mock_response(503, {"error": {"code": "service_unavailable"}})
        exchange.serve("/markets/trades", mock_response(json_data=newest), down)

        with pytest.raises(ReconciliationError):
            await _reconcile(state)
        [untouched] = await state.tracker.get_working_sim_orders(TICKER)
        assert untouched.fills == ()

        exchange.serve(
            "/markets/trades", mock_response(json_data=newest), mock_response(json_data=oldest)
        )
        await _reconcile(state)
        [working] = await state.tracker.get_working_sim_orders(TICKER)
        assert [(f.count, f.filled_at) for f in working.fills] == [
            (D(2), T0 + timedelta(seconds=20)),
            (D(3), T0 + timedelta(seconds=60)),
        ]

    async def test_the_tape_is_read_from_the_second_of_the_checkpoint(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """The exchange takes whole seconds: from the next one, trades later in the same
        second as the checkpoint would never be read."""
        await _place(state, 10, 0.40)
        exchange.tape(_print("0.45", "1.00", after=20.7))
        for _ in range(2):
            await _reconcile(state)
        bounds = [params["min_ts"] for path, params in exchange.calls if path == "/markets/trades"]
        start = int(T0.timestamp())
        assert bounds == [str(start + 1), str(start + 20)]

    async def test_a_trade_on_two_pages_fills_once(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """A trade that lands between two page reads can push an older one onto both."""
        await _place(state, 10, 0.40)
        older, newer = _print("0.38", "2.00", after=20), _print("0.39", "3.00", after=60)
        exchange.serve(
            "/markets/trades",
            mock_response(json_data={"trades": [newer, older], "cursor": "next"}),
            mock_response(json_data={"trades": [older]}),
        )
        await _reconcile(state)
        assert await _held(state) == D(5)

    async def test_prints_before_the_order_started_do_not_fill_it(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """The start is the exchange's clock, rounded up a second: this host's own, ten
        minutes ahead here, plays no part."""
        await _place(state, 10, 0.40)
        exchange.tape(_print("0.30", "5.00", after=-3), _print("0.30", "5.00", after=0.9))
        await _reconcile(state)
        assert await _held(state) == 0

        exchange.tape(_print("0.30", "5.00", after=1.1))
        await _reconcile(state)
        assert await _held(state) == D(5)

    async def test_a_save_that_fails_leaves_the_tape_unread(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Half a save would keep a fill whose trade is then read again, or lose one whose
        trade isn't."""
        await _place(state, 10, 0.40)
        exchange.tape(_print("0.39", "4.00", after=20), _print("0.38", "9.00", after=30))
        full = RuntimeError("database or disk is full")
        with monkeypatch.context() as patched:
            add_fill = AsyncMock(side_effect=[None, full])
            patched.setattr(state.tracker, "_add_sim_fill", add_fill)
            with pytest.raises(ReconciliationError):
                await _reconcile(state)
        [untouched] = await state.tracker.get_working_sim_orders()
        assert (untouched.fills, untouched.tape_at) == ((), T0 + timedelta(seconds=1))

        await _reconcile(state)
        assert await _held(state) == D(10)

    async def test_an_order_the_book_lost_comes_back_with_its_fills(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The venue took the order and Printer failed to save it: a full pass finds it by
        the client id it was sent with."""
        exchange.book(no={"0.60": "4.00"})
        with monkeypatch.context() as patched:
            failing = AsyncMock(side_effect=RuntimeError("database or disk is full"))
            patched.setattr(state.virtual_book, "record_order", failing)
            order = await _place(state, 10, 0.40)
        assert await _held(state) == ZERO

        await run_reconciliation(
            state.tracker,
            state.settings,
            structlog.get_logger(),
            brokers={BrokerName.KALSHI: state.broker},
            session_ids={SESSION},
        )

        [row] = await state.tracker.get_pending_session_orders(SESSION)
        assert (row.order_id, row.filled_qty) == (order.order_id, D(4))
        assert await _held(state) == D(4)

    async def test_orders_are_listed_from_the_time_asked(
        self, state: PredictionServerState
    ) -> None:
        order = await _place(state, 10, 0.40)
        now = int(datetime.now(UTC).timestamp())
        assert [o.order_id for o in await state.broker.get_orders(min_ts=now - 60)] == [
            order.order_id
        ]
        assert await state.broker.get_orders(min_ts=now + 60) == []

    async def test_an_offer_that_crosses_it_fills_it_at_its_own_price(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(yes={"0.38": "9.00"}, no={"0.55": "9.00"})
        await _place(state, 10, 0.40)
        exchange.book(yes={"0.38": "9.00"}, no={"0.63": "4.00"}, at=T0 + timedelta(seconds=30))
        for _ in range(2):
            await _reconcile(state)
        [row] = await state.tracker.get_pending_session_orders(SESSION)
        assert (row.filled_qty, row.filled_avg_price) == (D(4), D("0.40"))

    async def test_the_book_gives_only_what_the_tape_left_to_fill(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """In one pass: four of ten from a trade, then six of the eight now offered."""
        order = await _place(state, 10, 0.40)
        exchange.tape(_print("0.39", "4.00", after=20))
        exchange.book(no={"0.62": "8.00"}, at=T0 + timedelta(seconds=30))
        await _reconcile(state)

        journaled = await state.tracker.get_sim_order(order.order_id)
        assert journaled is not None
        assert [f.count for f in journaled.fills] == [D(4), D(6)]
        assert await _held(state) == D(10)
        assert await state.tracker.get_sim_taken(TICKER) == {(ContractSide.NO, D("0.62")): D(6)}

    async def test_a_new_order_leaves_an_offer_to_the_older_one_it_met(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Ten offered at 0.45 met the bid at 0.50 when they came, before the next buy."""
        first = await _place(state, 10, 0.50)
        exchange.book(no={"0.55": "10.00"}, at=T0 + timedelta(seconds=20))

        second = await _place(state, 10, 0.47)

        assert (second.status, second.filled_count) == (ContractOrderStatus.RESTING, ZERO)
        read = await state.broker.get_order(first.order_id)
        assert (read.filled_count, read.maker_fill_cost) == (D(10), D(5))
        await _reconcile(state)
        assert await _held(state) == D(10)

    @pytest.mark.parametrize("status", ["closed", "inactive"])
    async def test_resting_order_is_cancelled_when_its_market_closes(
        self, exchange: _Exchange, state: PredictionServerState, status: str
    ) -> None:
        """Or halts, since the exchange cancels what rests before trading resumes. The
        trades from before then count first."""
        order = await _place(state, 10, 0.40)
        exchange.market(status=status)
        exchange.tape(_print("0.37", "3.00", after=20))
        await _reconcile(state)
        assert await state.tracker.get_pending_session_orders(SESSION) == []
        read = await state.broker.get_order(order.order_id)
        assert (read.status, read.filled_count, read.remaining_count) == (
            ContractOrderStatus.CANCELED,
            D(3),
            ZERO,
        )
        assert await _held(state) == D(3)

    async def test_a_market_that_cant_be_read_cancels_nothing(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Neither a failed status read nor an answer without the market is a close."""
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        await _place(state, 10, 0.40)
        exchange.serve("/markets", mock_response(503, {"error": {"code": "unavailable"}}))
        with pytest.raises(ReconciliationError):
            await _reconcile(state)
        exchange.serve("/markets", mock_response(json_data={"markets": []}))
        await _reconcile(state)
        [working] = await state.tracker.get_working_sim_orders(TICKER)
        assert working.status is ContractOrderStatus.RESTING

    @pytest.mark.parametrize("refused", ["/markets", "/markets/trades"])
    async def test_a_market_is_read_once_in_thirty_seconds(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
        refused: str,
    ) -> None:
        """Counted from the attempt, so one that failed isn't repeated on every pass."""
        monkeypatch.setattr("printer.brokers.kalshi.simulated._ADVANCE_SECONDS", 30)
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        await _place(state, 10, 0.40)
        exchange.serve(refused, mock_response(503, {"error": {"code": "unavailable"}}))
        with pytest.raises(ReconciliationError):
            await _reconcile(state)

        exchange.market()
        exchange.tape(_print("0.30", "5.00", after=20))
        await _reconcile(state)
        assert await _held(state) == 0

    async def test_the_passes_in_between_dont_put_off_a_markets_next_read(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A trade just after one read fills the order thirty seconds on, with a pass every
        five. Put off by each, the market would never be read again, and nothing would say so."""
        clock = SimpleNamespace(now=0)
        clock.monotonic = lambda: clock.now
        monkeypatch.setattr("printer.brokers.kalshi.simulated.time", clock)
        monkeypatch.setattr("printer.brokers.kalshi.simulated._ADVANCE_SECONDS", 30)
        await _place(state, 10, 0.40)
        await _reconcile(state, full=False)
        exchange.tape(_print("0.35", "6.00", after=2))

        held = {}
        for seconds in range(5, 35, 5):
            clock.now = seconds
            await _reconcile(state, full=False)
            held[seconds] = await _held(state)
        assert held == {5: 0, 10: 0, 15: 0, 20: 0, 25: 0, 30: 6}

    async def test_after_a_long_round_the_next_pass_books_its_fills(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Forty markets at a second a read outlast the thirty seconds, and the one the
        exchange refuses fails that pass. All still work an order, and none is due again."""
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        tickers = [TICKER, *(f"KXEXAMPLE-26-B{n}" for n in range(39))]
        for ticker in tickers:
            exchange.market(ticker)
            exchange.book(ticker=ticker)
            await _place(state, 10, 0.40, ticker=ticker)
        row = {"event_ticker": "KXEXAMPLE-26", "status": "active"}
        rows = [row | {"ticker": ticker} for ticker in tickers]
        exchange.serve("/markets", mock_response(json_data={"markets": rows}))
        exchange.tape(_print("0.30", "4.00", after=20))
        exchange.serve(
            f"/markets/{tickers[-1]}/orderbook",
            mock_response(429, {"error": {"code": "too_many_requests"}}),
        )
        monkeypatch.setattr("printer.brokers.kalshi.simulated._ADVANCE_SECONDS", 30)
        clock = SimpleNamespace(monotonic=lambda: len(exchange.calls))
        monkeypatch.setattr("printer.brokers.kalshi.simulated.time", clock)

        with pytest.raises(ReconciliationError):
            await _reconcile(state, full=False)
        assert await _held(state) == 0
        await _reconcile(state, full=False)
        assert await _held(state) == D(4)

    async def test_cancel_books_a_print_that_came_first(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A trade through its price moments earlier beats the cancel, throttle or not."""
        monkeypatch.setattr("printer.brokers.kalshi.simulated._ADVANCE_SECONDS", 30)
        order = await _place(state, 10, 0.40)
        await _reconcile(state)
        exchange.tape(_print("0.38", "4.00", after=20))

        canceled: CancelStatus = await cancel_order(order_id=order.order_id, ctx=make_ctx(state))

        assert canceled.status == "canceled"
        assert canceled.warning is not None
        assert "4 of 10 filled before the cancel" in canceled.warning
        await _reconcile(state)
        assert await _held(state) == D(4)
        # Nothing is left to cancel again.
        assert await state.broker.cancel_order(order.order_id, symbol=f"{TICKER}:yes") is None


class TestSettlement:
    @pytest.mark.parametrize(
        ("side", "outcome", "payout"),
        [
            ("yes", {"result": "yes", "settlement_value_dollars": "1.0000"}, "1"),
            ("yes", {"result": "no", "settlement_value_dollars": "0.0000"}, "0"),
            ("no", {"result": "no"}, "1"),
            ("yes", {"result": "scalar", "settlement_value_dollars": "0.2700"}, "0.27"),
            ("no", {"result": "scalar", "settlement_value_dollars": "0.0000"}, "1"),
        ],
        ids=["yes wins", "yes loses", "no wins", "scalar", "scalar at zero"],
    )
    async def test_finalized_market_pays_out_with_no_drift_and_a_clean_ledger(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        side: str,
        outcome: dict[str, object],
        payout: str,
    ) -> None:
        exchange.book(yes={"0.40": "50.00"}, no={"0.60": "50.00"})
        await _place(state, 10, 0.40, side=side)
        _, _, spent = await state.broker.get_account_summary()

        # Decided, and open to dispute: neither the book nor the account is paid yet.
        exchange.market(status="determined", **outcome)
        await _reconcile(state)
        assert await _held(state, side) == D(10)
        assert len(await state.broker.get_positions()) == 1
        assert (await state.broker.get_account_summary())[2] == spent

        exchange.market(status="finalized", **outcome)
        for _ in range(2):
            logs = await _reconcile(state)
            assert not [e for e in logs if e["event"] == "position_drift"]

        assert await _held(state, side) == 0
        [settled] = await state.tracker.get_session_settlements(SESSION)
        assert settled.settlement_price == D(payout)
        equity, _, cash = await state.broker.get_account_summary()
        assert cash == equity == spent + 10 * D(payout)
        assert await state.broker.get_positions() == []

    async def test_a_finalized_market_with_no_result_yet_pays_nothing(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(no={"0.60": "10.00"})
        await _place(state, 10, 0.40)
        exchange.market(status="finalized", result="")
        await _reconcile(state)
        [position] = await state.broker.get_positions()
        assert position.yes_count == await _held(state) == D(10)

    async def test_a_void_market_pays_back_what_was_paid_for_the_rest(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """The profit already taken stays, in the account as in the session's book."""
        exchange.book(no={"0.70": "50.00"})
        await _place(state, 10, 0.30)
        exchange.book(yes={"0.90": "50.00"})
        await _place(state, 9, 0.90, action="sell")
        # With no quote to mark it at, the last contract counts at the price paid.
        equity, _, _ = await state.broker.get_account_summary()

        exchange.market(status="finalized", result="void")
        await _reconcile(state)

        assert await _held(state) == ZERO
        realized = await state.virtual_book.get_total_realized_pnl(SESSION)
        assert realized == 9 * D("0.60") - D("0.147") - D("0.0567") == D("5.1963")
        summary = await state.broker.get_account_summary()
        assert summary == (equity,) * 3 == (D("100005.19"),) * 3


async def _stopped(state: PredictionServerState) -> StrategyManager:
    """A manager over the venue, the session stopped."""
    await state.tracker.complete_session(SESSION, SessionStatus.STOPPED)
    manager = StrategyManager(
        state.settings, state.tracker, credentials={}, clear_refs_fd=None, refused_keys={}
    )
    host = mock_mcp_host(kalshi=cast(AsyncMock, state.broker))
    manager.configure_mcp(RunContextRegistry(), "http://test-mcp", host=host)
    return manager


async def _liquidate(state: PredictionServerState) -> LiquidationResult | None:
    return await (await _stopped(state)).liquidate_session(SESSION)


class TestLiquidation:
    async def test_liquidating_a_session_flattens_it_and_the_account(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Its resting order canceled, with a trade that beat the cancel sold too."""
        exchange.book(yes={"0.35": "50.00"}, no={"0.60": "6.00"})
        await _place(state, 6, 0.40)
        await _place(state, 5, 0.30)
        exchange.tape(_print("0.29", "2.00", after=20))

        result = await _liquidate(state)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await _held(state) == ZERO
        assert await state.broker.get_positions() == []
        assert await state.tracker.get_working_sim_orders() == []

    @pytest.mark.parametrize("delete", [False, True], ids=["liquidate", "delete"])
    async def test_an_order_the_book_never_recorded_goes_too(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
        delete: bool,
    ) -> None:
        """The book is empty: the venue filled 4 of the session's order, whose save failed."""
        exchange.book(yes={"0.35": "50.00"}, no={"0.60": "4.00"})
        with monkeypatch.context() as patched:
            failing = AsyncMock(side_effect=RuntimeError("database or disk is full"))
            patched.setattr(state.virtual_book, "record_order", failing)
            await _place(state, 10, 0.40)
        manager = await _stopped(state)

        run = manager.delete_session if delete else manager.liquidate_session
        result = await run(SESSION)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await _held(state) == ZERO
        assert await state.broker.get_positions() == []
        assert await state.tracker.get_working_sim_orders() == []

    @pytest.mark.parametrize(
        ("side", "bought_at", "limit"), [("yes", 0.05, "0.001"), ("no", 0.95, "0.999")]
    )
    async def test_a_position_bid_under_a_cent_is_closed(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        side: str,
        bought_at: float,
        limit: str,
    ) -> None:
        """On a market in tenths of a cent at its ends."""
        exchange.market(
            price_ranges=[
                {"start": "0.0000", "end": "0.1000", "step": "0.0010"},
                {"start": "0.1000", "end": "0.9000", "step": "0.0100"},
                {"start": "0.9000", "end": "1.0000", "step": "0.0010"},
            ]
        )
        other = "no" if side == "yes" else "yes"
        exchange.book(**{other: {"0.9500": "50.00"}})
        await _place(state, 50, bought_at, side=side)
        exchange.book(**{side: {"0.0020": "100.00", "0.0040": "30.00"}})

        result = await _liquidate(state)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        assert await _held(state, side) == ZERO
        assert await state.broker.get_positions() == []
        [close, _] = await state.tracker.get_session_orders(SESSION)
        # 30 at 0.004 and 20 at 0.002.
        assert (close.limit_price, close.filled_avg_price) == (D(limit), D("0.0032"))


class TestAccount:
    async def test_equity_marks_positions_and_resting_buys_hold_cash(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.book(no={"0.60": "10.00"})
        await _place(state, 10, 0.40)
        await _place(state, 20, 0.30)
        await _place(state, 10, 0.70, action="sell")
        exchange.market(yes_bid_dollars="0.45", yes_ask_dollars="0.47")

        equity, buying_power, cash = await state.broker.get_account_summary()

        # 4 paid and a fee of 0.168, in whole cents.
        assert cash == D("99995.83")
        assert buying_power == cash - 6
        assert equity == cash + D("4.5")

    @pytest.mark.usefixtures("drift_clock")
    async def test_a_drift_alert_sends_nobody_to_correct_the_account(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Opposite contracts of one market in two sessions cancel out in the account. Only
        one session's are in the books here."""
        exchange.book(yes={"0.40": "50.00"}, no={"0.60": "50.00"})
        await _place(state, 5, 0.40)
        await state.broker.submit_order(_buy(TICKER, 5, "0.40", side=ContractSide.NO))
        alerts = MagicMock()
        for _ in range(2):
            await run_reconciliation(
                state.tracker,
                state.settings,
                structlog.get_logger(),
                brokers={BrokerName.KALSHI: state.broker},
                alert_manager=alerts,
            )
        [sent] = alerts.send_nowait.call_args_list
        assert sent.args[1] == "Position drift detected (Kalshi, 1 symbol(s))"
        assert sent.args[2].endswith(
            "This account is simulated, so there is nothing to correct at the broker."
        )

    async def test_an_order_can_spend_what_the_read_rounds_off(
        self, exchange: _Exchange, tracking_store: TrackingStore
    ) -> None:
        """4 for the contracts and 0.168 for the fee is all the account holds."""
        exchange.book(no={"0.60": "10.00"})
        broker = _broker(exchange, tracking_store, kalshi_paper_balance=D("4.168"))
        assert await broker.get_account_summary() == (D("4.16"),) * 3
        order = await broker.submit_order(_buy(TICKER, 10, "0.40"))
        assert order.status is ContractOrderStatus.EXECUTED
        assert await broker.get_account_summary() == (D(4), ZERO, ZERO)

    async def test_agent_book_shows_resting_orders_less_taken(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """As the exchange's book would after the same orders."""
        exchange.book(yes={"0.35": "7.00", "0.30": "5.00"}, no={"0.60": "10.00", "0.55": "9.00"})
        await _place(state, 4, 0.40)
        await _place(state, 3, 0.35)
        await _place(state, 2, 0.38)
        await _place(state, 4, 0.42, action="sell")
        # Another session's order shows too: the account is one.
        await state.broker.submit_order(_buy(TICKER, 1, "0.45", side=ContractSide.NO))

        book = await get_orderbook(ticker=TICKER, ctx=make_ctx(state))

        assert book.yes_bids == [
            (D("0.38"), D(2)),
            (D("0.35"), D(10)),
            (D("0.30"), D(5)),
        ]
        assert book.no_bids == [
            (D("0.60"), D(6)),
            (D("0.58"), D(4)),
            (D("0.55"), D(10)),
        ]

    async def test_what_left_the_book_holds_nothing_back_when_more_comes(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Eight of ten taken, then four left of the ten: they can hide four at most, and
        still only four once new offers make it ten again."""
        exchange.book(no={"0.60": "10.00"})
        await _place(state, 8, 0.40)
        seen = []
        for size in ("4.00", "10.00"):
            exchange.book(no={"0.60": size})
            seen.append((await get_orderbook(ticker=TICKER, ctx=make_ctx(state))).no_bids)
        assert seen == [[], [(D("0.60"), D(6))]]

    async def test_a_book_read_waits_for_an_order_on_its_way_in(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Read between the order's match and its save, the book would still show what
        the order took."""
        exchange.book(no={"0.60": "5.00"})
        save, saving, go_on = state.tracker.save_sim_orders, asyncio.Event(), asyncio.Event()

        async def paused_save(*args: Any) -> None:
            saving.set()
            await go_on.wait()
            await save(*args)

        monkeypatch.setattr(state.tracker, "save_sim_orders", paused_save)
        order = asyncio.create_task(state.broker.submit_order(_buy(TICKER, 5, "0.40")))
        await saving.wait()
        read = asyncio.create_task(state.broker.get_orderbook(TICKER))
        await asyncio.sleep(0.05)
        go_on.set()
        assert (await order).filled_count == D(5)
        assert (await read).no_bids == []

    async def test_agent_book_is_never_crossed_by_its_own_order(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """An offer under a resting bid meets it, as it would on the exchange, before the
        agent can read both."""
        await _place(state, 10, 0.40)
        exchange.book(no={"0.62": "4.00", "0.55": "1.00"})
        book = await get_orderbook(ticker=TICKER, ctx=make_ctx(state))
        assert (book.yes_bids, book.no_bids) == ([(D("0.40"), D(6))], [(D("0.55"), D(1))])
        await _reconcile(state)
        assert await _held(state) == D(4)


_BODY = 'Order submission failed: HTTP {}: {{"error":{{"code":"{}","message":"{}"}}}}'


class TestRefusals:
    @pytest.mark.parametrize(
        ("changes", "order", "refusal"),
        [
            *(
                (
                    {"status": status},
                    {"count": 1, "yes_price": 0.40},
                    _BODY.format(409, "market_inactive", "market inactive"),
                )
                for status in ("closed", "determined")
            ),
            (
                {"status": "finalized", "result": "yes"},
                {"count": 1, "yes_price": 0.40},
                _BODY.format(404, "market_not_found", "market not found"),
            ),
            (
                {},
                {"count": 250_000, "yes_price": 0.40},
                _BODY.format(400, "insufficient_balance", "insufficient balance"),
            ),
            (
                {},
                {"count": 1, "yes_price": 0.405},
                _BODY.format(400, "invalid_price", "invalid price")
                + " — yes_price 0.405 is off this market's price grid ($0.01 steps there); "
                "nearest valid: 0.40 or 0.41",
            ),
            (
                {},
                {"count": 9, "yes_price": 0.40, "tif": "fok"},
                _BODY.format(
                    409,
                    "fill_or_kill_insufficient_resting_volume",
                    "fill or kill insufficient resting volume",
                ),
            ),
        ],
        ids=[
            "closed market",
            "decided market",
            "finalized market",
            "short of cash",
            "off the grid",
            "fill-or-kill short of size",
        ],
    )
    async def test_refusals_read_as_the_exchanges(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        changes: dict[str, object],
        order: dict[str, Any],
        refusal: str,
    ) -> None:
        exchange.market(**changes)
        exchange.book(no={"0.60": "5.00"})
        with pytest.raises(ToolError) as refused:
            await _place(state, **order)
        assert str(refused.value) == refusal
        # Nothing of a refused order stays, at the venue or in the book.
        assert await state.tracker.get_sim_orders(since=T0) == []
        assert await state.tracker.get_pending_session_orders(SESSION) == []

    @pytest.mark.parametrize(
        ("status", "closes_in", "read_after"),
        [("closed", 3600, 3), ("active", 0, 1), ("active", 0, 0)],
        ids=["closed early, on an old list", "closed on time", "in the second it closes"],
    )
    async def test_an_order_after_the_close_is_refused_whatever_kalshi_cached(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        status: str,
        closes_in: int,
        read_after: int,
    ) -> None:
        """A cached market reads as active past its close. The book, never cached, carries
        the exchange's own time, and here still shows the offer the order would take."""
        closes = (T0 + timedelta(seconds=closes_in)).isoformat()
        exchange.market(status=status, close_time=closes)
        row = {"ticker": TICKER, "event_ticker": "KXEXAMPLE-26", "status": "active"}
        exchange.serve("/markets", mock_response(json_data={"markets": [row]}))
        exchange.book(no={"0.60": "5.00"}, at=T0 + timedelta(seconds=read_after))
        with pytest.raises(ToolError) as refused:
            await _place(state, 5, 0.40)
        assert str(refused.value) == _BODY.format(409, "market_inactive", "market inactive")
        assert await state.tracker.get_sim_orders(since=T0) == []

        exchange.market(close_time=T0.isoformat())
        exchange.book(no={"0.60": "5.00"}, at=T0 - timedelta(seconds=1))
        assert (await _place(state, 5, 0.40)).filled_count == D(5)

    async def test_an_order_reads_its_market_once(
        self, exchange: _Exchange, tracking_store: TrackingStore
    ) -> None:
        """With its book and the exchange's status; its fee terms are kept for an hour."""
        broker = _broker(exchange, tracking_store)
        each = ["/exchange/status", f"/markets/{TICKER}", f"/markets/{TICKER}/orderbook"]
        for once in (["/events/KXEXAMPLE-26", "/series/KXEX"], []):
            exchange.calls.clear()
            await broker.submit_order(_buy(TICKER, 1, "0.40"))
            assert sorted(exchange.paths) == sorted(each + once)

    async def test_a_trading_pause_refuses_on_its_own_index(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        statuses = [{"exchange_index": 2, "trading_active": False}]
        exchange.serve(
            "/exchange/status",
            mock_response(json_data={"trading_active": True, "exchange_index_statuses": statuses}),
        )
        await _place(state, 1, 0.40)
        exchange.market(exchange_index=2)
        with pytest.raises(ToolError) as refused:
            await _place(state, 1, 0.40)
        assert str(refused.value) == _BODY.format(409, "trading_is_paused", "trading is paused")

    @pytest.mark.parametrize("http_status", [200, 503])
    async def test_a_pause_refuses_whatever_http_status_it_is_told_with(
        self, exchange: _Exchange, state: PredictionServerState, http_status: int
    ) -> None:
        """For part of a pause the exchange answers 503, with the same flags and no list of
        indexes. Read as a failure, it would leave an order that went nowhere in doubt."""
        paused = {"exchange_active": False, "trading_active": False}
        exchange.serve("/exchange/status", mock_response(http_status, paused))
        exchange.market(exchange_index=2)
        exchange.calls.clear()
        with pytest.raises(ToolError) as refused:
            await _place(state, 1, 0.40)
        assert str(refused.value) == _BODY.format(409, "trading_is_paused", "trading is paused")
        assert exchange.paths.count("/exchange/status") == 1

    @pytest.mark.parametrize(
        "answer",
        [
            httpx.Response(503, text="<html>Service Unavailable</html>"),
            mock_response(503, {"error": {"code": "service_unavailable"}}),
            mock_response(503, {"exchange_active": True, "trading_active": True}),
        ],
        ids=["html", "error", "trading"],
    )
    async def test_a_failed_status_read_that_says_no_pause_is_a_failure(
        self,
        exchange: _Exchange,
        state: PredictionServerState,
        monkeypatch: pytest.MonkeyPatch,
        answer: httpx.Response,
    ) -> None:
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        exchange.serve("/exchange/status", answer)
        with pytest.raises(ToolError, match="Order outcome unknown"):
            await _place(state, 1, 0.40)
        assert exchange.paths.count("/exchange/status") == 3

    async def test_an_unknown_market_is_refused_as_not_found(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        exchange.serve(f"/markets/{TICKER}", mock_response(404, {"error": {"code": "not_found"}}))
        with pytest.raises(ToolError) as refused:
            await _place(state, 1, 0.40)
        assert str(refused.value) == _BODY.format(404, "market_not_found", "market not found")

    @pytest.mark.parametrize(
        "ticker",
        [f"../markets/{TICKER}", f"x/../{TICKER}", f"./{TICKER}", f"%4B{TICKER[1:]}"],
    )
    async def test_a_market_read_under_another_spelling_is_refused_as_not_found(
        self, exchange: _Exchange, state: PredictionServerState, ticker: str
    ) -> None:
        """Each is a path to the market, whose book here would fill the order at once."""
        exchange.book(no={"0.60": "5.00"})
        with pytest.raises(ToolError) as refused:
            await _place(state, 5, 0.40, ticker=ticker)
        assert exchange.paths.count(f"/markets/{TICKER}") >= 1
        assert str(refused.value) == _BODY.format(404, "market_not_found", "market not found")
        assert await state.tracker.get_sim_orders(since=T0) == []
        assert await state.tracker.get_session_orders(SESSION) == []

    @pytest.mark.parametrize(
        ("ticker", "answer"),
        [
            (TICKER.lower(), "market not found"),
            (f"{TICKER} ", "market not found"),
            ("KXEXAMPLE-26", "market not found"),
            (f"{TICKER}?x=1", "No orderbook data in response"),
            (f"{TICKER}/", "Expecting value"),
        ],
        ids=["lower case", "a space", "its event's", "a query string", "a trailing slash"],
    )
    async def test_a_misspelled_ticker_buys_nothing(
        self, exchange: _Exchange, state: PredictionServerState, ticker: str, answer: str
    ) -> None:
        exchange.book(no={"0.60": "5.00"})
        unknown = mock_response(404, {"error": {"code": "not_found", "message": "not found"}})
        for path in (TICKER.lower(), f"{TICKER} ", "KXEXAMPLE-26"):
            exchange.serve(f"/markets/{path}", unknown)
        exchange.serve(f"/markets/{TICKER}/", httpx.Response(301, text="<a>Moved Permanently</a>"))
        with pytest.raises((ToolError, ValueError), match=answer):
            await _place(state, 5, 0.40, ticker=ticker)
        assert await state.tracker.get_sim_orders(since=T0) == []
        assert await state.tracker.get_session_orders(SESSION) == []

    async def test_an_unknown_order_reads_as_not_found(self, state: PredictionServerState) -> None:
        with pytest.raises(KalshiAPIError) as gone:
            await state.broker.get_order("never-placed")
        assert (gone.value.status_code, gone.value.error_code()) == (404, "not_found")


class TestSomeoneWhoTradesNoPredictionMarkets:
    async def test_reconcile_passes_ask_kalshi_nothing(
        self, exchange: _Exchange, tracking_store: TrackingStore
    ) -> None:
        """Every paper install has this broker, asked for or not, and passes run on it all
        day."""
        await tracking_store.create_session(SESSION, "example", "noop", "", MarketType.STOCKS)
        await seed_bought(tracking_store, SESSION, "AAPL", "10", "40")
        broker = _broker(exchange, tracking_store)
        for full in (False, True):
            await run_reconciliation(
                tracking_store,
                _settings(),
                structlog.get_logger(),
                brokers={BrokerName.KALSHI: broker},
                full=full,
            )
        assert exchange.calls == []


class TestFeeTerms:
    async def test_each_series_charges_its_own_fees_and_is_read_once(
        self, exchange: _Exchange, tracking_store: TrackingStore
    ) -> None:
        broker = _broker(exchange, tracking_store)
        double = {"ticker": "KXEX2", "fee_type": "quadratic", "fee_multiplier": 2}
        exchange.serve("/series/KXEX2", mock_response(json_data={"series": double}))
        event = {"event_ticker": "KXEXAMPLE2-26", "series_ticker": "KXEX2"}
        exchange.serve("/events/KXEXAMPLE2-26", mock_response(json_data={"event": event}))
        fees = {}
        for ticker, event_ticker in {
            TICKER: "KXEXAMPLE-26",
            "KXEXAMPLE-26-B": "KXEXAMPLE-26",
            "KXEXAMPLE2-26-A": "KXEXAMPLE2-26",
        }.items():
            exchange.market(ticker, event_ticker=event_ticker)
            exchange.book(no={"0.60": "5.00"}, ticker=ticker)
            fees[ticker] = (await broker.submit_order(_buy(ticker, 5, "0.40"))).taker_fees

        assert list(fees.values()) == [D("0.084"), D("0.084"), D("0.168")]
        assert [p for p in exchange.paths if p.startswith("/series/")] == [
            "/series/KXEX",
            "/series/KXEX2",
        ]


class TestVenue:
    @pytest.mark.parametrize("settings", [{"trading_mode": "live"}, {"kalshi_paper_venue": "demo"}])
    async def test_live_mode_cannot_build_it(
        self, tracking_store: TrackingStore, settings: dict[str, object]
    ) -> None:
        """Even with keys that load: only the venue stands in the way."""
        keyed = make_kalshi_settings(kalshi_private_key=kalshi_test_pem(), **settings)
        with pytest.raises(ValueError, match="Simulated Kalshi fills on the"):
            SimulatedKalshiBroker(keyed, tracking_store)

    async def test_the_registry_builds_it_only_on_its_venue(
        self, tracking_store: TrackingStore
    ) -> None:
        kalshi = BROKERS[BrokerName.KALSHI]
        assert kalshi.creds_ok(_settings())
        assert type(kalshi.build(_settings(), tracking_store)) is SimulatedKalshiBroker
        for signed in (
            {},
            {"trading_mode": "live"},
            {"trading_mode": "live", "kalshi_paper_venue": "simulated"},
        ):
            keyed = make_kalshi_settings(kalshi_private_key=kalshi_test_pem(), **signed)
            assert type(kalshi.build(keyed, tracking_store)) is KalshiBroker, signed

    async def test_no_store_gives_the_public_data_broker(self) -> None:
        broker = BROKERS[BrokerName.KALSHI].build(_settings(), None)
        assert type(broker) is KalshiBroker
        assert broker._client._auth is None

    async def test_order_ids_are_the_exchanges_kind(self, state: PredictionServerState) -> None:
        order = await _place(state, 1, 0.40, tif="gtc")
        assert uuid.UUID(order.order_id).version == 7
        assert str(uuid.UUID(order.order_id)) == order.order_id

    async def test_the_receipt_leaves_empty_what_the_exchanges_does(
        self, state: PredictionServerState
    ) -> None:
        order = await _place(state, 1, 0.40)
        assert (order.created_time, order.last_update_time, order.expiration_time) == (None,) * 3

    async def test_an_order_reads_as_it_does_from_the_exchanges_receipt(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """Eleven contracts swept over three prices, through the signed adapter over the
        receipt the exchange would send, whose averages are cut to four decimals, and
        here. What the agent gets back differs by the ids alone."""
        exchange.book(no={"0.60": "6.00", "0.59": "3.00", "0.58": "20.00"})
        simulated = await _place(state, 11, 0.42)

        signed = _Exchange()
        receipt = {
            "order_id": "signed",
            "fill_count": "11.00",
            "remaining_count": "0.00",
            "average_fill_price": "0.4063",  # 4.47 / 11
            "average_fee_paid": "0.0168",  # (0.1008 + 0.0508 + 0.0342) / 11
            "ts_ms": 1,
        }
        signed.serve("/portfolio/events/orders", mock_response(201, receipt))
        state.broker = kalshi_broker_over(signed)
        ids = {"order_id", "client_order_id"}

        assert simulated.model_dump(mode="json", exclude=ids) == (
            await _place(state, 11, 0.42)
        ).model_dump(mode="json", exclude=ids)

    async def test_an_order_reads_back_on_the_one_yes_book(
        self, exchange: _Exchange, state: PredictionServerState
    ) -> None:
        """A buy of NO is a sell of YES there, and its cost is in NO dollars."""
        exchange.book(yes={"0.30": "4.00"})
        placed = await _place(state, 4, 0.30, side="no")
        read = await state.broker.get_order(placed.order_id)
        assert (read.action, read.side, read.outcome_side) == (
            ContractAction.SELL,
            ContractSide.YES,
            ContractSide.NO,
        )
        assert (read.yes_price, read.no_price) == (D("0.30"), D("0.70"))
        assert read.taker_fill_cost == D("2.80")
        assert read.fill_price_for(ContractSide.NO) == D("0.70")
