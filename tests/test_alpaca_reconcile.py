"""Alpaca reconciliation tests — phase gating, orphan-info construction,
adoption of a replacement never recorded, expired-option settlement, and drift alerting.

The entry-point gating tests double as the contract for both brokers: a full
pass with no sessions still detects drift, and a failed session pass skips
drift instead of acting on a book it just failed to update.
"""

import asyncio
import functools
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, NamedTuple
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import structlog
import structlog.testing
from fastmcp.exceptions import ToolError

from printer.brokers.alpaca.client import parse_order
from printer.brokers.alpaca.market_data import MarketDataClient
from printer.brokers.alpaca.reconcile import (
    _build_orphan_broker_infos,
    _reconcile_alpaca_drift,
    _settle_expired_options,
    reconcile_alpaca,
)
from printer.brokers.names import BrokerName
from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.external_close import record_external_close
from printer.core.ledger_check import verify_session_ledger
from printer.core.manager import LiquidationResult, StrategyManager
from printer.core.reconciliation import run_reconciliation
from printer.core.virtual_book import VirtualBook
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.state import (
    CryptoServerState,
    EquityServerState,
    OptionsServerState,
    StockServerState,
)
from printer.mcp.tools.market.crypto import (
    close_crypto_position,
    place_crypto_order,
    replace_crypto_order,
)
from printer.mcp.tools.market.options import (
    close_option_position,
    place_option_order,
    replace_option_order,
)
from printer.mcp.tools.market.trading import (
    close_stock_position,
    place_stock_order,
    replace_stock_order,
)
from printer.mcp.tools.orders import cancel_order, get_orders
from printer.support import retry
from printer.support.alerts import AlertEvent
from printer.support.types import MarketType
from printer.support.utils import ZERO
from printer.tracking.models import OrderLog, Session, SessionStatus, StopReason
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    TERMINAL_ORDER_STATUSES,
    Bar,
    Order,
    OrderClass,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    Quote,
    TimeInForce,
)
from printer.trading.sessions import ET
from tests.helpers import (
    AlpacaOrders,
    alpaca_broker_over,
    frozen_datetime,
    make_base_state_kwargs,
    make_ctx,
    make_settings,
    mock_alpaca_client,
    mock_mcp_host,
    place_vertical,
    seed_position,
    store_clock,
)

log = structlog.get_logger()

# Expired relative to any test run date (repo era is 2026+).
_EXPIRED_CALL = "AAPL250710C00200000"  # AAPL 2025-07-10 C 200
_LIVE_CALL = "AAPL991231C00200000"  # far-future expiry


def _order(
    order_id: str = "o1",
    symbol: str | None = "AAPL",
    side: OrderSide | None = OrderSide.BUY,
    *,
    qty: str = "10",
    filled_qty: str = "0",
    order_class: OrderClass = OrderClass.SIMPLE,
    limit_price: str | None = None,
    stop_price: str | None = None,
    client_order_id: str | None = "ptr-abc12345-x",
    legs: list[Order] | None = None,
) -> Order:
    return Order(
        id=order_id,
        symbol=symbol,
        qty=Decimal(qty),
        filled_qty=Decimal(filled_qty),
        side=side,
        order_type=OrderType.LIMIT if limit_price else OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
        status=OrderStatus.NEW,
        limit_price=Decimal(limit_price) if limit_price else None,
        stop_price=Decimal(stop_price) if stop_price else None,
        client_order_id=client_order_id,
        order_class=order_class,
        legs=legs,
        submitted_at=datetime.now(UTC),
    )


def _position(symbol: str, qty: str) -> Position:
    return Position(
        symbol=symbol,
        qty=Decimal(qty),
        side=OrderSide.BUY,
        avg_entry_price=Decimal("100"),
        cost_basis=Decimal("100") * Decimal(qty),
        realized_pnl=Decimal("0"),
    )


def _session(session_id: str, market: str = "stocks") -> Session:
    return Session(
        id=session_id,
        strategy_name="test-strategy",
        harness="noop",
        model="m",
        market=market,
    )


class TestReconcileAlpacaPhaseGating:
    """Which passes run drift, and — critically — which must not."""

    async def test_full_pass_without_sessions_runs_drift_detection(
        self, tracking_store: TrackingStore
    ) -> None:
        """Account drift must be detected even when no session is active."""
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_awaited_once()

    async def test_fast_pass_without_sessions_does_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={},
            settings=make_settings(),
            log=log,
            full=False,
        )
        broker.get_positions.assert_not_awaited()

    async def test_full_pass_with_sessions_runs_drift_exactly_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """The session path runs drift itself; the global fallback must not run it again."""
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_awaited_once()

    async def test_failed_pending_reconcile_skips_drift(
        self, tracking_store: TrackingStore
    ) -> None:
        """A failed pending reconcile leaves the book stale, so unbooked fills would read
        as drift."""
        vbook = VirtualBook(tracking_store)
        vbook.reconcile_pending_orders = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("db unavailable")
        )
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_not_awaited()


class TestOrderGoneAtTheBroker:
    """An order the broker answers 404 for (a paper account reset drops every
    order) reads as canceled once past the read-lag grace."""

    @pytest.mark.parametrize(
        ("grace", "status"),
        [(timedelta(0), "canceled"), (None, "submitted")],
        ids=["after-grace", "within-grace"],
    )
    async def test_404_reads_as_canceled_after_the_grace(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        grace: timedelta | None,
        status: str,
    ) -> None:
        from printer.brokers.alpaca.client import AlpacaAPIError
        from printer.support import retry

        if grace is not None:
            monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", grace)
        await tracking_store.create_session("s1", "test-strategy", "noop", "m")
        await tracking_store.record_session_order(
            order_id="gone",
            client_order_id="ptr-gone",
            session_id="s1",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("100"),
        )
        reserved = {"AAPL": Decimal("1000")}
        assert await tracking_store.get_pending_buy_notional_by_symbol("s1") == reserved
        broker = mock_alpaca_client()
        broker.get_order.side_effect = AlpacaAPIError(404, "order not found")

        with structlog.testing.capture_logs() as logs:
            await reconcile_alpaca(
                vbook=VirtualBook(tracking_store),
                broker=broker,
                sessions={"s1": _session("s1")},
                settings=make_settings(),
                log=log,
                full=False,
            )

        row = await tracking_store.get_session_order("gone")
        assert row is not None and row.status == status
        still_reserved = reserved if status == "submitted" else {}
        assert await tracking_store.get_pending_buy_notional_by_symbol("s1") == still_reserved
        gone = [
            e["log_level"] for e in logs if e["event"] == "alpaca_order_gone_treating_as_canceled"
        ]
        # It releases the order's reservation, so it is worth a look.
        assert gone == (["warning"] if status == "canceled" else [])


_SHORT_PUT, _LONG_PUT = "ACME991231P00054000", "ACME991231P00053000"


class TestSpreadLegsAreReadFromTheSpread:
    """A spread's legs are read from its own order, both at once. By a leg's own id the
    broker answers 404 by the next day, whatever the leg filled."""

    @pytest.fixture(autouse=True)
    def _past_the_read_lag_grace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", timedelta(0))

    async def _place(self, store: TrackingStore) -> tuple[AlpacaOrders, dict[str, Any]]:
        await store.create_session("s1", "test-strategy", "noop", "m", market=MarketType.OPTIONS)
        alpaca = AlpacaOrders()
        order = await place_vertical(store, "s1", alpaca, short=_SHORT_PUT, long=_LONG_PUT, qty=2)
        return alpaca, order

    async def _full_pass(self, store: TrackingStore, alpaca: AlpacaOrders) -> None:
        await reconcile_alpaca(
            vbook=store.virtual_book,
            broker=alpaca.broker,
            sessions={"s1": _session("s1", "options")},
            settings=make_settings(),
            log=log,
            full=True,
        )

    async def _rows(self, store: TrackingStore) -> dict[str, tuple[str, int]]:
        rows = await store.get_session_orders("s1")
        return {o.symbol: (o.status, int(o.filled_qty)) for o in rows}

    @pytest.mark.parametrize("leg_ids_gone", [False, True], ids=["same-day", "next-day"])
    @pytest.mark.parametrize("listed", [True, False], ids=["listed", "past-the-list"])
    @pytest.mark.parametrize(
        ("status", "filled"),
        [
            ("filled", 2),
            ("partially_filled", 1),
            ("accepted", 0),
            ("canceled", 1),
            ("canceled", 0),
            ("expired", 0),
        ],
    )
    async def test_what_happened_while_printer_was_down_is_booked(
        self,
        tracking_store: TrackingStore,
        status: str,
        filled: int,
        listed: bool,
        leg_ids_gone: bool,
    ) -> None:
        """Rows and book end equal to the broker, from one read of the spread."""
        alpaca, order = await self._place(tracking_store)
        alpaca.move(order, status, filled)
        alpaca.listed, alpaca.leg_ids_gone = listed, leg_ids_gone

        await self._full_pass(tracking_store, alpaca)

        assert await self._rows(tracking_store) == {
            _SHORT_PUT: (status, filled),
            _LONG_PUT: (status, filled),
        }
        book = await tracking_store.virtual_book.get_positions("s1")
        assert {p.symbol: p.qty for p in book} == alpaca.account
        entries = {p.symbol: p.avg_entry_price for p in book}
        assert entries == ({_SHORT_PUT: Decimal(30), _LONG_PUT: Decimal(20)} if filled else {})
        assert alpaca.read_by_id == ([] if listed else [order["id"]])

    async def test_a_spread_the_broker_no_longer_has_reads_as_canceled(
        self, tracking_store: TrackingStore
    ) -> None:
        """A paper account reset drops spreads too."""
        alpaca, _ = await self._place(tracking_store)
        alpaca.orders.clear()

        await self._full_pass(tracking_store, alpaca)

        assert await self._rows(tracking_store) == {
            _SHORT_PUT: ("canceled", 0),
            _LONG_PUT: ("canceled", 0),
        }


class TestReconcileSettlement:
    """A working buy ``o1`` the broker reports on, across passes."""

    _FILLED = _order(filled_qty="10", limit_price="100").model_copy(
        update={"status": OrderStatus.FILLED, "filled_avg_price": Decimal("100")}
    )

    async def _seed(self, tracking_store: TrackingStore, status: str = "accepted") -> VirtualBook:
        vbook = VirtualBook(tracking_store)
        await vbook.record_order(
            "o1", "ptr-abc12345-x", "s1", "test-strategy", "AAPL", OrderSide.BUY, Decimal("10"),
            order_type="limit", limit_price=Decimal("100"), status=status,
        )  # fmt: skip
        return vbook

    async def _reconcile_pass(self, vbook: VirtualBook, *reported: Order) -> None:
        broker = mock_alpaca_client()
        broker.get_orders_since.return_value = list(reported)
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=False,
        )

    async def _assert_pending(self, tracking_store: TrackingStore) -> None:
        pending = await tracking_store.get_pending_session_orders(session_id="s1")
        assert [o.order_id for o in pending] == ["o1"]

    async def _assert_settled(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        row = await tracking_store.get_session_order("o1")
        assert row is not None
        assert (row.status, row.filled_qty) == ("filled", Decimal("10"))
        pos = await vbook.get_position("s1", "AAPL")
        assert pos is not None and pos.qty == Decimal("10")

    @pytest.mark.parametrize("failing", ["record_fill_atomic", "update_session_order"])
    async def test_failed_write_leaves_an_unbooked_fill_for_the_next_pass(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        """A failed fill or status write leaves a filled order pending, never
        terminal at zero filled, and the next pass settles it."""
        vbook = await self._seed(tracking_store)
        real = getattr(tracking_store, failing)
        calls = 0

        async def fail_once(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise sqlite3.OperationalError("disk I/O error")
            return await real(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(tracking_store, failing, fail_once)
            await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_pending(tracking_store)

        await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_settled(vbook, tracking_store)

    async def test_a_fill_reported_without_a_price_waits_for_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled order whose fill has no price yet stays pending, writing
        nothing while it waits, and settles on the pass that sees the price."""
        vbook = await self._seed(tracking_store)
        unpriced = self._FILLED.model_copy(update={"filled_avg_price": None})

        async def versions() -> int:
            return await tracking_store._count(
                "SELECT COUNT(*) FROM order_versions WHERE order_id = 'o1'", ()
            )

        await self._reconcile_pass(vbook, unpriced)
        held = await versions()
        await self._reconcile_pass(vbook, unpriced)
        await self._assert_pending(tracking_store)
        assert await versions() == held

        await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_settled(vbook, tracking_store)

    async def test_a_replaced_order_fill_without_a_price_waits_for_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """A replaced order the broker reports part filled with no price stays
        unchecked, and its fill books on the pass that sees the price."""
        vbook = await self._seed(tracking_store)
        await vbook.record_replacement(
            "o1", "o2", "ptr-abc12345-y", qty=Decimal("10"), order_type="limit",
            limit_price=Decimal("101"), stop_price=None, trail_percent=None, time_in_force="day",
            expires_at=None, extended_hours=False, cycle_id=None, risk_price=None,
        )  # fmt: skip
        unpriced = _order("o1", filled_qty="4", limit_price="100").model_copy(
            update={"status": OrderStatus.REPLACED}
        )
        working = _order("o2", limit_price="101", client_order_id="ptr-abc12345-y")

        async def checked() -> int:
            row = await tracking_store.get_session_order("o1")
            assert row is not None
            return row.replacement_fill_checked

        await self._reconcile_pass(vbook, unpriced, working)
        assert await checked() == 0
        assert await vbook.get_position("s1", "AAPL") is None

        priced = unpriced.model_copy(update={"filled_avg_price": Decimal("100")})
        await self._reconcile_pass(vbook, priced, working)
        assert await checked() == 1
        pos = await vbook.get_position("s1", "AAPL")
        assert pos is not None and pos.qty == Decimal("4")

    @pytest.mark.parametrize("read_status", ["accepted", "new"])
    async def test_a_cancel_landing_mid_pass_is_not_reverted(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, read_status: str
    ) -> None:
        """The agent's cancel, written after the pass read the order, outranks the
        pass's older broker report, whether or not that report changed the status."""
        vbook = await self._seed(tracking_store, read_status)
        read_pending = tracking_store.get_pending_session_orders

        async def read_then_cancel(*args: Any, **kwargs: Any) -> list[OrderLog]:
            rows = await read_pending(*args, **kwargs)
            await vbook.record_confirmed_cancel(rows[0], Decimal("10"))
            return rows

        monkeypatch.setattr(tracking_store, "get_pending_session_orders", read_then_cancel)
        stale = _order().model_copy(update={"status": OrderStatus.ACCEPTED})
        await self._reconcile_pass(vbook, stale)

        row = await tracking_store.get_session_order("o1")
        assert row is not None and row.status == "canceled"


class TestBuildOrphanBrokerInfos:
    def test_stock_order_passes_through(self) -> None:
        infos = _build_orphan_broker_infos([_order(limit_price="101.50")])
        assert len(infos) == 1
        assert infos[0].symbol == "AAPL"
        assert str(infos[0].limit_price) == "101.50"
        assert infos[0].order_class == "simple"
        assert infos[0].spread_group_id is None

    def test_single_leg_option_prices_scale_to_premium_notional(self) -> None:
        infos = _build_orphan_broker_infos(
            [_order(symbol=_LIVE_CALL, limit_price="2.50", stop_price="1.25")]
        )
        # Per-contract, at the scale the order row stores.
        assert str(infos[0].limit_price) == "250.00"
        assert str(infos[0].stop_price) == "125.00"

    def test_mleg_parent_expands_into_legs(self) -> None:
        legs = [
            _order("leg1", _LIVE_CALL, OrderSide.BUY, client_order_id="broker-uuid-1"),
            _order("leg2", _EXPIRED_CALL, OrderSide.SELL, client_order_id="broker-uuid-2"),
        ]
        parent = _order(
            "parent1",
            symbol=None,
            side=None,
            order_class=OrderClass.MLEG,
            client_order_id="ptr-abc12345-spread",
            legs=legs,
        )
        infos = _build_orphan_broker_infos([parent])
        assert [i.order_id for i in infos] == ["leg1", "leg2"]
        # Legs inherit the parent's session-prefixed id; broker leg UUIDs don't carry it.
        assert all(i.client_order_id == "ptr-abc12345-spread" for i in infos)
        assert all(i.spread_group_id == "parent1" for i in infos)
        assert all(i.limit_price is None for i in infos)
        assert all(i.order_class == "mleg" for i in infos)

    def test_mleg_parent_without_legs_is_skipped(self) -> None:
        parent = _order("p", symbol=None, side=None, order_class=OrderClass.MLEG, legs=None)
        assert _build_orphan_broker_infos([parent]) == []


# ── Replacements, over Alpaca's HTTP API ─────────────────────────────────────


class _Tools(NamedTuple):
    state: Callable[..., EquityServerState]
    place: Callable[..., Awaitable[Order]]
    replace: Callable[..., Awaitable[Order]]
    close: Callable[..., Awaitable[Any]]
    symbols: tuple[str, str]


_TOOLS = {
    MarketType.STOCKS: _Tools(
        StockServerState, place_stock_order, replace_stock_order, close_stock_position,
        ("XYZ", "QRS"),
    ),
    MarketType.CRYPTO: _Tools(
        CryptoServerState, place_crypto_order, replace_crypto_order, close_crypto_position,
        ("BTC/USD", "ETH/USD"),
    ),
    MarketType.OPTIONS: _Tools(
        OptionsServerState, place_option_order, replace_option_order, close_option_position,
        ("XYZ991231C00050000", "QRS991231C00050000"),
    ),
}  # fmt: skip


class _Desk:
    """One market's order tools, client, adapter and passes, the real ones, over
    ``AlpacaOrders``: a session to a symbol, marked asleep, as coin fees are trued only
    between cycles."""

    def __init__(self, store: TrackingStore, market: MarketType, **settings: Any) -> None:
        self.store, self.market, self.tools = store, market, _TOOLS[market]
        self.symbol = self.tools.symbols[0]
        self.venue, self.settings = AlpacaOrders(), make_settings(**settings)
        self.broker = self.venue.broker
        self.alerts = MagicMock()
        self.contexts: dict[str, Any] = {}

    def session_id(self, symbol: str | None = None) -> str:
        session_id: str = self.contexts[symbol or self.symbol].lifespan_context.session_id
        return session_id

    async def open(self, *, holds: int, symbol: str | None = None) -> None:
        """A session trading *symbol*, *holds* of it bought at 3.00."""
        symbol = symbol or self.symbol
        session_id = uuid.uuid4().hex[:16]
        await self.store.create_session(session_id, "test-strategy", "noop", "m", self.market)
        await self.store.mark_session_sleeping(session_id)
        quotes = AsyncMock()
        quotes.get_latest_quote.return_value = Quote(
            symbol=symbol,
            bid_price=Decimal("3.90"),
            ask_price=Decimal("4.20"),
            bid_size=1,
            ask_size=1,
            timestamp=datetime.now(UTC),
        )
        base = await make_base_state_kwargs(
            self.store,
            self.settings.risk,
            cycle_id=None,
            session_id=session_id,
            settings_factory=lambda **_: self.settings,
        )
        self.contexts[symbol] = ctx = make_ctx(
            self.tools.state(
                **base | {"virtual_book": self.store.virtual_book, "alert_manager": self.alerts},
                broker=self.broker,
                market_data=quotes,
                market=self.market,
                default_time_in_force=TimeInForce.GTC,
            )
        )
        if holds:
            await self.tools.place(
                symbol=symbol, side="buy", qty=holds, order_type="market", ctx=ctx
            )
            await self.passes()

    async def order(self, side: str, *, filled: str = "2", symbol: str | None = None) -> str:
        """A new session's limit order for 5 at 4.00, *filled* of it filled and booked. A
        session that sells holds 9."""
        await self.open(holds=9 if side == "sell" else 0, symbol=symbol)
        placed = await self.place(side, 5, 4.00, symbol=symbol)
        if Decimal(filled):
            self.venue.fill(placed.id, filled, "4.00")
        await self.passes()
        return placed.id

    async def place(
        self, side: str, qty: int, price: float = 4.10, *, symbol: str | None = None, **terms: Any
    ) -> Order:
        symbol = symbol or self.symbol
        return await self.tools.place(
            symbol=symbol,
            side=side,
            qty=qty,
            order_type="limit",
            limit_price=price,
            ctx=self.contexts[symbol],
            **terms,
        )

    async def reprice(
        self, order_id: str, lost: str | None = None, *, symbol: str | None = None
    ) -> str:
        """Re-price an order to 4.10 and return its replacement's ID. *lost* is how the
        replacement goes unrecorded, if it does."""
        ctx = self.contexts[symbol or self.symbol]
        await self.lose(lost, self.tools.replace(order_id=order_id, limit_price=4.10, ctx=ctx))
        return next(reversed(self.venue.orders))

    async def lose(self, how: str | None, call: Awaitable[Order]) -> None:
        """Make an order *call* that the broker accepts and *how* keeps out of the book."""
        locked = sqlite3.OperationalError("database is locked")
        match how:
            case None:
                await call
            case "row":
                with patch.object(self.store, "record_session_order", side_effect=locked):
                    await call
            case "exits' rows":
                book = self.store.virtual_book
                with patch.object(book, "record_leg_orders", side_effect=locked):
                    await call
            case "process":
                self.venue.on_accept.side_effect = asyncio.CancelledError
                with pytest.raises(asyncio.CancelledError):
                    await call
                del self.store.virtual_book  # the restarted process opens its own
            case _:
                self.venue.on_accept.side_effect = {
                    "504": [httpx.Response(504, text="gateway timeout")],
                    "timeout": httpx.ReadTimeout("timed out"),
                    "dropped": httpx.RemoteProtocolError("server disconnected"),
                }[how]
                with pytest.raises(ToolError, match="Order outcome unknown"):
                    await call
        self.venue.on_accept.side_effect = None

    async def passes(self, count: int = 1, *, full: bool = True) -> None:
        """*count* reconcile passes over every session."""
        for _ in range(count):
            await run_reconciliation(
                self.store,
                self.settings,
                log,
                brokers={BrokerName.ALPACA: self.broker},
                session_ids={self.session_id(symbol) for symbol in self.contexts},
                full=full,
            )

    async def liquidate(self) -> LiquidationResult | None:
        """Stop the session and liquidate it, as the operator does."""
        sid = self.session_id()
        await self.store.complete_session(sid, SessionStatus.STOPPED, reason=StopReason.GRACEFUL)
        manager = StrategyManager(
            self.settings, self.store, credentials={}, clear_refs_fd=None, refused_keys={}
        )
        host = mock_mcp_host(alpaca=self.broker)
        manager.configure_mcp(RunContextRegistry(), "http://test-mcp", host=host)
        with patch("printer.core.manager._SETTLE_SECONDS", 0.1):
            return await manager.liquidate_session(sid)

    async def counted(self, side: str) -> Decimal:
        """The quantity of the *side* orders the risk checks count: what is booked of them
        and what the working ones still reserve."""
        session_id, book = self.session_id(), self.store.virtual_book
        working = book.get_pending_buy_qty if side == "buy" else book.get_pending_sell_qty
        fills = await self.store.get_fill_events_for_replay(session_id)
        booked = sum((f.fill_qty for f in fills if f.side == side), ZERO)
        return booked + await working(session_id, self.symbol)

    async def booked(self, symbol: str | None = None) -> dict[str, Decimal]:
        """The quantity booked on each order, once the book equals the broker, each fee taken
        in the coin was booked per execution, the ledger replays clean and no replaced order
        is left to settle."""
        symbol, session_id = symbol or self.symbol, self.session_id(symbol)
        row = await self.store.get_session_position(session_id, symbol)
        assert (row["qty"] if row else ZERO) == self.venue.held[symbol]
        assert await verify_session_ledger(self.store, session_id) == []
        assert await self.store.get_unchecked_replaced_orders({session_id}) == []
        booked: defaultdict[str, Decimal] = defaultdict(Decimal)
        fees: defaultdict[str, Decimal] = defaultdict(Decimal)
        for fill in await self.store.get_fill_events_for_replay(session_id):
            booked[fill.order_id] += fill.fill_qty
            fees[fill.order_id] += fill.fee_in_base or ZERO
        for record in self.venue.fill_records:
            if (order_id := record["order_id"]) in booked:
                fees[order_id] -= self.broker.estimate_fee_in_base(
                    symbol=symbol,
                    filled_qty=Decimal(record["qty"]),
                    filled_avg_price=ZERO,
                    side=OrderSide(self.venue.orders[order_id]["side"]),
                )
        assert set(fees.values()) <= {ZERO}
        return dict(booked)

    async def shown(self, symbol: str) -> list[dict[str, Any]]:
        """What ``get_orders`` shows of *symbol*'s session, each order by its kind and not by
        what tells the session apart."""
        names: dict[str | None, str | None] = {None: None}
        orders = (await get_orders(ctx=self.contexts[symbol])).orders
        for o in orders:
            names[o.order_id] = f"{o.side} {o.order_type} {o.limit_price or o.stop_price}"
        own = {"order_id", "client_order_id", "symbol", "created_at", "updated_at"}
        rows = [
            {"order": names[o.order_id]}
            | o.model_dump(exclude=own)
            | {"parent_order_id": names[o.parent_order_id]}
            for o in orders
        ]
        return sorted(rows, key=lambda row: str(row["order"]))

    async def rows(self, symbol: str | None = None) -> list[tuple[str, str | None]]:
        """Each order's status and the order it replaced, oldest first."""
        rows = await self.store.get_session_orders(self.session_id(symbol))
        return [(o.status, o.replaces_order_id) for o in reversed(rows)]

    async def totals(self, symbol: str) -> object:
        """The session's position and each order's totals, to the sixth decimal."""
        session_id = self.session_id(symbol)
        row = await self.store.get_session_position(session_id, symbol)
        fees = await self.store.get_order_fees_for_replay(session_id)
        return (
            row and [round(row[k], 6) for k in ("qty", "avg_entry_price", "realized_pnl")],
            sorted(
                (
                    str(o.order_type),
                    o.order_class,
                    o.status,
                    o.filled_qty,
                    round(o.filled_avg_price or ZERO, 6),
                    o.total_fees,
                )
                for o in await self.store.get_session_orders(session_id)
            ),
            sorted(f.fees for f in fees),
        )


_EVERY_MARKET = pytest.mark.parametrize("market", list(_TOOLS))
_BOTH_SIDES = pytest.mark.parametrize("side", ["buy", "sell"])


_GROUPS: dict[str, dict[str, Any]] = {
    "bracket": {"side": "buy", "price": 4.00, "take_profit_limit_price": 5.00},
    "oto": {"side": "buy", "price": 4.00},
    "oco": {"side": "sell", "price": 5.00},
}


class TestAdoptedWithItsExits:
    """The broker took a bracket, OTO or OCO that Printer didn't record, or not its exits.
    The next full pass adopts the exits with their entry, as the tool records them."""

    @staticmethod
    async def _group(
        desk: _Desk, order_class: str, lost: str | None, symbol: str | None = None
    ) -> dict[str, dict[str, Any]]:
        """A new session's group of 5 with a stop at 2.00: the broker's orders by role."""
        await desk.open(holds=5 if order_class == "oco" else 0, symbol=symbol)
        terms = _GROUPS[order_class] | {"order_class": order_class, "stop_loss_stop_price": 2.00}
        await desk.lose(lost, desk.place(qty=5, symbol=symbol, **terms))
        return desk.venue.group(next(reversed(desk.venue.orders)))

    @pytest.mark.parametrize("order_class", list(_GROUPS))
    @pytest.mark.parametrize(
        ("lost", "fills"),
        [
            *((lost, {"entry": "5"}) for lost in ("504", "process", "row", "exits' rows")),
            ("timeout", {}),
            ("timeout", {"entry": "2"}),
            ("timeout", {"entry": "5", "take_profit": "2"}),
            ("timeout", {"entry": "5", "stop_loss": "2"}),
            ("timeout", {"entry": "5", "stop_loss": "5"}),
        ],
        ids=lambda value: value if isinstance(value, str) else "-".join(value) or "unfilled",
    )
    async def test_it_ends_as_one_whose_answer_arrived(
        self, tracking_store: TrackingStore, order_class: str, lost: str, fills: dict[str, str]
    ) -> None:
        """Two sessions place the group and one's goes unrecorded; each then has *fills*
        when the pass reads it, and its stop fills what is left after."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        groups = [
            await self._group(desk, order_class, how, symbol)
            for symbol, how in zip(desk.tools.symbols, (None, lost), strict=True)
        ]
        for group in groups:
            for role, qty in fills.items():
                if role in group:
                    desk.venue.fill(group[role]["id"], qty, "4.00")
        await desk.passes(2)

        async def end(symbol: str) -> object:
            await desk.booked(symbol)
            return await desk.shown(symbol), await desk.totals(symbol)

        recorded, unrecorded = [await end(symbol) for symbol in desk.tools.symbols]
        assert unrecorded == recorded
        assert len(await desk.shown(desk.tools.symbols[1])) == len(groups[1]) + (
            order_class == "oco"  # the buy it exits
        )

        for group in groups:
            for role in ("entry", "stop_loss"):
                order = group.get(role)
                if order and order["status"] not in TERMINAL_ORDER_STATUSES:
                    left = Decimal(order["qty"]) - Decimal(order["filled_qty"])
                    desk.venue.fill(order["id"], str(left), "2.00")
        await desk.passes(2)
        recorded, unrecorded = [await end(symbol) for symbol in desk.tools.symbols]
        assert unrecorded == recorded

    @pytest.mark.parametrize("order_class", list(_GROUPS))
    @pytest.mark.parametrize("way", ["close", "liquidate"])
    async def test_its_position_can_be_closed(
        self, tracking_store: TrackingStore, order_class: str, way: str
    ) -> None:
        """The broker holds the shares for the exits, so they are cancelled first."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        group = await self._group(desk, order_class, "504")
        if order_class != "oco":
            desk.venue.fill(group["entry"]["id"], "5", "4.00")
        await desk.passes()

        if way == "close":
            await desk.tools.close(symbol=desk.symbol, ctx=desk.contexts[desk.symbol])
        else:
            result = await desk.liquidate()
            assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        await desk.passes(2)

        await desk.booked()
        assert desk.venue.held[desk.symbol] == ZERO
        assert all(o["status"] in TERMINAL_ORDER_STATUSES for o in desk.venue.orders.values())

    async def test_an_exit_can_be_repriced_and_cancelled(
        self, tracking_store: TrackingStore
    ) -> None:
        desk = _Desk(tracking_store, MarketType.STOCKS)
        group = await self._group(desk, "bracket", "504")
        desk.venue.fill(group["entry"]["id"], "5", "4.00")
        await desk.passes()
        ctx = desk.contexts[desk.symbol]

        moved = await desk.tools.replace(
            order_id=group["stop_loss"]["id"], stop_price=2.50, ctx=ctx
        )
        row = await tracking_store.get_session_order(moved.id)
        assert row is not None and row.parent_order_id == group["entry"]["id"]

        cancelled = await cancel_order(order_id=moved.id, ctx=ctx)
        assert cancelled.status == "canceled"
        assert {leg.order_id: leg.status for leg in cancelled.linked_orders} == {
            group["entry"]["id"]: "filled",
            group["take_profit"]["id"]: "canceled",
        }

    @pytest.mark.parametrize(
        ("role", "group_lost", "replace_lost"),
        [("entry", None, "504"), ("take_profit", None, "504"), ("entry", "exits' rows", None)],
    )
    async def test_one_of_its_orders_replaced_before_the_pass(
        self,
        tracking_store: TrackingStore,
        role: str,
        group_lost: str | None,
        replace_lost: str | None,
    ) -> None:
        """Two sessions re-price one order of a bracket; one's bracket or its replacement
        goes unrecorded."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        recorded_symbol, symbol = desk.tools.symbols
        group = await self._group(desk, "bracket", None, recorded_symbol)
        await desk.reprice(group[role]["id"], symbol=recorded_symbol)
        group = await self._group(desk, "bracket", group_lost, symbol)
        await desk.reprice(group[role]["id"], replace_lost, symbol=symbol)
        await desk.passes(2)

        recorded, unrecorded = [await desk.shown(symbol) for symbol in desk.tools.symbols]
        assert unrecorded == recorded

    @pytest.mark.parametrize("lost", [None, "504"], ids=["recorded", "lost"])
    async def test_an_exit_repriced_on_the_brokers_site(
        self, tracking_store: TrackingStore, lost: str | None
    ) -> None:
        """Its replacement's client order ID is the broker's too, and its totals carry the 2 of
        5 the exit had filled."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        group = await self._group(desk, "bracket", lost)
        stop = group["stop_loss"]["id"]
        desk.venue.fill(group["entry"]["id"], "5", "4.00")
        desk.venue.fill(stop, "2", "2.00")
        moved = await desk.broker.replace_order(
            stop, stop_price=Decimal("2.50"), client_order_id="made-on-the-site"
        )
        desk.venue.fill(moved.id, "3", "2.50")
        await desk.passes(2)

        assert await desk.booked() == {
            group["entry"]["id"]: Decimal("5"),
            stop: Decimal("2"),
            moved.id: Decimal("3"),
        }
        row = await tracking_store.get_session_order(moved.id)
        assert row is not None
        assert (row.replaces_order_id, row.parent_order_id) == (stop, group["entry"]["id"])

    async def test_a_pass_that_adopts_it_before_its_answer(
        self, tracking_store: TrackingStore
    ) -> None:
        desk = _Desk(tracking_store, MarketType.STOCKS)
        desk.venue.on_accept.side_effect = desk.passes
        group = await self._group(desk, "bracket", None)

        assert {o.order_id for o in await tracking_store.get_session_orders(desk.session_id())} == {
            order["id"] for order in group.values()
        }
        desk.alerts.send_nowait.assert_not_called()

    async def test_an_exit_whose_fill_was_recorded_by_hand_is_not_booked_again(
        self, tracking_store: TrackingStore
    ) -> None:
        """A build that adopted the entry alone missed the stop's fill, and the operator
        recorded the close. The first pass to know the group reads that stop, filled."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        group = await self._group(desk, "bracket", "504")
        desk.venue.fill(group["entry"]["id"], "5", "4.00")
        with patch("printer.brokers.alpaca.reconcile._group_parents", return_value={}):
            await desk.passes()
            desk.venue.fill(group["stop_loss"]["id"], "5", "2.00")
            await desk.passes()
        sid = desk.session_id()
        await record_external_close(tracking_store, sid, desk.symbol, Decimal("2.00"))

        await desk.passes(2)

        assert await desk.booked() == {group["entry"]["id"]: Decimal("5")}
        assert await tracking_store.get_session_order(group["stop_loss"]["id"]) is None


class TestAdoptedBeforeItsAnswer:
    """A full pass that reads the broker between an order's acceptance and its answer
    adopts it, and the tool then finds the row there."""

    @pytest.mark.parametrize("saved", [True, False], ids=["adopted", "not-saved"])
    @pytest.mark.parametrize("call", ["place", "replace"])
    async def test_only_an_order_with_no_row_pages_the_operator(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        call: str,
        saved: bool,
    ) -> None:
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order("buy")
        if saved:
            desk.venue.on_accept.side_effect = desk.passes
        else:
            locked = AsyncMock(side_effect=sqlite3.OperationalError("database is locked"))
            monkeypatch.setattr(tracking_store, "record_session_order", locked)

        if call == "place":
            answer = await desk.place("buy", 1)
        else:
            answer = await desk.tools.replace(
                order_id=first, limit_price=4.10, ctx=desk.contexts[desk.symbol]
            )

        assert answer.client_order_id == desk.venue.orders[answer.id]["client_order_id"]
        assert (await tracking_store.get_session_order(answer.id) is not None) == saved
        pages = [c.kwargs["cooldown_scope"] for c in desk.alerts.send_nowait.call_args_list]
        assert pages == ([] if saved else [answer.id])

    async def test_the_answers_older_status_is_not_written_over_the_passs(
        self, tracking_store: TrackingStore
    ) -> None:
        """The answer has 2 of 5 filled. The pass that ran before it arrived read all 5."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        await desk.order("buy")
        order_id = f"order-{len(desk.venue.orders) + 1}"

        async def fill_the_rest_and_pass() -> httpx.Response:
            desk.venue.fill(order_id, "2", "4.10")
            answer = httpx.Response(200, json=desk.venue.orders[order_id])
            desk.venue.fill(order_id, "3", "4.10")
            await desk.passes()
            return answer

        desk.venue.on_accept.side_effect = fill_the_rest_and_pass
        answer = await desk.place("buy", 5)

        assert (answer.status, answer.filled_qty) == ("partially_filled", Decimal("2"))
        assert (await desk.booked())[order_id] == Decimal("5")
        assert (await desk.rows())[-1] == ("filled", None)


class TestReplacedBeforeItsFillsAreBooked:
    """An order the broker has part filled is re-priced before a pass books those fills.
    The replacement opens at the fills booked, so the risk checks go on counting the rest
    as reserved, and once booked as held: at every moment the whole order, once."""

    @pytest.mark.parametrize(
        ("market", "limit"),
        [
            (market, limit)
            for market in _TOOLS
            for limit in ("max_exposure", "max_position_value", "max_symbol_exposure")
            # The account's symbol cap covers stocks and crypto.
            if (market, limit) != (MarketType.OPTIONS, "max_symbol_exposure")
        ],
    )
    async def test_a_buy_past_the_limit_is_refused(
        self, tracking_store: TrackingStore, market: MarketType, limit: str
    ) -> None:
        """The limit has room for 6, and the order was for 5, 4 of them filled."""
        cap = {limit: Decimal("24.60") * (100 if market is MarketType.OPTIONS else 1)}
        settings: dict[str, Any] = (
            {"portfolio_risk": PortfolioRiskLimits(**cap)}
            if limit == "max_symbol_exposure"
            else {"risk": RiskLimits(**cap)}
        )
        desk = _Desk(tracking_store, market, **settings)
        first = await desk.order("buy", filled="0")
        desk.venue.fill(first, "4", "4.00")
        await desk.reprice(first)

        for _ in ("before a pass", "after it"):
            assert await desk.counted("buy") == Decimal("5")
            with pytest.raises(ToolError, match=f"{limit}|Account-wide safety limit"):
                await desk.place("buy", 2)
            await desk.passes(full=False)
        await desk.place("buy", 1)

    @_EVERY_MARKET
    async def test_a_sell_past_what_is_held_is_refused(
        self, tracking_store: TrackingStore, market: MarketType
    ) -> None:
        """Of 9 held, the order sells 5, and 4 of them filled. A crypto position is short
        of 9 by its fee, so 3 are left to sell in every market."""
        desk = _Desk(tracking_store, market)
        first = await desk.order("sell", filled="0")
        desk.venue.fill(first, "4", "4.00")
        await desk.reprice(first)

        for _ in ("before a pass", "after it"):
            assert await desk.counted("sell") == Decimal("5")
            with pytest.raises(ToolError, match="Cannot sell"):
                await desk.place("sell", 5)
            await desk.passes(full=False)
        await desk.place("sell", 3)

    async def test_a_replacement_raised_past_the_limit_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        limits = RiskLimits(max_exposure=Decimal("24.60"))
        desk = _Desk(tracking_store, MarketType.STOCKS, risk=limits)
        first = await desk.order("buy", filled="0")
        desk.venue.fill(first, "4", "4.00")
        replacement = await desk.reprice(first)
        raise_to = functools.partial(desk.tools.replace, ctx=desk.contexts[desk.symbol])

        with pytest.raises(ToolError, match="max_exposure"):
            await raise_to(order_id=replacement, qty=7)
        await raise_to(order_id=replacement, qty=6)

        assert await desk.counted("buy") == Decimal("6")
        await desk.passes(full=False)
        assert await desk.counted("buy") == Decimal("6")

    @_BOTH_SIDES
    async def test_nine_replaces_before_a_pass(
        self, tracking_store: TrackingStore, side: str
    ) -> None:
        """The order fills 1 before its first replace, its fourth and its seventh."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        order_id = await desk.order(side, filled="0")
        took = []
        for replaces in range(9):
            if replaces % 3 == 0:
                desk.venue.fill(order_id, "1", "4.00")
                took.append(order_id)
            order_id = await desk.reprice(order_id)
            assert await desk.counted(side) == Decimal("5")
        await desk.passes(full=False)

        assert await desk.counted(side) == Decimal("5")
        booked = await desk.booked()
        assert [booked.get(o) for o in took] == [Decimal("1")] * 3

    @_BOTH_SIDES
    @pytest.mark.parametrize("replaces", [1, 2])
    async def test_a_replaced_order_slow_to_end(
        self, tracking_store: TrackingStore, side: str, replaces: int
    ) -> None:
        """The order still reads ``pending_replace`` when a pass books its 4, and by then
        its last replacement has filled the other 1, which waits until the order has ended."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order(side, filled="0")
        desk.venue.fill(first, "4", "4.00")
        replacement = first
        for _ in range(replaces):
            replacement = await desk.reprice(replacement)
        desk.venue.fill(replacement, "1", "4.10")
        desk.venue.orders[first]["status"] = "pending_replace"
        await desk.passes(full=False)
        assert await desk.counted(side) == Decimal("5")

        desk.venue.orders[first]["status"] = "replaced"
        await desk.passes(full=False)
        assert await desk.counted(side) == Decimal("5")
        booked = await desk.booked()
        assert (booked[first], booked[replacement]) == (Decimal("4"), Decimal("1"))

    async def test_a_second_replacement_that_books_before_the_first_order_ends(
        self, tracking_store: TrackingStore
    ) -> None:
        """Passes go on settling the first order while its second replacement works on."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order("buy", filled="0")
        desk.venue.fill(first, "3", "4.00")
        last = await desk.reprice(await desk.reprice(first))
        desk.venue.fill(last, "1", "4.10")
        desk.venue.orders[first]["status"] = "pending_replace"
        await desk.passes(3, full=False)
        desk.venue.orders[first]["status"] = "replaced"
        await desk.passes(full=False)

        assert await desk.booked() == {first: Decimal("3"), last: Decimal("1")}
        assert await desk.counted("buy") == Decimal("5")

    async def test_a_pass_that_books_them_while_the_replace_is_out(
        self, tracking_store: TrackingStore
    ) -> None:
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order("buy", filled="0")
        desk.venue.fill(first, "4", "4.00")
        desk.venue.on_accept.side_effect = functools.partial(desk.passes, full=False)

        await desk.reprice(first)
        assert await desk.counted("buy") == Decimal("5")

        await desk.passes(full=False)
        assert await desk.booked() == {first: Decimal("4")}
        assert await desk.counted("buy") == Decimal("5")


class TestReplacementNeverRecorded:
    """The broker made a replacement that Printer didn't record. The next full pass adopts
    it as the replacement of the order it names, whose fills its totals carry, so every
    fill is booked once, on the order that took it."""

    @_EVERY_MARKET
    @_BOTH_SIDES
    @pytest.mark.parametrize("lost", ["504", "timeout", "dropped", "process", "row"])
    async def test_it_ends_as_one_whose_answer_arrived(
        self, tracking_store: TrackingStore, market: MarketType, side: str, lost: str
    ) -> None:
        """Two sessions re-price an order with 2 of 5 filled, and one's replacement goes
        unrecorded. Each replacement fills 1 before the next full pass, then 1 and 1. A
        crypto fill's record, filed under the order that took it, tops its estimate, so
        the crypto books equal the broker once both orders are trued to their own."""
        desk = _Desk(tracking_store, market)
        desk.venue.crypto_fee_rate = Decimal("0.0026")
        orders: dict[str, tuple[str, str]] = {}
        for symbol, how in zip(desk.tools.symbols, (None, lost), strict=True):
            first = await desk.order(side, symbol=symbol)
            orders[symbol] = (first, await desk.reprice(first, how, symbol=symbol))
        for _ in range(3):
            for _, replacement in orders.values():
                desk.venue.fill(replacement, "1", "4.10")
            await desk.passes()
        await desk.passes()

        for symbol, (first, replacement) in orders.items():
            booked = await desk.booked(symbol)
            assert (booked[first], booked[replacement]) == (Decimal("2"), Decimal("3"))
            assert (await desk.rows(symbol))[-2:] == [("replaced", None), ("filled", first)]
        recorded, unrecorded = [await desk.totals(symbol) for symbol in orders]
        assert unrecorded == recorded

    @_EVERY_MARKET
    @_BOTH_SIDES
    async def test_an_order_that_fills_as_it_is_replaced(
        self, tracking_store: TrackingStore, market: MarketType, side: str
    ) -> None:
        """Unfilled when it was re-priced, the order fills whole as the replace lands, and
        the broker rejects the replacement, whose totals still read 5 filled."""
        desk = _Desk(tracking_store, market)
        first = await desk.order(side, filled="0")
        desk.venue.fills_as_replaced = True
        replacement = await desk.reprice(first, "504")
        await desk.passes(4)

        booked = await desk.booked()
        assert booked[first] == Decimal("5") and replacement not in booked
        assert (await desk.rows())[-2:] == [("filled", None), ("rejected", first)]

    @_EVERY_MARKET
    @_BOTH_SIDES
    async def test_a_chain_with_both_answers_lost(
        self, tracking_store: TrackingStore, market: MarketType, side: str
    ) -> None:
        desk = _Desk(tracking_store, market)
        first = await desk.order(side)
        second = await desk.reprice(first, "504")
        desk.venue.fill(second, "1", "4.10")
        await desk.passes()
        third = await desk.reprice(second, "timeout")
        desk.venue.fill(third, "2", "4.10")
        await desk.passes(4)

        booked = await desk.booked()
        assert [booked[o] for o in (first, second, third)] == [2, 1, 2]
        assert (await desk.rows())[-3:] == [
            ("replaced", None),
            ("replaced", first),
            ("filled", second),
        ]

    async def test_a_replacement_done_before_the_replaced_order_reads_final(
        self, tracking_store: TrackingStore
    ) -> None:
        """The order took 1 more before the replace landed, and its replacement the last 2.
        The pass that adopts the replacement still reads the order without that fill."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order("buy")
        behind = desk.venue.orders[first] | {"status": "pending_replace"}
        desk.venue.fill(first, "1", "4.00")
        replacement = await desk.reprice(first, "504")
        desk.venue.fill(replacement, "2", "4.10")
        final, desk.venue.orders[first] = desk.venue.orders[first], behind
        await desk.passes()
        desk.venue.orders[first] = final
        await desk.passes(3)

        assert await desk.booked() == {first: Decimal("3"), replacement: Decimal("2")}
        assert await desk.rows() == [("replaced", None), ("filled", first)]

    @_EVERY_MARKET
    @pytest.mark.parametrize(
        ("side", "passes_first"),
        [("buy", 0), ("buy", 1), ("sell", 1)],
        ids=["buy-at-once", "buy", "sell"],
    )
    async def test_a_close_ends_flat(
        self, tracking_store: TrackingStore, market: MarketType, side: str, passes_first: int
    ) -> None:
        desk = _Desk(tracking_store, market)
        await desk.reprice(await desk.order(side), "504")
        await desk.passes(passes_first)

        await desk.tools.close(symbol=desk.symbol, ctx=desk.contexts[desk.symbol])
        await desk.passes(4)

        await desk.booked()
        assert desk.venue.held[desk.symbol] == ZERO

    @_EVERY_MARKET
    @_BOTH_SIDES
    async def test_a_liquidation_ends_flat(
        self, tracking_store: TrackingStore, market: MarketType, side: str
    ) -> None:
        """Its first pass adopts the replacement, which it cancels before it closes."""
        desk = _Desk(tracking_store, market)
        replacement = await desk.reprice(await desk.order(side), "504")
        desk.venue.fill(replacement, "1", "4.10")
        result = await desk.liquidate()
        await desk.passes(2)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed={})
        await desk.booked()
        assert desk.venue.held[desk.symbol] == ZERO
        assert desk.venue.orders[replacement]["status"] == "canceled"

    @pytest.mark.parametrize("first_to_record", ["pass", "tool"])
    async def test_a_full_pass_that_meets_a_replace_in_flight(
        self, tracking_store: TrackingStore, first_to_record: str
    ) -> None:
        """No answer is lost: a full pass reads the orders once the broker has made the
        replacement and before the tool has its answer. Whichever records it first, the
        replacement has one row, and the tool answers as it always does."""
        desk = _Desk(tracking_store, MarketType.STOCKS)
        first = await desk.order("buy")
        orders_read, tool_done = asyncio.Event(), asyncio.Event()
        read_orders = desk.broker.get_orders_since

        async def read_then_wait(*args: Any, **kwargs: Any) -> list[Order]:
            orders = await read_orders(*args, **kwargs)
            orders_read.set()
            if first_to_record == "tool":
                await tool_done.wait()
            return orders

        async def meet_a_pass() -> None:
            running.append(asyncio.create_task(desk.passes()))
            await (running[0] if first_to_record == "pass" else orders_read.wait())

        running: list[asyncio.Task[None]] = []
        desk.venue.on_accept.side_effect = meet_a_pass
        with patch.object(desk.broker, "get_orders_since", read_then_wait):
            answer = await desk.tools.replace(
                order_id=first, limit_price=4.10, ctx=desk.contexts[desk.symbol]
            )
            tool_done.set()
            await running[0]
        assert answer == parse_order(desk.venue.orders[answer.id])

        desk.venue.fill(answer.id, "3", "4.10")
        await desk.passes(2)

        assert await desk.booked() == {first: Decimal("2"), answer.id: Decimal("3")}
        assert await desk.rows() == [("replaced", None), ("filled", first)]


def _patched_market_data(bars: list[Bar]) -> Any:
    """Patch the reconcile module's MarketDataClient with a canned get_bars."""
    client = AsyncMock()
    client.get_bars.return_value = bars
    cm = MagicMock()
    cm.return_value.__aenter__ = AsyncMock(return_value=client)
    cm.return_value.__aexit__ = AsyncMock(return_value=False)
    return patch("printer.brokers.alpaca.reconcile.MarketDataClient", cm)


class TestSettleExpiredOptions:
    async def _seed_option(
        self, store: TrackingStore, symbol: str, qty: str = "2", entry: str = "500"
    ) -> str:
        sid = "opt-sess-1"
        await store.create_session(sid, "test-strategy", "noop", "m", market=MarketType.OPTIONS)
        await seed_position(store, sid, symbol, qty, entry, "0")
        return sid

    async def test_unexpired_position_untouched(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _LIVE_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(vbook, mock_alpaca_client(), make_settings(), {}, log)
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")

    async def test_broker_still_holding_defers_settlement(
        self, tracking_store: TrackingStore
    ) -> None:
        """Overnight expiry processing in flight — never front-run the broker."""
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(
                vbook, mock_alpaca_client(), make_settings(), {_EXPIRED_CALL: Decimal("2")}, log
            )
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")

    async def test_expired_itm_settles_at_intrinsic(self, tracking_store: TrackingStore) -> None:
        """Strike 200, close 208 → $8/share intrinsic → $800/contract settlement."""
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL, qty="2", entry="500")
        bar = Bar(
            symbol="AAPL",
            timestamp=datetime(2025, 7, 10, 20, 0, tzinfo=UTC),
            open=Decimal("205"),
            high=Decimal("209"),
            low=Decimal("204"),
            close=Decimal("208"),
            volume=Decimal("1000"),
        )
        with _patched_market_data([bar]):
            await _settle_expired_options(vbook, mock_alpaca_client(), make_settings(), {}, log)
        assert await vbook.get_positions(sid) == []
        realized = await vbook.get_total_realized_pnl(sid)
        assert realized == Decimal("600")  # (800 - 500) * 2

    async def test_expired_otm_settles_worthless(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL, qty="1", entry="300")
        bar = Bar(
            symbol="AAPL",
            timestamp=datetime(2025, 7, 10, 20, 0, tzinfo=UTC),
            open=Decimal("195"),
            high=Decimal("199"),
            low=Decimal("194"),
            close=Decimal("198"),
            volume=Decimal("1000"),
        )
        with _patched_market_data([bar]):
            await _settle_expired_options(vbook, mock_alpaca_client(), make_settings(), {}, log)
        assert await vbook.get_positions(sid) == []
        realized = await vbook.get_total_realized_pnl(sid)
        assert realized == Decimal("-300")

    async def test_no_usable_bar_retries_next_pass(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(vbook, mock_alpaca_client(), make_settings(), {}, log)
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")


_BEFORE_THE_SPLIT, _EXPIRY, _EX_DATE = date(2026, 12, 14), date(2026, 12, 18), date(2026, 12, 21)
# Each day's close as it traded: ACME splits 10 for 1 on _EX_DATE.
_CLOSES = {
    "ACME": {_EXPIRY: 1208.80, _EX_DATE: 122.00, date(2026, 12, 22): 125.00},
    "BRK.B": {_EXPIRY: 504.00},
}


_SPLITS = "/v1/corporate-actions"


class _AfterExpiry:
    """Alpaca over HTTP on *day*, the account holding none of the options any more.

    Bars asked for split-adjusted come on the scale of *day*. The asset read of an
    option's root answers with its stock, and with a 404 for a root no stock has, as an
    adjusted contract's. ``refusals`` holds the status that refuses a (path, stock).
    """

    def __init__(self, day: date) -> None:
        self.day = day
        self.refusals: dict[tuple[str, str], int] = {}
        self.broker = alpaca_broker_over(self)

    def market_data(self, *args: Any, **kwargs: Any) -> MarketDataClient:
        client = MarketDataClient(*args, **kwargs)
        client._http = httpx.AsyncClient(
            base_url="https://data.test", transport=httpx.MockTransport(self)
        )
        return client

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        stock = params.get("symbols", "")
        if status := self.refusals.get((path, stock)):
            return httpx.Response(status, json={"message": "request refused"})
        match path.split("/"):
            case ["", "v2", "positions"]:
                return httpx.Response(200, json=[])
            case ["", "v2", "assets", root]:
                found = {"ACME": "ACME", "BRKB": "BRK.B"}.get(root)
                if found is None:
                    return httpx.Response(404, json={"message": f"asset not found for {root}"})
                return httpx.Response(200, json={"symbol": found, "class": "us_equity"})
            case ["", "v2", "stocks", "bars"]:
                bars: dict[str, list[dict[str, Any]]] = {}
                for day, close in _CLOSES.get(stock, {}).items():
                    split_since = stock == "ACME" and day < _EX_DATE <= self.day
                    if split_since and params["adjustment"] == "split":
                        close /= 10
                    if params["start"] <= day.isoformat() < params["end"]:
                        row = {"t": f"{day}T05:00:00Z", "c": close, "v": 1000}
                        bars[stock] = [row | dict.fromkeys("ohl", close), *bars.get(stock, [])]
                return httpx.Response(200, json={"bars": bars, "next_page_token": None})
            case ["", "v1", "corporate-actions"] if stock in _CLOSES:
                ex_date = _EX_DATE.isoformat()
                split = {"id": "split-1", "symbol": stock, "old_rate": 1, "new_rate": 10}
                in_range = params["start"] <= ex_date <= params["end"]
                rows = [split | {"ex_date": ex_date}] if stock == "ACME" and in_range else []
                return httpx.Response(200, json={"corporate_actions": {"forward_splits": rows}})
            case _:
                raise AssertionError(f"unexpected {request.method} {request.url}")


class TestSettlementPrice:
    """An expired option settles at its real stock's close on expiry day, as it traded
    then: the strike's own scale."""

    async def _hold(self, store: TrackingStore, sid: str, symbol: str, opened: date) -> None:
        await store.create_session(sid, "test-strategy", "noop", "m", market=MarketType.OPTIONS)
        with store_clock(datetime(opened.year, opened.month, opened.day, 11, tzinfo=ET)):
            await seed_position(store, sid, symbol, "1", "2000", "0")

    async def _full_pass(
        self, store: TrackingStore, alpaca: _AfterExpiry, *, hour: int = 9
    ) -> MagicMock:
        """A pass at *hour* ET; returns its alerts."""
        alerts = MagicMock()
        now = datetime(alpaca.day.year, alpaca.day.month, alpaca.day.day, hour, tzinfo=ET)
        module = "printer.brokers.alpaca.reconcile"
        with (
            patch(f"{module}.datetime", frozen_datetime(now)),
            patch(f"{module}.MarketDataClient", alpaca.market_data),
        ):
            await _reconcile_alpaca_drift(
                store.virtual_book, alpaca.broker, make_settings(), log, alert_manager=alerts
            )
        return alerts

    async def _settled(self, store: TrackingStore, *sids: str) -> dict[str, Decimal]:
        return {
            sid: s.settlement_price
            for sid in sids
            for s in await store.get_session_settlements(sid)
        }

    @pytest.mark.parametrize("day", [date(2026, 12, 19), _EX_DATE], ids=["next-day", "after-split"])
    @pytest.mark.parametrize(
        ("symbol", "worth"),
        [
            pytest.param("ACME261218C01200000", "880", id="call"),
            pytest.param("ACME261218P01210000", "120", id="put"),
            pytest.param("BRKB261218C00500000", "400", id="share-class"),
        ],
    )
    async def test_the_close_is_the_stocks_own_as_it_traded_on_expiry_day(
        self, tracking_store: TrackingStore, symbol: str, worth: str, day: date
    ) -> None:
        """Whenever the pass runs: a later split rescales neither the close nor the strike.
        An option's root has no dot, the stock of a share class does."""
        await self._hold(tracking_store, "s1", symbol, _BEFORE_THE_SPLIT)
        await self._full_pass(tracking_store, _AfterExpiry(day))
        assert await self._settled(tracking_store, "s1") == {"s1": Decimal(worth)}

    @pytest.mark.parametrize(
        ("symbol", "opened_after", "worth"),
        [
            pytest.param("ACME261221C00120000", _EX_DATE, "200", id="expired-on-the-ex-date"),
            pytest.param("ACME261222C00120000", date(2026, 12, 22), "500", id="expired-after-it"),
        ],
    )
    async def test_an_option_held_across_a_split_is_left_to_the_operator(
        self, tracking_store: TrackingStore, symbol: str, opened_after: date, worth: str
    ) -> None:
        """At a split the broker moves the option to another contract, so the one in the
        book isn't the one that expired. It stays as drift, whose alert keeps rescaling
        for stock. A session that opened it from the ex-date on holds the one that did."""
        await self._hold(tracking_store, "across", symbol, _EX_DATE - timedelta(days=1))
        await self._hold(tracking_store, "after", symbol, opened_after)
        alpaca = _AfterExpiry(date(2026, 12, 23))

        await self._full_pass(tracking_store, alpaca, hour=9)
        alerts = await self._full_pass(tracking_store, alpaca, hour=10)

        settled = await self._settled(tracking_store, "across", "after")
        assert settled == {"after": Decimal(worth)}
        [held] = await tracking_store.virtual_book.get_positions("across")
        assert held.qty == Decimal(1)
        [alert] = alerts.send_nowait.call_args_list
        assert alert.args[0] == AlertEvent.POSITION_DRIFT_DETECTED
        assert f"Symbol: {symbol}\nBroker qty: 0\nVbook qty: 1\n" in alert.args[2]
        assert "rescale of a whole stock position: `printer ctl adjust-position`" in alert.args[2]

    @pytest.mark.parametrize(
        ("symbol", "path", "status"),
        [
            pytest.param("ACME1261218C00120000", "", 0, id="adjusted-root"),
            pytest.param("ACME261218C01200000", _SPLITS, 422, id="splits-unread"),
            pytest.param("ACME261218C01200000", _SPLITS, 401, id="splits-unread-401"),
            pytest.param("ACME261218C01200000", "/v2/stocks/bars", 422, id="close-unread"),
        ],
    )
    async def test_one_that_cant_be_priced_waits_and_the_rest_settle(
        self, tracking_store: TrackingStore, symbol: str, path: str, status: int
    ) -> None:
        await self._hold(tracking_store, "waits", symbol, _BEFORE_THE_SPLIT)
        await self._hold(tracking_store, "settles", "BRKB261218C00500000", _BEFORE_THE_SPLIT)
        alpaca = _AfterExpiry(date(2026, 12, 19))
        alpaca.refusals = {(path, "ACME"): status}

        await self._full_pass(tracking_store, alpaca)

        settled = await self._settled(tracking_store, "waits", "settles")
        assert settled == {"settles": Decimal("400")}

    async def test_a_data_plan_without_splits_holds_no_option_back(
        self, tracking_store: TrackingStore
    ) -> None:
        """The broker answers 403 for data the plan doesn't cover, on every pass: no split
        is known, and the log says so once."""
        await self._hold(tracking_store, "acme", "ACME261218C01200000", _BEFORE_THE_SPLIT)
        await self._hold(tracking_store, "brkb", "BRKB261218C00500000", _BEFORE_THE_SPLIT)
        alpaca = _AfterExpiry(date(2026, 12, 19))
        alpaca.refusals = {(_SPLITS, "ACME"): 403, (_SPLITS, "BRK.B"): 403}

        with structlog.testing.capture_logs() as logs:
            alerts = await self._full_pass(tracking_store, alpaca)

        settled = await self._settled(tracking_store, "acme", "brkb")
        assert settled == {"acme": Decimal("880"), "brkb": Decimal("400")}
        [refused] = [e for e in logs if e["event"] == "options_settlement_splits_refused"]
        assert (refused["log_level"], refused["stocks"]) == ("warning", ["ACME", "BRK.B"])
        alerts.send_nowait.assert_not_called()


@pytest.mark.usefixtures("drift_clock")
class TestAlpacaDriftAlerts:
    """Drift alerts once persistent, and reconcile never trades on it."""

    async def _run_drift(self, vbook: VirtualBook, broker: AsyncMock, *, passes: int) -> MagicMock:
        alerts = MagicMock()
        for _ in range(passes):
            await _reconcile_alpaca_drift(vbook, broker, make_settings(), log, alert_manager=alerts)
        return alerts

    async def test_first_sighting_does_not_alert(self, tracking_store: TrackingStore) -> None:
        broker = mock_alpaca_client()
        broker.get_positions.return_value = [_position("AAPL", "5")]
        alerts = await self._run_drift(VirtualBook(tracking_store), broker, passes=1)
        alerts.send_nowait.assert_not_called()

    @pytest.mark.parametrize("symbol", ["AAPL", "BTC/USD", _LIVE_CALL])
    async def test_persistent_unclaimed_drift_alerts_without_trading(
        self, tracking_store: TrackingStore, symbol: str
    ) -> None:
        """No session claims the position: the operator is alerted, and nothing
        is closed or canceled."""
        broker = mock_alpaca_client()
        broker.get_positions.return_value = [_position(symbol, "5")]
        alerts = await self._run_drift(VirtualBook(tracking_store), broker, passes=2)
        events = [c.args[0] for c in alerts.send_nowait.call_args_list]
        assert events == [AlertEvent.POSITION_DRIFT_DETECTED]
        broker.close_position.assert_not_awaited()
        broker.cancel_order.assert_not_awaited()
        broker.submit_order.assert_not_awaited()
