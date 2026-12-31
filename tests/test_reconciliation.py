"""Reconciliation orchestration tests.

Tests the dispatch, error handling, and conditional logic in reconciliation.py.
VirtualBook internals (fill recording, drift detection, orphan recovery) are
tested in test_virtual_book.py — here we verify the orchestration layer.
"""

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_UP, Decimal
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import structlog
import structlog.testing

from printer.brokers import BrokerName
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError, AlpacaClient, CryptoFees
from printer.brokers.alpaca.fees import CRYPTO_FEE_RATE, CRYPTO_QTY_QUANTUM
from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift, _reconcile_alpaca_sessions
from printer.core.external_close import record_external_close
from printer.core.ledger_check import verify_session_ledger
from printer.core.orchestrator import resume_strategy_loop
from printer.core.reconciliation import ReconciliationError, run_reconciliation
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.core.virtual_book import AdjustmentPlan, VirtualBook, session_order_prefix
from printer.support.types import AgentRole, MarketType
from printer.support.utils import ZERO
from printer.tracking.models import (
    AdjustmentKind,
    AdjustmentSource,
    FeeCorrection,
    Session,
    SessionStatus,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    Bar,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    ReconciliationDrift,
    TimeInForce,
)
from printer.trading.sessions import ET
from tests.helpers import (
    closed_position_row,
    make_services,
    make_settings,
    make_strategy,
    mock_alpaca_client,
    mock_kalshi_client,
    mock_response,
    mock_session_brokers,
    seed_position,
    ticking_datetime,
    unguarded,
)


def _make_drift(
    symbol: str = "AAPL",
    broker_qty: str = "10",
    virtual_sum_qty: str = "0",
) -> ReconciliationDrift:
    bq = Decimal(broker_qty)
    vq = Decimal(virtual_sum_qty)
    return ReconciliationDrift(
        symbol=symbol,
        broker_qty=bq,
        virtual_sum_qty=vq,
        drift=bq - vq,
        session_breakdown={},
        session_strategies={},
    )


def _make_broker_order(
    order_id: str = "ord-1",
    symbol: str = "AAPL",
    status: OrderStatus = OrderStatus.FILLED,
) -> Order:
    return Order(
        id=order_id,
        symbol=symbol,
        qty=Decimal("10"),
        filled_qty=Decimal("10"),
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
        status=status,
    )


def _make_session(
    session_id: str = "sess-1",
    market: MarketType | str = MarketType.STOCKS,
) -> Session:
    from datetime import UTC, datetime

    # Accept a MarketType enum (single market) or a pre-formatted
    # comma-separated string for multi-market sessions.
    # Check MarketType first — StrEnum is a str subclass.
    market_str = market.value if isinstance(market, MarketType) else market
    return Session(
        id=session_id,
        strategy_name="test-strategy",
        harness="test",
        model="test",
        market=market_str,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


# ── Entry point & session discovery ──────────────────────────────────────


class TestRunReconciliation:
    async def test_waits_for_a_running_pass(self, tracking_store: TrackingStore) -> None:
        """A pass started while another holds the lock waits for it, then runs."""
        alpaca = mock_alpaca_client()

        async with tracking_store.virtual_book.reconcile_lock:
            waiting = asyncio.create_task(
                run_reconciliation(
                    tracking_store,
                    make_settings(),
                    structlog.get_logger(),
                    brokers={BrokerName.ALPACA: alpaca},
                )
            )
            for _ in range(10):
                await asyncio.sleep(0)
            queued = not waiting.done()
            calls_while_held = list(alpaca.method_calls)
        async with asyncio.timeout(5):
            reconciled = await waiting

        assert queued
        assert calls_while_held == []
        assert reconciled == frozenset({BrokerName.ALPACA})
        alpaca.get_positions.assert_called_once()

    async def test_no_sessions_no_work(self, tracking_store: TrackingStore) -> None:
        """No pending orders or positions → no client calls."""
        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()

        await run_reconciliation(tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca})

        alpaca.get_orders_since.assert_not_called()

    async def test_returns_the_brokers_it_reconciled(self, tracking_store: TrackingStore) -> None:
        """A fast pass reports only the brokers it had work for; a full pass, all."""
        brokers = {BrokerName.ALPACA: mock_alpaca_client(), BrokerName.KALSHI: mock_kalshi_client()}
        log = structlog.get_logger()

        fast = await run_reconciliation(
            tracking_store, make_settings(), log, brokers=brokers, full=False
        )
        full = await run_reconciliation(tracking_store, make_settings(), log, brokers=brokers)

        assert (fast, full) == (frozenset(), frozenset(brokers))

    async def test_discovers_sessions_from_pending_orders(
        self, tracking_store: TrackingStore
    ) -> None:
        """A pending order in the DB → session discovered → its orders reconcile."""
        session_id = "sess-pending"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        # Return the order as filled so the pass can reconcile it
        alpaca.get_orders_since.return_value = [
            _make_broker_order("ord-1", "AAPL", OrderStatus.FILLED)
        ]

        await run_reconciliation(tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca})

        # Alpaca was called (session was discovered and reconciled)
        alpaca.get_orders_since.assert_called()

    async def test_all_brokers_failing_raises(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Every attempted broker failing should propagate so the manager alerts."""
        import dataclasses as _dc

        import pytest

        from printer.brokers import BROKERS

        session_id = "sess-all-fail"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-fail",
            client_order_id="coid-fail",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        async def _always_fail(**_kw: object) -> None:
            raise RuntimeError("upstream outage")

        failing_spec = _dc.replace(BROKERS[BrokerName.ALPACA], reconcile=_always_fail)
        monkeypatch.setattr(
            "printer.core.reconciliation.BROKERS", {BrokerName.ALPACA: failing_spec}
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()

        with pytest.raises(ReconciliationError) as raised:
            await run_reconciliation(
                tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca}
            )
        assert str(raised.value) == "1 of 1 brokers failed — alpaca: upstream outage"
        assert raised.value.failures.keys() == {BrokerName.ALPACA}
        assert raised.value.reconciled == frozenset()

    async def test_one_failed_broker_fails_the_pass_after_the_others_run(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """One broker down fails the pass, so the manager's alarm sees a one-broker
        outage; the healthy broker still reconciles, and the heartbeat counts the failure."""
        import dataclasses as _dc

        from printer.brokers import BROKERS

        stocks_sid = "sess-stocks"
        prediction_sid = "sess-prediction"
        await tracking_store.create_session(
            stocks_sid, "stocks-strategy", "test", "test", MarketType.STOCKS
        )
        await tracking_store.create_session(
            prediction_sid, "prediction-strategy", "test", "test", MarketType.PREDICTION
        )
        cid_stocks = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="stocks-strategy",
            session_id=stocks_sid,
        )
        await tracking_store.record_session_order(
            order_id="ord-stocks",
            client_order_id="coid-stocks",
            session_id=stocks_sid,
            strategy_name="stocks-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cid_stocks,
        )

        async def _fail(**_kw: object) -> None:
            raise httpx.ConnectTimeout("")

        kalshi_reconcile = AsyncMock()
        monkeypatch.setattr(
            "printer.core.reconciliation.BROKERS",
            {
                BrokerName.ALPACA: _dc.replace(BROKERS[BrokerName.ALPACA], reconcile=_fail),
                BrokerName.KALSHI: _dc.replace(
                    BROKERS[BrokerName.KALSHI], reconcile=kalshi_reconcile
                ),
            },
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()

        with (
            structlog.testing.capture_logs() as captured,
            pytest.raises(
                ReconciliationError, match=r"^1 of 2 brokers failed — alpaca: ConnectTimeout$"
            ) as raised,
        ):
            await run_reconciliation(
                tracking_store,
                settings,
                log,
                brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
            )

        kalshi_reconcile.assert_awaited_once()
        assert raised.value.reconciled == {BrokerName.KALSHI}
        events = {e["event"]: e for e in captured}
        assert events["broker_reconciliation_failed"]["error"] == "ConnectTimeout"
        assert events["reconciliation_pass"]["failed"] == 1


@pytest.mark.usefixtures("drift_clock")
class TestDriftAlertsPerBroker:
    async def test_a_standing_alpaca_drift_leaves_kalshi_its_own_alert(
        self, tracking_store: TrackingStore
    ) -> None:
        """Alpaca reconciles first, so with one cooldown key its standing drift
        alert would hold Kalshi's in cooldown on every pass."""
        from printer.support.alerts import AlertManager
        from printer.trading.prediction import ContractPosition

        alpaca, kalshi = mock_alpaca_client(), mock_kalshi_client()
        alpaca.get_positions.return_value = [
            Position(
                symbol="AAPL",
                qty=Decimal("5"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("100"),
                cost_basis=Decimal("500"),
                realized_pnl=Decimal("0"),
            )
        ]
        kalshi.get_positions.return_value = [ContractPosition(ticker="KXTEST", yes_count=5)]
        alerts = AlertManager("https://hooks.slack.com/services/T/B/X")
        dispatch = AsyncMock()

        with patch.object(alerts, "_dispatch", dispatch):
            for _ in range(2):  # the first sighting isn't persistent yet
                await run_reconciliation(
                    tracking_store,
                    make_settings(),
                    structlog.get_logger(),
                    brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
                    alert_manager=alerts,
                )
                await asyncio.sleep(0)
            await alerts.close()

        assert [c.args[0] for c in dispatch.call_args_list] == [
            "Position drift detected (1 symbol(s))",
            "Position drift detected (Kalshi, 1 symbol(s))",
        ]


class TestLedgerCheckDispatch:
    async def _seed_corrupted_session(self, tracking_store: TrackingStore) -> str:
        session_id = "sess-ledger"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        vbook = VirtualBook(tracking_store)
        await vbook.record_order(
            order_id="ord-lc1",
            client_order_id=f"ptr-{session_id[:8]}-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("ord-lc1", Decimal("10"), Decimal("150"))
        with unguarded(tracking_store):
            await tracking_store._write(
                "UPDATE session_positions SET realized_pnl = '77' WHERE session_id = ?",
                (session_id,),
            )
        return session_id

    async def test_full_pass_fires_alert_on_corrupted_ledger(
        self, tracking_store: TrackingStore
    ) -> None:
        session_id = await self._seed_corrupted_session(tracking_store)
        alpaca = mock_alpaca_client()
        alerts = MagicMock()

        await run_reconciliation(
            tracking_store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={session_id},
            full=True,
            alert_manager=alerts,
        )

        alerts.send_nowait.assert_called_once()
        assert alerts.send_nowait.call_args.args[0].value == "ledger_replay_mismatch"

    async def test_fast_pass_skips_ledger_check(self, tracking_store: TrackingStore) -> None:
        session_id = await self._seed_corrupted_session(tracking_store)
        alpaca = mock_alpaca_client()
        alerts = MagicMock()

        await run_reconciliation(
            tracking_store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={session_id},
            full=False,
            alert_manager=alerts,
        )

        alerts.send_nowait.assert_not_called()


class TestReconciliationHeartbeat:
    """Fast passes are silent unless something changed, so the full pass carries liveness."""

    async def _pass_events(self, tracking_store: TrackingStore, *, full: bool) -> list[Any]:
        with structlog.testing.capture_logs() as captured:
            await run_reconciliation(
                tracking_store,
                make_settings(),
                structlog.get_logger(),
                brokers={BrokerName.ALPACA: mock_alpaca_client()},
                session_ids=set(),
                full=full,
            )
        return [e for e in captured if e["event"] == "reconciliation_pass"]

    async def test_full_pass_logs_heartbeat(self, tracking_store: TrackingStore) -> None:
        assert len(await self._pass_events(tracking_store, full=True)) == 1

    async def test_fast_pass_logs_nothing(self, tracking_store: TrackingStore) -> None:
        assert await self._pass_events(tracking_store, full=False) == []


# ── Crypto sell fees: the dollar true-up ─────────────────────────────────


async def _booked_crypto_sell(
    tracking_store: TrackingStore, market: MarketType = MarketType.CRYPTO
) -> str:
    """A terminal BTC sell booked with its estimated 2.50 taker fee; returns the session,
    recorded as trading *market*."""
    session_id = "sess-cfee"
    await tracking_store.create_session(session_id, "test-strategy", "test", "test", market)
    await tracking_store.record_session_order(
        order_id="ord-cfee",
        client_order_id=f"ptr-{session_id[:8]}-x",
        session_id=session_id,
        strategy_name="test-strategy",
        symbol="BTC/USD",
        side="sell",
        qty=Decimal("1"),
        cycle_id=None,
        status="filled",
    )
    # Estimated taker fee 2.50 already folded into realized (1000 - 2.50).
    await tracking_store.record_fill_atomic(
        "ord-cfee",
        filled_qty=Decimal("1"),
        filled_avg_price=Decimal("50000"),
        qty=Decimal("0"),
        avg_entry_price=Decimal("49000"),
        realized_pnl=Decimal("997.50"),
        total_fees=Decimal("2.50"),
        fill_event_id="fe-cfee",
        fill_qty=Decimal("1"),
        fill_price=Decimal("50000"),
        fill_fee=Decimal("2.50"),
        fill_fee_in_base=Decimal("0"),
    )
    return session_id


class TestCryptoFeeTrueUp:
    async def test_reconcile_pass_corrects_fees_from_activities(
        self, tracking_store: TrackingStore
    ) -> None:
        """End to end: a CFEE activity for a terminal crypto sell replaces the
        estimated fee and returns the overage to realized P&L."""
        session_id = await _booked_crypto_sell(tracking_store)

        settings = make_settings()
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []
        alpaca.get_orders_since.return_value = [_make_broker_order("ord-cfee", "BTC/USD")]
        alpaca.get_crypto_fee_activities.return_value = CryptoFees(
            {"ord-cfee": Decimal("1.50")}, {}, None
        )

        # Explicit session_ids mirrors the pre-cycle reconcile path — a flat
        # session isn't auto-discovered but is always passed for the live one.
        await run_reconciliation(
            tracking_store,
            settings,
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={session_id},
        )

        order = await tracking_store.get_session_order("ord-cfee")
        assert order is not None and order.total_fees == Decimal("1.50")
        _, realized = await closed_position_row(tracking_store, session_id, "BTC/USD")
        assert realized == Decimal("998.50")

    async def test_one_failed_correction_leaves_the_rest_applied(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session_id = await _booked_crypto_sell(tracking_store)
        original = VirtualBook.correct_fill_fee

        async def correct(self: VirtualBook, order_id: str, actual: Decimal) -> bool:
            if order_id == "ord-broken":
                raise RuntimeError("no position row")
            return await original(self, order_id, actual)

        monkeypatch.setattr(VirtualBook, "correct_fill_fee", correct)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []
        alpaca.get_orders_since.return_value = [
            _make_broker_order(order_id, "BTC/USD") for order_id in ("ord-broken", "ord-cfee")
        ]
        alpaca.get_crypto_fee_activities.return_value = CryptoFees(
            {"ord-broken": Decimal("9"), "ord-cfee": Decimal("1.50")}, {}, None
        )

        await run_reconciliation(
            tracking_store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={session_id},
        )

        order = await tracking_store.get_session_order("ord-cfee")
        assert order is not None and order.total_fees == Decimal("1.50")

    async def test_failed_activities_fetch_warns_and_the_pass_continues(
        self, tracking_store: TrackingStore
    ) -> None:
        session_id = await _booked_crypto_sell(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []
        alpaca.get_orders_since.return_value = []
        alpaca.get_crypto_fee_activities.side_effect = ConnectionError("activities down")
        vbook = tracking_store.virtual_book

        with (
            structlog.testing.capture_logs() as captured,
            patch.object(vbook, "correct_fill_fee") as correct,
            patch.object(vbook, "reconcile_orphaned_orders", return_value=0) as orphans,
        ):
            await run_reconciliation(
                tracking_store,
                make_settings(),
                structlog.get_logger(),
                brokers={BrokerName.ALPACA: alpaca},
                session_ids={session_id},
            )

        [warning] = [e for e in captured if e["event"] == "crypto_fee_activities_failed"]
        assert warning["log_level"] == "warning" and "activities down" in warning["error"]
        correct.assert_not_called()
        orphans.assert_called()
        order = await tracking_store.get_session_order("ord-cfee")
        assert order is not None and order.total_fees == Decimal("2.50")


_RSID = "sess-cfee-replaced"


def _sell(
    order_id: str, filled: str, avg: str, status: OrderStatus, *, replaces: str | None = None
) -> Order:
    """The broker's report of a BTC/USD limit sell of 0.06."""
    return Order(
        id=order_id,
        symbol="BTC/USD",
        qty=Decimal("0.06"),
        filled_qty=Decimal(filled),
        filled_avg_price=Decimal(avg),
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        time_in_force=TimeInForce.GTC,
        status=status,
        limit_price=Decimal(avg),
        replaces=replaces,
    )


_BOUGHT = Order(
    id="b",
    symbol="BTC/USD",
    qty=Decimal("0.1"),
    filled_qty=Decimal("0.1"),
    filled_avg_price=Decimal("40000"),
    side=OrderSide.BUY,
    order_type=OrderType.LIMIT,
    time_in_force=TimeInForce.GTC,
    status=OrderStatus.FILLED,
    limit_price=Decimal("40000"),
)
# s2 sells the other 0.036 at 40,500: a 6.10 estimate on all 0.06, 3.64 its own.
_S2_FILLED = _sell("s2", "0.06", "40700", OrderStatus.FILLED, replaces="s")


class TestCryptoFeeTrueUpOfReplacements:
    """A replacement's totals open with the fees of the fills it carried over,
    while the broker files each execution's fee under the order that took it:
    the true-up keeps the carried fees, so each order nets its own actual.

    Hold 0.1 BTC bought at 40,000 and sell 0.06: 0.024 fill at 41,000 with a
    2.46 fee estimate, then the sell is replaced by s2, opening at those fills.
    """

    @pytest.fixture
    def alpaca(self) -> AsyncMock:
        return mock_alpaca_client()

    @staticmethod
    async def _pass(
        store: TrackingStore, alpaca: AsyncMock, orders: list[Order], fees: dict[str, str]
    ) -> None:
        alpaca.get_orders_since.return_value = [_BOUGHT, *orders]
        alpaca.get_crypto_fee_activities.return_value = CryptoFees(
            {k: Decimal(v) for k, v in fees.items()}, {}, None
        )
        await run_reconciliation(
            store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={_RSID},
        )

    @staticmethod
    async def _replace(store: TrackingStore, replaced: str, new: str) -> None:
        """Record the replace as the replace tool does."""
        await store.virtual_book.record_replacement(
            replaced, new, f"ptr-{new}", qty=Decimal("0.06"), order_type="limit",
            limit_price=Decimal("40500"), stop_price=None, trail_percent=None,
            time_in_force="gtc", expires_at=None, extended_hours=None, cycle_id=None,
            risk_price=None,
        )  # fmt: skip

    async def _sell_replaced(self, store: TrackingStore, alpaca: AsyncMock) -> None:
        await store.create_session(_RSID, "test-strategy", "test", "test", MarketType.CRYPTO)
        for order_id, side, qty in (("b", OrderSide.BUY, "0.1"), ("s", OrderSide.SELL, "0.06")):
            await store.virtual_book.record_order(
                order_id=order_id,
                client_order_id=f"ptr-{order_id}",
                session_id=_RSID,
                strategy_name="test-strategy",
                symbol="BTC/USD",
                side=side,
                qty=Decimal(qty),
                order_type="limit",
            )
        part = _sell("s", "0.024", "41000", OrderStatus.PARTIALLY_FILLED)
        await self._pass(store, alpaca, [part], {})
        await self._replace(store, "s", "s2")

    @staticmethod
    def _s_replaced(filled: str = "0.024") -> Order:
        return _sell("s", filled, "41000", OrderStatus.REPLACED)

    @staticmethod
    async def _books(store: TrackingStore) -> tuple[Decimal, dict[str, Decimal], int]:
        """(realized P&L, each order's own fees, fee corrections journaled), once
        the ledger check finds the journals agree."""
        _, realized = await closed_position_row(store, _RSID, "BTC/USD")
        own = {f.order_id: f.fees for f in await store.get_order_fees_for_replay(_RSID)}
        assert await verify_session_ledger(store, _RSID) == []
        return realized, own, len(await store.get_fee_corrections_for_replay(_RSID))

    @pytest.mark.parametrize(
        ("s2_actual", "realized", "corrections"),
        [
            # The actuals are the estimates: 0.024 x 1,000 + 0.036 x 500, less 6.10.
            ("3.64", Decimal("35.90"), 0),
            # s2's 3 cents above.
            ("3.67", Decimal("35.87"), 1),
        ],
    )
    async def test_a_replacement_nets_its_own_actual(
        self,
        tracking_store: TrackingStore,
        alpaca: AsyncMock,
        s2_actual: str,
        realized: Decimal,
        corrections: int,
    ) -> None:
        await self._sell_replaced(tracking_store, alpaca)
        # s2's own fills come in two, so its opening is read from its first.
        s2_part = _sell("s2", "0.04", "40800", OrderStatus.PARTIALLY_FILLED, replaces="s")
        await self._pass(tracking_store, alpaca, [self._s_replaced(), s2_part], {})
        records = {"s": "2.46", "s2": s2_actual}

        for _ in range(3):  # later passes write nothing
            await self._pass(tracking_store, alpaca, [self._s_replaced(), _S2_FILLED], records)
            assert await self._books(tracking_store) == (
                realized,
                {"b": ZERO, "s": Decimal("2.46"), "s2": Decimal(s2_actual)},
                corrections,
            )

    async def test_a_chain_trued_from_records_in_two_batches(
        self, tracking_store: TrackingStore, alpaca: AsyncMock
    ) -> None:
        """s2 sells 0.016 at 40,800 (1.63 estimated) and is replaced by s3, which
        sells the last 0.02 at 40,500 (2.03). Each record is a cent above."""
        await self._sell_replaced(tracking_store, alpaca)
        s2_part = _sell("s2", "0.04", "40920", OrderStatus.PARTIALLY_FILLED, replaces="s")
        await self._pass(tracking_store, alpaca, [self._s_replaced(), s2_part], {})
        await self._replace(tracking_store, "s2", "s3")
        s2_replaced = s2_part.model_copy(update={"status": OrderStatus.REPLACED})
        s3 = _sell("s3", "0.06", "40780", OrderStatus.FILLED, replaces="s2")
        orders = [self._s_replaced(), s2_replaced, s3]

        await self._pass(tracking_store, alpaca, orders, {"s3": "2.04"})
        assert (await self._books(tracking_store))[0] == Decimal("40.67")
        for _ in range(2):
            await self._pass(
                tracking_store, alpaca, orders, {"s": "2.47", "s2": "1.64", "s3": "2.04"}
            )
            # 24 + 12.80 + 10 of gains, less 2.47 + 1.64 + 2.04.
            assert await self._books(tracking_store) == (
                Decimal("40.65"),
                {"b": ZERO, "s": Decimal("2.47"), "s2": Decimal("1.64"), "s3": Decimal("2.04")},
                3,
            )

    async def test_a_replacement_with_no_fills_of_its_own_is_left_alone(
        self, tracking_store: TrackingStore, alpaca: AsyncMock
    ) -> None:
        await self._sell_replaced(tracking_store, alpaca)
        s2_canceled = _sell("s2", "0.024", "41000", OrderStatus.CANCELED, replaces="s")

        await self._pass(tracking_store, alpaca, [self._s_replaced(), s2_canceled], {"s": "2.48"})

        s2 = await tracking_store.get_session_order("s2")
        assert s2 is not None and s2.total_fees == Decimal("2.46")
        assert await self._books(tracking_store) == (
            Decimal("21.52"),
            {"b": ZERO, "s": Decimal("2.48"), "s2": ZERO},
            1,
        )

    async def test_a_replacement_trued_to_its_own_actual_alone_heals(
        self, tracking_store: TrackingStore, alpaca: AsyncMock
    ) -> None:
        """A replacement trued to its broker figure alone is trued back to that
        figure plus the fees it carried over."""
        await self._sell_replaced(tracking_store, alpaca)
        orders = [self._s_replaced(), _S2_FILLED]
        await self._pass(tracking_store, alpaca, orders, {})
        await tracking_store.apply_fee_correction(order_id="s2", total_fees=Decimal("3.64"))
        assert await self._books(tracking_store) == (
            Decimal("38.36"),
            {"b": ZERO, "s": Decimal("2.46"), "s2": Decimal("1.18")},
            1,
        )

        for _ in range(2):
            await self._pass(tracking_store, alpaca, orders, {"s": "2.46", "s2": "3.64"})
            assert await self._books(tracking_store) == (
                Decimal("35.90"),
                {"b": ZERO, "s": Decimal("2.46"), "s2": Decimal("3.64")},
                2,
            )

    async def test_a_replaced_order_is_trued_once_its_late_fill_is_booked(
        self, tracking_store: TrackingStore, alpaca: AsyncMock
    ) -> None:
        """The replace's answer missed a fill: s had sold 0.03, not 0.024. Its
        record (2 cents above its 3.08 estimate) arrives while its own read fails.
        Trued then, its late fill would write the estimate back over the true-up
        and the next pass would charge the 2 cents again."""
        await self._sell_replaced(tracking_store, alpaca)
        # s2 sells the other 0.03 at 40,500: 6.11 estimated on all 0.06, 3.03 its own.
        s2 = _sell("s2", "0.06", "40750", OrderStatus.FILLED, replaces="s")
        records = {"s": "3.10", "s2": "3.04"}
        alpaca.get_order.side_effect = ConnectionError("read failed")
        await self._pass(tracking_store, alpaca, [s2], records)
        assert (await self._books(tracking_store))[1:] == (
            {"b": ZERO, "s": Decimal("2.46"), "s2": ZERO},
            0,
        )

        alpaca.get_order.side_effect = None
        for _ in range(2):
            await self._pass(tracking_store, alpaca, [self._s_replaced("0.03"), s2], records)
            # 0.03 x 1,000 + 0.03 x 500, less 3.10 + 3.04.
            assert await self._books(tracking_store) == (
                Decimal("38.86"),
                {"b": ZERO, "s": Decimal("3.10"), "s2": Decimal("3.04")},
                2,
            )

    async def test_a_record_of_a_fill_the_book_never_took_charges_nothing(
        self, tracking_store: TrackingStore, alpaca: AsyncMock
    ) -> None:
        """The broker suspends s2 before it sells, which ends the book's polling, and
        fills it afterwards."""
        await self._sell_replaced(tracking_store, alpaca)
        s2_suspended = _sell("s2", "0.024", "41000", OrderStatus.SUSPENDED, replaces="s")
        await self._pass(tracking_store, alpaca, [self._s_replaced(), s2_suspended], {})

        for _ in range(2):
            await self._pass(
                tracking_store,
                alpaca,
                [self._s_replaced(), _S2_FILLED],
                {"s": "2.46", "s2": "3.64"},
            )
            assert await self._books(tracking_store) == (
                Decimal("21.54"),  # s's 24 of gains less its 2.46
                {"b": ZERO, "s": Decimal("2.46"), "s2": ZERO},
                0,
            )


# ── Crypto buy fees: the coin true-up ────────────────────────────────────

_MAKER = Decimal("0.0015")


@dataclass(frozen=True)
class _Execution:
    qty: Decimal
    price: Decimal
    rate: Decimal  # the fee rate the broker charged it
    at: datetime  # when, and when its fee record was created
    cum: Decimal  # the order's filled quantity after it


class _WaitClock:
    """What the wait for fill records runs on in place of real time, so a stalled machine
    changes no outcome. A read that takes time and the pause before a second read move the
    clock, each to its end in turn once nothing else can go on, and take no real time. The
    wait's own limit ends as the clock passes it, never while only real work is under way."""

    def __init__(self) -> None:
        self.now = 0.0
        self._ends: dict[asyncio.Timeout, float] = {}
        self._pauses = 0
        self._quiet = 0  # turns of the loop since a pause last began or ended
        self._mover: asyncio.Task[None] | None = None

    def monotonic(self) -> float:
        return self.now

    @contextlib.asynccontextmanager
    async def timeout(self, seconds: float) -> AsyncIterator[None]:
        async with asyncio.timeout(None if seconds > 0 else 0) as limit:
            if seconds > 0:
                self._ends[limit] = self.now + seconds
            try:
                yield
            finally:
                self._ends.pop(limit, None)

    async def wait_for(self, awaited: Awaitable[object], seconds: float) -> None:
        self._pauses += 1
        self._quiet = 0
        if self._mover is None:
            self._mover = asyncio.create_task(self._move())
        try:
            async with self.timeout(seconds):
                await awaited
        finally:
            self._pauses -= 1
            self._quiet = 0

    async def sleep(self, seconds: float) -> None:
        if seconds:
            with contextlib.suppress(TimeoutError):
                await self.wait_for(asyncio.Event().wait(), seconds)
        else:
            await asyncio.sleep(0)

    async def _move(self) -> None:
        while self._pauses:
            await asyncio.sleep(0)
            self._quiet += 1
            if self._quiet > 20:  # what the last one set off has come to rest
                limit = min(self._ends, key=self._ends.__getitem__)
                # A hair late, as a real one is.
                self.now = max(self.now, self._ends.pop(limit)) + 1e-6
                limit.reschedule(0)
                self._quiet = 0
        self._mover = None


class _Venue:
    """The broker and its account in a fee true-up test.

    Orders are recorded in the book as the order tools record them and fill at
    the broker in executions. Each execution posts one fee record, its rate on
    its size rounded up: a buy's in the coin, at 9 places, a sell's in dollars,
    to the cent. The account holds every buy execution less its record, less
    every sell and what was swept. Its order list and its fee records honor a read's
    start, and its fill records are read by their order; the real client reads both
    records over HTTP. *clock* is the store's, the book's and the pass's, each reading a
    microsecond after the last so writes keep their order; the wait for fill records runs
    on its own.
    """

    def __init__(self, store: TrackingStore, alpaca: AsyncMock, clock: Any) -> None:
        self.store = store
        self.alpaca = alpaca
        self.clock = clock
        self.wait_clock = _WaitClock()
        self.sessions: set[str] = set()
        self.reports: dict[str, Order] = {}
        self.executions: defaultdict[str, list[_Execution]] = defaultdict(list)
        self.posted: set[str] = set()  # orders whose records have posted
        self.unlisted: set[str] = set()  # orders the pass's batch leaves out
        self.stray_coin: dict[str, Decimal] = {}  # coin records no buy explains
        self.complete_after: datetime | None = None
        self.filters_by_date = False  # a read's start is compared with a record's date
        # How many of an order's latest executions have no fill record yet, at each read of
        # them in turn; the last figure holds.
        self.unshown: dict[str, list[int]] = {}
        # What a read of an order's gets instead: a refusal's status, or an error.
        self.refused: dict[str, int | Exception] = {}
        self.fill_records_take = 0.0  # seconds to answer a read of them
        self.takes: dict[str, float] = {}  # and of one order's, where it differs
        self.fill_reads: list[str] = []  # the orders asked for
        self.reading = self.most_reading = 0  # reads of them in flight, now and at most
        self.swept = ZERO
        self.client = AlpacaClient(make_settings())
        self.client._http.request = AsyncMock(side_effect=self._activities)  # type: ignore[method-assign]
        alpaca._client = self.client
        alpaca.get_executions.side_effect = partial(AlpacaBroker.get_executions, alpaca)
        alpaca.estimate_fee_in_base = partial(AlpacaBroker.estimate_fee_in_base, alpaca)
        alpaca.get_orders_since.side_effect = self._orders_since
        alpaca.get_order.side_effect = lambda order_id: self.reports[order_id]
        alpaca.get_crypto_fee_activities.side_effect = self.fees

    async def session(self, sid: str) -> None:
        """A crypto session, asleep between cycles."""
        await self.store.create_session(sid, "test-strategy", "test", "test", MarketType.CRYPTO)
        await self.store.mark_session_sleeping(sid)
        self.sessions.add(sid)

    async def place(
        self, sid: str, order_id: str, side: OrderSide, qty: str, *, recorded: bool = True
    ) -> None:
        """An order working at the broker, which the order tools recorded unless not
        *recorded*: still on its way to the book."""
        self.reports[order_id] = Order(
            id=order_id,
            symbol="BTC/USD",
            qty=Decimal(qty),
            filled_qty=ZERO,
            side=side,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.ACCEPTED,
            submitted_at=self.clock.now(UTC),
        )
        if recorded:
            await self.record(sid, order_id)

    async def record(self, sid: str, order_id: str) -> None:
        """Record a placed order in the book, as the order tools do."""
        report = self.reports[order_id]
        await self.store.virtual_book.record_order(
            order_id=order_id,
            client_order_id=f"ptr-{order_id}",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="BTC/USD",
            side=report.side or OrderSide.BUY,
            qty=report.qty or ZERO,
            order_type="limit",
        )

    async def replace(self, order_id: str, new_id: str, *, recorded: bool = True) -> None:
        """Replace a working buy, which the replace tool recorded unless not *recorded*:
        its answer was lost."""
        old = self.reports[order_id]
        if recorded:
            await self.store.virtual_book.record_replacement(
                order_id, new_id, f"ptr-{new_id}", qty=old.qty or ZERO, order_type="limit",
                limit_price=None, stop_price=None, trail_percent=None, time_in_force="gtc",
                expires_at=None, extended_hours=None, cycle_id=None, risk_price=None,
            )  # fmt: skip
        self.reports[order_id] = old.model_copy(update={"status": OrderStatus.REPLACED})
        self.reports[new_id] = old.model_copy(
            update={
                "id": new_id,
                "status": OrderStatus.ACCEPTED,
                "replaces": order_id,
                "submitted_at": self.clock.now(UTC),
            }
        )

    def execute(self, order_id: str, qty: str, price: str, rate: Decimal = CRYPTO_FEE_RATE) -> None:
        """The broker fills *qty* of the order at *price*, charging *rate*."""
        report = self.reports[order_id]
        filled = report.filled_qty + Decimal(qty)
        execution = _Execution(Decimal(qty), Decimal(price), rate, self.clock.now(UTC), filled)
        self.executions[order_id].append(execution)
        cost = (
            report.filled_qty * (report.filled_avg_price or ZERO) + execution.qty * execution.price
        )
        status = OrderStatus.FILLED if filled == report.qty else OrderStatus.PARTIALLY_FILLED
        self.reports[order_id] = report.model_copy(
            update={"filled_qty": filled, "filled_avg_price": cost / filled, "status": status}
        )

    def cancel(self, order_id: str) -> None:
        self.reports[order_id] = self.reports[order_id].model_copy(
            update={"status": OrderStatus.CANCELED}
        )

    def _bought(self, order_id: str) -> bool:
        return self.reports[order_id].side == OrderSide.BUY

    def _record(self, order_id: str, execution: _Execution) -> Decimal:
        if self._bought(order_id):
            return (execution.qty * execution.rate).quantize(CRYPTO_QTY_QUANTUM, ROUND_UP)
        notional = execution.qty * execution.price
        return (notional * execution.rate).quantize(Decimal("0.01"), ROUND_UP)

    async def _orders_since(self, after: str, **_: object) -> list[Order]:
        start = datetime.fromisoformat(after)
        return [
            o
            for o in self.reports.values()
            if o.id not in self.unlisted and o.submitted_at is not None and o.submitted_at > start
        ]

    async def _activities(self, *_: object, params: dict[str, Any]) -> httpx.Response:
        """A page of the account's fee records from the read's start on, or of one order's
        fill records, newest first."""
        if params["activity_types"] == "FILL":
            return await self._fill_records(params["order_id"], params["page_size"])
        rows = self._fee_rows(datetime.fromisoformat(params["after"]))
        rows.sort(key=lambda row: row["id"], reverse=True)
        if (token := params.get("page_token")) is not None:
            rows = [row for row in rows if row["id"] < token]
        return mock_response(json_data=rows[: params["page_size"]])

    async def _fill_records(self, order_id: str, page_size: int) -> httpx.Response:
        """*order_id*'s fill records shown so far, one per execution, those of one
        millisecond in no order."""
        self.fill_reads.append(order_id)
        self.reading += 1
        self.most_reading = max(self.reading, self.most_reading)
        try:
            await self.wait_clock.sleep(self.takes.get(order_id, self.fill_records_take))
        finally:
            self.reading -= 1
        match self.refused.get(order_id):
            case int(status):
                return mock_response(status, {"message": "refused"})
            case Exception() as error:
                raise error
            case _:
                pass
        unshown = self.unshown.get(order_id, [0])
        late = unshown.pop(0) if len(unshown) > 1 else unshown[0]
        executions = self.executions[order_id]
        rows = [
            {
                "id": f"{e.at.astimezone(ET):%Y%m%d%H%M%S%f}"[:17] + f"::{7 * n % 20:02}",
                "activity_type": "FILL", "order_id": order_id, "symbol": "BTC/USD",
                "transaction_time": e.at.isoformat(), "price": str(e.price),
                "qty": str(e.qty), "cum_qty": str(e.cum),
                "side": "buy" if self._bought(order_id) else "sell",
            }
            for n, e in enumerate(executions[: len(executions) - late])
        ]  # fmt: skip
        rows.sort(key=lambda row: row["id"], reverse=True)
        return mock_response(json_data=rows[:page_size])

    def _fee_rows(self, start: datetime) -> list[dict[str, Any]]:
        """The posted fee records, each dated by New York's day, by which they page."""
        rows = []
        for order_id in self.posted:
            for n, e in enumerate(self.executions[order_id]):
                day = datetime.combine(e.at.astimezone(ET), time(), tzinfo=UTC)
                if (day if self.filters_by_date else e.at) <= start:
                    continue
                fee = str(-self._record(order_id, e))
                row = {"id": f"{day:%Y%m%d}000000000::{order_id}-{n}", "order_id": order_id}
                charged = (
                    {"symbol": "BTCUSD", "qty": fee, "net_amount": "0"}
                    if self._bought(order_id)
                    else {"net_amount": fee}
                )
                rows.append(row | charged)
        return rows

    async def fees(self, since: datetime) -> CryptoFees:
        read = await self.client.get_crypto_fee_activities(since)
        cut = self.complete_after or read.complete_after
        return CryptoFees(read.usd, self.stray_coin | read.coin, cut)

    def held(self) -> Decimal:
        """The coin the account holds."""
        held = -self.swept
        for order_id, executions in self.executions.items():
            for e in executions:
                held += e.qty - self._record(order_id, e) if self._bought(order_id) else -e.qty
        return held

    def wait(self) -> None:
        """Let a few minutes pass, as between full passes."""
        self.clock.last += timedelta(minutes=3)

    async def maker_buy(self, sid: str = "S", order_id: str = "b") -> None:
        """The maker buy, booked."""
        await self.place(sid, order_id, OrderSide.BUY, "0.01")
        self.execute(order_id, "0.01", "46000", _MAKER)
        await self.full_pass()

    async def taker_sweep(self, sid: str = "S", order_id: str = "b") -> None:
        """The taker sweep, booked with its fill records refused: at one fee on the whole."""
        await self.place(sid, order_id, OrderSide.BUY, "0.003400703")
        self.execute(order_id, "0.0030007", "61000")
        self.execute(order_id, "0.000400003", "61000")
        self.refused[order_id] = 403
        await self.full_pass()

    async def sell(self, order_id: str, qty: str, price: str, sid: str = "S") -> None:
        """A sell filled at the taker rate, booked."""
        await self.place(sid, order_id, OrderSide.SELL, qty)
        self.execute(order_id, qty, price)
        await self.full_pass()

    async def full_pass(self, *sids: str, full: bool = True) -> None:
        """A full pass over *sids*, as a session's cycle start runs for it alone, or
        over every session."""
        await run_reconciliation(
            self.store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: self.alpaca},
            session_ids=set(sids or self.sessions),
            full=full,
        )

    async def fast_pass(self) -> None:
        await self.full_pass(full=False)

    async def pass_later(self) -> None:
        self.wait()
        await self.full_pass()

    async def book(self, sid: str) -> Decimal:
        row = await self.store.get_session_position(sid, "BTC/USD")
        return row["qty"] if row is not None else ZERO

    async def books(self) -> dict[str, Decimal]:
        return {sid: await self.book(sid) for sid in sorted(self.sessions)}

    async def corrections(self) -> list[FeeCorrection]:
        return [
            c
            for sid in sorted(self.sessions)
            for c in await self.store.get_fee_corrections_for_replay(sid)
        ]

    async def coin_corrections(self) -> list[FeeCorrection]:
        return [c for c in await self.corrections() if c.coin_delta]

    async def settle(self) -> dict[str, Decimal]:
        """Each session's book once the true-up is done: two more passes, each some
        minutes on, write nothing, and every session's journals replay its ledger."""
        state = (await self.books(), await self.corrections())
        for _ in range(2):
            await self.pass_later()
            assert (await self.books(), await self.corrections()) == state
        for sid in self.sessions:
            assert await verify_session_ledger(self.store, sid) == []
        return state[0]

    async def trips_gap(self, sid: str) -> Decimal:
        """A flat session's round trips less its realized P&L."""
        assert await self.book(sid) == ZERO
        trips = replay_trades(await load_trade_journal(self.store, sid)).round_trips
        _, realized = await closed_position_row(self.store, sid, "BTC/USD")
        return sum((t.pnl for t in trips), ZERO) - realized


@pytest.fixture
def venue(tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch) -> _Venue:
    clock = ticking_datetime(datetime.now(UTC), timedelta(microseconds=1))
    for module in (
        "printer.tracking._helpers",
        "printer.core.virtual_book",
        "printer.brokers.alpaca.reconcile",
    ):
        monkeypatch.setattr(f"{module}.datetime", clock)
    venue = _Venue(tracking_store, mock_alpaca_client(), clock)
    wait = venue.wait_clock
    timed = {"timeout": wait.timeout, "wait_for": wait.wait_for}
    book = "printer.core.virtual_book"
    monkeypatch.setattr(f"{book}.time", SimpleNamespace(monotonic=wait.monotonic))
    monkeypatch.setattr(f"{book}.asyncio", SimpleNamespace(**vars(asyncio) | timed))
    return venue


class TestCryptoCoinFeeTrueUp:
    """A crypto buy's fee is taken in the coin: the book holds each fill less the
    taker estimate, the account each fill less the broker's per-execution records.
    The true-up moves the position the buy filled into by the difference.

    The maker buy: 0.01 BTC that rested, booked 0.009975, held 0.009985 (a record
    of 0.000015 against the 0.000025 estimate). The taker sweep: 0.0030007 and
    0.000400003 taken in two executions the book saw as one, their fill records
    refused, booked 0.003392201, held 0.0033922 (records of 0.000007502 and
    0.000001001 against 0.000008502).
    """

    # ── When a correction applies ──

    async def test_a_maker_buy_sold_before_its_record_never_applies(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.maker_buy()
        await venue.sell("s", "0.009975", "46500")
        venue.posted |= {"b", "s"}

        await venue.pass_later()

        # Flat before the record: the residue stays unowned at the broker, as before.
        assert await venue.settle() == {"S": ZERO}
        assert (venue.held(), await venue.coin_corrections()) == (Decimal("0.00001"), [])

    async def test_an_over_booked_buy_is_removed_at_the_first_pass_and_closes(
        self, venue: _Venue
    ) -> None:
        await venue.session("S")
        await venue.taker_sweep()
        # The book is a billionth above the account: the broker refuses its close.
        assert (await venue.book("S"), venue.held()) == (
            Decimal("0.003392201"),
            Decimal("0.003392200"),
        )

        venue.posted.add("b")
        await venue.full_pass()  # the records' first pass, the fill seconds old
        assert await venue.book("S") == venue.held()
        await venue.sell("s", "0.0033922", "61500")
        venue.posted.add("s")
        await venue.pass_later()

        assert await venue.settle() == {"S": ZERO}
        assert venue.held() == ZERO
        [removal] = await venue.coin_corrections()
        assert (removal.fee_in_base_before, removal.fee_in_base_after) == (
            Decimal("0.000008502"),
            Decimal("0.000008503"),
        )

    async def test_the_dust_an_over_booked_buy_leaves_is_removed(self, venue: _Venue) -> None:
        """Its close refused, the agent sells the quantity the error names."""
        await venue.session("S")
        await venue.taker_sweep()
        await venue.place("S", "s", OrderSide.SELL, "0.0033922")
        venue.execute("s", "0.0033922", "61500")
        venue.posted |= {"b", "s"}

        await venue.full_pass()

        assert await venue.settle() == {"S": ZERO}
        assert venue.held() == ZERO
        # The removed billionth's cost leaves the book and its lot alike.
        assert abs(await venue.trips_gap("S")) <= Decimal("1E-8")

    async def test_a_record_after_a_partial_sell_trues_what_is_left(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.maker_buy()
        await venue.sell("s1", "0.005", "47000")
        venue.posted |= {"b", "s1"}

        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.004985")} == {"S": venue.held()}
        await venue.sell("s2", "0.004985", "47500")
        venue.posted.add("s2")
        await venue.pass_later()
        assert await venue.settle() == {"S": ZERO}
        _, realized = await closed_position_row(venue.store, "S", "BTC/USD")
        # 235 + 236.7875 of sales against the 460 the buy cost, all of it carried,
        # less the sells' records of 0.59 and 0.60.
        assert realized == Decimal("10.5975")
        assert abs(await venue.trips_gap("S")) <= Decimal("1E-8")

    # ── What holds a correction back, or stops it ──

    async def test_a_hand_adjustment_while_it_waits_stops_it(self, venue: _Venue) -> None:
        """A working stop holds the addition; the operator sets the book to the
        account; the stop is canceled. The addition would count the coin twice."""
        await venue.session("S")
        await venue.maker_buy()
        await venue.place("S", "stop", OrderSide.SELL, "0.009975")
        venue.posted.add("b")
        await venue.pass_later()
        assert await venue.book("S") == Decimal("0.009975")

        row = await venue.store.get_session_position("S", "BTC/USD")
        assert row is not None
        await venue.store.virtual_book.record_position_adjustments([
            AdjustmentPlan(
                session_id="S", symbol="BTC/USD", kind=AdjustmentKind.OPERATOR_RESCALE,
                old_rate=Decimal("0.009975"), new_rate=Decimal("0.009985"),
                expected_qty=row["qty"], expected_avg=row["avg_entry_price"],
                source=AdjustmentSource.OPERATOR, corporate_action_id="operator-1",
            )
        ])  # fmt: skip
        venue.cancel("stop")
        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.009985")} == {"S": venue.held()}
        assert await venue.coin_corrections() == []

    async def test_a_part_closed_by_hand_while_it_waits_stops_it(self, venue: _Venue) -> None:
        """The operator sells part of the position at the broker and records it: how much
        of the fee's difference went with the part is unknown."""
        await venue.session("S")
        await venue.maker_buy()
        venue.swept = Decimal("0.004")
        await record_external_close(venue.store, "S", "BTC/USD", Decimal("47000"), qty=venue.swept)
        venue.posted.add("b")

        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.005975")}
        assert await venue.coin_corrections() == []

    async def test_a_fill_from_before_the_fee_journal_is_left_alone(self, venue: _Venue) -> None:
        """What it booked as its coin fee isn't on record, so nor is the difference."""
        await venue.session("S")
        await venue.maker_buy()
        await venue.store._write("UPDATE fill_events SET fee = NULL, fee_in_base = NULL", ())
        venue.posted.add("b")

        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.009975")}
        assert await venue.coin_corrections() == []

    async def test_a_swept_residue_never_joins_the_next_position(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.maker_buy(order_id="b1")
        venue.posted.add("b1")
        await venue.full_pass()  # the fill seconds old: the addition waits
        await venue.sell("s", "0.009975", "46500")
        venue.swept = Decimal("0.00001")  # the operator sweeps the residue at the broker
        assert venue.held() == ZERO

        venue.wait()
        await venue.place("S", "b2", OrderSide.BUY, "0.02")
        venue.execute("b2", "0.02", "45000", _MAKER)
        await venue.full_pass()
        venue.posted |= {"s", "b2"}
        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.01997")} == {"S": venue.held()}
        assert [c.order_id for c in await venue.coin_corrections()] == ["b2"]

    async def test_a_working_stop_holds_only_its_own_sessions_addition(self, venue: _Venue) -> None:
        for sid in ("S", "T"):
            await venue.session(sid)
            await venue.maker_buy(sid, f"b-{sid}")
        await venue.place("S", "stop", OrderSide.SELL, "0.009975")
        venue.posted |= {"b-S", "b-T"}

        await venue.pass_later()

        assert await venue.books() == {"S": Decimal("0.009975"), "T": Decimal("0.009985")}
        venue.cancel("stop")
        await venue.pass_later()
        books = await venue.settle()
        assert books == {"S": Decimal("0.009985"), "T": Decimal("0.009985")}
        assert sum(books.values()) == venue.held()

    async def test_a_removal_left_by_a_session_gone_flat_stays_with_the_account(
        self, venue: _Venue
    ) -> None:
        """S closes its whole over-booked book before its records post; T's coin
        covers the billionth, so the broker fills it. S is flat, so its removal never
        applies, and T's book stays a billionth above what is left: as before."""
        for sid in ("S", "T"):
            await venue.session(sid)
        await venue.place("T", "b-T", OrderSide.BUY, "0.01")
        venue.execute("b-T", "0.01", "61000")
        await venue.taker_sweep("S", "b-S")
        await venue.sell("s", "0.003392201", "61500")
        venue.posted |= {"b-T", "b-S", "s"}

        await venue.pass_later()

        assert await venue.settle() == {"S": ZERO, "T": Decimal("0.009975")}
        assert venue.held() == Decimal("0.009974999")
        assert await venue.coin_corrections() == []

    async def test_a_deleted_sessions_records_are_left_alone(self, venue: _Venue) -> None:
        for sid in ("S", "T"):
            await venue.session(sid)
        await venue.maker_buy()
        await venue.store.complete_session("S", SessionStatus.STOPPED)
        assert await venue.store.delete_session("S")
        venue.sessions.discard("S")
        venue.posted.add("b")

        with structlog.testing.capture_logs() as captured:
            await venue.pass_later()

        assert not [e for e in captured if e["event"] == "crypto_fee_correction_failed"]
        assert await venue.settle() == {"T": ZERO}

    async def test_records_posting_in_two_parts_true_the_buy_twice_and_no_more(
        self, venue: _Venue
    ) -> None:
        await venue.session("S")
        await venue.maker_buy()
        venue.stray_coin["b"] = Decimal("0.00001")  # the first part of its records
        await venue.pass_later()
        assert await venue.book("S") == Decimal("0.00999")

        venue.posted.add("b")  # the rest posts
        await venue.pass_later()
        assert await venue.book("S") == venue.held() == Decimal("0.009985")
        # A later pass reads the second correction, not the first.
        assert await venue.settle() == {"S": Decimal("0.009985")}
        assert len(await venue.coin_corrections()) == 2

    async def test_no_records_change_nothing(self, venue: _Venue) -> None:
        """Paper posts no fee records."""
        await venue.session("S")
        await venue.maker_buy()

        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.009975")}
        assert await venue.coin_corrections() == []

    async def test_a_replaced_buy_is_trued_once_its_late_fill_is_booked(
        self, venue: _Venue
    ) -> None:
        """b1 rests 0.004, then 0.001 more that no pass has booked, and is
        replaced by b2, which rests the last 0.005: records of 0.000006, 0.0000015
        and 0.0000075, each under the order that took it. Trued while b1's late fill
        is unbooked, b1 would be trued short of it and its estimate would stay."""
        await venue.session("S")
        await venue.place("S", "b1", OrderSide.BUY, "0.01")
        venue.execute("b1", "0.004", "46000", _MAKER)
        await venue.full_pass()
        venue.execute("b1", "0.001", "46000", _MAKER)
        await venue.replace("b1", "b2")
        assert venue.reports["b1"].filled_qty == Decimal("0.005")
        venue.execute("b2", "0.005", "46000", _MAKER)
        venue.posted |= {"b1", "b2"}
        venue.unlisted.add("b1")
        venue.alpaca.get_order.side_effect = ConnectionError("read failed")
        await venue.pass_later()
        assert (await venue.book("S"), await venue.coin_corrections()) == (Decimal("0.00399"), [])

        venue.unlisted.clear()
        venue.alpaca.get_order.side_effect = None
        await venue.full_pass()  # settles b1, then books b2's own fills
        await venue.pass_later()

        assert await venue.settle() == {"S": Decimal("0.009985")} == {"S": venue.held()}
        assert sorted(c.order_id for c in await venue.coin_corrections()) == ["b1", "b2"]

    # ── Edges of the rules ──

    async def test_a_coin_record_on_a_sell_fails_that_order_each_pass(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.place("S", "b", OrderSide.BUY, "0.01")
        venue.execute("b", "0.01", "46000")
        await venue.full_pass()
        await venue.sell("s", "0.004", "46500")
        venue.posted |= {"b", "s"}
        venue.stray_coin["s"] = Decimal("0.00001")

        for _ in range(2):
            with structlog.testing.capture_logs() as captured:
                await venue.pass_later()
            [failed] = [e for e in captured if e["event"] == "crypto_fee_correction_failed"]
            assert (failed["order_id"], failed["log_level"]) == ("s", "error")

        assert await venue.book("S") == Decimal("0.005975") == venue.held()
        assert await venue.coin_corrections() == []

    @pytest.mark.parametrize("asleep", [SessionStatus.SLEEPING, SessionStatus.STOPPED])
    @pytest.mark.parametrize(
        "hold", ["fill under 120 s", "running", "stopping", "sell working", "buy working"]
    )
    async def test_an_addition_waits_out_each_hold_then_applies_asleep(
        self, venue: _Venue, hold: str, asleep: SessionStatus
    ) -> None:
        await venue.session("S")
        await venue.place("S", "b", OrderSide.BUY, "0.02")
        venue.execute("b", "0.01", "46000", _MAKER)
        if hold != "buy working":
            venue.execute("b", "0.01", "46000", _MAKER)
        await venue.full_pass()
        match hold:
            case "running":
                await venue.store.mark_session_running("S")
            case "stopping":
                await venue.store.mark_session_stopping("S")
            case "sell working":
                await venue.place("S", "s", OrderSide.SELL, "0.005")
            case _:
                pass
        venue.posted.add("b")
        if hold == "fill under 120 s":
            await venue.full_pass()
        else:
            await venue.pass_later()
        held = await venue.book("S")
        assert await venue.coin_corrections() == []

        match hold:
            case "sell working":
                venue.cancel("s")
            case "buy working":
                venue.cancel("b")
            case _:
                pass
        if asleep == SessionStatus.STOPPED:
            await venue.store.complete_session("S", SessionStatus.STOPPED)
        else:
            await venue.store.mark_session_sleeping("S")
        await venue.pass_later()

        assert await venue.settle() == {"S": venue.held()}
        assert venue.held() - held == Decimal("0.00001") * (1 if hold == "buy working" else 2)

    @pytest.mark.parametrize("in_cycle", [SessionStatus.RUNNING, SessionStatus.STOPPING])
    async def test_a_removal_waits_out_a_cycle_not_a_sell_the_corrected_book_covers(
        self, venue: _Venue, in_cycle: SessionStatus
    ) -> None:
        await venue.session("S")
        await venue.taker_sweep()
        if in_cycle == SessionStatus.RUNNING:
            await venue.store.mark_session_running("S")
        else:
            await venue.store.mark_session_stopping("S")
        await venue.place("S", "s", OrderSide.SELL, "0.001")
        venue.posted.add("b")

        await venue.full_pass()  # the fill seconds old
        assert await venue.book("S") == Decimal("0.003392201")
        await venue.store.mark_session_sleeping("S")
        await venue.full_pass()

        assert await venue.book("S") == Decimal("0.0033922") == venue.held()

    async def test_a_removal_waits_out_a_sell_still_on_its_way_to_the_book(
        self, venue: _Venue
    ) -> None:
        """Mid-cycle, a whole-book sell is filled at the broker, covered by an earlier
        buy's unowned residue, and the order tool hasn't recorded it yet when the
        pass runs. Removed then, the book would go short once the sell is booked."""
        await venue.session("S")
        await venue.maker_buy(order_id="b0")
        await venue.sell("s0", "0.009975", "45500")
        await venue.taker_sweep(order_id="b1")
        await venue.store.mark_session_running("S")
        await venue.place("S", "s1", OrderSide.SELL, "0.003392201", recorded=False)
        venue.execute("s1", "0.003392201", "60000")
        venue.posted |= {"b0", "s0", "b1"}

        await venue.pass_later()

        assert await venue.book("S") == Decimal("0.003392201")
        await venue.record("S", "s1")
        await venue.full_pass()
        await venue.store.mark_session_sleeping("S")
        venue.posted.add("s1")
        await venue.pass_later()
        assert await venue.settle() == {"S": ZERO}
        assert venue.held() == Decimal("0.000009999")
        assert await venue.coin_corrections() == []

    async def test_a_removal_waits_while_a_working_sell_needs_the_coin(self, venue: _Venue) -> None:
        """A stop for the whole over-booked book is accepted: the account also holds
        an earlier buy's unowned residue. Removed under it, the book would go short
        when the stop fills."""
        await venue.session("S")
        await venue.maker_buy(order_id="b0")
        await venue.sell("s0", "0.009975", "45500")
        await venue.taker_sweep(order_id="b1")
        await venue.place("S", "stop", OrderSide.SELL, "0.003392201")
        assert Decimal("0.003392201") <= venue.held()  # so the broker accepts it
        venue.posted |= {"b0", "s0", "b1"}

        await venue.pass_later()

        assert await venue.book("S") == Decimal("0.003392201")
        venue.execute("stop", "0.003392201", "60000")
        await venue.full_pass()
        venue.posted.add("stop")
        await venue.pass_later()
        assert await venue.settle() == {"S": ZERO}
        assert venue.held() == Decimal("0.000009999")  # what is left of b0's residue
        assert await venue.coin_corrections() == []

    async def test_a_capped_read_trues_only_orders_of_the_batch_from_its_cut(
        self, venue: _Venue
    ) -> None:
        """Every record dated after the cut's day was read whole: an order of the
        pass's batch submitted from the cut has all of its records in the read."""
        await venue.session("S")
        await venue.maker_buy(order_id="old")
        await venue.maker_buy(order_id="unlisted")
        venue.wait()
        await venue.maker_buy(order_id="new")
        venue.posted |= {"old", "unlisted", "new"}
        venue.unlisted.add("unlisted")
        venue.complete_after = venue.reports["new"].submitted_at

        with structlog.testing.capture_logs() as captured:
            await venue.pass_later()

        assert not [e for e in captured if e["event"] == "crypto_fee_activities_page_cap"]
        assert [c.order_id for c in await venue.coin_corrections()] == ["new"]
        # 3 x 0.009975 plus the one addition; the other two stay with the account.
        assert await venue.settle() == {"S": Decimal("0.029935")}
        assert venue.held() == Decimal("0.029955")

    async def test_a_capped_read_with_nothing_from_its_cut_warns(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.maker_buy()
        await venue.sell("s", "0.005", "46500")
        venue.posted |= {"b", "s"}
        venue.wait()
        venue.complete_after = venue.clock.last

        with structlog.testing.capture_logs() as captured:
            await venue.pass_later()

        [warning] = [e for e in captured if e["event"] == "crypto_fee_activities_page_cap"]
        assert warning["log_level"] == "warning"
        assert await venue.settle() == {"S": Decimal("0.004975")}
        assert await venue.store.get_fee_corrections_for_replay("S") == []


class TestCryptoFeePerExecution:
    """The broker rounds a buy's coin fee up on each execution, so the book takes it per
    execution too, from the order's fill records. They can come a second or two after the
    fill, which booking it waits for: one fee on the whole of it is booked without them.
    """

    @staticmethod
    def _pieces(n: int) -> list[str]:
        """*n* executions whose fees come to n - 1 billionths or fewer above one fee on them all."""
        return [f"0.0004{i:02}001" for i in range(n)]

    @staticmethod
    async def _closes_flat(venue: _Venue) -> None:
        """S's book sells whole, which leaves the account none, and nothing later moves it."""
        await venue.sell("close", str(await venue.book("S")), "47000")
        venue.posted.add("close")
        await venue.pass_later()
        assert await venue.settle() == {"S": ZERO}
        assert venue.held() == ZERO

    @pytest.mark.parametrize("fees_post", [True, False])
    @pytest.mark.parametrize("dollars", [True, False])
    @pytest.mark.parametrize("pieces", [1, 2, 5, 20])
    async def test_the_book_is_the_account_in_the_cycle_that_bought(
        self, venue: _Venue, pieces: int, dollars: bool, fees_post: bool
    ) -> None:
        """Bought at once: the broker fills it before its answer is recorded."""
        await venue.session("S")
        await venue.store.mark_session_running("S")
        total = sum(map(Decimal, self._pieces(pieces)), ZERO)
        await venue.place("S", "b", OrderSide.BUY, str(total), recorded=False)
        for size in self._pieces(pieces):
            venue.execute("b", size, "46000")
        filled = venue.reports["b"]
        if dollars:  # recorded at an estimated quantity; the broker's order names none
            venue.reports["b"] = filled.model_copy(update={"qty": Decimal("0.0005")})
        await venue.record("S", "b")
        if dollars:
            venue.reports["b"] = filled.model_copy(update={"qty": None})

        await venue.full_pass()

        assert await venue.book("S") == venue.held()
        if fees_post:
            venue.posted.add("b")
        await venue.store.mark_session_sleeping("S")
        await venue.pass_later()
        assert await venue.coin_corrections() == []
        assert venue.fill_reads == ["b"]
        await self._closes_flat(venue)

    @pytest.mark.parametrize("pieces", [1, 2, 5, 20])
    async def test_a_rested_buy_booked_over_passes_is_trued_to_its_lower_rate_once(
        self, venue: _Venue, pieces: int
    ) -> None:
        await venue.session("S")
        sizes = self._pieces(pieces)
        await venue.place("S", "b", OrderSide.BUY, str(sum(map(Decimal, sizes))))
        for n, size in enumerate(sizes):
            venue.execute("b", size, "46000", _MAKER)
            if n % 3 == 0:  # later passes book three executions each
                await venue.full_pass()
        await venue.full_pass()
        taker = [e.qty * CRYPTO_FEE_RATE for e in venue.executions["b"]]
        fees = sum((f.quantize(CRYPTO_QTY_QUANTUM, ROUND_UP) for f in taker), ZERO)
        assert await venue.book("S") == sum(map(Decimal, sizes), ZERO) - fees

        venue.posted.add("b")
        await venue.pass_later()

        assert await venue.settle() == {"S": venue.held()}
        assert len(await venue.coin_corrections()) == 1
        await self._closes_flat(venue)

    @pytest.mark.parametrize("hours", [0.1, 20])
    async def test_a_recovered_buys_executions_are_older_than_its_row(
        self, venue: _Venue, hours: float
    ) -> None:
        """Its answer was lost, so the next full pass finds it: with nothing else in the
        book, that is the one before its session's next cycle."""
        await venue.session("S")
        await self._buys(venue, "b", recorded=False)
        venue.clock.last += timedelta(hours=hours)

        await venue.full_pass()

        assert await venue.book("S") == venue.held()
        await self._closes_flat(venue)

    async def test_an_execution_past_the_order_read_is_left_to_the_next_pass(
        self, venue: _Venue
    ) -> None:
        """The third fills between the pass's read of the order and of its records."""
        await venue.session("S")
        first, second, third = self._pieces(3)
        await venue.place("S", "b", OrderSide.BUY, "0.02")
        venue.execute("b", first, "46000")
        venue.execute("b", second, "46000")
        read, two = venue.reports["b"], venue.held()
        venue.execute("b", third, "46000")
        after, venue.reports["b"] = venue.reports["b"], read
        await venue.full_pass()
        assert await venue.book("S") == two

        venue.reports["b"] = after
        await venue.full_pass()
        assert await venue.book("S") == venue.held()

    @pytest.mark.parametrize("answered", [True, False])
    async def test_a_replacement_takes_only_its_own_executions(
        self, venue: _Venue, answered: bool
    ) -> None:
        """b1 takes three executions, one that no pass has booked, and b2, which carries
        them, two more. Not *answered*, the replace's answer was lost and a pass adopts b2."""
        await venue.session("S")
        sizes = self._pieces(5)
        await venue.place("S", "b1", OrderSide.BUY, str(sum(map(Decimal, sizes))))
        venue.execute("b1", sizes[0], "46000")
        venue.execute("b1", sizes[1], "46000")
        await venue.full_pass()
        venue.execute("b1", sizes[2], "46000")
        await venue.replace("b1", "b2", recorded=answered)
        venue.reports["b2"].client_order_id = f"{session_order_prefix('S')}b2"
        for size in sizes[3:]:
            venue.execute("b2", size, "46000")
        await venue.full_pass()
        if not answered:  # adopted as b1's replacement, it books once b1 is settled
            assert await venue.book("S") < venue.held()
            await venue.full_pass()

        assert await venue.settle() == {"S": venue.held()}
        assert await venue.coin_corrections() == []
        fills = await venue.store.get_fill_events_for_replay("S")
        assert sum((f.fill_qty for f in fills), ZERO) == sum(map(Decimal, sizes), ZERO)
        await self._closes_flat(venue)

    async def _buys(
        self, venue: _Venue, *order_ids: str, sid: str = "S", recorded: bool = True
    ) -> None:
        """Buys that filled in two executions, booked a billionth high at one fee each. Not
        *recorded*, their answers were lost, and a full pass adopts them."""
        for order_id in order_ids:
            await venue.place(sid, order_id, OrderSide.BUY, "0.000801002", recorded=recorded)
            if not recorded:
                venue.reports[order_id].client_order_id = f"{session_order_prefix(sid)}{order_id}"
            for size in self._pieces(2):
                venue.execute(order_id, size, "46000")

    @staticmethod
    async def _over(venue: _Venue) -> int:
        """How many billionths the books are above the account."""
        return int((sum((await venue.books()).values()) - venue.held()) / CRYPTO_QTY_QUANTUM)

    async def test_records_not_all_there_at_first_are_asked_for_once_more(
        self, venue: _Venue
    ) -> None:
        await venue.session("S")
        await venue.store.mark_session_running("S")
        await self._buys(venue, "there", "late")
        venue.unshown["late"] = [1, 0]

        await venue.full_pass()

        assert sorted(venue.fill_reads) == ["late", "late", "there"]
        assert await venue.book("S") == venue.held()
        assert await venue.coin_corrections() == []
        await self._closes_flat(venue)

    @pytest.mark.parametrize("unshown", [1, 2], ids=["some", "none"])
    async def test_one_fee_is_booked_without_every_record(
        self, venue: _Venue, unshown: int
    ) -> None:
        """They are asked for twice and never again; the fee records true the book."""
        await venue.session("S")
        await self._buys(venue, "b")
        venue.unshown["b"] = [unshown]

        await venue.full_pass()

        assert await self._over(venue) == 1
        venue.posted.add("b")
        await venue.pass_later()
        assert await venue.settle() == {"S": venue.held()}
        assert venue.fill_reads == ["b", "b"]
        await self._closes_flat(venue)

    async def test_a_pass_reads_its_buys_together(self, venue: _Venue) -> None:
        """25 buys of two sessions, 0.5 s a read, 3 s to wait: one after another, six would
        have their records."""
        for sid, n in (("S", 15), ("T", 10)):
            await venue.session(sid)
            await self._buys(venue, *(f"{sid}{i}" for i in range(n)), sid=sid)
        venue.fill_records_take = 0.5

        await venue.fast_pass()

        assert (len(venue.fill_reads), venue.most_reading) == (25, 10)
        assert await self._over(venue) == 0

    async def test_a_429_ends_a_passs_reads(self, venue: _Venue) -> None:
        """The third of twenty buys meets it, with nine reads in flight, which finish, and
        the first buy waiting to be read again, which isn't. The rest, and a buy the pass
        then adopts, aren't asked for. The next pass asks for its own."""
        await venue.session("S")
        buys = [f"b{i}" for i in range(20)]
        await self._buys(venue, *buys)
        await self._buys(venue, "adopted", recorded=False)
        venue.fill_records_take = 0.2
        venue.takes = {"b0": 0, "b2": 0.1}
        venue.unshown = {"b0": [1, 0], "b5": [1, 0]}
        venue.refused["b2"] = 429

        with structlog.testing.capture_logs() as captured:
            await venue.full_pass()

        assert venue.wait_clock.now == pytest.approx(0.2, abs=0.001)
        assert venue.fill_reads == buys[:11]
        estimated = ["b0", "b2", "b5", *buys[11:], "adopted"]
        assert [e["order_id"] for e in captured if e["event"] == "executions_not_read"] == estimated
        assert not [e for e in captured if e["log_level"] == "error"]
        assert await self._over(venue) == len(estimated)
        await self._buys(venue, "next")
        await venue.fast_pass()
        assert venue.fill_reads == [*buys[:11], "next"]
        venue.posted |= {*buys, "adopted", "next"}
        await venue.pass_later()
        assert await venue.settle() == {"S": venue.held()}
        await self._closes_flat(venue)

    @pytest.mark.parametrize(
        "failure",
        ["no answer", httpx.ReadTimeout("timed out"), httpx.ReadError("dropped"), 403, 503],
    )
    async def test_any_other_failure_is_that_buys_alone(
        self, venue: _Venue, failure: str | int | Exception
    ) -> None:
        """Of twenty buys, the third's read fails, which is final, and the other nineteen's go
        on, the fourth's to a second."""
        await venue.session("S")
        buys = [f"b{i}" for i in range(20)]
        await self._buys(venue, *buys)
        venue.fill_records_take = 0.1
        venue.unshown["b3"], venue.takes["b3"] = [1, 0], 0
        if isinstance(failure, str):
            venue.takes["b2"] = 60
        else:
            venue.takes["b2"] = 0
            venue.refused["b2"] = failure

        with structlog.testing.capture_logs() as captured:
            await venue.full_pass()

        assert sorted(venue.fill_reads) == sorted([*buys, "b3"])
        [missed] = [e for e in captured if e["event"] == "executions_not_read"]
        assert missed["order_id"] == "b2"
        assert await self._over(venue) == 1

    async def test_reads_that_never_answer_hold_a_pass_for_its_wait_alone(
        self, venue: _Venue
    ) -> None:
        """The orders not asked for by then aren't, and the next pass has its own wait."""
        await venue.session("S")
        await self._buys(venue, *(f"b{i}" for i in range(12)))
        venue.fill_records_take = 60

        await venue.full_pass()

        assert venue.wait_clock.now == pytest.approx(3, abs=0.001)
        assert (len(venue.fill_reads), await self._over(venue)) == (10, 12)
        venue.fill_records_take = 0
        await venue.pass_later()
        assert len(venue.fill_reads) == 10
        await self._buys(venue, "next")
        await venue.full_pass()
        assert (len(venue.fill_reads), await self._over(venue)) == (11, 12)

    async def test_a_queued_pass_waits_on_its_own_and_not_for_the_running_one(
        self, venue: _Venue
    ) -> None:
        """A fast pass queues behind one that has read a replaced buy's records and has 1 s
        of its 3 s left for a working one's. The buy the running pass then adopts is still
        not asked for, and the queued one's own buy is."""
        await venue.session("S")
        await venue.place("S", "replaced", OrderSide.BUY, "0.01")
        for size in self._pieces(2):
            venue.execute("replaced", size, "46000")
        await venue.replace("replaced", "resting")
        await self._buys(venue, "working")
        await self._buys(venue, "adopted", recorded=False)
        venue.fill_records_take = 2
        read, queued = venue.alpaca.get_executions.side_effect, []

        async def queued_behind(order_id: str) -> Any:
            if order_id == "working":
                queued.append(asyncio.create_task(venue.fast_pass()))
                await asyncio.sleep(0)  # to the lock the running pass holds
            return await read(order_id)

        venue.alpaca.get_executions.side_effect = queued_behind
        await venue.full_pass()
        assert venue.fill_reads == ["replaced", "working"]
        await self._buys(venue, "next")
        await asyncio.gather(*queued)
        await venue.fast_pass()

        assert venue.fill_reads == ["replaced", "working", "next"]
        assert await self._over(venue) == 2

    async def _replaced_unread(self, venue: _Venue) -> None:
        """b2 replaced b1, which is booked, and has filled. No pass can read b1, so b2's totals
        can't be told from b1's."""
        await venue.session("S")
        await self._buys(venue, "b1")
        venue.reports["b1"].qty = Decimal("0.01")
        await venue.full_pass()
        await venue.replace("b1", "b2")
        for size in self._pieces(2):
            venue.execute("b2", size, "46000")
        venue.unlisted.add("b1")
        venue.alpaca.get_order.side_effect = ConnectionError("read failed")

    async def test_a_replacement_that_cannot_book_yet_is_not_asked_for(self, venue: _Venue) -> None:
        await self._replaced_unread(venue)
        await venue.full_pass()
        assert venue.fill_reads == ["b1"]

        venue.unlisted.clear()
        await venue.full_pass()
        assert venue.fill_reads == ["b1", "b2"]
        assert await venue.book("S") == venue.held()

    async def test_a_replacement_a_tool_settles_during_a_passs_reads_is_asked_for(
        self, venue: _Venue
    ) -> None:
        """An order tool reads the original as the pass reads another buy's records: the
        replacement can book now, so its own are read."""
        await self._replaced_unread(venue)
        await self._buys(venue, "beside")
        read = venue.alpaca.get_executions.side_effect

        async def settled_meanwhile(order_id: str) -> Any:
            if order_id == "beside":
                original = await venue.store.get_session_order("b1")
                assert original is not None
                await venue.store.virtual_book.settle_replaced_order(
                    original, original.filled_qty, original.filled_avg_price, "replaced",
                    fee=ZERO, broker=venue.alpaca,
                )  # fmt: skip
            return await read(order_id)

        venue.alpaca.get_executions.side_effect = settled_meanwhile
        await venue.fast_pass()

        assert venue.fill_reads == ["b1", "beside", "b2"]
        assert await venue.book("S") == venue.held()

    @pytest.mark.parametrize("in_a_pass", [True, False])
    @pytest.mark.parametrize("meanwhile", [2, 3, 4])
    async def test_what_is_booked_while_the_records_are_read_is_not_booked_again(
        self, venue: _Venue, meanwhile: int, in_a_pass: bool
    ) -> None:
        """A pass that saw four executions, or a tool that saw three, reads their records as
        another tool books *meanwhile*."""
        await venue.session("S")
        sizes = [Decimal(size) for size in self._pieces(4)]
        await venue.place("S", "b", OrderSide.BUY, str(sum(sizes)))
        for size in sizes:
            venue.execute("b", str(size), "46000")
        book, read = venue.store.virtual_book, venue.alpaca.get_executions.side_effect

        async def booked(n: int) -> None:
            total = sum(sizes[:n], ZERO)
            await book.record_fill("b", total, Decimal("46000"), broker=venue.alpaca)

        async def overtaken(*args: Any) -> Any:
            venue.alpaca.get_executions.side_effect = read
            await booked(meanwhile)
            return await read(*args)

        venue.alpaca.get_executions.side_effect = overtaken
        await (venue.fast_pass() if in_a_pass else booked(3))

        fees = [(q * CRYPTO_FEE_RATE).quantize(CRYPTO_QTY_QUANTUM, ROUND_UP) for q in sizes]
        n = 4 if in_a_pass else max(meanwhile, 3)
        assert await venue.book("S") == sum(sizes[:n], ZERO) - sum(fees[:n], ZERO)
        assert await verify_session_ledger(venue.store, "S") == []

    async def test_only_a_booked_buy_of_a_coin_reads_fill_records(self, venue: _Venue) -> None:
        """Once for each fill it books."""
        await venue.session("S")
        await venue.maker_buy()
        await venue.place("S", "working", OrderSide.BUY, "0.01")
        venue.execute("working", "0.001", "46000")
        await venue.full_pass()
        await venue.store.virtual_book.record_fill(
            "working", Decimal("0.001"), Decimal("46000"), broker=venue.alpaca
        )
        assert venue.fill_reads == ["b", "working"]
        await venue.sell("s", "0.004", "47000")
        await venue.store.virtual_book.record_order(
            order_id="stock", client_order_id="ptr-stock", session_id="S",
            strategy_name="test-strategy", symbol="AAPL", side=OrderSide.BUY,
            qty=Decimal("1"), order_type="market",
        )  # fmt: skip
        venue.reports["stock"] = _make_broker_order("stock").model_copy(
            update={"submitted_at": venue.clock.now(UTC), "filled_avg_price": Decimal("100")}
        )
        for _ in range(2):
            await venue.pass_later()

        stock = await venue.store.get_session_order("stock")
        assert stock is not None
        assert stock.filled_qty == Decimal("10")
        assert venue.fill_reads == ["b", "working"]


@pytest.mark.parametrize("side", [OrderSide.BUY, OrderSide.SELL])
class TestCryptoFeeReadStart:
    """An order that rests can fill in parts hours apart, each with its own fee record.
    A read that starts between two of them holds part of the order's fee, never to be
    booked as the whole.

    S's order x rests and fills 0.024, then the rest. As a buy of 0.04 BTC, 0.0001 of
    it is booked as the fee and the records are 0.000036 and 0.000024. As a sell of the
    0.0399 S holds, at 50,000, $4.99 is booked and the records are $1.80 and $1.20.
    """

    @staticmethod
    def _figures(side: OrderSide) -> tuple[Decimal, Decimal]:
        """x's fee as booked at the taker rate, and by its records."""
        if side == OrderSide.BUY:
            return Decimal("0.0001"), Decimal("0.00006")
        return Decimal("4.99"), Decimal("3.00")

    @staticmethod
    async def _place(venue: _Venue, side: OrderSide, *, recorded: bool = True) -> None:
        """Place x: a sell of what a taker buy left S, or a buy."""
        if side == OrderSide.SELL:
            await venue.place("S", "held", OrderSide.BUY, "0.04")
            venue.execute("held", "0.04", "46000")
            await venue.full_pass()
        qty = "0.04" if side == OrderSide.BUY else "0.0399"
        await venue.place("S", "x", side, qty, recorded=recorded)

    @staticmethod
    def _fill(venue: _Venue, side: OrderSide, *, rest: bool = False) -> None:
        """Fill x's first part, or the *rest* of it, at the maker rate."""
        part = "0.024" if not rest else "0.016" if side == OrderSide.BUY else "0.0159"
        venue.execute("x", part, "46000" if side == OrderSide.BUY else "50000", _MAKER)

    @staticmethod
    async def _fee(venue: _Venue, side: OrderSide) -> Decimal:
        """x's fee in S's books, whose journals replay its ledger."""
        assert await verify_session_ledger(venue.store, "S") == []
        if side == OrderSide.BUY:
            return Decimal("0.04") - await venue.book("S")
        order = await venue.store.get_session_order("x")
        assert order is not None
        return order.total_fees

    @staticmethod
    async def _closes_whole(venue: _Venue, side: OrderSide) -> None:
        """S's book is the account's, and once flat its round trips are its realized P&L."""
        assert await venue.book("S") == venue.held()
        if side == OrderSide.BUY:
            await venue.sell("close", str(venue.held()), "50000")
        assert abs(await venue.trips_gap("S")) <= Decimal("1E-8")

    async def test_a_younger_sessions_pass_reads_back_to_an_older_order(
        self, venue: _Venue, side: OrderSide
    ) -> None:
        """T starts between x's parts, so x is in the batch of none of its passes."""
        booked, actual = self._figures(side)
        await venue.session("S")
        await self._place(venue, side)
        self._fill(venue, side)
        await venue.full_pass()
        venue.clock.last += timedelta(hours=6)
        await venue.session("T")
        self._fill(venue, side, rest=True)
        await venue.full_pass()
        assert await self._fee(venue, side) == booked
        venue.posted.add("x")

        for sid in ("T", "S", "T"):
            venue.wait()
            await venue.full_pass(sid)
            assert await self._fee(venue, side) == actual
        assert len(await venue.corrections()) == 1
        await self._closes_whole(venue, side)

    @pytest.mark.parametrize("down", [False, True])
    async def test_an_order_whose_first_record_left_the_window_keeps_its_true_fee(
        self, venue: _Venue, side: OrderSide, down: bool
    ) -> None:
        """30 days on, a read starts between x's records, then after both. With Printer
        *down* while x filled, the book dates its first fill after both."""
        booked, actual = self._figures(side)
        await venue.session("S")
        await self._place(venue, side)
        self._fill(venue, side)
        if not down:
            await venue.full_pass()
        venue.clock.last += timedelta(hours=6)
        self._fill(venue, side, rest=True)
        await venue.full_pass()
        assert await self._fee(venue, side) == booked
        venue.posted.add("x")
        await venue.pass_later()
        assert await self._fee(venue, side) == actual

        for days in (29.9, 1, 1):
            venue.clock.last += timedelta(days=days)
            await venue.full_pass()
            assert await self._fee(venue, side) == actual
        assert len(await venue.corrections()) == 1
        await self._closes_whole(venue, side)

    @pytest.mark.parametrize(("first", "rest"), [(31, 0), (20, 15)])
    async def test_an_order_that_rested_out_of_the_batch_is_trued(
        self, venue: _Venue, side: OrderSide, first: int, rest: int
    ) -> None:
        """x rests *first* days before its first part and *rest* more before the other."""
        booked, actual = self._figures(side)
        await venue.session("S")
        await self._place(venue, side)
        venue.clock.last += timedelta(days=first)
        self._fill(venue, side)
        await venue.full_pass()
        venue.clock.last += timedelta(days=rest)
        self._fill(venue, side, rest=True)
        await venue.full_pass()
        assert await self._fee(venue, side) == booked
        venue.posted.add("x")

        for days in (0, 16, 13, 2):  # to past 30 days after each part
            venue.clock.last += timedelta(days=days)
            await venue.pass_later()
            assert await self._fee(venue, side) == actual
        assert len(await venue.corrections()) == 1
        await self._closes_whole(venue, side)

    async def test_a_recovered_order_is_read_from_its_submission_not_its_recovery(
        self, venue: _Venue, side: OrderSide
    ) -> None:
        """x's first part fills on day 1, the book recovers x on day 29, and the rest
        fills on day 33. A read from the recovery, or from T's y of day 5, would hold the
        second record alone."""
        booked, actual = self._figures(side)
        await venue.session("S")
        await self._place(venue, side, recorded=False)
        venue.reports["x"].client_order_id = f"{session_order_prefix('S')}x"
        venue.clock.last += timedelta(days=1)
        self._fill(venue, side)
        venue.clock.last += timedelta(days=4)
        await venue.session("T")
        await venue.place("T", "y", OrderSide.BUY, "0.01")
        venue.clock.last += timedelta(days=24)
        await venue.full_pass()
        venue.clock.last += timedelta(days=4)
        self._fill(venue, side, rest=True)
        venue.execute("y", "0.01", "46000", _MAKER)
        await venue.full_pass()
        venue.posted.add("x")
        await venue.pass_later()
        assert await self._fee(venue, side) == booked

        venue.clock.last += timedelta(days=27)
        await venue.full_pass()
        assert await self._fee(venue, side) == actual

    async def _two_rested(self, venue: _Venue, side: OrderSide) -> None:
        """x fills its first part on day 1, T's z fills on day 2, and T's y is placed on
        day 5. x's rest and y fill on day 35."""
        await venue.session("S")
        await self._place(venue, side)
        venue.clock.last += timedelta(days=1)
        self._fill(venue, side)
        await venue.full_pass()
        venue.clock.last += timedelta(days=1)
        await venue.session("T")
        await venue.place("T", "z", OrderSide.BUY, "0.02")
        venue.execute("z", "0.01", "46000")
        venue.execute("z", "0.01", "46000")
        await venue.full_pass()
        venue.clock.last += timedelta(days=3)
        await venue.place("T", "y", OrderSide.BUY, "0.01")
        venue.clock.last += timedelta(days=30)
        self._fill(venue, side, rest=True)
        venue.execute("y", "0.01", "46000", _MAKER)
        await venue.full_pass()
        venue.posted |= {"x", "y", "z"}

    async def test_a_rested_order_the_broker_no_longer_has_keeps_its_booked_fee(
        self, venue: _Venue, side: OrderSide
    ) -> None:
        """The read starts at y's submission, so it holds x's second record alone."""
        booked, actual = self._figures(side)
        await self._two_rested(venue, side)

        async def without_x(order_id: str) -> Order:
            if order_id == "x":
                raise AlpacaAPIError(404, "order not found")
            return venue.reports[order_id]

        venue.alpaca.get_order.side_effect = without_x
        with structlog.testing.capture_logs() as captured:
            await venue.pass_later()

        [unread] = [e for e in captured if e["event"] == "crypto_fee_order_read_failed"]
        assert (unread["order_id"], unread["log_level"]) == ("x", "warning")
        assert await self._fee(venue, side) == booked
        assert [c.order_id for c in await venue.corrections()] == ["y"]

        venue.alpaca.get_order.side_effect = lambda order_id: venue.reports[order_id]
        await venue.pass_later()
        assert await self._fee(venue, side) == actual

    async def test_the_page_cap_leaves_out_a_rested_order_and_none_of_the_batch(
        self, venue: _Venue, side: OrderSide, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Four records of a read that goes back to x's submission: the batch's, x's
        second, y's, and one of z's from day 2, short of x's first."""
        booked, _ = self._figures(side)
        await self._two_rested(venue, side)
        monkeypatch.setattr("printer.brokers.alpaca.client._ACTIVITIES_PAGE_SIZE", 2)
        monkeypatch.setattr("printer.brokers.alpaca.client._ACTIVITIES_MAX_PAGES", 2)
        await venue.place("T", "batch", OrderSide.BUY, "0.01")
        venue.execute("batch", "0.01", "46000", _MAKER)
        await venue.full_pass()
        venue.posted.add("batch")
        await venue.pass_later()

        assert await self._fee(venue, side) == booked
        assert {c.order_id for c in await venue.corrections()} == {"batch", "y"}

    async def test_a_read_filtered_by_the_records_date_holds_the_first_days(
        self, venue: _Venue, side: OrderSide
    ) -> None:
        """S starts and places x just after midnight UTC, still the day before in New
        York: the first record's date is before S's start."""
        _, actual = self._figures(side)
        venue.filters_by_date = True
        tomorrow = datetime.now(UTC).date() + timedelta(days=1)
        venue.clock.last = datetime.combine(tomorrow, time(0, 30), tzinfo=UTC)
        await venue.session("S")
        await self._place(venue, side)
        self._fill(venue, side)
        await venue.full_pass()
        venue.clock.last += timedelta(hours=30)
        self._fill(venue, side, rest=True)
        await venue.full_pass()
        venue.posted.add("x")
        await venue.pass_later()

        assert await self._fee(venue, side) == actual


class TestRestedCryptoOrders:
    async def test_only_orders_whose_fee_can_still_change_are_read(self, venue: _Venue) -> None:
        """Placed before the batch and filled since: S's sell, and its buy while S holds
        the coin. Not T's buy, sold since, nor one that filled before, still works, or
        trades a stock."""
        for sid in ("S", "T"):
            await venue.session(sid)
        await venue.maker_buy("S", "filled before")
        for sid, order_id, side in (
            ("S", "buy", OrderSide.BUY),
            ("S", "sell", OrderSide.SELL),
            ("S", "working", OrderSide.BUY),
            ("T", "sold", OrderSide.BUY),
        ):
            await venue.place(sid, order_id, side, "0.004")
        await venue.store.virtual_book.record_order(
            order_id="stock", client_order_id="ptr-stock", session_id="S",
            strategy_name="test-strategy", symbol="AAPL", side=OrderSide.BUY,
            qty=Decimal("1"), order_type="limit",
        )  # fmt: skip
        venue.wait()
        since = venue.clock.now(UTC)
        venue.wait()
        for order_id in ("buy", "sell", "sold"):
            venue.execute(order_id, "0.004", "46000", _MAKER)
        venue.execute("working", "0.001", "46000", _MAKER)
        await venue.store.virtual_book.record_fill_and_status(
            "stock", Decimal("1"), Decimal("100"), "filled"
        )
        await venue.full_pass()
        await venue.maker_buy("S", "placed since")
        await venue.sell("close", str(await venue.book("T")), "47000", "T")

        assert set(await venue.store.get_rested_crypto_orders(since)) == {"buy", "sell"}

    async def test_a_pass_with_none_reads_from_the_batch_alone(self, venue: _Venue) -> None:
        await venue.session("S")
        await venue.maker_buy()
        session = await venue.store.get_session("S")
        assert session is not None
        request = venue.client._http.request
        assert isinstance(request, AsyncMock)
        request.reset_mock()

        await venue.pass_later()

        venue.alpaca.get_order.assert_not_awaited()
        [read] = request.await_args_list
        assert (
            read.kwargs["params"]["after"] == (session.started_at - timedelta(days=2)).isoformat()
        )


class TestAlpacaPassFailures:
    async def test_a_failed_pending_reconcile_skips_orphan_recovery(
        self, tracking_store: TrackingStore
    ) -> None:
        """When reconcile_pending_orders raises, orphan recovery is skipped."""
        session_id = "sess-fail"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()

        vbook = tracking_store.virtual_book
        # Patch reconcile_pending_orders to raise
        with (
            patch.object(vbook, "reconcile_pending_orders", side_effect=RuntimeError("boom")),
            patch.object(vbook, "reconcile_orphaned_orders") as mock_orphan,
        ):
            await run_reconciliation(
                tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca}
            )

        mock_orphan.assert_not_called()

    async def test_batch_fetch_failure_fails_the_broker_without_per_order_fetches(
        self, tracking_store: TrackingStore
    ) -> None:
        """A failed batch fails Alpaca's pass at once: no fetch per pending order (each
        would wait out the same dead broker), no orphan recovery, no drift."""
        session_id = "sess-batch-fail"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        alpaca = mock_alpaca_client()
        alpaca.get_orders_since.side_effect = ConnectionError("API down")

        vbook = tracking_store.virtual_book
        with (
            patch.object(vbook, "reconcile_orphaned_orders") as mock_orphan,
            pytest.raises(RuntimeError, match="alpaca: API down"),
        ):
            await run_reconciliation(
                tracking_store,
                make_settings(),
                structlog.get_logger(),
                brokers={BrokerName.ALPACA: alpaca},
            )

        alpaca.get_order.assert_not_called()
        mock_orphan.assert_not_called()
        alpaca.get_positions.assert_not_called()


class TestForeignAccountOrder:
    @pytest.mark.parametrize(
        ("time_in_force", "unparseable"), [("opg", []), ("cls", []), ("gtd", ["ext-1"])]
    )
    async def test_a_full_pass_leaves_it_out_of_the_book(
        self, tracking_store: TrackingStore, time_in_force: str, unparseable: list[str]
    ) -> None:
        """An order placed from the Alpaca app stays out of the session's book, through
        orphan recovery too. An auction order (opg, cls) parses; one with a time in
        force the model lacks (one Alpaca adds later) is left out of the batch instead
        of failing it. The session's own orphan, beside it, is adopted."""
        from printer.brokers.alpaca.broker import AlpacaBroker

        session_id = "sess-opg"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="ptr-sess-opg-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
        )
        now = datetime.now(UTC).isoformat()
        row = {"qty": "10", "side": "buy", "type": "market", "submitted_at": now}
        orders = [
            {
                **row,
                "id": "ord-1",
                "client_order_id": "ptr-sess-opg-1",
                "symbol": "AAPL",
                "time_in_force": "day",
                "status": "filled",
                "filled_qty": "10",
                "filled_avg_price": "150",
            },
            {
                **row,
                "id": "ord-2",
                "client_order_id": "ptr-sess-opg-2",
                "symbol": "AAPL",
                "time_in_force": "day",
                "status": "new",
            },
            {
                **row,
                "id": "ext-1",
                "client_order_id": "app-order-1",
                "symbol": "MSFT",
                "time_in_force": time_in_force,
                "status": "new",
            },
        ]
        aapl = {
            "symbol": "AAPL",
            "qty": "10",
            "side": "long",
            "market_value": "1500",
            "cost_basis": "1500",
            "unrealized_pl": "0",
            "current_price": "150",
            "avg_entry_price": "150",
        }
        routes = {"/v2/orders": orders, "/v2/positions": [aapl], "/v2/account/activities": []}

        async def alpaca_api(method: str, path: str, **_: object) -> httpx.Response:
            return mock_response(json_data=routes[path])

        broker = AlpacaBroker(make_settings())
        broker._client._http.request = AsyncMock(side_effect=alpaca_api)  # type: ignore[method-assign]
        try:
            with structlog.testing.capture_logs() as logs:
                await run_reconciliation(
                    tracking_store,
                    make_settings(),
                    structlog.get_logger(),
                    brokers={BrokerName.ALPACA: broker},
                    full=True,
                )
        finally:
            await broker.close()

        assert [e["order_id"] for e in logs if e["event"] == "order_unparseable"] == unparseable
        assert await tracking_store.get_session_order("ord-2") is not None
        assert await tracking_store.get_session_order("ext-1") is None
        order = await tracking_store.get_session_order("ord-1")
        assert order is not None and order.status == "filled"
        position = await tracking_store.virtual_book.get_position(session_id, "AAPL")
        assert position is not None and position.qty == Decimal("10")


class TestAlpacaOrderFetchAnchor:
    """The batch order fetch is bounded to a lookback window, so one
    long-lived session can't pin it to a months-old anchor."""

    async def test_old_session_anchor_capped_to_lookback(
        self, tracking_store: TrackingStore
    ) -> None:
        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        # _make_session's started_at (2026-01-01) is far beyond the lookback.
        sessions = {"sess-old": _make_session("sess-old")}

        await _reconcile_alpaca_sessions(
            tracking_store.virtual_book, alpaca, settings, sessions, log, full=False
        )

        after = datetime.fromisoformat(alpaca.get_orders_since.call_args.args[0])
        assert after >= datetime.now(UTC) - timedelta(days=31)
        assert alpaca.get_orders_since.call_args.kwargs == {"status": "all"}

    async def test_fresh_session_anchor_is_started_at(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        started = datetime.now(UTC) - timedelta(days=1)
        session = _make_session("sess-fresh").model_copy(update={"started_at": started})

        await _reconcile_alpaca_sessions(
            tracking_store.virtual_book, alpaca, settings, {"sess-fresh": session}, log, full=False
        )

        alpaca.get_orders_since.assert_called_once_with(started.isoformat(), status="all")


# ── Alpaca drift tracking ────────────────────────────────────────────────


class TestAlpacaDriftTracking:
    async def test_drift_tracker_scoped_per_broker(self, tracking_store: TrackingStore) -> None:
        """Mixed stock+crypto drift populates the single Alpaca-scope tracker."""
        vbook = VirtualBook(tracking_store)
        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()

        stock_drift = _make_drift("AAPL", broker_qty="10", virtual_sum_qty="0")
        crypto_drift = _make_drift("BTC/USD", broker_qty="1", virtual_sum_qty="0")

        with patch.object(vbook, "reconcile", return_value=[stock_drift, crypto_drift]):
            await _reconcile_alpaca_drift(vbook, alpaca, settings, log)

        assert {s: amt for s, (amt, _) in vbook._previous_drifts["alpaca"].items()} == {
            "AAPL": Decimal("10"),
            "BTC/USD": Decimal("1"),
        }


# ── Expired-options settlement ───────────────────────────────────────────


# Strike 500, expired 2025-06-20. Position rows store premium-notional per
# contract, so entry "200" = a $2.00/share premium.
_EXPIRED_CALL = "SPY250620C00500000"
_EXPIRED_PUT = "SPY250620P00500000"


def _bar(symbol: str, day: date, close: str) -> Bar:
    price = Decimal(close)
    return Bar(
        symbol=symbol,
        timestamp=datetime.combine(day, time(12), tzinfo=ET),
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Decimal("1"),
    )


def _patched_market_data(bars: list[Bar]) -> Any:
    md = MagicMock()
    md.__aenter__.return_value = md
    md.__aexit__.return_value = False
    md.get_bars = AsyncMock(return_value=bars)
    return patch("printer.brokers.alpaca.reconcile.MarketDataClient", return_value=md)


class TestMarketsAddedSinceASessionStarted:
    async def test_their_reads_run_once_it_resumes(self, tracking_store: TrackingStore) -> None:
        """A session that started on stocks has sold crypto and holds an expired option.
        Passes true the fee and settle the option once a resume has recorded both markets."""
        sid = await _booked_crypto_sell(tracking_store, MarketType.STOCKS)
        await seed_position(tracking_store, sid, _EXPIRED_CALL, "1", "200", "0")
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []
        alpaca.get_orders_since.return_value = [_make_broker_order("ord-cfee", "BTC/USD")]
        alpaca.get_crypto_fee_activities.return_value = CryptoFees(
            {"ord-cfee": Decimal("1.50")}, {}, None
        )

        async def after_a_pass() -> tuple[Decimal | None, list[str]]:
            with _patched_market_data([_bar("SPY", date(2025, 6, 20), "495")]):
                await run_reconciliation(
                    tracking_store,
                    make_settings(),
                    structlog.get_logger(),
                    brokers={BrokerName.ALPACA: alpaca},
                    session_ids={sid},
                )
            order = await tracking_store.get_session_order("ord-cfee")
            assert order is not None
            held = await tracking_store.virtual_book.get_positions(sid)
            return order.total_fees, [p.symbol for p in held]

        assert await after_a_pass() == (Decimal("2.50"), [_EXPIRED_CALL])

        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        session = await tracking_store.get_session(sid)
        assert session is not None
        with patch("printer.core.orchestrator._strategy_loop", new_callable=AsyncMock):
            await resume_strategy_loop(
                make_strategy(markets=[MarketType.STOCKS, MarketType.OPTIONS, MarketType.CRYPTO]),
                make_services(tracking_store),
                asyncio.Event(),
                session,
                session_brokers=mock_session_brokers(alpaca=alpaca),
            )
        assert await after_a_pass() == (Decimal("1.50"), [])


class TestExpiredOptionsSettlement:
    async def _seed(
        self,
        store: TrackingStore,
        *positions: tuple[str, str, str],
        session_id: str = "sess-opt",
    ) -> None:
        """Create an options session holding *(symbol, qty, avg_entry)* rows."""
        await store.create_session(
            session_id,
            "test-strategy",
            "test",
            "test",
            frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
        )
        for symbol, qty, entry in positions:
            await seed_position(store, session_id, symbol, qty, entry, "0")

    async def _position(
        self, store: TrackingStore, symbol: str, session_id: str = "sess-opt"
    ) -> tuple[Decimal, Decimal]:
        return await closed_position_row(store, session_id, symbol)

    async def test_otm_long_settles_at_zero(self, tracking_store: TrackingStore) -> None:
        """OTM expiry realizes the full premium as a loss and clears the drift."""
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", date(2025, 6, 20), "495")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, realized = await self._position(tracking_store, _EXPIRED_CALL)
        assert qty == Decimal("0")
        assert realized == Decimal("-200")
        # Real vbook.reconcile ran after settlement — nothing left to drift.
        assert vbook._previous_drifts["alpaca"] == {}

    async def test_itm_call_settles_at_intrinsic(self, tracking_store: TrackingStore) -> None:
        """ITM call settles at (close - strike) x 100."""
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", date(2025, 6, 20), "512")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, realized = await self._position(tracking_store, _EXPIRED_CALL)
        assert qty == Decimal("0")
        # (12 intrinsic x 100) - 200 premium = +1000
        assert realized == Decimal("1000")

    async def test_short_leg_settles_sign_correct(self, tracking_store: TrackingStore) -> None:
        """Short put expiring OTM realizes +premium."""
        await self._seed(tracking_store, (_EXPIRED_PUT, "-1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", date(2025, 6, 20), "512")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, realized = await self._position(tracking_store, _EXPIRED_PUT)
        assert qty == Decimal("0")
        assert realized == Decimal("200")

    async def test_not_settled_while_broker_still_holds(
        self, tracking_store: TrackingStore
    ) -> None:
        """Broker still reporting the contract means expiry processing isn't done."""
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = [
            Position(
                symbol=_EXPIRED_CALL,
                qty=Decimal("1"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("200"),
                cost_basis=Decimal("200"),
                realized_pnl=Decimal("0"),
            )
        ]

        with _patched_market_data([_bar("SPY", date(2025, 6, 20), "495")]) as md_cls:
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())
            md_cls.assert_not_called()  # no candidates -> no market-data client built

        qty, _ = await self._position(tracking_store, _EXPIRED_CALL)
        assert qty == Decimal("1")

    async def test_not_settled_on_expiry_day(self, tracking_store: TrackingStore) -> None:
        """Settlement waits one calendar day past expiry (ET)."""
        today_occ = f"SPY{datetime.now(ET).date():%y%m%d}C00500000"
        await self._seed(tracking_store, (today_occ, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", datetime.now(ET).date(), "512")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, _ = await self._position(tracking_store, today_occ)
        assert qty == Decimal("1")

    async def test_missing_bar_skips_and_retries_next_pass(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, _ = await self._position(tracking_store, _EXPIRED_CALL)
        assert qty == Decimal("1")

    async def test_prior_session_close_used_for_holiday_shifted_expiry(
        self, tracking_store: TrackingStore
    ) -> None:
        """No bar on the OCC date itself — the latest earlier bar prices intrinsic."""
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", date(2025, 6, 18), "512")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        _, realized = await self._position(tracking_store, _EXPIRED_CALL)
        assert realized == Decimal("1000")

    async def test_stock_rows_in_options_session_ignored(
        self, tracking_store: TrackingStore
    ) -> None:
        """A stocks,options session returns stock rows too — they must not settle."""
        await self._seed(tracking_store, (_EXPIRED_CALL, "1", "200"), ("AAPL", "10", "150"))
        vbook = VirtualBook(tracking_store)
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []

        with _patched_market_data([_bar("SPY", date(2025, 6, 20), "495")]):
            await _reconcile_alpaca_drift(vbook, alpaca, make_settings(), structlog.get_logger())

        qty, _ = await self._position(tracking_store, "AAPL")
        assert qty == Decimal("10")
        occ_qty, _ = await self._position(tracking_store, _EXPIRED_CALL)
        assert occ_qty == Decimal("0")


# ── Kalshi dispatch ──────────────────────────────────────────────────────


class TestKalshiDispatch:
    async def test_kalshi_session_uses_kalshi_client(self, tracking_store: TrackingStore) -> None:
        """A Kalshi session dispatches to Kalshi reconciliation, not Alpaca."""
        session_id = "sess-kalshi"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.PREDICTION
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-k1",
            client_order_id="coid-k1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="KXBTC-YES",
            side="buy",
            qty=Decimal("5"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()

        await run_reconciliation(
            tracking_store,
            settings,
            log,
            brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
        )

        # Alpaca should NOT have been called for orders (no Alpaca sessions)
        alpaca.get_orders_since.assert_not_called()
        # Kalshi should have been called
        kalshi.get_orders.assert_called()

    async def test_mixed_sessions_dispatch_both(self, tracking_store: TrackingStore) -> None:
        """Mixed Alpaca + Kalshi sessions → both clients called."""
        # Alpaca session
        sid_alpaca = "sess-alpaca"
        await tracking_store.create_session(
            sid_alpaca, "strat-a", "test", "test", MarketType.STOCKS
        )
        cid_a = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="strat-a",
            session_id=sid_alpaca,
        )
        await tracking_store.record_session_order(
            order_id="ord-a1",
            client_order_id="coid-a1",
            session_id=sid_alpaca,
            strategy_name="strat-a",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cid_a,
        )

        # Kalshi session
        sid_kalshi = "sess-kalshi-2"
        await tracking_store.create_session(
            sid_kalshi, "strat-k", "test", "test", MarketType.PREDICTION
        )
        cid_k = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="strat-k",
            session_id=sid_kalshi,
        )
        await tracking_store.record_session_order(
            order_id="ord-k1",
            client_order_id="coid-k1",
            session_id=sid_kalshi,
            strategy_name="strat-k",
            symbol="KXBTC-YES",
            side="buy",
            qty=Decimal("5"),
            cycle_id=cid_k,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()

        await run_reconciliation(
            tracking_store,
            settings,
            log,
            brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
        )

        alpaca.get_orders_since.assert_called()
        kalshi.get_orders.assert_called()


# ── Kalshi 404 handling ─────────────────────────────────────────────────


class TestKalshi404Handling:
    """Orders that have been purged from Kalshi (404) should be marked canceled."""

    @pytest.mark.parametrize(
        ("grace", "expected"), [(timedelta(0), "canceled"), (None, "submitted")]
    )
    async def test_kalshi_404_marks_order_canceled(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        grace: timedelta | None,
        expected: str,
    ) -> None:
        """A 404 cancels an order past the read-lag grace; a just-placed order can
        404 on the lagging read replica while live, so it stays pending."""
        from printer.brokers.kalshi.client import KalshiAPIError
        from printer.support import retry

        if grace is not None:
            monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", grace)

        session_id = "sess-kalshi-404"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.PREDICTION
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        # Insert an order that will 404 on Kalshi
        await tracking_store.record_session_order(
            order_id="ord-gone",
            client_order_id="coid-gone",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="KXTEST:yes",
            side="buy",
            qty=Decimal("50"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()
        # Batch fetch returns empty (order not in batch)
        kalshi.get_orders.return_value = []
        # Individual fetch returns 404
        kalshi.get_order.side_effect = KalshiAPIError(404, '{"error":{"code":"not_found"}}')

        with structlog.testing.capture_logs() as logs:
            await run_reconciliation(
                tracking_store,
                settings,
                log,
                brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
            )

        order = await tracking_store.get_session_order("ord-gone")
        assert order is not None
        assert order.status == expected
        gone = [
            e["log_level"] for e in logs if e["event"] == "kalshi_order_gone_treating_as_canceled"
        ]
        assert gone == (["warning"] if expected == "canceled" else [])

    async def test_kalshi_non_404_error_stays_pending(self, tracking_store: TrackingStore) -> None:
        """Non-404 errors (e.g. 500) leave the order pending for retry."""
        from printer.brokers.kalshi.client import KalshiAPIError

        session_id = "sess-kalshi-500"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.PREDICTION
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-500",
            client_order_id="coid-500",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="KXTEST:yes",
            side="buy",
            qty=Decimal("50"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()
        kalshi.get_orders.return_value = []
        kalshi.get_order.side_effect = KalshiAPIError(500, "server error")

        await run_reconciliation(
            tracking_store,
            settings,
            log,
            brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
        )

        # Order should still be pending (submitted)
        order = await tracking_store.get_session_order("ord-500")
        assert order is not None
        assert order.status == "submitted"


# ── Crypto symbol normalization ─────────────────────────────────────────


class TestCryptoSymbolNormalization:
    async def test_crypto_symbol_normalized_in_drift(self, tracking_store: TrackingStore) -> None:
        """Broker returns BTCUSD, virtual book has BTC/USD → no phantom drift after fix."""
        from printer.trading.models import BrokerPosition

        session_id = "sess-crypto"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.CRYPTO
        )
        # Record a virtual position for BTC/USD via the store
        await seed_position(
            tracking_store,
            session_id=session_id,
            symbol="BTC/USD",
            qty="1",
            avg_entry_price="50000",
            realized_pnl="0",
        )

        vbook = tracking_store.virtual_book

        # Broker returns a position with the normalized symbol (BTC/USD)
        # since parse_position now normalizes BTCUSD → BTC/USD
        broker_positions = [
            BrokerPosition(
                symbol="BTC/USD",  # post-normalization
                qty=Decimal("1"),
                side=OrderSide.BUY,
                market_value=Decimal("50000"),
                cost_basis=Decimal("50000"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("50000"),
                avg_entry_price=Decimal("50000"),
            )
        ]

        drifts = await vbook.reconcile(broker_positions)
        assert len(drifts) == 0, f"Expected no drift, got: {drifts}"


# ── Kalshi drift on a session pass ───────────────────────────────────────


class TestKalshiSessionPassDrift:
    async def test_other_sessions_resting_order_left_alone(
        self, tracking_store: TrackingStore
    ) -> None:
        """A pass carrying one session sees another session's resting order and
        unclaimed drift, and cancels nothing."""
        from printer.brokers.kalshi.reconcile import _reconcile_kalshi_sessions
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractOrderStatus,
            ContractPosition,
            ContractSide,
        )

        session_id = "sess-active1"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.PREDICTION
        )
        session = await tracking_store.get_session(session_id)
        assert session is not None
        kalshi = mock_kalshi_client()
        kalshi.get_orders.return_value = [
            ContractOrder(
                order_id="ord-other",
                ticker="KXOTHER",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                status=ContractOrderStatus.RESTING,
                client_order_id="ptr-deadbeef-xyz",
            )
        ]
        kalshi.get_positions.return_value = [ContractPosition(ticker="KXOTHER", yes_count=5)]

        await _reconcile_kalshi_sessions(
            tracking_store.virtual_book,
            kalshi,
            {session_id: session},
            structlog.get_logger(),
            full=True,
        )

        kalshi.get_positions.assert_awaited_once()
        kalshi.cancel_order.assert_not_called()
        kalshi.submit_order.assert_not_called()


# ── Alpaca replaced orders ───────────────────────────────────────────────


class TestAlpacaReplacedOrders:
    async def test_replaced_orders_settle_before_pending_orders(
        self, tracking_store: TrackingStore
    ) -> None:
        """A replacement's cumulative totals carry its replaced order's fills, so
        the replaced orders are settled before the pending orders are booked."""
        session_id = "sess-replaced"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        alpaca.get_orders_since.return_value = [_make_broker_order("ord-1")]

        vbook = tracking_store.virtual_book
        calls = AsyncMock()
        with (
            patch.object(vbook, "verify_replaced_order_fills", calls.verify),
            patch.object(vbook, "reconcile_pending_orders", calls.pending),
        ):
            await run_reconciliation(
                tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca}
            )

        assert [c[0] for c in calls.mock_calls] == ["verify", "pending"]

    async def test_a_failed_replaced_order_settle_still_runs_orphan_recovery(
        self, tracking_store: TrackingStore
    ) -> None:
        """When verify_replaced_order_fills raises, orphan recovery still runs."""
        session_id = "sess-replaced-fail"
        await tracking_store.create_session(
            session_id, "test-strategy", "test", "test", MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=session_id,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        alpaca.get_orders_since.return_value = [_make_broker_order("ord-1")]

        vbook = tracking_store.virtual_book
        with (
            patch.object(vbook, "verify_replaced_order_fills", side_effect=RuntimeError("boom")),
            patch.object(vbook, "reconcile_orphaned_orders", return_value=0) as mock_orphan,
        ):
            await run_reconciliation(
                tracking_store, settings, log, brokers={BrokerName.ALPACA: alpaca}
            )

        mock_orphan.assert_called()


# ── AlpacaOrderWithFees wrapper ──────────────────────────────────────────


class TestAlpacaOrderWithFees:
    def test_equity_sell_fee(self) -> None:
        """Equity sell order gets FINRA TAF fee."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-1",
            symbol="AAPL",
            qty=Decimal("100"),
            filled_qty=Decimal("100"),
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("150"),
        )
        wrapped = _AlpacaOrderWithFees(order)

        assert wrapped.total_fees is not None
        assert wrapped.total_fees > Decimal("0")
        # FINRA TAF: 100 * 0.000195 = 0.02 + SEC §31: 15000 * 0.0000206 = 0.31
        taf = (Decimal("100") * Decimal("0.000195")).quantize(Decimal("0.01"))
        sec = (Decimal("100") * Decimal("150") * Decimal("0.0000206")).quantize(Decimal("0.01"))
        assert wrapped.total_fees == taf + sec

    def test_crypto_sell_fee(self) -> None:
        """Crypto sell gets the percentage fee in USD."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-2",
            symbol="BTC/USD",
            qty=Decimal("1"),
            filled_qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("50000"),
        )
        wrapped = _AlpacaOrderWithFees(order)

        assert wrapped.total_fees is not None
        # 0.25% of $50,000 = $125
        expected = (Decimal("1") * Decimal("50000") * Decimal("0.0025")).quantize(Decimal("0.01"))
        assert wrapped.total_fees == expected

    def test_crypto_buy_fee_is_zero(self) -> None:
        """Crypto buy fees are taken in the base asset, never estimated in USD."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-2b",
            symbol="BTC/USD",
            qty=Decimal("1"),
            filled_qty=Decimal("1"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("50000"),
        )
        assert _AlpacaOrderWithFees(order).total_fees == Decimal("0")

    def test_equity_buy_no_taf_fee(self) -> None:
        """Equity buy order — no FINRA TAF (only applies to sells)."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-3",
            symbol="AAPL",
            qty=Decimal("100"),
            filled_qty=Decimal("100"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("150"),
        )
        wrapped = _AlpacaOrderWithFees(order)

        # Equity buy: fee_rate=0, sell_fee_per_share=EQUITY_SELL_FEE_PER_SHARE but side is BUY
        # No crypto fee (no /), no sell TAF (buy side) → fee = 0
        assert wrapped.total_fees == Decimal("0")

    def test_properties_proxy(self) -> None:
        """Wrapper proxies filled_qty, filled_avg_price, status from inner order."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-4",
            symbol="MSFT",
            qty=Decimal("50"),
            filled_qty=Decimal("30"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.PARTIALLY_FILLED,
            filled_avg_price=Decimal("400"),
            limit_price=Decimal("405"),
        )
        wrapped = _AlpacaOrderWithFees(order)

        assert wrapped.filled_qty == Decimal("30")
        assert wrapped.filled_avg_price == Decimal("400")
        assert wrapped.status == OrderStatus.PARTIALLY_FILLED

    def test_unfilled_order_returns_none_fees(self) -> None:
        """Unfilled order → total_fees is None."""
        from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees

        order = Order(
            id="ord-5",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            filled_avg_price=None,
        )
        wrapped = _AlpacaOrderWithFees(order)
        assert wrapped.total_fees is None


class TestMultiMarketSessionGrouping:
    """Multi-market sessions must appear in both broker groups."""

    async def test_multi_market_session_in_both_groups(self, tracking_store: TrackingStore) -> None:
        """A STOCKS+EVENTS session triggers both Alpaca and Kalshi reconciliation."""
        session_id = "sess-multi"
        await tracking_store.create_session(
            session_id,
            "multi-strategy",
            "test",
            "test",
            market=frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
        )
        # Give it a pending order so reconciliation discovers it
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="multi-strategy",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-multi-1",
            client_order_id="coid-multi-1",
            session_id=session_id,
            strategy_name="multi-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()

        alpaca.get_orders_since.return_value = [
            _make_broker_order("ord-multi-1", "AAPL", OrderStatus.FILLED)
        ]
        kalshi.get_orders.return_value = []

        await run_reconciliation(
            tracking_store,
            settings,
            log,
            brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
        )

        # Both brokers should have been called — the session has STOCKS+EVENTS
        alpaca.get_orders_since.assert_called()
        kalshi.get_orders.assert_called()

    async def test_stocks_only_session_skips_kalshi(self, tracking_store: TrackingStore) -> None:
        """A STOCKS-only session should not trigger Kalshi session reconciliation.

        The Kalshi global drift pass still runs on a full pass (detection isn't
        gated on sessions) — but only the position read, never an order fetch.
        """
        session_id = "sess-stocks"
        await tracking_store.create_session(
            session_id, "stocks-only", "test", "test", market=MarketType.STOCKS
        )
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="stocks-only",
            session_id=session_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-s1",
            client_order_id="coid-s1",
            session_id=session_id,
            strategy_name="stocks-only",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            cycle_id=cycle_id,
        )

        settings = make_settings()
        log = structlog.get_logger()
        alpaca = mock_alpaca_client()
        kalshi = mock_kalshi_client()

        alpaca.get_orders_since.return_value = [
            _make_broker_order("ord-s1", "AAPL", OrderStatus.FILLED)
        ]

        await run_reconciliation(
            tracking_store,
            settings,
            log,
            brokers={BrokerName.ALPACA: alpaca, BrokerName.KALSHI: kalshi},
        )

        alpaca.get_orders_since.assert_called()
        kalshi.get_orders.assert_not_called()
        kalshi.get_positions.assert_called()

    async def test_session_grouping_respects_market_types(self) -> None:
        """Multi-market session appears in both broker groups; single-market only in one."""
        multi = _make_session("sess-multi", market="prediction,stocks")
        stocks_only = _make_session("sess-stocks", market=MarketType.STOCKS)
        events_only = _make_session("sess-prediction", market=MarketType.PREDICTION)

        # Verify the grouping logic directly
        sessions = {
            "sess-multi": multi,
            "sess-stocks": stocks_only,
            "sess-prediction": events_only,
        }
        alpaca_sessions = {
            sid: s
            for sid, s in sessions.items()
            if s.market_types & {MarketType.STOCKS, MarketType.CRYPTO}
        }
        kalshi_sessions = {
            sid: s for sid, s in sessions.items() if MarketType.PREDICTION in s.market_types
        }

        # Multi-market session appears in BOTH groups
        assert "sess-multi" in alpaca_sessions
        assert "sess-multi" in kalshi_sessions
        # Single-market sessions appear only in their group
        assert "sess-stocks" in alpaca_sessions
        assert "sess-stocks" not in kalshi_sessions
        assert "sess-prediction" not in alpaca_sessions
        assert "sess-prediction" in kalshi_sessions
