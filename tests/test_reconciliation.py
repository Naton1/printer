"""Reconciliation orchestration tests.

Tests the dispatch, error handling, and conditional logic in reconciliation.py.
VirtualBook internals (fill recording, drift detection, orphan recovery) are
tested in test_virtual_book.py — here we verify the orchestration layer.
"""

import asyncio
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import structlog
import structlog.testing

from printer.brokers import BrokerName
from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift, _reconcile_alpaca_sessions
from printer.core.ledger_check import verify_session_ledger
from printer.core.reconciliation import ReconciliationError, run_reconciliation
from printer.core.virtual_book import VirtualBook
from printer.support.types import AgentRole, MarketType
from printer.support.utils import ZERO
from printer.tracking.models import Session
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
    make_settings,
    mock_alpaca_client,
    mock_kalshi_client,
    mock_response,
    seed_position,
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
        """A pending order in the DB → session discovered → Phase 1 runs."""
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
        # Return the order as filled so Phase 1 can reconcile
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


# ── Alpaca Phase 1 ───────────────────────────────────────────────────────


async def _booked_crypto_sell(tracking_store: TrackingStore) -> str:
    """A terminal BTC sell booked with its estimated 2.50 taker fee; returns the session."""
    session_id = "sess-cfee"
    await tracking_store.create_session(
        session_id, "test-strategy", "test", "test", MarketType.CRYPTO
    )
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
        """Phase 1.7 end-to-end: a CFEE activity for a terminal crypto sell
        replaces the estimated fee and returns the overage to realized P&L."""
        session_id = await _booked_crypto_sell(tracking_store)

        settings = make_settings()
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = []
        alpaca.get_orders_since.return_value = []
        alpaca.get_crypto_fee_activities.return_value = {"ord-cfee": Decimal("1.50")}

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
        alpaca.get_orders_since.return_value = []
        alpaca.get_crypto_fee_activities.return_value = {
            "ord-broken": Decimal("9"),
            "ord-cfee": Decimal("1.50"),
        }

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
        alpaca.get_crypto_fee_activities.return_value = {k: Decimal(v) for k, v in fees.items()}
        await run_reconciliation(
            store,
            make_settings(),
            structlog.get_logger(),
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={_RSID},
        )

    @staticmethod
    async def _replace(
        store: TrackingStore, replaced: str, new: str, *, filled: str, avg: str, fees: str
    ) -> None:
        """Record the replace as the replace tool does, at the broker's answer's fills."""
        original = await store.get_session_order(replaced)
        assert original is not None
        await store.virtual_book.record_replacement(
            original, new, f"ptr-{new}", qty=Decimal("0.06"), order_type="limit",
            limit_price=Decimal("40500"), stop_price=None, trail_percent=None,
            time_in_force="gtc", expires_at=None, extended_hours=None, cycle_id=None,
            risk_price=None, filled_qty=Decimal(filled), filled_avg_price=Decimal(avg),
            total_fees=Decimal(fees),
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
        await self._replace(store, "s", "s2", filled="0.024", avg="41000", fees="2.46")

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
        await self._replace(tracking_store, "s2", "s3", filled="0.04", avg="40920", fees="4.09")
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


class TestAlpacaPhase1:
    async def test_phase1_failure_skips_orphan_recovery(
        self, tracking_store: TrackingStore
    ) -> None:
        """When Phase 1 (reconcile_pending_orders) raises, orphan recovery is skipped."""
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

        # Orphan recovery (Phase 2.5) should be skipped when Phase 1 fails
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


# ── Alpaca Phase 3 — drift tracking ─────────────────────────────────────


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


# ── Expired-options settlement (phase 2.8) ───────────────────────────────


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


# ── Alpaca Phase 1.5 — replaced order fill verification ──────────────────


class TestAlpacaPhase15:
    async def test_replaced_orders_settle_before_pending_orders(
        self, tracking_store: TrackingStore
    ) -> None:
        """A replacement's cumulative totals carry its replaced order's fills, so
        the replaced orders are settled before the pending orders are booked."""
        session_id = "sess-p15"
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

    async def test_phase15_failure_does_not_block_phase2(
        self, tracking_store: TrackingStore
    ) -> None:
        """Phase 1.5 failure → orphan recovery (Phase 2.5) still runs."""
        session_id = "sess-p15f"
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

        # Orphan recovery should still run despite Phase 1.5 failure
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
