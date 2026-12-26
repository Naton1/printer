"""End-to-end integration tests for Kalshi prediction market support."""

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from printer.brokers.kalshi.reconcile import reconcile_kalshi_settlements
from printer.brokers.kalshi.settlement import settlement_price
from printer.core.cycle import run_cycle
from printer.core.virtual_book import VirtualBook
from printer.harnesses.base import AgentResult
from printer.mcp.run_context import RunContextRegistry
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import MarketType
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide
from printer.trading.prediction import (
    ContractOrder,
    ContractOrderStatus,
    ContractSide,
    Market,
    MarketStatus,
)
from tests.helpers import (
    TEST_MCP_URL,
    closed_position_row,
    harness_mock,
    make_arrival,
    make_kalshi_settings,
    make_settings,
    make_strategy,
    mock_alpaca_client,
    mock_kalshi_client,
    mock_session_brokers,
    seed_position,
    wire_batch_markets,
)


class TestKalshiIntegration:
    async def test_kalshi_strategy_runs_with_unified_endpoint(
        self, tracking_store: TrackingStore
    ) -> None:
        """A Kalshi strategy uses the same unified MCP endpoint as all markets."""
        settings = make_kalshi_settings()
        strategy = make_strategy(markets=["prediction"])

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="Predicted election outcomes",
            exit_code=0,
            metadata={},
        )

        outcome = await run_cycle(
            strategy,
            settings,
            tracking_store,
            RunContextRegistry(),
            TEST_MCP_URL,
            session_id="test-session",
            arrival=make_arrival(),
            session_brokers=mock_session_brokers(kalshi=mock_kalshi_client()),
            harness=mock_harness,
            stop_requested=asyncio.Event(),
        )
        result = outcome.result

        assert result.exited_clean
        assert result.output == "Predicted election outcomes"

        # Verify the MCP config has the unified URL
        call_args = mock_harness.run.call_args
        mcp_config = call_args[0][1]
        assert mcp_config.trading_url == TEST_MCP_URL

    async def test_prediction_open_orders_come_from_the_book(
        self, tracking_store: TrackingStore
    ) -> None:
        """A prediction-only strategy's open orders come from its own order record
        (the broker's reads describe the YES-leg book, not the order's contract)."""
        from printer.config import effective_risk_limits
        from printer.core.cycle_inputs import _fetch_live_state

        settings = make_kalshi_settings()
        strategy = make_strategy(markets=["prediction"])
        sid = await tracking_store.create_session("kal-sess", "test", "noop", "noop")

        await tracking_store.record_session_order(
            order_id="mine-1",
            client_order_id="c1",
            session_id=sid,
            strategy_name="test",
            symbol="KXBTCD:no",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.45"),
            status="resting",
        )
        kalshi = mock_kalshi_client()

        live = await _fetch_live_state(
            settings,
            tracking_store,
            sid,
            strategy,
            effective_risk=effective_risk_limits(settings, strategy),
            session_brokers=mock_session_brokers(kalshi=kalshi),
        )

        assert [(o.order_id, o.symbol, o.side) for o in live.open_orders or []] == [
            ("mine-1", "KXBTCD:no", "buy")
        ]
        kalshi.get_orders.assert_not_awaited()

    async def test_alpaca_strategy_uses_same_endpoint(self, tracking_store: TrackingStore) -> None:
        """Alpaca strategies use the same unified MCP endpoint."""
        settings = make_settings()
        strategy = make_strategy()  # default market=stocks

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="Bought AAPL dip",
            exit_code=0,
            metadata={},
        )

        with patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client()):
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert result.exited_clean

        # Verify the MCP config has the unified URL
        call_args = mock_harness.run.call_args
        mcp_config = call_args[0][1]
        assert mcp_config.trading_url == TEST_MCP_URL

    async def test_strategy_markets_field_loads(self) -> None:
        """The markets field on Strategy should parse correctly."""
        stocks = make_strategy(markets=["stocks"])
        assert stocks.market_types == frozenset({MarketType.STOCKS})

        events = make_strategy(markets=["prediction"])
        assert events.market_types == frozenset({MarketType.PREDICTION})

    async def test_example_prediction_strategy_loads(self) -> None:
        from printer.core.strategy import load_strategy

        strategy = load_strategy("example-prediction-trader")
        assert strategy.market_types == frozenset({MarketType.PREDICTION})
        assert strategy.name == "example-prediction-trader"


# ── Settlement Price Logic ──────────────────────────────────────────────────


_ENTRY = Decimal("0.42")


def _settlement_price(
    result: str, side: ContractSide, *, settlement_value: Decimal | None = None
) -> Decimal | None:
    return settlement_price(result, side, avg_entry_price=_ENTRY, settlement_value=settlement_value)


class TestSettlementPrice:
    def test_yes_result_yes_side(self) -> None:
        assert _settlement_price("yes", ContractSide.YES) == Decimal("1")

    def test_yes_result_no_side(self) -> None:
        assert _settlement_price("yes", ContractSide.NO) == Decimal("0")

    def test_no_result_yes_side(self) -> None:
        assert _settlement_price("no", ContractSide.YES) == Decimal("0")

    def test_no_result_no_side(self) -> None:
        assert _settlement_price("no", ContractSide.NO) == Decimal("1")

    def test_void_refunds_at_cost(self) -> None:
        assert _settlement_price("void", ContractSide.YES) == _ENTRY
        assert _settlement_price("void", ContractSide.NO) == _ENTRY

    def test_unknown_result_returns_none(self) -> None:
        assert _settlement_price("scalar", ContractSide.YES) is None

    def test_settlement_value_binary_yes_wins(self) -> None:
        """With settlement_value=$1.00 (standard binary), YES gets $1."""
        assert _settlement_price("yes", ContractSide.YES, settlement_value=Decimal("1")) == Decimal(
            "1"
        )
        assert _settlement_price("yes", ContractSide.NO, settlement_value=Decimal("1")) == Decimal(
            "0"
        )

    def test_settlement_value_scalar_market(self) -> None:
        """Scalar market with partial payout."""
        assert _settlement_price(
            "scalar", ContractSide.YES, settlement_value=Decimal("0.73")
        ) == Decimal("0.73")
        assert _settlement_price(
            "scalar", ContractSide.NO, settlement_value=Decimal("0.73")
        ) == Decimal("0.27")

    def test_settlement_value_zero(self) -> None:
        """Explicit settlement value of $0: YES gets $0, NO gets $1."""
        assert _settlement_price("no", ContractSide.YES, settlement_value=Decimal("0")) == Decimal(
            "0"
        )
        assert _settlement_price("no", ContractSide.NO, settlement_value=Decimal("0")) == Decimal(
            "1"
        )

    def test_settlement_value_void_ignores_value(self) -> None:
        """Void result refunds at cost regardless of settlement value."""
        assert (
            _settlement_price("void", ContractSide.YES, settlement_value=Decimal("0.50")) == _ENTRY
        )


# ── Settlement Reconciliation ───────────────────────────────────────────────


def _make_settled_market(
    ticker: str,
    result: str,
    status: MarketStatus = MarketStatus.FINALIZED,
) -> Market:
    """Build a Market with a settled status and result."""
    return Market(
        ticker=ticker,
        event_ticker="EVT-1",
        title="Test",
        status=status,
        yes_bid=Decimal("0"),
        yes_ask=Decimal("0"),
        no_bid=Decimal("0"),
        no_ask=Decimal("0"),
        last_price=Decimal("0"),
        volume=0,
        open_interest=0,
        result=result,
    )


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


class TestSettlementReconciliation:
    async def test_yes_win(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        """YES position + market settles YES → realized profit."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "yes")
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        qty, realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert qty == Decimal("0")
        assert realized == Decimal("4.00")

    async def test_yes_loss(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        """YES position + market settles NO → realized loss."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.80", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "no")
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        qty, realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert qty == Decimal("0")
        assert realized == Decimal("-8.00")

    async def test_no_win(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        """NO position + market settles NO → realized profit."""
        await seed_position(tracking_store, "sess-1", "MKT-1:no", "5", "0.35", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "no")
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        qty, realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:no")
        assert qty == Decimal("0")
        assert realized == Decimal("3.25")

    async def test_void_zero_pnl(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        """Void settlement refunds at cost → zero P&L."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.55", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "void")
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        qty, realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert qty == Decimal("0")
        assert realized == Decimal("0.00")

    async def test_active_market_skipped(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Active markets are not settled."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")

        client = AsyncMock()
        client.get_market.return_value = Market(
            ticker="MKT-1",
            event_ticker="EVT-1",
            title="Active Market",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.60"),
            yes_ask=Decimal("0.65"),
            no_bid=Decimal("0.35"),
            no_ask=Decimal("0.40"),
            last_price=Decimal("0.62"),
            volume=100,
            open_interest=50,
        )
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 0

        # Position unchanged
        pos = await vbook.get_position("sess-1", "MKT-1:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_partial_settlement(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Only settled markets are processed; active ones are left alone."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")
        await seed_position(tracking_store, "sess-1", "MKT-2:no", "5", "0.40", "0")

        async def mock_get_market(ticker: str) -> Market:
            if ticker == "MKT-1":
                return _make_settled_market("MKT-1", "yes")
            return Market(
                ticker="MKT-2",
                event_ticker="EVT-2",
                title="Active",
                status=MarketStatus.ACTIVE,
                yes_bid=Decimal("0.55"),
                yes_ask=Decimal("0.60"),
                no_bid=Decimal("0.40"),
                no_ask=Decimal("0.45"),
                last_price=Decimal("0.57"),
                volume=50,
                open_interest=30,
            )

        client = AsyncMock()
        client.get_market.side_effect = mock_get_market
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        # MKT-1 settled
        qty1, realized1 = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert qty1 == Decimal("0")
        assert realized1 == Decimal("4.00")

        # MKT-2 unchanged
        pos2 = await vbook.get_position("sess-1", "MKT-2:no")
        assert pos2 is not None
        assert pos2.qty == Decimal("5")
        assert pos2.realized_pnl == Decimal("0")

    async def test_both_sides_settled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Both YES and NO positions on the same market are settled independently."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")
        await seed_position(tracking_store, "sess-1", "MKT-1:no", "5", "0.40", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "yes")
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 2

        yes_qty, yes_realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert yes_qty == Decimal("0")
        assert yes_realized == Decimal("4.00")  # 10 * (1 - 0.60)

        no_qty, no_realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:no")
        assert no_qty == Decimal("0")
        assert no_realized == Decimal("-2.00")  # 5 * (0 - 0.40)

    async def test_api_failure_skips_ticker(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """API failure for one ticker doesn't block others."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")
        await seed_position(tracking_store, "sess-1", "MKT-2:yes", "5", "0.50", "0")

        async def mock_get_market(ticker: str) -> Market:
            if ticker == "MKT-1":
                raise ConnectionError("network error")
            return _make_settled_market("MKT-2", "yes")

        client = AsyncMock()
        client.get_market.side_effect = mock_get_market
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1  # MKT-2 settled, MKT-1 skipped

        # MKT-1 unchanged
        pos1 = await vbook.get_position("sess-1", "MKT-1:yes")
        assert pos1 is not None
        assert pos1.qty == Decimal("10")

        # MKT-2 settled
        qty2, realized2 = await closed_position_row(tracking_store, "sess-1", "MKT-2:yes")
        assert qty2 == Decimal("0")
        assert realized2 == Decimal("2.50")

    async def test_no_positions_returns_zero(self, vbook: VirtualBook) -> None:
        """No open positions → 0 settlements."""
        client = AsyncMock()
        log = Mock()
        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 0

    async def test_determined_status_not_settled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Markets with 'determined' status (not yet finalized) are NOT settled."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.70", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market(
            "MKT-1", "yes", status=MarketStatus.DETERMINED
        )
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 0

        # Position unchanged — not settled until FINALIZED
        pos = await vbook.get_position("sess-1", "MKT-1:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_scalar_settlement_uses_actual_value(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Scalar market settlement uses actual payout from Settlement API."""
        from printer.trading.prediction import Settlement

        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.50", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "scalar")
        client.get_settlements.return_value = (
            [
                Settlement(
                    ticker="MKT-1",
                    event_ticker="EVT-1",
                    market_result="scalar",
                    value=73,
                )
            ],
            None,
        )
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 1

        qty, realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert qty == Decimal("0")
        # P&L: 10 * (0.73 - 0.50) = 2.30
        assert realized == Decimal("2.30")

    async def test_disputed_market_not_settled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Markets with 'disputed' status are not settled."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")

        client = AsyncMock()
        client.get_market.return_value = Market(
            ticker="MKT-1",
            event_ticker="EVT-1",
            title="Disputed Market",
            status=MarketStatus.DISPUTED,
            yes_bid=Decimal("0"),
            yes_ask=Decimal("0"),
            no_bid=Decimal("0"),
            no_ask=Decimal("0"),
            last_price=Decimal("0"),
            volume=0,
            open_interest=0,
            result="yes",
        )
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 0

        pos = await vbook.get_position("sess-1", "MKT-1:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_scalar_without_settlement_data_skipped(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Scalar market without Settlement API data is NOT settled prematurely."""
        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.50", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "scalar")
        # Settlement API returns empty — payout not yet processed
        client.get_settlements.return_value = ([], None)
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 0

        # Position unchanged — can't determine scalar payout without settlement data
        pos = await vbook.get_position("sess-1", "MKT-1:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_both_sides_no_fee_deduction(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Settlement zeroes both YES and NO positions on same ticker without fee deduction.

        Fees are already tracked at the fill level — Kalshi's Settlement API fee_cost
        is a lifetime total, not a settlement-specific charge.
        """
        from printer.trading.prediction import Settlement

        await seed_position(tracking_store, "sess-1", "MKT-1:yes", "10", "0.60", "0")
        await seed_position(tracking_store, "sess-1", "MKT-1:no", "5", "0.40", "0")

        client = AsyncMock()
        client.get_market.return_value = _make_settled_market("MKT-1", "yes")
        client.get_settlements.return_value = (
            [
                Settlement(
                    ticker="MKT-1",
                    event_ticker="EVT-1",
                    market_result="yes",
                    value=100,
                    fee_cost=Decimal("0.20"),
                )
            ],
            None,
        )
        log = Mock()

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, "sess-1", log)
        assert settled == 2

        yes_qty, yes_realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:yes")
        assert yes_qty == Decimal("0")
        # P&L: 10 * (1.00 - 0.60) = 4.00 (no fee deduction — fees tracked on fills)
        assert yes_realized == Decimal("4")

        no_qty, no_realized = await closed_position_row(tracking_store, "sess-1", "MKT-1:no")
        assert no_qty == Decimal("0")
        # P&L: 5 * (0.00 - 0.40) = -2.00
        assert no_realized == Decimal("-2")


# ── Orphaned Order Recovery ───────────────────────────────────────────────


class TestNoSideFillsFromReads:
    """A NO order's later fills arrive via reads, which report YES-leg action/side."""

    @staticmethod
    def _sell_no_read(filled: str, yes_cost: str) -> ContractOrder:
        return ContractOrder.model_validate(
            {
                "order_id": "sell-no",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "outcome_side": "yes",
                "status": "resting",
                "fill_count_fp": filled,
                "taker_fill_cost_dollars": yes_cost,
            }
        )

    async def test_sell_no_filled_across_receipt_and_reads_books_no_prices(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Regression: a NO sale's order reads carry YES-dollar costs, which were
        booked as NO prices (20 @ 1.80, 30 @ 0.85 instead of 0.20 and 0.15)."""
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter
        from printer.core.ledger_check import verify_session_ledger

        sid = "sess-sell-no"
        await tracking_store.create_session(sid, "k", "noop", "noop", MarketType.PREDICTION)
        await vbook.record_order("buy", "c1", sid, "k", "T:no", OrderSide.BUY, Decimal("90"))
        await vbook.record_fill("buy", Decimal("90"), Decimal("0.4500"))
        await vbook.record_order("sell-no", "c2", sid, "k", "T:no", OrderSide.SELL, Decimal("90"))
        await vbook.record_fill("sell-no", Decimal("40"), Decimal("0.2500"))  # from the receipt

        for filled, yes_cost in (("60.00", "46.00"), ("90.00", "71.50")):
            read = self._sell_no_read(filled, yes_cost)
            await vbook.reconcile_pending_orders(
                AsyncMock(return_value=KalshiOrderAdapter(read, ContractSide.NO))
            )

        prices = [
            f.fill_price for f in await tracking_store.get_fill_events(sid, order_id="sell-no")
        ]
        assert sorted(round(p, 3) for p in prices) == [
            Decimal("0.150"),
            Decimal("0.200"),
            Decimal("0.250"),
        ]
        row = await tracking_store.get_session_order("sell-no")
        assert row is not None
        assert round(row.filled_avg_price or 0, 4) == Decimal("0.2056")
        assert await verify_session_ledger(tracking_store, sid) == []

    async def test_fractional_fills_from_reads_book_exact_counts(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Kalshi counts are fixed-point: each read's fractional increment is booked
        exactly, at the price its cumulative cost implies, through a cancel."""
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter
        from printer.core.ledger_check import verify_session_ledger

        sid = "sess-frac"
        await tracking_store.create_session(sid, "k", "noop", "noop", MarketType.PREDICTION)
        await vbook.record_order("frac", "c1", sid, "k", "T:no", OrderSide.BUY, Decimal("10"))
        await vbook.record_fill("frac", Decimal("2.37"), Decimal("0.80"))  # from the receipt

        for status, filled, no_cost in (("resting", "6.45", "5.16"), ("canceled", "7.91", "6.255")):
            read = ContractOrder.model_validate(
                {
                    "order_id": "frac",
                    "action": "sell",
                    "side": "yes",
                    "outcome_side": "no",
                    "status": status,
                    "fill_count_fp": filled,
                    "maker_fill_cost_dollars": no_cost,
                }
            )
            await vbook.reconcile_pending_orders(
                AsyncMock(return_value=KalshiOrderAdapter(read, ContractSide.NO))
            )

        fills = await tracking_store.get_fill_events(sid, order_id="frac")
        assert sorted((f.fill_qty, round(f.fill_price, 6)) for f in fills) == [
            (Decimal("1.46"), Decimal("0.750000")),
            (Decimal("2.37"), Decimal("0.800000")),
            (Decimal("4.08"), Decimal("0.800000")),
        ]
        pos = await vbook.get_position(sid, "T:no")
        assert pos is not None
        assert pos.qty == Decimal("7.91")
        assert abs(pos.qty * pos.avg_entry_price - Decimal("6.255")) < Decimal("0.00001")
        row = await tracking_store.get_session_order("frac")
        assert row is not None
        assert (row.status, row.filled_qty) == ("canceled", Decimal("7.91"))
        assert await verify_session_ledger(tracking_store, sid) == []

    async def test_buy_no_maker_fill_books_the_no_price(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A resting buy NO reads back as a YES-leg sell; its fill is per NO contract."""
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter

        sid = "sess-salmon"
        await tracking_store.create_session(sid, "k", "noop", "noop", MarketType.PREDICTION)
        await vbook.record_order("salmon", "c1", sid, "k", "T:no", OrderSide.BUY, Decimal("50"))
        read = ContractOrder.model_validate(
            {
                "order_id": "salmon",
                "action": "sell",
                "side": "yes",
                "outcome_side": "no",
                "status": "executed",
                "fill_count_fp": "50.00",
                "maker_fill_cost_dollars": "26.00",
            }
        )

        await vbook.reconcile_pending_orders(
            AsyncMock(return_value=KalshiOrderAdapter(read, ContractSide.NO))
        )

        pos = await vbook.get_position(sid, "T:no")
        assert pos is not None
        assert (pos.qty, pos.avg_entry_price) == (Decimal("50"), Decimal("0.52"))


class TestReconcileOrphanedKalshiOrders:
    async def test_recovers_matching_orders(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Orders with matching session prefix are recovered into the vbook."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractSide,
        )

        session_id = "abcdef1234567890"
        prefix = f"ptr-{session_id[:8]}-"

        orders = [
            ContractOrder(
                order_id="order-1",
                client_order_id=f"{prefix}buy-1",
                ticker="PRES-2024",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                status=ContractOrderStatus.EXECUTED,
                count=10,
                filled_count=10,
                taker_fill_cost=Decimal("6.00"),
                taker_fees=Decimal("0.10"),
                outcome_side=ContractSide.YES,
            ),
        ]

        recovered = await reconcile_orphaned_kalshi_orders(
            vbook, orders, session_id, "test-strategy"
        )
        assert recovered == 1

        # Order was tracked and fill recorded
        assert await vbook.is_session_order(session_id, "order-1")
        pos = await vbook.get_position(session_id, "PRES-2024:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_skips_non_matching_prefix(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Orders with a different session prefix are not recovered."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractSide,
        )

        orders = [
            ContractOrder(
                order_id="order-1",
                client_order_id="ptr-OTHER000-buy-1",
                ticker="PRES-2024",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                status=ContractOrderStatus.EXECUTED,
                count=5,
                filled_count=5,
                taker_fill_cost=Decimal("3.00"),
            ),
        ]

        recovered = await reconcile_orphaned_kalshi_orders(
            vbook, orders, "abcdef1234567890", "test-strategy"
        )
        assert recovered == 0

    async def test_fee_included_only_when_filled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Filled orders pass fees; unfilled orders pass None."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractSide,
        )

        session_id = "abcdef1234567890"
        prefix = f"ptr-{session_id[:8]}-"

        orders = [
            ContractOrder(
                order_id="order-unfilled",
                client_order_id=f"{prefix}buy-1",
                ticker="MKT-1",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                status=ContractOrderStatus.RESTING,
                count=5,
                filled_count=0,
                taker_fees=Decimal("0.05"),
                outcome_side=ContractSide.YES,
            ),
        ]

        recovered = await reconcile_orphaned_kalshi_orders(
            vbook, orders, session_id, "test-strategy"
        )
        assert recovered == 1

        # Unfilled order tracked but no position (no fill recorded)
        assert await vbook.is_session_order(session_id, "order-unfilled")
        pos = await vbook.get_position(session_id, "MKT-1:yes")
        # No fill means position stays at default (qty=0 or None)
        assert pos is None or pos.qty == Decimal("0")

    async def test_orphan_closing_a_held_no_books_as_a_no_sell(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A sell NO reads back as a YES-leg buy; while the session holds NO it
        closes that holding (the exchange nets), priced per NO contract."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders
        from printer.trading.prediction import ContractOrder

        session_id = "abcdef1234567890"
        await vbook.record_order(
            "open-no", "ptr-abcdef12-a", session_id, "s", "T:no", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("open-no", Decimal("10"), Decimal("0.40"))
        close = ContractOrder.model_validate(
            {
                "order_id": "close-no",
                "client_order_id": "ptr-abcdef12-b",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "outcome_side": "yes",
                "status": "executed",
                "initial_count_fp": "10.00",
                "fill_count_fp": "10.00",
                "taker_fill_cost_dollars": "3.00",
            }
        )

        assert await reconcile_orphaned_kalshi_orders(vbook, [close], session_id, "s") == 1

        row = await tracking_store.get_session_order("close-no")
        assert row is not None
        assert (row.symbol, row.side) == ("T:no", OrderSide.SELL)
        assert row.filled_avg_price == Decimal("0.70")
        assert await vbook.get_position(session_id, "T:no") is None
        assert await vbook.get_position(session_id, "T:yes") is None

    async def test_orphan_with_nothing_held_opens_the_acquired_contract(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders
        from printer.trading.prediction import ContractOrder

        session_id = "abcdef1234567890"
        buy_no = ContractOrder.model_validate(
            {
                "order_id": "buy-no",
                "client_order_id": "ptr-abcdef12-c",
                "ticker": "T",
                "action": "sell",
                "side": "yes",
                "outcome_side": "no",
                "status": "executed",
                "initial_count_fp": "5.00",
                "fill_count_fp": "5.00",
                "taker_fill_cost_dollars": "2.60",
            }
        )

        assert await reconcile_orphaned_kalshi_orders(vbook, [buy_no], session_id, "s") == 1

        pos = await vbook.get_position(session_id, "T:no")
        assert pos is not None
        assert (pos.qty, pos.avg_entry_price) == (Decimal("5"), Decimal("0.52"))

    @pytest.mark.parametrize(
        ("action", "outcome_side", "reserved"),
        [("buy", ContractSide.YES, Decimal("4.00")), ("sell", ContractSide.NO, Decimal("6.00"))],
    )
    async def test_adopted_resting_buy_keeps_its_limit_and_reserves(
        self,
        vbook: VirtualBook,
        tracking_store: TrackingStore,
        action: str,
        outcome_side: ContractSide,
        reserved: Decimal,
    ) -> None:
        """An adopted order stores its YES-equivalent limit, as a placed one does,
        so a resting buy of either contract reserves its cost while it works."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders

        session_id = "abcdef1234567890"
        resting = ContractOrder.model_validate(
            {
                "order_id": "rest-1",
                "client_order_id": "ptr-abcdef12-d",
                "ticker": "T",
                "action": action,
                "side": "yes",
                "outcome_side": outcome_side.value,
                "type": "limit",
                "status": "resting",
                "yes_price_dollars": "0.4000",
                "no_price_dollars": "0.6000",
                "initial_count_fp": "10.00",
                "remaining_count_fp": "10.00",
                "fill_count_fp": "0.00",
            }
        )

        assert await reconcile_orphaned_kalshi_orders(vbook, [resting], session_id, "s") == 1

        symbol = f"T:{outcome_side.value}"
        row = await tracking_store.get_session_order("rest-1")
        assert row is not None
        assert (row.symbol, row.side) == (symbol, OrderSide.BUY)
        assert (row.order_type, row.limit_price) == ("limit", Decimal("0.40"))
        assert await tracking_store.get_pending_buy_notional_by_symbol(session_id) == {
            symbol: reserved
        }

    async def test_empty_orders_returns_zero(self, vbook: VirtualBook) -> None:
        """Empty order list returns 0."""
        from printer.brokers.kalshi.reconcile import reconcile_orphaned_kalshi_orders

        recovered = await reconcile_orphaned_kalshi_orders(vbook, [], "sess-1", "test-strategy")
        assert recovered == 0


# ── Position Drift Detection ─────────────────────────────────────────────


@pytest.mark.usefixtures("drift_clock")
class TestReconcileKalshiPositionDrift:
    async def test_no_drift_when_positions_match(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """No drift logged when broker and virtual positions match."""
        from printer.brokers.kalshi.reconcile import reconcile_kalshi_position_drift
        from printer.trading.prediction import ContractPosition

        await tracking_store.create_session(
            "sess-1", "strat1", "noop", "noop", market=MarketType.PREDICTION
        )
        await seed_position(tracking_store, "sess-1", "PRES:yes", "10", "0.60", "0")

        client = AsyncMock()
        client.get_positions.return_value = [
            ContractPosition(ticker="PRES", yes_count=10, no_count=0),
        ]
        manager = MagicMock(spec=AlertManager)

        for _ in range(2):
            await reconcile_kalshi_position_drift(client, vbook, alert_manager=manager)
        manager.send_nowait.assert_not_called()

    async def test_detects_broker_only_drift(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Broker-only drift is tracked and alerts once persistent (2 passes)."""
        from printer.brokers.kalshi.broker import KalshiBroker
        from printer.brokers.kalshi.reconcile import reconcile_kalshi_position_drift
        from printer.trading.prediction import ContractPosition

        client = AsyncMock(simulated=KalshiBroker.simulated)
        client.get_positions.return_value = [
            ContractPosition(ticker="ORPHAN", yes_count=5, no_count=0),
        ]
        manager = MagicMock(spec=AlertManager)

        await reconcile_kalshi_position_drift(client, vbook, alert_manager=manager)
        assert manager.send_nowait.call_count == 0  # first sighting — not yet persistent
        await reconcile_kalshi_position_drift(client, vbook, alert_manager=manager)
        assert manager.send_nowait.call_count == 1
        call = manager.send_nowait.call_args
        assert call.args[0] == AlertEvent.POSITION_DRIFT_DETECTED
        assert "ORPHAN" in call.args[2]
        assert "Held by: no session" in call.args[2]
        assert call.args[2].endswith("Otherwise, correct the account at the broker.")

    async def test_drift_alert_names_the_sessions_holding_the_symbol(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        from printer.brokers.kalshi.reconcile import reconcile_kalshi_position_drift
        from printer.trading.prediction import ContractPosition

        await tracking_store.create_session(
            "sess-held",
            "example-prediction-trader",
            "claude_agent_sdk",
            "opus",
            MarketType.PREDICTION,
        )
        await seed_position(tracking_store, "sess-held", "HELD:no", "161", "0.84", "0")
        client = AsyncMock()
        client.get_positions.return_value = [
            ContractPosition(ticker="HELD", yes_count=Decimal("0"), no_count=Decimal("163.50")),
        ]
        manager = MagicMock(spec=AlertManager)

        for _ in range(2):
            await reconcile_kalshi_position_drift(client, vbook, alert_manager=manager)

        body = manager.send_nowait.call_args.args[2]
        assert "Held by: example-prediction-trader sess-held (161)" in body

    async def test_api_failure_fails_the_pass(self, vbook: VirtualBook) -> None:
        """A failed position fetch raises, so the pass counts the broker failed."""
        from printer.brokers.kalshi.reconcile import reconcile_kalshi_position_drift

        client = AsyncMock()
        client.get_positions.side_effect = ConnectionError("network down")

        with pytest.raises(ConnectionError, match="network down"):
            await reconcile_kalshi_position_drift(client, vbook)

    async def test_persistent_drift_never_trades(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Persistent unclaimed drift is left to the operator: nothing submitted or canceled."""
        from printer.brokers.kalshi.reconcile import reconcile_kalshi_position_drift
        from printer.trading.prediction import ContractPosition

        client = AsyncMock()
        client.get_positions.return_value = [
            ContractPosition(ticker="DRIFT", yes_count=5, no_count=0),
        ]
        for _ in range(2):
            await reconcile_kalshi_position_drift(client, vbook)

        client.submit_order.assert_not_called()
        client.cancel_order.assert_not_called()
