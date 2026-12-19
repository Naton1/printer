"""Kalshi settlement reconciliation edge-case tests.

Tests the settlement flow in prediction/reconcile.py when API calls fail,
verifying binary fallback and scalar skip behavior.
"""

from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
import structlog

from printer.brokers.kalshi.reconcile import reconcile_kalshi_settlements
from printer.core.virtual_book import VirtualBook
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide, Position
from printer.trading.prediction import (
    ContractSide,
    Market,
    MarketResult,
    MarketStatus,
    vbook_symbol,
)
from tests.helpers import wire_batch_markets


def _make_position(
    ticker: str,
    side: ContractSide,
    qty: int = 10,
    avg_entry: str = "0.50",
) -> Position:
    symbol = vbook_symbol(ticker, side)
    return Position(
        symbol=symbol,
        qty=Decimal(qty),
        side=OrderSide.BUY,
        avg_entry_price=Decimal(avg_entry),
        cost_basis=Decimal(avg_entry) * qty,
        realized_pnl=Decimal("0"),
    )


class TestSettlementMarketFetchFailure:
    async def test_settlement_skips_when_market_fetch_fails(
        self, tracking_store: TrackingStore
    ) -> None:
        """get_market() raises → position not settled, warning logged."""
        vbook = VirtualBook(tracking_store)
        session_id = "sess-settle-fail"
        log = structlog.get_logger()
        client = AsyncMock()

        pos = _make_position("KXTEST", ContractSide.YES)

        # VirtualBook has an open position
        vbook.get_positions = AsyncMock(return_value=[pos])  # type: ignore[method-assign]

        # get_market raises for this ticker
        client.get_market.side_effect = ConnectionError("API down")

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, session_id, log)

        assert settled == 0
        client.get_market.assert_called_once_with("KXTEST")


class TestSettlementFetchFailureFallback:
    async def test_binary_market_settles_without_settlement_api(
        self, tracking_store: TrackingStore
    ) -> None:
        """get_settlements() raises for binary YES market → falls back to $1/$0."""
        vbook = VirtualBook(tracking_store)
        session_id = "sess-binary-fallback"
        log = structlog.get_logger()
        client = AsyncMock()

        pos = _make_position("KXELECTION", ContractSide.YES)
        vbook.get_positions = AsyncMock(return_value=[pos])  # type: ignore[method-assign]

        # Market is finalized with result=YES
        client.get_market.return_value = Market(
            ticker="KXELECTION",
            event_ticker="KXELECTION-EVENT",
            title="Test",
            status=MarketStatus.FINALIZED,
            result=MarketResult.YES,
        )
        # Settlement API fails
        client.get_settlements.side_effect = ConnectionError("settlement API down")

        # Mock record_settlement to verify it's called with the binary fallback price
        vbook.record_settlement = AsyncMock(return_value=True)  # type: ignore[method-assign]

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, session_id, log)

        assert settled == 1
        vbook.record_settlement.assert_called_once()
        call_args = vbook.record_settlement.call_args
        assert call_args[0][2] == Decimal("1")  # YES holder gets $1 on YES result

    async def test_scalar_market_skipped_without_settlement_api(
        self, tracking_store: TrackingStore
    ) -> None:
        """get_settlements() raises for scalar market → position skipped (no binary fallback)."""
        vbook = VirtualBook(tracking_store)
        session_id = "sess-scalar-skip"
        log = structlog.get_logger()
        client = AsyncMock()

        pos = _make_position("KXCPI", ContractSide.YES)
        vbook.get_positions = AsyncMock(return_value=[pos])  # type: ignore[method-assign]

        # Market is finalized with a scalar result (not YES/NO/VOID)
        client.get_market.return_value = Market(
            ticker="KXCPI",
            event_ticker="KXCPI-EVENT",
            title="CPI Forecast",
            status=MarketStatus.FINALIZED,
            result="scalar",  # non-binary
        )
        # Settlement API fails
        client.get_settlements.side_effect = ConnectionError("settlement API down")

        vbook.record_settlement = AsyncMock(return_value=True)  # type: ignore[method-assign]

        wire_batch_markets(client)
        settled = await reconcile_kalshi_settlements(client, vbook, session_id, log)

        assert settled == 0
        vbook.record_settlement.assert_not_called()


class TestReconcileKalshiPhaseGating:
    """Full-pass drift must run without sessions, and never after a failed phase 1."""

    async def test_full_pass_without_sessions_detects_drift(
        self, tracking_store: TrackingStore
    ) -> None:
        """Drift on an otherwise idle broker is detected, from positions alone."""
        from printer.brokers.kalshi.reconcile import reconcile_kalshi
        from printer.trading.prediction import ContractPosition
        from tests.helpers import make_settings

        vbook = VirtualBook(tracking_store)
        broker = AsyncMock()
        broker.get_positions.return_value = [ContractPosition(ticker="KXTEST", yes_count=5)]
        await reconcile_kalshi(
            vbook=vbook,
            broker=broker,
            sessions={},
            settings=make_settings(),
            log=structlog.get_logger(),
            full=True,
        )
        broker.get_positions.assert_awaited_once()
        broker.get_orders.assert_not_awaited()
        broker.cancel_order.assert_not_awaited()

    async def test_position_fetch_error_fails_the_pass(self, tracking_store: TrackingStore) -> None:
        """A transport error httpx raises past its retries fails the broker's pass."""
        import httpx

        from printer.brokers.kalshi.reconcile import reconcile_kalshi
        from tests.helpers import make_settings

        broker = AsyncMock()
        broker.get_positions.side_effect = httpx.ConnectTimeout("timed out")
        with pytest.raises(httpx.ConnectTimeout):
            await reconcile_kalshi(
                vbook=VirtualBook(tracking_store),
                broker=broker,
                sessions={},
                settings=make_settings(),
                log=structlog.get_logger(),
                full=True,
            )

    async def test_failed_batch_fetch_fails_the_pass_before_drift(
        self, tracking_store: TrackingStore
    ) -> None:
        """A failed batch fails the pass; drift never runs on the stale book, where
        unbooked fills would read as drift."""
        from printer.brokers.kalshi.reconcile import reconcile_kalshi
        from printer.tracking.models import Session
        from tests.helpers import make_settings

        vbook = VirtualBook(tracking_store)
        broker = AsyncMock()
        broker.get_orders.side_effect = ConnectionError("API down")
        session = Session(
            id="ks1", strategy_name="test-strategy", harness="noop", model="m", market="prediction"
        )
        with pytest.raises(ConnectionError):
            await reconcile_kalshi(
                vbook=vbook,
                broker=broker,
                sessions={"ks1": session},
                settings=make_settings(),
                log=structlog.get_logger(),
                full=True,
            )
        broker.get_positions.assert_not_awaited()
