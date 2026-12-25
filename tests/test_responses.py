"""Tests for MCP response model factories."""

from datetime import UTC, datetime
from decimal import Decimal

from printer.mcp.responses import CycleOrderSummary, FillEventSummary, OrderSummary
from printer.tracking.models import FillEvent, OrderLog
from printer.trading.models import OrderSide


class TestFillEventSummary:
    def test_from_fill_basic(self) -> None:
        fill = FillEvent(
            id="fe-1",
            session_id="sess-1",
            order_id="ord-1",
            symbol="AAPL",
            side="buy",
            fill_qty=Decimal("5"),
            fill_price=Decimal("150.25"),
            total_filled_qty=Decimal("10"),
            total_qty=Decimal("20"),
            order_type="limit",
            limit_price=Decimal("151.00"),
            timestamp=datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC),
        )
        summary = FillEventSummary.from_fill(fill)

        assert summary.order_id == "ord-1"
        assert summary.symbol == "AAPL"
        assert summary.side == "buy"
        assert summary.fill_qty == Decimal("5")
        assert summary.fill_price == Decimal("150.25")
        assert summary.total_filled_qty == Decimal("10")
        assert summary.total_qty == Decimal("20")
        assert summary.order_type == "limit"
        assert summary.limit_price == Decimal("151.00")
        assert summary.timestamp == "2026-03-01T12:00:00+00:00"

        # JSON wire shape: Decimals serialize to the same plain strings as before.
        wire = summary.model_dump(mode="json")
        assert wire["fill_qty"] == "5"
        assert wire["fill_price"] == "150.25"
        assert wire["total_filled_qty"] == "10"
        assert wire["total_qty"] == "20"
        assert wire["limit_price"] == "151"

    def test_from_fill_none_limit_price(self) -> None:
        fill = FillEvent(
            id="fe-2",
            session_id="sess-1",
            order_id="ord-2",
            symbol="MSFT",
            side="sell",
            fill_qty=Decimal("10"),
            fill_price=Decimal("300"),
            total_filled_qty=Decimal("10"),
            total_qty=Decimal("10"),
            order_type="market",
            limit_price=None,
            timestamp=datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC),
        )
        summary = FillEventSummary.from_fill(fill)
        assert summary.limit_price is None
        assert summary.order_type == "market"


class TestOrderSummary:
    def test_from_order_basic(self) -> None:
        order = OrderLog(
            order_id="ord-1",
            client_order_id="ptr-sess1-ord1",
            session_id="sess-1",
            strategy_name="test-strat",
            cycle_id="cyc-1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150.50"),
            status="filled",
            created_at=datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC),
            updated_at=datetime(2026, 3, 1, 12, 1, 0, tzinfo=UTC),
            total_fees=Decimal("0.50"),
            parent_order_id="parent-1",
            order_class="bracket",
            order_type="limit",
            limit_price=Decimal("148.00"),
            stop_price=Decimal("140.00"),
            trail_percent=Decimal("2.5"),
            time_in_force="gtc",
            expires_at=datetime(2026, 11, 6, 21, 0, 0, tzinfo=UTC),
            extended_hours=False,
        )
        summary = OrderSummary.from_order(order, order.order_class)

        assert summary.order_id == "ord-1"
        assert summary.client_order_id == "ptr-sess1-ord1"
        assert summary.symbol == "AAPL"
        assert summary.side == "buy"
        assert summary.order_type == "limit"
        assert summary.limit_price == Decimal("148.00")
        assert summary.stop_price == Decimal("140.00")
        assert summary.trail_percent == Decimal("2.5")
        assert summary.qty == Decimal("10")
        assert summary.filled_qty == Decimal("10")
        assert summary.filled_avg_price == Decimal("150.50")
        assert summary.status == "filled"
        assert summary.total_fees == Decimal("0.50")
        assert summary.parent_order_id == "parent-1"
        assert summary.order_class == "bracket"
        assert summary.time_in_force == "gtc"
        assert summary.expires_at == "2026-11-06T21:00:00+00:00"
        assert summary.extended_hours is False
        assert "2026-03-01" in summary.created_at
        assert "2026-03-01" in summary.updated_at

        # JSON wire shape: Decimals serialize to the same plain strings as before.
        wire = summary.model_dump(mode="json")
        assert wire["qty"] == "10"
        assert wire["filled_qty"] == "10"
        assert wire["filled_avg_price"] == "150.5"
        assert wire["total_fees"] == "0.5"

    def test_from_order_unfilled_defaults(self) -> None:
        """An unfilled order: zero filled/fees, None avg price and optional fields."""
        order = OrderLog(
            order_id="ord-2",
            client_order_id="ptr-sess1-ord2",
            session_id="sess-1",
            strategy_name="test-strat",
            symbol="MSFT",
            side=OrderSide.SELL,
            qty=Decimal("5"),
            filled_avg_price=None,
            status="submitted",
            created_at=datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC),
            updated_at=None,
        )
        summary = OrderSummary.from_order(order, order.order_class)

        assert summary.filled_qty == Decimal("0")
        assert summary.filled_avg_price is None
        assert summary.total_fees == Decimal("0")
        assert summary.time_in_force is None
        assert summary.expires_at is None
        assert summary.extended_hours is None
        assert summary.order_type == "market"
        assert summary.limit_price is None
        assert summary.stop_price is None
        assert summary.trail_percent is None
        # updated_at falls back to created_at when None
        assert summary.updated_at == summary.created_at

        # JSON wire shape: defaults still serialize as "0"; None stays None.
        wire = summary.model_dump(mode="json")
        assert wire["filled_qty"] == "0"
        assert wire["total_fees"] == "0"
        assert wire["filled_avg_price"] is None


_OPTION = "SPY250127C00608000"


class TestOptionPricesPerShare:
    """Option prices are stored per contract (x100); agent-facing orders and fills read
    per share — the unit orders are placed in. Other markets pass through unchanged."""

    def test_order_summary(self) -> None:
        order = OrderLog(
            order_id="o1",
            symbol=_OPTION,
            side=OrderSide.BUY,
            qty=Decimal("2"),
            filled_qty=Decimal("2"),
            order_type="stop_limit",
            limit_price=Decimal("150"),
            stop_price=Decimal("120"),
            filled_avg_price=Decimal("145"),
            total_fees=Decimal("0.20"),
            status="filled",
        )
        wire = OrderSummary.from_order(order, order.order_class).model_dump(mode="json")
        assert (wire["limit_price"], wire["stop_price"]) == ("1.5", "1.2")
        assert wire["filled_avg_price"] == "1.45"
        assert (wire["qty"], wire["total_fees"]) == ("2", "0.2")
        cycle = CycleOrderSummary.from_order(order).model_dump(mode="json")
        assert (cycle["limit_price"], cycle["filled_avg_price"]) == ("1.5", "1.45")
        assert (cycle["qty"], cycle["filled_qty"]) == ("2", "2")

    def test_prediction_order_unchanged(self) -> None:
        """A NO book's limit stays in YES terms and its fill per contract of its own side."""
        order = OrderLog(
            order_id="o1",
            symbol="KXBTC-26MAR:no",
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("0.25"),
            filled_avg_price=Decimal("0.75"),
            status="filled",
        )
        summary = OrderSummary.from_order(order, order.order_class)
        assert (summary.limit_price, summary.filled_avg_price) == (Decimal("0.25"), Decimal("0.75"))

    def test_fill_summary(self) -> None:
        fill = FillEvent(
            id="fe-1",
            session_id="sess-1",
            order_id="o1",
            symbol=_OPTION,
            side="buy",
            fill_qty=Decimal("2"),
            fill_price=Decimal("145"),
            total_filled_qty=Decimal("2"),
            total_qty=Decimal("2"),
            order_type="limit",
            limit_price=Decimal("150"),
        )
        summary = FillEventSummary.from_fill(fill)
        assert (summary.fill_price, summary.limit_price) == (Decimal("1.45"), Decimal("1.5"))
