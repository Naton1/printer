"""Fill messages: what they say, when they batch, and that nothing sends with the setting off."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import structlog

from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees
from printer.core import fill_alerts
from printer.core.fill_alerts import FillAlerts, format_fills
from printer.core.manager import StrategyManager
from printer.core.virtual_book import BookedFill, BrokerOrderInfo, VirtualBook
from printer.support.types import KalshiVenue
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderSide, OrderStatus, OrderType, TimeInForce
from tests.helpers import capturing_alerts, make_settings

_HOOK = "https://alerts.example.com/hook"


def _fill(
    symbol: str = "AAPL",
    qty: str = "10",
    price: str = "201.34",
    *,
    side: OrderSide = OrderSide.BUY,
    order_id: str | None = None,
    strategy: str = "strategy-a",
    session_id: str = "s1",
    spread: str | None = None,
) -> BookedFill:
    return BookedFill(
        session_id=session_id,
        strategy=strategy,
        order_id=order_id or f"o-{symbol}-{qty}",
        symbol=symbol,
        side=side,
        qty=Decimal(qty),
        price=Decimal(price),
        spread_group_id=spread,
    )


class TestMessageText:
    def test_a_stock_fill(self) -> None:
        assert format_fills([_fill()]) == (
            "Fill",
            "strategy-a bought 10 AAPL at $201.34 ($2,013.40)",
        )

    def test_one_orders_pieces_read_as_one_line_at_their_average(self) -> None:
        pieces = [
            _fill(qty="4", price="200", order_id="o1"),
            _fill(qty="6", price="201", order_id="o1"),
        ]
        assert format_fills(pieces) == (
            "Fill",
            "strategy-a bought 10 AAPL at $200.60 ($2,006.00)",
        )

    def test_prediction_contracts_name_their_side(self) -> None:
        _, body = format_fills(
            [
                _fill("KXFED-25DEC-T4.00:yes", "10", "0.45"),
                _fill("KXFED-25DEC-T4.00:no", "1", "0.56", side=OrderSide.SELL),
            ]
        )
        assert body.splitlines() == [
            "strategy-a bought 10 YES contracts on KXFED-25DEC-T4.00 at $0.45 ($4.50)",
            "strategy-a sold 1 NO contract on KXFED-25DEC-T4.00 at $0.56 ($0.56)",
        ]

    def test_an_option_reads_per_share_with_the_contracts_value(self) -> None:
        _, body = format_fills([_fill("AAPL250117C00200000", "2", "340")])
        assert body == (
            "strategy-a bought 2 AAPL 2025-01-17 $200 call contracts at $3.40 ($680.00)"
        )

    def test_a_spreads_legs_sit_under_its_net(self) -> None:
        legs = [
            _fill("AAPL250117C00200000", "2", "340", spread="g1"),
            _fill("AAPL250117C00210000", "2", "120", side=OrderSide.SELL, spread="g1"),
        ]
        assert format_fills(legs) == (
            "2 fills",
            (
                "strategy-a traded a 2-leg AAPL spread for a net $440.00 debit:\n"
                "  bought 2 AAPL 2025-01-17 $200 call contracts at $3.40 ($680.00)\n"
                "  sold 2 AAPL 2025-01-17 $210 call contracts at $1.20 ($240.00)"
            ),
        )

    def test_a_spread_with_no_net_premium_says_neither_debit_nor_credit(self) -> None:
        legs = [
            _fill("AAPL250117C00200000", "1", "150", spread="g1"),
            _fill("AAPL250117P00200000", "1", "150", side=OrderSide.SELL, spread="g1"),
        ]
        _, body = format_fills(legs)
        assert body.splitlines()[0] == "strategy-a traded a 2-leg AAPL spread for a net $0.00:"

    def test_a_lone_leg_reads_as_its_own_fill(self) -> None:
        _, body = format_fills([_fill("AAPL250117P00190000", "1", "95.5", spread="g1")])
        assert body == "strategy-a bought 1 AAPL 2025-01-17 $190 put contract at $0.96 ($95.50)"

    @pytest.mark.parametrize(
        ("symbol", "price", "shown"),
        [
            ("BTC/USD", "64250.5", "$64,250.50"),
            ("DOGE/USD", "0.123456", "$0.1235"),
            ("SNDL", "0.4523", "$0.45"),
            ("KXFED-25DEC-T4.00:yes", "0.845", "$0.845"),
        ],
    )
    def test_prices_read_as_the_agent_reads_them(self, symbol: str, price: str, shown: str) -> None:
        _, body = format_fills([_fill(symbol, "100", price)])
        assert f" at {shown} (" in body

    @pytest.mark.parametrize(
        ("symbol", "qty", "price", "shown"),
        [
            ("PEPE/USD", "50000000", "0.00001024", "$0.00001024 ($512.00)"),
            ("SNDL", "10000", "0.0042", "$0.004200 ($42.00)"),
        ],
    )
    def test_a_price_under_a_cent_keeps_its_digits(
        self, symbol: str, qty: str, price: str, shown: str
    ) -> None:
        _, body = format_fills([_fill(symbol, qty, price)])
        assert body == f"strategy-a bought {qty} {symbol} at {shown}"

    def test_a_burst_is_capped_and_counted(self) -> None:
        burst = [_fill(f"S{i}", side=OrderSide.SELL, strategy="liquidated") for i in range(20)]
        title, body = format_fills(burst)
        lines = body.splitlines()
        assert title == "20 fills"
        assert len(lines) == 16
        assert lines[0] == "liquidated sold 10 S0 at $201.34 ($2,013.40)"
        assert lines[-1] == "and 5 more: see the dashboard"


async def _order(vbook: VirtualBook, order_id: str, symbol: str = "AAPL", **kw: object) -> None:
    await vbook.record_order(
        order_id,
        f"ptr-s1-{order_id}",
        "sess-1",
        "strategy-a",
        symbol,
        OrderSide.BUY,
        Decimal("10"),
        **kw,  # type: ignore[arg-type]
    )


class TestBatching:
    async def test_simulated_fill_alert_says_so(self) -> None:
        """Kalshi's alone: Alpaca paper fills are the broker's own."""
        fills = [_fill("KXEXAMPLE-A:no", "4", "0.35"), _fill()]
        alerts, sent = capturing_alerts(_HOOK)
        notifier = FillAlerts(alerts, KalshiVenue.SIMULATED)
        for fill in fills:
            notifier.add(fill)
        notifier.flush()
        await alerts.close()
        marked = "strategy-a bought 4 NO contracts on KXEXAMPLE-A at $0.35 ($1.40)"
        assert f"{marked} (simulated)" in sent[0].content.decode()
        assert sent[0].content.decode().count("(simulated)") == 1
        assert "(simulated)" not in format_fills(fills)[1]

    async def test_a_burst_sends_one_message(self, tracking_store: TrackingStore) -> None:
        alerts, sent = capturing_alerts(_HOOK, dashboard_url="https://printer.example.com")
        notifier = FillAlerts(alerts, KalshiVenue.DEMO)
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(notifier.add)
        for i in range(3):
            await _order(vbook, f"o{i}", f"S{i}")
            await vbook.record_fill(f"o{i}", Decimal("10"), Decimal("5"))
        notifier.flush()
        await alerts.close()
        assert len(sent) == 1
        text = json.loads(sent[0].content)["text"]
        assert text == (
            "*3 fills*\n"
            "strategy-a bought 10 S0 at $5.00 ($50.00)\n"
            "strategy-a bought 10 S1 at $5.00 ($50.00)\n"
            "strategy-a bought 10 S2 at $5.00 ($50.00)\n\n"
            "Open: <https://printer.example.com/sessions/sess-1#tab-fills>"
        )

    async def test_the_window_sends_by_itself(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(fill_alerts, "_BATCH_SECONDS", 0.01)
        alerts, sent = capturing_alerts(_HOOK, dashboard_url="https://printer.example.com")
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(FillAlerts(alerts, KalshiVenue.DEMO).add)
        await _order(vbook, "o1")
        await vbook.record_fill("o1", Decimal("4"), Decimal("200"))
        # Timers run in deadline order, so the window's has fired by the time this wakes.
        await asyncio.sleep(0.05)
        await alerts.close()
        assert len(sent) == 1

    async def test_sessions_in_one_message_link_to_activity(self) -> None:
        alerts, sent = capturing_alerts(_HOOK, dashboard_url="https://printer.example.com")
        notifier = FillAlerts(alerts, KalshiVenue.DEMO)
        notifier.add(_fill(session_id="a"))
        notifier.add(_fill("MSFT", session_id="b", strategy="swing"))
        notifier.flush()
        await alerts.close()
        assert json.loads(sent[0].content)["text"].endswith(
            "Open: <https://printer.example.com/activity#tab-fills>"
        )

    async def test_fills_are_never_held_by_a_cooldown(self) -> None:
        alerts, sent = capturing_alerts(_HOOK, dashboard_url="https://printer.example.com")
        notifier = FillAlerts(alerts, KalshiVenue.DEMO)
        for symbol in ("AAPL", "MSFT"):
            notifier.add(_fill(symbol))
            notifier.flush()
        await alerts.close()
        assert len(sent) == 2


class TestOnePerFill:
    """The book's single booking point hands each fill over once."""

    async def test_rebooking_the_same_report_sends_nothing_more(
        self, tracking_store: TrackingStore
    ) -> None:
        seen: list[BookedFill] = []
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(seen.append)
        await _order(vbook, "o1")
        await vbook.record_fill("o1", Decimal("4"), Decimal("200"))
        await vbook.record_fill("o1", Decimal("4"), Decimal("200"))
        await vbook.record_fill("o1", Decimal("10"), Decimal("200.6"))
        assert [(f.qty, f.price) for f in seen] == [
            (Decimal("4"), Decimal("200")),
            (Decimal("6"), Decimal("201.00000000")),
        ]

    async def test_an_option_hands_over_its_contract_price(
        self, tracking_store: TrackingStore
    ) -> None:
        seen: list[BookedFill] = []
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(seen.append)
        await _order(vbook, "o1", "AAPL250117C00200000")
        await vbook.record_fill("o1", Decimal("2"), Decimal("3.40"))
        assert seen[0].price == Decimal("340.00")

    async def test_a_failing_listener_leaves_the_fill_booked(
        self, tracking_store: TrackingStore
    ) -> None:
        def broken(fill: BookedFill) -> None:
            raise RuntimeError("listener bug")

        vbook = VirtualBook(tracking_store)
        vbook.on_fill(broken)
        await _order(vbook, "o1")
        with structlog.testing.capture_logs() as logs:
            await vbook.record_fill("o1", Decimal("10"), Decimal("200"))
        position = await vbook.get_position("sess-1", "AAPL")
        assert position is not None and position.qty == Decimal("10")
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["fill_listener_failed"]

    async def test_a_fill_reconciled_late_reads_like_any_other(
        self, tracking_store: TrackingStore
    ) -> None:
        """A fill booked hours after the broker filled it reads like any other."""
        alerts, sent = capturing_alerts(_HOOK)
        notifier = FillAlerts(alerts, KalshiVenue.DEMO)
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(notifier.add)
        await _order(vbook, "o1")
        broker_order = Order(
            id="o1",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("200"),
            filled_at=datetime.now(UTC) - timedelta(hours=3),
        )
        get_order = AsyncMock(return_value=_AlpacaOrderWithFees(broker_order))
        await vbook.reconcile_pending_orders(get_order)
        await vbook.reconcile_pending_orders(get_order)
        notifier.flush()
        await alerts.close()
        assert [json.loads(r.content)["text"] for r in sent] == [
            "*Fill*\nstrategy-a bought 10 AAPL at $200.00 ($2,000.00)"
        ]

    async def test_a_recovered_orphan_is_handed_over_once(
        self, tracking_store: TrackingStore
    ) -> None:
        seen: list[BookedFill] = []
        vbook = VirtualBook(tracking_store)
        vbook.on_fill(seen.append)
        orphan = BrokerOrderInfo(
            order_id="b1",
            client_order_id="ptr-sess-1-x",
            symbol="AAPL",
            side=OrderSide.SELL,
            qty=Decimal("3"),
            filled_qty=Decimal("3"),
            filled_avg_price=Decimal("199"),
            status="filled",
        )
        for _ in range(2):
            await vbook.reconcile_orphaned_orders("sess-1", "strategy-a", [orphan])
        assert [(f.order_id, f.side, f.qty) for f in seen] == [("b1", OrderSide.SELL, Decimal("3"))]


class TestTheSetting:
    """ALERT_ON_FILLS off (the default) sends what it sent before: nothing for a fill."""

    @pytest.mark.parametrize(
        ("setting", "messages"),
        [({}, 0), ({"alert_on_fills": False}, 0), ({"alert_on_fills": True}, 1)],
    )
    async def test_a_booked_fill_sends_only_with_the_setting_on(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        setting: dict[str, bool],
        messages: int,
    ) -> None:
        monkeypatch.setattr(fill_alerts, "_BATCH_SECONDS", 0.01)
        settings = make_settings(alert_webhook_url=_HOOK, **setting)
        manager = StrategyManager(settings, credentials={}, refused_keys={}, clear_refs_fd=None)
        manager.set_store(tracking_store)
        vbook = tracking_store.virtual_book
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as post:
            await _order(vbook, "o1")
            await vbook.record_fill("o1", Decimal("10"), Decimal("200"))
            await asyncio.sleep(0.05)
            await manager.alert_manager.close()
        assert post.call_count == messages

    @pytest.mark.parametrize(
        ("venue", "marked"),
        [
            ({"kalshi_paper_venue": "simulated"}, True),
            ({"kalshi_paper_venue": "demo"}, False),
            ({"kalshi_paper_venue": "simulated", "trading_mode": "live"}, False),
        ],
        ids=["simulated", "demo", "live, whatever the paper venue"],
    )
    async def test_only_the_simulated_venues_fills_are_marked(
        self, tracking_store: TrackingStore, venue: dict[str, str], marked: bool
    ) -> None:
        """A real fill called simulated would be worse than the reverse."""
        settings = make_settings(alert_webhook_url=_HOOK, alert_on_fills=True, **venue)
        manager = StrategyManager(settings, credentials={}, refused_keys={}, clear_refs_fd=None)
        manager.set_store(tracking_store)
        vbook = tracking_store.virtual_book
        assert manager._fill_alerts is not None
        with patch.object(manager.alert_manager, "send_nowait") as send:
            await _order(vbook, "o1", "KXEXAMPLE-A:no")
            await vbook.record_fill("o1", Decimal("10"), Decimal("0.35"))
            manager._fill_alerts.flush()
        [(_, _, body)] = [call.args for call in send.call_args_list]
        assert body == "strategy-a bought 10 NO contracts on KXEXAMPLE-A at $0.35 ($3.50)" + (
            " (simulated)" if marked else ""
        )

    async def test_the_setting_without_a_webhook_says_so_once(self) -> None:
        with structlog.testing.capture_logs() as logs:
            StrategyManager(
                make_settings(alert_on_fills=True),
                credentials={},
                refused_keys={},
                clear_refs_fd=None,
            )
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == [
            "alert_on_fills_without_webhook"
        ]
