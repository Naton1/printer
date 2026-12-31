"""One session's P&L, read by its agent and by its operator: the same figure, counted
from zero at the session's birth, whenever its first snapshot came."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from printer.core.cycle_inputs import build_performance_context
from printer.mcp.state import StockServerState
from printer.mcp.tools.history import get_session_metrics
from printer.support.types import MarketType
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide
from tests.conftest import dashboard_client
from tests.helpers import (
    make_base_state_kwargs,
    make_ctx,
    make_snapshot,
    make_strategy,
    override_services,
    store_clock,
    summary_tiles,
)

_SID = "sess-pnl"
_T0 = datetime.now(UTC) - timedelta(hours=3)


async def _fill(store: TrackingStore, side: OrderSide, qty: str, price: str) -> None:
    order_id = f"{side.value}-{qty}"
    await store.virtual_book.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{order_id}",
        session_id=_SID,
        strategy_name="test-strategy",
        symbol="AAPL",
        side=side,
        qty=Decimal(qty),
        order_type="limit",
        limit_price=Decimal(price),
    )
    await store.virtual_book.record_fill_and_status(
        order_id, Decimal(qty), Decimal(price), "filled"
    )


async def _snapshot(store: TrackingStore, pnl: str) -> None:
    equity = Decimal(10000) + Decimal(pnl)
    await store.log_portfolio_snapshot(
        None,
        equity,
        equity,
        Decimal(pnl),
        session_id=_SID,
        capital_allocation=Decimal(10000),
    )


@pytest.mark.parametrize("first_snapshot", ["after the first fill", "before the first fill"])
async def test_agent_and_dashboard_show_the_same_pnl(
    tracking_store: TrackingStore,
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    first_snapshot: str,
) -> None:
    """Worked by hand on $10,000: 10 AAPL bought at 100 and 4 sold at 110, +40.00
    realized. The other 6 are +60.00 at 110, where the snapshot after the fills is taken
    (+100.00 in all), and +90.00 at 115, the last one and the dashboard's quote: +130.00,
    +1.30%, not the +30.00 since the first snapshot when a fill came before it."""
    with store_clock(_T0):
        await tracking_store.create_session(_SID, "test-strategy", "noop", "")
        if first_snapshot == "before the first fill":
            await _snapshot(tracking_store, "0")
    with store_clock(_T0 + timedelta(minutes=1)):
        await _fill(tracking_store, OrderSide.BUY, "10", "100")
        await _fill(tracking_store, OrderSide.SELL, "4", "110")
    for minutes, pnl in ((2, "100"), (60, "130")):
        with store_clock(_T0 + timedelta(minutes=minutes)):
            await _snapshot(tracking_store, pnl)

    prompt = await build_performance_context(tracking_store, _SID)
    state = StockServerState(
        **await make_base_state_kwargs(tracking_store, session_id=_SID),
        market_data=AsyncMock(),
        broker=AsyncMock(),
        market=MarketType.STOCKS,
    )
    metrics = await get_session_metrics(ctx=make_ctx(state))

    monkeypatch.setattr(
        "printer.dashboard.routes._data.load_strategy",
        lambda name, **_: make_strategy(name=name, capital_allocation=Decimal(10000)),
    )
    quotes = AsyncMock()
    quotes.get_snapshots.return_value = [make_snapshot("AAPL", price=Decimal(115))]
    app = make_app()
    override_services(app, market_data={MarketType.STOCKS: quotes})
    async with dashboard_client(app) as client:
        home = summary_tiles((await client.get("/")).text)
        header = (await client.get(f"/partials/sessions/{_SID}/header")).text
        api = (await client.get(f"/api/ctl/sessions/{_SID}")).json()

    assert prompt.splitlines()[0] == "Orders: 2 | P&L: $+130.00"
    assert (metrics.total_pnl, metrics.return_pct) == (Decimal(130), Decimal("1.30"))
    assert home["Total P&L"] == "+$130.00 all sessions"
    assert ">+$130.00<" in header and ">+1.30%<" in header
    assert Decimal(api["pnl"]["total"]) == metrics.total_pnl
