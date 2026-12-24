"""A market tool's symbol argument is trimmed, rid of format characters, upper-cased
and matched to the tool's market before anything below the tool sees it."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError

from printer.brokers import classify_symbol
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.risk import RiskManager
from printer.mcp.state import CryptoServerState, OptionsServerState, StockServerState
from printer.mcp.tools.market.crypto import CRYPTO_TOOLS, place_crypto_order
from printer.mcp.tools.market.options import (
    OPTIONS_TOOLS,
    get_option_position,
    place_option_order,
)
from printer.mcp.tools.market.trading import (
    STOCK_TOOLS,
    close_stock_position,
    get_stock_quote,
    get_stock_quotes,
    place_stock_order,
    replace_stock_order,
)
from printer.support.types import MarketType
from printer.support.utils import ZERO
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderRequest, OrderSide, OrderStatus, TimeInForce
from tests.helpers import make_base_state_kwargs, make_ctx, seed_position

_SID = "boundary-session"
_OCC = "SPY270115C00600000"

_OTHER_MARKETS = {
    MarketType.STOCKS: ("BTC/USD", _OCC),
    MarketType.CRYPTO: ("AAPL", _OCC),
    MarketType.OPTIONS: ("AAPL", "BTC/USD"),
}


def _symbol_tool_calls() -> Iterator[Any]:
    """Each registered tool taking a symbol, with each other market's symbol spelled
    upper case, lower case and padded."""
    for tools, market in (
        (STOCK_TOOLS, MarketType.STOCKS),
        (CRYPTO_TOOLS, MarketType.CRYPTO),
        (OPTIONS_TOOLS, MarketType.OPTIONS),
    ):
        for tool in tools:
            params = inspect.signature(tool).parameters
            arg = next((a for a in ("symbol", "symbols") if a in params), None)
            if arg is None:
                continue
            for other in _OTHER_MARKETS[market]:
                for spelled in (other, other.lower(), f" {other} "):
                    yield pytest.param(tool, arg, spelled, id=f"{tool.__name__}-{spelled!r}")


def _unreached_state() -> MagicMock:
    state = MagicMock()
    state.broker = AsyncMock()
    state.market_data = AsyncMock()
    return state


@pytest.mark.parametrize(("tool", "arg", "symbol"), list(_symbol_tool_calls()))
async def test_every_symbol_tool_refuses_another_markets_symbol(
    tool: Callable[..., Any], arg: str, symbol: str
) -> None:
    state = _unreached_state()
    params = inspect.signature(tool).parameters
    kwargs: dict[str, Any] = {arg: symbol, "ctx": make_ctx(state)}
    if "side" in params:
        kwargs["side"] = "buy"
    if "qty" in params:
        kwargs["qty"] = 1
    with pytest.raises(ToolError):
        await tool(**kwargs)
    assert state.broker.mock_calls == []
    assert state.market_data.mock_calls == []


def _answer(req: OrderRequest) -> Order:
    return Order(
        id=f"order-{req.symbol}",
        symbol=req.symbol,
        qty=req.qty or ZERO,
        filled_qty=ZERO,
        side=req.side,
        order_type=req.order_type,
        time_in_force=req.time_in_force,
        status=OrderStatus.ACCEPTED,
        limit_price=req.limit_price,
    )


async def _states(
    store: TrackingStore,
) -> tuple[StockServerState, CryptoServerState, OptionsServerState]:
    """One session's stock, crypto and option states over one store and a fake broker."""
    await store.create_session(_SID, "example-strategy", "noop", "m")
    broker = MagicMock()
    broker.error_types = ()
    broker.format_error = lambda e: str(e)
    broker.estimate_fee = lambda **_kw: ZERO
    broker.classify_market = AlpacaBroker.classify_market
    broker.submit_order = AsyncMock(side_effect=_answer)
    broker.replace_order = AsyncMock()
    base = await make_base_state_kwargs(store, RiskLimits(), cycle_id=None, session_id=_SID)
    return (
        StockServerState(**base, broker=broker, market_data=MagicMock(), market=MarketType.STOCKS),
        CryptoServerState(
            **base,
            broker=broker,
            market_data=MagicMock(),
            market=MarketType.CRYPTO,
            default_time_in_force=TimeInForce.GTC,
        ),
        OptionsServerState(
            **base, broker=broker, market_data=MagicMock(), market=MarketType.OPTIONS
        ),
    )


@pytest.mark.parametrize(
    ("market", "symbol", "canonical"),
    [
        (MarketType.STOCKS, " aapl ", "AAPL"),
        (MarketType.STOCKS, "brk-b", "BRK.B"),
        (MarketType.STOCKS, "IN\u200bTC", "INTC"),
        (MarketType.STOCKS, "T\ufeffLT", "TLT"),
        (MarketType.CRYPTO, "btc/usd", "BTC/USD"),
        (MarketType.OPTIONS, _OCC.lower(), _OCC),
    ],
)
async def test_order_reaches_the_broker_in_canonical_form(
    tracking_store: TrackingStore, market: MarketType, symbol: str, canonical: str
) -> None:
    stock, crypto, options = await _states(tracking_store)
    tool, state = {
        MarketType.STOCKS: (place_stock_order, stock),
        MarketType.CRYPTO: (place_crypto_order, crypto),
        MarketType.OPTIONS: (place_option_order, options),
    }[market]
    await tool(
        symbol=symbol,
        qty=1,
        side="buy",
        order_type="limit",
        limit_price=1.0,
        ctx=make_ctx(state),
    )
    sent = state.broker.submit_order.await_args.args[0]
    assert sent.symbol == canonical
    rows = await tracking_store.get_session_orders(_SID)
    assert [row.symbol for row in rows] == [canonical]


@pytest.mark.parametrize("symbol", ["BTCUSD", "ethusdt"])
async def test_stock_order_refuses_what_the_broker_reads_as_a_pair(symbol: str) -> None:
    state = _unreached_state()
    with pytest.raises(ToolError) as refused:
        await place_stock_order(symbol=symbol, qty=1, side="buy", ctx=make_ctx(state))
    assert str(refused.value) == (
        f"Not a stock ticker: {symbol!r}. Use the ticker like AAPL or BRK.B."
    )
    assert state.broker.mock_calls == []


@pytest.mark.parametrize("symbol", ["C E G", "F\tC", "A\nA", "T\nX", "A\x00A"])
async def test_a_ticker_split_by_a_space_or_control_character_is_refused(symbol: str) -> None:
    """Only format characters are dropped: letters split by whitespace or another
    control character stay split, so they aren't fused into another ticker."""
    state = _unreached_state()
    with pytest.raises(ToolError) as refused:
        await place_stock_order(symbol=symbol, qty=1, side="buy", ctx=make_ctx(state))
    assert str(refused.value) == (
        f"Not a stock ticker: {symbol!r}. Use the ticker like AAPL or BRK.B."
    )
    assert state.broker.mock_calls == []


async def test_a_close_split_by_a_tab_leaves_the_fused_ticker_alone(
    tracking_store: TrackingStore,
) -> None:
    stock, _, _ = await _states(tracking_store)
    await seed_position(tracking_store, _SID, "FC", "10", "40", "0")
    with pytest.raises(ToolError):
        await close_stock_position(symbol="F\tC", ctx=make_ctx(stock))
    stock.broker.submit_order.assert_not_awaited()


async def test_a_data_tool_keeps_a_newline_inside_a_symbol(tracking_store: TrackingStore) -> None:
    stock, _, _ = await _states(tracking_store)
    stock.market_data.get_latest_quotes = AsyncMock(return_value=[])
    await get_stock_quotes(symbols="AAPL\nMSFT", ctx=make_ctx(stock))
    stock.market_data.get_latest_quotes.assert_awaited_once_with(["AAPL\nMSFT"])


async def test_a_data_tool_drops_an_invisible_character_inside_a_listed_ticker(
    tracking_store: TrackingStore,
) -> None:
    stock, _, _ = await _states(tracking_store)
    stock.market_data.get_latest_quotes = AsyncMock(return_value=[])
    await get_stock_quotes(symbols="AAPL,IN\u200bTC", ctx=make_ctx(stock))
    stock.market_data.get_latest_quotes.assert_awaited_once_with(["AAPL", "INTC"])


async def test_stock_data_tool_takes_a_long_symbol() -> None:
    """Data tools keep taking what isn't a ticker, as they always have."""
    state = _unreached_state()
    await get_stock_quote(symbol="acmeholdings", ctx=make_ctx(state))
    state.market_data.get_latest_quote.assert_awaited_once_with("ACMEHOLDINGS")


async def test_lower_case_occ_is_an_option_everywhere(tracking_store: TrackingStore) -> None:
    with pytest.raises(ToolError) as refused:
        await place_stock_order(
            symbol=_OCC.lower(), qty=1, side="buy", ctx=make_ctx(_unreached_state())
        )
    assert str(refused.value) == (
        f"OCC option symbol {_OCC.lower()!r} routed to a stocks tool — use the matching "
        "place_option_order / get_option_position / etc. instead."
    )
    _, _, options = await _states(tracking_store)
    await options.virtual_book.record_order(
        "held", "ptr-held", _SID, "example-strategy", _OCC, OrderSide.BUY, Decimal("1")
    )
    await options.virtual_book.record_fill_and_status("held", Decimal("1"), Decimal("2"), "filled")
    options.market_data.get_snapshots = AsyncMock(return_value={})
    position = await get_option_position(symbol=_OCC.lower(), ctx=make_ctx(options))
    assert position.symbol == _OCC


async def test_replace_refuses_an_order_of_another_market(tracking_store: TrackingStore) -> None:
    stock, crypto, _ = await _states(tracking_store)
    await place_crypto_order(
        symbol="BTC/USD",
        qty=1,
        side="buy",
        order_type="limit",
        limit_price=1.0,
        ctx=make_ctx(crypto),
    )
    with pytest.raises(ToolError) as refused:
        await replace_stock_order(order_id="order-BTC/USD", limit_price=2.0, ctx=make_ctx(stock))
    assert str(refused.value) == (
        "Crypto pair 'BTC/USD' routed to a stocks tool — use the matching "
        "place_crypto_order / get_crypto_quote / etc. instead."
    )
    stock.broker.replace_order.assert_not_awaited()


@pytest.mark.parametrize("symbol", ["AAPL", "BRK.B", "BTC/USD", _OCC, "KXFOO-26:yes"])
def test_can_short_classifies_as_the_boundary_does(symbol: str) -> None:
    """The risk manager's own test for a stock agrees with the classifier the tools use."""
    risk = RiskManager(RiskLimits(allow_short=True), PortfolioRiskLimits())
    assert risk.can_short(symbol) is (classify_symbol(symbol) == MarketType.STOCKS)
