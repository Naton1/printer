"""Crypto trading tools with risk guardrails.

Thin wrappers over shared _impl functions in printer.mcp.tools.market.execution,
with crypto-specific defaults (GTC time-in-force) and docstrings.
"""

from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastmcp.server.context import Context
from pydantic import Field

from printer.mcp.auth import CORE_TAG, MARKET_READ, TRADE, tool_spec
from printer.mcp.responses import AssetList, BarList, ClosePositionResult, NewsList, QuoteList
from printer.mcp.tools.market.data import (
    BarTimeframe,
    get_asset_impl,
    get_assets_impl,
    get_bars_impl,
    get_news_impl,
    get_quote_impl,
    get_quotes_impl,
    get_snapshot_impl,
    get_technicals_impl,
)
from printer.mcp.tools.market.execution import (
    INVALIDATION_DESCRIPTION,
    THESIS_DESCRIPTION,
    close_position_impl,
    get_position_impl,
    place_order_impl,
    replace_order_impl,
)
from printer.support.types import MarketType
from printer.trading.models import AssetInfo, MarketSnapshot, Order, Position, Quote
from printer.trading.technicals import TechnicalSnapshot

# ── Crypto tool wrappers ─────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.CRYPTO, tags=CORE_TAG)
async def get_crypto_position(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    ctx: Context,
) -> Position:
    """Get your position in a specific crypto pair.

    Returns quantity, average entry price, current price, cost basis,
    and unrealized P&L.
    """
    return await get_position_impl(ctx, symbol=symbol, market=MarketType.CRYPTO)


@tool_spec(TRADE, market=MarketType.CRYPTO)
async def close_crypto_position(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    ctx: Context,
) -> ClosePositionResult:
    """Close your entire crypto position by selling all holdings at market, after cancelling
    your open orders in the pair."""
    return await close_position_impl(ctx, symbol=symbol, market=MarketType.CRYPTO)


@tool_spec(TRADE, market=MarketType.CRYPTO)
async def place_crypto_order(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD', 'ETH/USD')")],
    qty: Annotated[
        float | None,
        Field(
            description="Quantity to trade (fractional allowed, e.g. 0.5; this or notional)", gt=0
        ),
    ] = None,
    notional: Annotated[
        float | None,
        Field(
            description="Dollar amount to buy instead of qty (e.g. 500 buys exactly $500 "
            "of the pair). Market buys only",
            gt=0,
        ),
    ] = None,
    *,
    side: Annotated[Literal["buy", "sell"], Field(description="Trade direction")],
    order_type: Annotated[
        Literal["market", "limit", "stop_limit"],
        Field(description="Order type"),
    ] = "market",
    time_in_force: Annotated[
        Literal["gtc", "ioc", "fok"],
        Field(description="Time in force"),
    ] = "gtc",
    limit_price: Annotated[
        float | None, Field(description="Required for limit and stop_limit orders", gt=0)
    ] = None,
    stop_price: Annotated[
        float | None, Field(description="Required for stop_limit orders", gt=0)
    ] = None,
    thesis: Annotated[
        str | None,
        Field(description=THESIS_DESCRIPTION),
    ] = None,
    invalidation: Annotated[
        str | None,
        Field(description=INVALIDATION_DESCRIPTION),
    ] = None,
    ctx: Context | None = None,
) -> Order:
    """Place a crypto order.

    Crypto markets trade 24/7. Default time_in_force is GTC (good til canceled).
    Fractional quantities are supported.
    """
    return await place_order_impl(
        ctx,
        symbol=symbol,
        qty=qty,
        notional=notional,
        side=side,
        order_type=order_type,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        thesis=thesis,
        invalidation=invalidation,
        log_component="crypto_order",
        market=MarketType.CRYPTO,
    )


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_quote(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    ctx: Context,
) -> Quote:
    """Get the latest quote via the broker (bid/ask) for a crypto pair."""
    return await get_quote_impl(ctx, symbol=symbol, market=MarketType.CRYPTO)


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_quotes(
    symbols: Annotated[
        str, Field(description="Comma-separated pairs, e.g. 'BTC/USD,ETH/USD,SOL/USD'")
    ],
    ctx: Context,
) -> QuoteList:
    """Get latest quotes via the broker for multiple crypto pairs."""
    return await get_quotes_impl(ctx, symbols=symbols, market=MarketType.CRYPTO)


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_bars(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[int, Field(description="Number of bars to return", ge=1, le=1000)] = 30,
    ctx: Context | None = None,
) -> BarList:
    """Get historical OHLCV bars via the broker for a crypto pair.

    forming_last_bar=true means the newest bar's window is still open. The newest
    bar can still change for about 30s after its window closes.
    """
    return await get_bars_impl(
        ctx, symbol=symbol, timeframe=timeframe, limit=limit, market=MarketType.CRYPTO
    )


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_snapshot(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    ctx: Context,
) -> MarketSnapshot:
    """Get real-time snapshot for a crypto pair: latest trade price, quote, minute/daily bars.

    More efficient than separate get_crypto_quote + get_crypto_bars calls — returns all
    current data in a single request. The daily bar covers the UTC calendar day.
    """
    return await get_snapshot_impl(ctx, symbol=symbol, market=MarketType.CRYPTO)


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_news(
    symbols: Annotated[
        str, Field(description="Comma-separated tickers (e.g. 'BTC/USD,ETH/USD'). Empty for all")
    ] = "",
    limit: Annotated[
        int, Field(description="Number of articles to return (max 50)", ge=1, le=50)
    ] = 10,
    include_content: Annotated[
        bool,
        Field(
            description="Include each article's body as markdown text. "
            "Default false for compact scanning"
        ),
    ] = False,
    start: Annotated[
        str, Field(description="ISO 8601 start time filter (e.g. '2026-03-17T10:00:00Z')")
    ] = "",
    end: Annotated[
        str, Field(description="ISO 8601 end time filter (e.g. '2026-03-17T16:00:00Z')")
    ] = "",
    ctx: Context | None = None,
) -> NewsList:
    """Get recent crypto news via the broker (single source, not comprehensive).

    Optionally filtered by symbol and/or time range.
    """
    return await get_news_impl(
        ctx,
        symbols=symbols,
        limit=limit,
        include_content=include_content,
        start=start,
        end=end,
        market=MarketType.CRYPTO,
    )


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_technicals(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD')")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[
        int,
        Field(
            description="Bars to fetch for computation (more = better long-period accuracy)",
            ge=1,
            le=1000,
        ),
    ] = 200,
    ctx: Context | None = None,
) -> TechnicalSnapshot:
    """Get technical indicators via the broker: moving averages, RSI, MACD, Bollinger Bands, ATR.

    Returns the latest value of each indicator (SMA 20/50/200, EMA 9/21, RSI 14,
    MACD line/signal/histogram, Bollinger Bands, ATR 14, average volume of the 20
    bars before the latest) computed from bars at the requested timeframe, plus
    the latest close, so you don't need to compute them from raw bars. An
    indicator is null when the bars don't cover its period. Interpret the values
    yourself against price.
    """
    return await get_technicals_impl(
        ctx, symbol=symbol, timeframe=timeframe, limit=limit, market=MarketType.CRYPTO
    )


@tool_spec(TRADE, market=MarketType.CRYPTO)
async def replace_crypto_order(
    order_id: Annotated[str, Field(description="The order ID to replace")],
    qty: Annotated[
        float | None, Field(description="New quantity (overrides existing)", gt=0)
    ] = None,
    limit_price: Annotated[float | None, Field(description="New limit price", gt=0)] = None,
    stop_price: Annotated[float | None, Field(description="New stop price", gt=0)] = None,
    time_in_force: Annotated[
        Literal["gtc", "ioc", "fok"] | None,
        Field(description="New time in force"),
    ] = None,
    ctx: Context | None = None,
) -> Order:
    """Replace (modify) an existing open crypto order.

    Each parameter overrides the corresponding attribute on the existing
    order. Parameters not specified remain unchanged. The broker creates a new
    order with a new ID — the original transitions to 'replaced' status.
    """
    return await replace_order_impl(
        ctx,
        order_id=order_id,
        qty=qty,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=time_in_force,
        market=MarketType.CRYPTO,
    )


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_asset(
    symbol: Annotated[str, Field(description="Crypto pair (e.g. 'BTC/USD', 'ETH/USD')")],
    ctx: Context | None = None,
) -> AssetInfo:
    """Look up crypto asset information via the broker: name, exchange, type, and tradability."""
    return await get_asset_impl(ctx, symbol=symbol, market=MarketType.CRYPTO)


@tool_spec(MARKET_READ, market=MarketType.CRYPTO)
async def get_crypto_assets(ctx: Context) -> AssetList:
    """List all tradeable crypto pairs available via the broker (e.g. BTC/USD, ETH/USD).

    Use this to discover what crypto assets you can trade. Returns symbol,
    name, and whether each asset supports fractional trading.
    """
    return await get_assets_impl(ctx, asset_class="crypto", market=MarketType.CRYPTO)


CRYPTO_TOOLS: tuple[Callable[..., Any], ...] = (
    place_crypto_order,
    replace_crypto_order,
    get_crypto_position,
    close_crypto_position,
    get_crypto_quote,
    get_crypto_quotes,
    get_crypto_bars,
    get_crypto_snapshot,
    get_crypto_news,
    get_crypto_technicals,
    get_crypto_asset,
    get_crypto_assets,
)
