"""Options trading tools: single-leg long opens and closes, and multi-leg spreads.

Thin wrappers over shared _impl functions in printer.mcp.tools.market.execution,
with options-specific defaults (DAY time-in-force, integer qty, restricted
order types) and OCC-aware docstrings.

Premium-notional convention: the virtual book stores avg_entry_price and
position values as dollars-per-contract (= broker quote * 100). All position
values are in premium notional uniformly.
"""

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Annotated, Any, Literal

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.brokers import classify_symbol
from printer.mcp.auth import CORE_TAG, MARKET_READ, TRADE, tool_spec
from printer.mcp.responses import BarList, ClosePositionResult, OptionChainList
from printer.mcp.tools.market.data import (
    BarTimeframe,
    get_bars_impl,
    get_chain_impl,
    get_snapshot_impl,
)
from printer.mcp.tools.market.execution import (
    INVALIDATION_DESCRIPTION,
    THESIS_DESCRIPTION,
    close_position_impl,
    get_position_impl,
    place_order_impl,
    place_spread_impl,
    replace_order_impl,
)
from printer.support.types import MarketType, OptionType
from printer.trading.models import (
    MultilegLeg,
    OptionSnapshot,
    Order,
    Position,
    PositionIntent,
)


@tool_spec(MARKET_READ, market=MarketType.OPTIONS)
async def get_option_chain(
    underlying: Annotated[
        str,
        Field(description="Underlying ticker (e.g. 'SPY', 'AAPL'). Returned chain is filtered."),
    ],
    expiration_date: Annotated[
        str | None,
        Field(
            description="Filter to a single expiry, YYYY-MM-DD format (e.g. '2025-01-27'). "
            "Omit for the default front-month chain."
        ),
    ] = None,
    option_type: Annotated[
        Literal["call", "put"] | None,
        Field(description="Filter to one side. Omit for both calls and puts."),
    ] = None,
    strike_min: Annotated[
        Decimal | None,
        Field(description="Minimum strike (inclusive). Omit for no lower bound.", gt=0),
    ] = None,
    strike_max: Annotated[
        Decimal | None,
        Field(description="Maximum strike (inclusive). Omit for no upper bound.", gt=0),
    ] = None,
    limit: Annotated[
        int,
        Field(
            description="Contracts fetched per request — if the chain is truncated, "
            "raise this (max 1000)",
            ge=1,
            le=1000,
        ),
    ] = 100,
    ctx: Context | None = None,
) -> OptionChainList:
    """Get the option chain for an underlying with Greeks/IV + spot price.

    Each contract entry includes parsed underlying/expiry/option_type/strike
    (no need to parse the OCC symbol), latest trade and quote, and Greeks
    (delta/gamma/theta/vega) plus implied volatility.

    The response also embeds the underlying spot price (mid quote) and the
    quote timestamp — chain endpoint doesn't include it, so the tool fetches
    a stocks quote for the underlying as well. Use the spot price to evaluate
    moneyness and pick strikes.

    Outside regular market hours, contract quotes and IV are the prior
    session's last values — re-pull after the open before acting on them.
    """
    underlying_market = classify_symbol(underlying)
    if underlying_market != MarketType.STOCKS:
        kind = underlying_market.value if underlying_market else "unknown"
        raise ToolError(
            f"underlying must be a stock ticker (e.g. 'SPY'), got {kind}: {underlying!r}"
        )
    if expiration_date is not None:
        try:
            date.fromisoformat(expiration_date)
        except ValueError as e:
            raise ToolError(
                f"Invalid expiration_date {expiration_date!r}: must be YYYY-MM-DD"
            ) from e
    return await get_chain_impl(
        ctx,
        underlying=underlying,
        expiration_date=expiration_date,
        option_type=OptionType(option_type) if option_type is not None else None,
        strike_min=strike_min,
        strike_max=strike_max,
        limit=limit,
    )


@tool_spec(MARKET_READ, market=MarketType.OPTIONS)
async def get_option_snapshot(
    symbol: Annotated[str, Field(description="OCC option symbol (e.g. 'SPY250127C00608000')")],
    ctx: Context,
) -> OptionSnapshot:
    """Get a real-time snapshot for one option contract with Greeks and IV.

    Returns latest trade, latest quote (bid/ask), Greeks (delta/gamma/theta/
    vega), and implied volatility. The contract metadata (underlying/expiry/
    strike/option_type) is parsed from the OCC symbol and surfaced as typed
    fields. Outside regular market hours, quotes and IV are the prior
    session's last values — check the quote timestamp and re-pull after the
    open before acting on them.
    """
    snap = await get_snapshot_impl(ctx, symbol=symbol, market=MarketType.OPTIONS)
    # Narrow the protocol return so the JSON schema carries Greeks/IV.
    if not isinstance(snap, OptionSnapshot):
        raise ToolError(f"Expected OptionSnapshot for {symbol}, got {type(snap).__name__}")
    return snap


@tool_spec(MARKET_READ, market=MarketType.OPTIONS, tags=CORE_TAG)
async def get_option_position(
    symbol: Annotated[str, Field(description="OCC option symbol (e.g. 'SPY250127C00608000')")],
    ctx: Context,
) -> Position:
    """Get your position in a specific option contract.

    Returns quantity (in contracts), average entry price (premium per
    contract = broker quote * 100), cost basis, current price, and
    unrealized P&L. Note: avg_entry_price and current_price are in
    dollars-per-contract - the 100-share multiplier is applied.
    """
    return await get_position_impl(ctx, symbol=symbol, market=MarketType.OPTIONS)


@tool_spec(MARKET_READ, market=MarketType.OPTIONS)
async def get_option_bars(
    symbol: Annotated[str, Field(description="OCC option symbol (e.g. 'SPY250127C00608000')")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[int, Field(description="Newest bars to return", ge=1, le=1000)] = 30,
    ctx: Context | None = None,
) -> BarList:
    """Get historical OHLCV bars for an option contract.

    Bar prices are per-share premium (broker convention) - multiply by 100
    to get dollars-per-contract. Shows premium price action, range, and
    volume over time. Periods without a trade have no bar, so thin names can
    return fewer than limit. Greeks and implied volatility are not in bars -
    those come only from the current snapshot. forming_last_bar=true means the
    newest bar's window is still open; for 1Day that is the New York calendar
    day, so it stays true for hours after options stop trading. The newest bar
    can still change for about 30s after its window closes.
    """
    return await get_bars_impl(
        ctx, symbol=symbol, timeframe=timeframe, limit=limit, market=MarketType.OPTIONS
    )


@tool_spec(TRADE, market=MarketType.OPTIONS)
async def place_option_order(
    symbol: Annotated[str, Field(description="OCC option symbol (e.g. 'SPY250127C00608000')")],
    qty: Annotated[
        int, Field(description="Number of contracts (whole integer, no fractional)", gt=0)
    ],
    side: Annotated[
        Literal["buy", "sell"],
        Field(
            description="buy = open long position; sell = close existing long. "
            "Short positions are not supported."
        ),
    ],
    order_type: Annotated[
        Literal["market", "limit", "stop", "stop_limit"],
        Field(description="Order type. Trailing stops are not supported for options."),
    ] = "market",
    time_in_force: Annotated[
        Literal["day", "gtc"],
        Field(description="Time in force. IOC/FOK are not supported for options."),
    ] = "day",
    limit_price: Annotated[
        float | None,
        Field(
            description="Per-share premium (e.g. $1.50). Required for limit / stop_limit.",
            gt=0,
        ),
    ] = None,
    stop_price: Annotated[
        float | None,
        Field(description="Per-share premium. Required for stop / stop_limit.", gt=0),
    ] = None,
    position_intent: Annotated[
        Literal["sell_to_close", "buy_to_close"] | None,
        Field(
            description="Optional explicit close intent. Required when closing a "
            "leg of a previously-opened multi-leg spread — without it the broker may "
            "infer the wrong intent and inadvertently grow rather than close the "
            "position. Omit on simple opens."
        ),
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
    """Place an option order — opens long calls/puts or closes existing positions.

    Quantity is integer contracts. One contract represents 100 shares of the
    underlying - the recorded position avg_entry_price is premium notional
    (broker quote * 100), so position values are in dollars-per-contract uniformly.

    Standard usage: BUY to open long, SELL to close long. To close a leg of a
    previously-opened multi-leg spread (placed via `place_option_spread`), pass
    explicit `position_intent` — `sell_to_close` for the long leg, `buy_to_close`
    for the short leg — so the broker doesn't infer a fresh open. Close the short
    leg first.
    Naked shorts and covered/cash-secured single-leg structures aren't supported.
    """
    intent = PositionIntent(position_intent) if position_intent is not None else None
    return await place_order_impl(
        ctx,
        symbol=symbol,
        qty=qty,
        side=side,
        order_type=order_type,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        position_intent=intent,
        thesis=thesis,
        invalidation=invalidation,
        log_component="option_order",
        market=MarketType.OPTIONS,
    )


@tool_spec(TRADE, market=MarketType.OPTIONS)
async def place_option_spread(
    legs: Annotated[
        list[MultilegLeg],
        Field(
            description="2-4 legs of an options spread. Each leg has `symbol` (OCC), "
            "`side` ('buy' or 'sell'), `position_intent` ('buy_to_open' or "
            "'sell_to_open'), and optional `ratio_qty` (default 1, must reduce to "
            "GCD=1 across all legs). All legs must share underlying and expiry. "
            "Mixed call/put is allowed (iron condors, straddles). The combined "
            "structure must be net long on each side (calls and puts) — every "
            "short leg needs a covering long."
        ),
    ],
    qty: Annotated[
        int,
        Field(description="Number of spreads (>= 1).", ge=1),
    ],
    limit_price: Annotated[
        float,
        Field(
            description="Net premium per spread in dollars-per-share. "
            "Positive = net debit (you pay), negative = net credit (you receive), "
            "zero = par/collar. Multiply by 100 for dollars-per-spread."
        ),
    ],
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
    """Place a multi-leg options spread (2-4 legs).

    Supports any bounded spread structure: verticals, iron condors, butterflies,
    straddles, strangles, credit spreads, ratio spreads (debit). Mixed call/put
    legs are allowed within a single order. Net premium can be debit, credit,
    or zero. Time in force is `day` only.

    The structure must be bounded — every short leg must be covered by a
    long leg on the same side (calls or puts). Naked shorts and ratio
    backspreads with net-short on either side are rejected.

    Closing a spread is leg-by-leg, short legs first, via `place_option_order` with explicit
    `position_intent` ('sell_to_close' for long legs, 'buy_to_close' for
    short legs) — single-order multi-leg closes are not supported.

    Examples (per leg shape):
    - Debit call vertical: long 100C + short 105C, +1.50 limit
    - Credit put vertical: long 95P + short 100P, -1.00 limit
    - Iron condor: long 80P + short 90P + short 110C + long 120C, -2.00 limit
    - Long call butterfly: long 95C + short 100C (ratio 2) + long 105C, +1.00 limit
    - Long straddle: long 100C + long 100P, +5.00 limit
    """
    return await place_spread_impl(
        ctx,
        legs=legs,
        qty=qty,
        limit_price=limit_price,
        thesis=thesis,
        invalidation=invalidation,
        log_component="option_spread",
    )


@tool_spec(TRADE, market=MarketType.OPTIONS)
async def replace_option_order(
    order_id: Annotated[str, Field(description="The order ID to replace")],
    qty: Annotated[int | None, Field(description="New quantity in contracts", gt=0)] = None,
    limit_price: Annotated[
        float | None, Field(description="New per-share premium for limit / stop_limit", gt=0)
    ] = None,
    stop_price: Annotated[
        float | None, Field(description="New per-share premium for stop / stop_limit", gt=0)
    ] = None,
    time_in_force: Annotated[
        Literal["day", "gtc"] | None,
        Field(description="New time in force"),
    ] = None,
    ctx: Context | None = None,
) -> Order:
    """Replace (modify) an existing open option order.

    Useful for chasing fills on options with wide bid-ask spreads — adjust
    the limit price without canceling and re-placing (lower latency, atomic
    at the broker, less exposure to mid-flight market moves).
    """
    return await replace_order_impl(
        ctx,
        order_id=order_id,
        qty=qty,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=time_in_force,
        log_component="replace_option_order",
        market=MarketType.OPTIONS,
    )


@tool_spec(TRADE, market=MarketType.OPTIONS)
async def close_option_position(
    symbol: Annotated[str, Field(description="OCC option symbol (e.g. 'SPY250127C00608000')")],
    ctx: Context,
) -> ClosePositionResult:
    """Close your entire position in an option contract at market, after cancelling your open
    orders in it (a working spread order stays).

    Sells to close a long; buys to close a short — so it unwinds either leg of a spread.
    Close a spread's short leg first: a long leg that covers a short can't be sold while
    you hold the short.
    """
    return await close_position_impl(ctx, symbol=symbol, market=MarketType.OPTIONS)


OPTIONS_TOOLS: tuple[Callable[..., Any], ...] = (
    place_option_order,
    place_option_spread,
    replace_option_order,
    close_option_position,
    get_option_position,
    get_option_chain,
    get_option_snapshot,
    get_option_bars,
)
