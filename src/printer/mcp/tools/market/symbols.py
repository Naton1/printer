"""The one place a tool's symbol argument is normalised and matched to its market.

Its own module rather than living in ``common`` or ``execution``: both import
it, and having it in either meant the other reached across with a
function-scoped import to break the cycle.
"""

from __future__ import annotations

import re
import unicodedata

from fastmcp.exceptions import ToolError

from printer.brokers import classify_symbol
from printer.support.types import MarketType
from printer.support.utils import pluralize

# Exchanges issue root symbols of one to five letters; a class or issue suffix follows a dot.
_STOCK_TICKER = re.compile(r"[A-Z]{1,5}(\.[A-Z0-9.]+)?")
# A model can emit a format character (a zero-width space, a byte-order mark) inside a
# ticker, unseen. Control characters, whitespace among them, stay and are refused.
_FORMAT = "Cf"


def canonical_symbol(symbol: str, market: MarketType) -> str:
    """*symbol* as everything below a *market* tool sees it: trimmed, without format
    characters, upper case, a stock's share class after a dot. Raises ``ToolError`` for
    another market's symbol, which would be risk-checked, priced and booked as this one's.
    """
    sym = "".join(c for c in symbol if unicodedata.category(c) != _FORMAT)
    sym = sym.strip().upper()
    if market == MarketType.STOCKS:
        sym = sym.replace("-", ".")  # screeners print BRK-B, the broker lists BRK.B
    actual = classify_symbol(sym)
    if actual == market:
        return sym
    if market == MarketType.OPTIONS:
        raise ToolError(
            f"Not an OCC option symbol: {symbol!r}. Use the OCC format like SPY250127C00608000."
        )
    if actual == MarketType.OPTIONS:
        raise ToolError(
            f"OCC option symbol {symbol!r} routed to a {market.value} tool — "
            "use the matching place_option_order / get_option_position / etc. instead."
        )
    if market == MarketType.CRYPTO:
        raise ToolError(f"Not a crypto pair: {symbol!r}. Use the pair format like BTC/USD.")
    if actual == MarketType.CRYPTO:
        raise ToolError(
            f"Crypto pair {symbol!r} routed to a stocks tool — "
            "use the matching place_crypto_order / get_crypto_quote / etc. instead."
        )
    raise ToolError(_not_a_ticker(symbol))


def order_symbol(symbol: str, market: MarketType) -> str:
    """``canonical_symbol`` for a new order. A stock must also be in ticker form: the
    broker reads a longer run of letters as a crypto pair written without its slash."""
    sym = canonical_symbol(symbol, market)
    if market == MarketType.STOCKS and not _STOCK_TICKER.fullmatch(sym):
        raise ToolError(_not_a_ticker(symbol))
    return sym


def _not_a_ticker(symbol: str) -> str:
    return f"Not a stock ticker: {symbol!r}. Use the ticker like AAPL or BRK.B."


def require_symbol_cap(symbols: list[str], max_symbols: int) -> None:
    """Refuse a batch call naming more than *max_symbols* tickers."""
    if len(symbols) > max_symbols:
        raise ToolError(
            f"{pluralize(len(symbols), 'symbol')} requested — send at most {max_symbols} per call."
        )
