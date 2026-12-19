"""Broker-agnostic market-data contract.

``MarketDataProtocol`` is the contract every market-data feed implements.
Adapter-specific JSON parsers and HTTP plumbing (``BaseMarketDataClient``,
pagination, timeframe parsing, auth, parse_quote/bar/snapshot/news) live
under ``brokers/alpaca/data_common.py``.

Live read-only probe: ``uv run s probe_clients``.
"""

from datetime import datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from printer.support.types import OptionType
from printer.trading.models import (
    ActiveStock,
    Bar,
    MarketMover,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    Quote,
)

BAR_MINUTES: dict[str, int] = {
    "1Min": 1,
    "5Min": 5,
    "15Min": 15,
    "30Min": 30,
    "1Hour": 60,
    "1Day": 1440,
    "1Week": 10080,
    # 31 days: a 30-day period undershoots long months, calling a still-forming
    # monthly bar final on the 31st. Overshooting errs the safe way (forming).
    "1Month": 44640,
}


def is_intraday(timeframe: str) -> bool:
    """Whether bars of this (canonical) timeframe are shorter than a day."""
    return BAR_MINUTES[timeframe] < BAR_MINUTES["1Day"]


@runtime_checkable
class MarketDataProtocol(Protocol):
    """Protocol for market data clients (stocks, crypto, options).

    Asset-specific methods (``get_market_movers``/``get_most_actives`` for
    stocks; ``get_chain`` for options) are on the protocol but may raise
    ``NotImplementedError`` on feeds that don't support them; tools that
    rely on them are gated to the relevant market type.
    """

    async def get_latest_quote(self, symbol: str) -> Quote: ...

    async def get_latest_quotes(self, symbols: list[str]) -> list[Quote]: ...

    async def get_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 30,
    ) -> list[Bar]: ...

    async def get_multi_bars(
        self,
        symbols: list[str],
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 30,
    ) -> dict[str, list[Bar]]: ...

    async def get_snapshot(self, symbol: str) -> MarketSnapshot: ...

    async def get_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]: ...

    async def get_news(
        self,
        symbols: list[str] | None = None,
        limit: int = 10,
        include_content: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
        exclude_contentless: bool = False,
    ) -> list[NewsArticle]: ...

    async def get_market_movers(self, top: int = 10) -> dict[str, list[MarketMover]]: ...

    async def get_most_actives(self, top: int = 10) -> list[ActiveStock]: ...

    async def get_chain(
        self,
        underlying: str,
        *,
        expiration_date: str | None = None,
        option_type: OptionType | None = None,
        strike_min: Decimal | None = None,
        strike_max: Decimal | None = None,
        limit: int = 100,
    ) -> list[OptionSnapshot]: ...

    async def close(self) -> None: ...
