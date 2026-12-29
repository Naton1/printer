"""Async wrapper around the Alpaca Stock Market Data REST API.

API docs: https://docs.alpaca.markets/reference
"""

from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.alpaca.data_common import EQUITY_PATHS, BaseMarketDataClient
from printer.config import Settings
from printer.support.utils import to_decimal
from printer.trading.models import (
    ActiveStock,
    MarketMover,
)
from printer.trading.sessions import overnight_session_date, uses_overnight_feed

# Overnight (8pm-4am ET) data-feed fallback: Algo Trader Plus (boats) -> the
# Basic-plan overnight feed -> account default (None). Each feed maps to its
# successor once a 403 reveals it isn't entitled; resolved feed is cached.
_OVERNIGHT_FEED_PRIMARY = "boats"
_OVERNIGHT_FEED_NEXT: dict[str, str | None] = {"boats": "overnight", "overnight": None}


def _parse_mover(data: dict[str, Any]) -> MarketMover:
    """Convert an Alpaca market mover JSON dict to our domain model."""
    return MarketMover(
        symbol=data["symbol"],
        percent_change=to_decimal(data["percent_change"]),
        change=to_decimal(data["change"]),
        price=to_decimal(data["price"]),
    )


def _parse_active(data: dict[str, Any]) -> ActiveStock:
    """Convert an Alpaca active stock JSON dict to our domain model."""
    return ActiveStock(
        symbol=data["symbol"],
        volume=to_decimal(data["volume"]),
        trade_count=int(data["trade_count"]),
    )


class MarketDataClient(BaseMarketDataClient):
    """Async wrapper around the Alpaca Stock Market Data API, returning our domain models.

    Bars come split-adjusted, or as they traded with *adjustment* "raw".
    """

    def __init__(
        self,
        settings: Settings,
        *,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        adjustment: Literal["split", "raw"] = "split",
    ) -> None:
        super().__init__(settings, paths=EQUITY_PATHS, component="market_data")
        self._now_fn = now_fn
        self._adjustment = adjustment
        # Best overnight feed known to work; None once the chain is exhausted (use default).
        self._overnight_feed: str | None = _OVERNIGHT_FEED_PRIMARY
        # Overnight-session date the feed was resolved for (keyed by session, not
        # calendar day, since the session spans midnight ET).
        self._overnight_feed_session: date | None = None
        # Set once a bars fetch shows the account isn't entitled to recent SIP data.
        self._sip_blocked = False

    def _stock_feed(self) -> str | None:
        now = self._now_fn()
        if not uses_overnight_feed(now):
            return None
        # Re-probe from the preferred feed once per overnight session so a one-off 403
        # doesn't disable overnight data for the lifetime of this (per-process) client.
        session = overnight_session_date(now)
        if self._overnight_feed_session != session:
            self._overnight_feed = _OVERNIGHT_FEED_PRIMARY
            self._overnight_feed_session = session
        return self._overnight_feed

    def _on_feed_unentitled(self, feed: str) -> str | None:
        # Downgrade to the feed's successor (None = account default) and cache it.
        nxt = _OVERNIGHT_FEED_NEXT.get(feed)
        self._overnight_feed = nxt
        self._log.info("overnight_feed_unentitled", tried=feed, falling_back_to=nxt or "default")
        return nxt

    def _bars_params(
        self,
        symbols: str,
        timeframe: str,
        start: datetime | None,
        end: datetime | None,
        limit: int,
    ) -> dict[str, Any]:
        params = super()._bars_params(symbols, timeframe, start, end, limit)
        # Only stock bars support split adjustment (crypto has no splits).
        params["adjustment"] = self._adjustment
        # Bars are history (daily/hourly technicals). The overnight feed carries only the
        # overnight ATS tape, so daily bars come back as the overnight aggregate and
        # regular-session ranges come back empty — keep bars on SIP (free tier falls back
        # to IEX). The live overnight price the agent prices off comes from quotes/snapshots.
        if self._sip_blocked and (end is None or end > datetime.now(UTC) - timedelta(minutes=15)):
            params["feed"] = "iex"
        return params

    async def _fetch_bars[T](
        self, params: dict[str, Any], fetch: Callable[[dict[str, Any]], Awaitable[T]]
    ) -> T:
        """Run a bars fetch, retrying once on IEX when the account isn't entitled to SIP."""
        try:
            return await fetch(params)
        except AlpacaAPIError as e:
            if e.status_code != 403 or "sip" not in str(e).lower() or "feed" in params:
                raise
            self._sip_blocked = True
            self._log.info("sip_feed_blocked_falling_back_to_iex")
            params["feed"] = "iex"
            return await fetch(params)

    async def get_market_movers(self, top: int = 10) -> dict[str, list[MarketMover]]:
        """Get top market movers (gainers and losers)."""
        data = await self._get("/v1beta1/screener/stocks/movers", params={"top": top})
        return {
            "gainers": [_parse_mover(m) for m in data.get("gainers", [])],
            "losers": [_parse_mover(m) for m in data.get("losers", [])],
        }

    async def get_most_actives(self, top: int = 10) -> list[ActiveStock]:
        """Get most active stocks by volume."""
        data = await self._get("/v1beta1/screener/stocks/most-actives", params={"top": top})
        return [_parse_active(a) for a in data.get("most_actives", [])]
