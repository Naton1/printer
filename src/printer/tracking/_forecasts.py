"""Forecasts mixin — the probabilities recorded on prediction buys, and how those
markets resolved."""

from collections.abc import Iterable
from decimal import Decimal

import aiosqlite

from printer.tracking._base import TrackingStoreBase
from printer.tracking._helpers import _parse_dt
from printer.tracking.models import Forecast
from printer.trading.orders import contract_unit_price
from printer.trading.prediction import Market, MarketStatus, parse_vbook_symbol

_IS_FORECAST = "o.side = 'buy' AND o.yes_probability IS NOT NULL"
# An order names a contract book ('TICKER:yes'), prediction_markets the ticker alone.
_TICKER = "substr(o.symbol, 1, instr(o.symbol, ':') - 1)"
_MARKET_JOIN = f"LEFT JOIN prediction_markets m ON m.ticker = {_TICKER}"


def _row_to_forecast(row: aiosqlite.Row) -> Forecast:
    symbol = row["symbol"]
    market, side = parse_vbook_symbol(symbol)
    # A fill price is already the held side's; the limit and the probability are YES's.
    fill = row["filled_avg_price"]
    return Forecast(
        placed_at=_parse_dt(row["created_at"]),
        market=market,
        side=side,
        event=row["event_ticker"] or market,
        result=row["result"],
        stated=contract_unit_price(symbol, Decimal(str(row["yes_probability"]))),
        price=(
            Decimal(fill)
            if fill is not None
            else contract_unit_price(symbol, Decimal(row["limit_price"]))
        ),
        filled=fill is not None,
        model=row["model"],
    )


class ForecastsMixin(TrackingStoreBase):
    """What the Forecasts tab scores."""

    async def has_forecasts(self, session_id: str) -> bool:
        """Whether any buy of the session has a probability recorded."""
        return await self._exists(
            f"SELECT 1 FROM orders o WHERE o.session_id = ? AND {_IS_FORECAST} LIMIT 1",
            (session_id,),
        )

    async def get_forecasts(self, session_id: str) -> list[Forecast]:
        """The session's buys with a probability recorded, oldest first."""
        cursor = await self._conn.execute(
            "SELECT o.created_at, o.symbol, o.limit_price, o.filled_avg_price, "
            "o.yes_probability, c.model, m.event_ticker, m.result "
            "FROM orders o "
            f"LEFT JOIN cycles c ON c.id = o.cycle_id {_MARKET_JOIN} "
            f"WHERE o.session_id = ? AND {_IS_FORECAST} ORDER BY o.created_at, o.rowid",
            (session_id,),
        )
        return [_row_to_forecast(row) for row in await cursor.fetchall()]

    async def count_buys_without_number(self, session_id: str) -> int:
        """The session's buys with no probability recorded, since its first with one."""
        return await self._count(
            "SELECT COUNT(*) FROM orders WHERE session_id = ? AND side = 'buy' "
            "AND yes_probability IS NULL AND created_at > ("
            f"SELECT MIN(o.created_at) FROM orders o WHERE o.session_id = ? AND {_IS_FORECAST})",
            (session_id, session_id),
        )

    async def get_unresolved_forecast_markets(self) -> list[str]:
        """Tickers, across sessions, of markets with a forecast and no result saved."""
        cursor = await self._conn.execute(
            f"SELECT DISTINCT {_TICKER} AS ticker FROM orders o {_MARKET_JOIN} "
            f"WHERE {_IS_FORECAST} AND m.result IS NULL ORDER BY ticker"
        )
        return [row["ticker"] for row in await cursor.fetchall()]

    async def save_prediction_markets(self, markets: Iterable[Market]) -> None:
        """Save each market's event, and its result once the market is finalized."""
        await self._writemany(
            "INSERT INTO prediction_markets (ticker, event_ticker, result) VALUES (?, ?, ?) "
            "ON CONFLICT(ticker) DO UPDATE SET event_ticker = excluded.event_ticker, "
            "result = excluded.result",
            [
                (m.ticker, m.event_ticker, m.result if m.status is MarketStatus.FINALIZED else None)
                for m in markets
            ],
        )
