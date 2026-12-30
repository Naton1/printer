"""Position price enrichment — mark open positions at current market prices.

Domain logic, not an MCP concern: the dashboard, the portfolio snapshot writer,
and the MCP tools all need it, and having it live under ``mcp/tools`` forced
three of those callers into function-scoped imports to dodge a cycle.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Protocol

import structlog

from printer.brokers.base import PredictionBroker
from printer.support.types import MarketType
from printer.support.utils import error_text, position_unit_price
from printer.trading.models import (
    MarketSnapshot,
    OptionSnapshot,
    Position,
    enrich_position,
    round_mid,
)

logger = structlog.get_logger()


class SnapshotSource(Protocol):
    """What position pricing asks of a market-data client."""

    async def get_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]: ...


def _snapshot_price(snap: MarketSnapshot) -> Decimal | None:
    """Extract the best available price from a snapshot.

    Options are marked at NBBO midpoint when both sides are quoted: an option's
    last trade is often a stale, one-sided print, and a multi-leg position's legs
    print at different times, so trade-based marks make a spread's value jump and
    can even invert. Stocks/crypto prefer ``latest_trade_price`` (a real executed
    price that tracks the quote closely) and fall back to mid.
    """
    bid, ask = snap.bid_price, snap.ask_price
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None

    if isinstance(snap, OptionSnapshot) and mid is not None and mid > 0:
        return round_mid(snap.symbol, mid)
    if snap.latest_trade_price is not None and snap.latest_trade_price > 0:
        return snap.latest_trade_price
    if mid is not None and mid > 0:
        return round_mid(snap.symbol, mid)
    return None


async def enrich_positions_with_quotes(
    market_data: SnapshotSource,
    positions: list[Position],
) -> list[Position]:
    """Enrich positions with current market prices via snapshots.

    Prices come from ``_snapshot_price`` (options at NBBO mid, stocks/crypto at
    last trade). Works with any market data client satisfying
    ``SnapshotSource``; option prices are converted to premium notional via
    ``position_unit_price``.
    """
    if not positions:
        return positions

    symbols = list(dict.fromkeys(p.symbol for p in positions))
    try:
        snapshots = await market_data.get_snapshots(symbols)
        price_map = {
            snap.symbol: price for snap in snapshots if (price := _snapshot_price(snap)) is not None
        }
    except Exception as e:
        logger.warning("position_price_enrichment_failed", symbols=symbols, error=error_text(e))
        return positions

    return [
        enrich_position(p, position_unit_price(p.symbol, price))
        if (price := price_map.get(p.symbol)) is not None and price > 0
        else p
        for p in positions
    ]


async def enrich_positions_by_broker(
    market: MarketType,
    positions: list[Position],
    *,
    market_data: SnapshotSource | None = None,
    prediction_broker: PredictionBroker | None = None,
) -> list[Position]:
    """Dispatch position enrichment to the appropriate market-type-specific path.

    Stocks/Crypto: uses ``enrich_positions_with_quotes`` via the market data client.
    Events: delegates to ``PredictionBroker.enrich_positions``.

    Positions whose symbol doesn't belong to *market* are passed through
    unchanged so that mixed-market position lists don't get cross-fed to a
    venue that doesn't recognize the symbol format (e.g. sending a Kalshi
    vbook symbol to Alpaca's snapshot API).
    """
    from printer.brokers import classify_symbol

    match market:
        case MarketType.STOCKS | MarketType.CRYPTO | MarketType.OPTIONS:
            if market_data is None:
                return positions
            # By position, not symbol: a list spanning sessions can hold a symbol twice.
            relevant = [i for i, p in enumerate(positions) if classify_symbol(p.symbol) == market]
            if not relevant:
                return positions
            enriched = await enrich_positions_with_quotes(
                market_data, [positions[i] for i in relevant]
            )
            out = list(positions)
            for i, p in zip(relevant, enriched, strict=True):
                out[i] = p
            return out
        case MarketType.PREDICTION:
            if prediction_broker is not None:
                return await prediction_broker.enrich_positions(positions)
        case _:
            raise ValueError(f"Unknown market type: {market}")
    return positions
