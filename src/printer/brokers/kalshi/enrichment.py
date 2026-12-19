"""Shared position enrichment for Kalshi prediction markets."""

from collections.abc import Awaitable, Callable
from decimal import Decimal

import structlog

from printer.brokers.kalshi.settlement import settlement_price
from printer.support.utils import ONE, ZERO
from printer.trading.models import Position, enrich_position
from printer.trading.prediction import (
    RESOLVED_MARKET_STATUSES,
    ContractSide,
    Market,
    MarketResult,
    MarketStatus,
    decompose_contract_positions,
)

logger = structlog.get_logger()
_MIN_TICK = Decimal("0.01")  # Kalshi minimum price increment


def _with_timing(position: Position, market: Market) -> Position:
    """Attach the market's trading-close / resolution timing to the position."""
    return position.model_copy(
        update={
            "close_time": market.close_time,
            "expected_expiration_time": market.expected_expiration_time,
            "can_close_early": market.can_close_early,
        }
    )


def _resolve_price(market: Market, side: ContractSide) -> Decimal:
    """Best available exit price: bid -> mid -> complement -> last_price.

    Falls back through progressively less precise sources so positions
    stay enriched even in illiquid markets where the bid may be zero.
    Mid-prices below the minimum tick ($0.01) are skipped — they arise
    from zero-bid / minimum-ask books and aren't real tradeable prices.
    A mid is also skipped when the ask sits at the $1.00 cap: a capped ask
    means "no seller", so its midpoint carries no price information — this
    is the degenerate [0, 1] book Kalshi returns for closed-but-unsettled
    markets, where last_price is the meaningful mark.
    """
    if side == ContractSide.YES:
        mid = market.yes_mid if (market.yes_mid >= _MIN_TICK and market.yes_ask < ONE) else ZERO
        candidates = [
            market.yes_bid,
            mid,
            (ONE - market.no_ask) if market.no_ask > ZERO else ZERO,
            market.last_price,
        ]
    else:
        mid = market.no_mid if (market.no_mid >= _MIN_TICK and market.no_ask < ONE) else ZERO
        candidates = [
            market.no_bid,
            mid,
            (ONE - market.yes_ask) if market.yes_ask > ZERO else ZERO,
            (ONE - market.last_price) if market.last_price > ZERO else ZERO,
        ]
    for price in candidates:
        if price > ZERO:
            return price
    return ZERO


async def enrich_contract_positions(
    fetch_markets: Callable[[list[str]], Awaitable[dict[str, Market]]],
    positions: list[Position],
) -> list[Position]:
    """Enrich virtual positions with current Kalshi market prices.

    Uses a fallback chain (bid -> mid -> complement -> last_price) so
    positions remain enriched even in illiquid markets.

    Args:
        fetch_markets: Async callable that batch-fetches markets by ticker,
            returning a ``ticker -> Market`` map (tickers it can't fetch are
            simply absent — those positions stay unenriched).
        positions: Virtual positions with composite symbols (``TICKER:yes``).
    """
    if not positions:
        return positions

    symbol_map, unique_tickers = decompose_contract_positions(positions)
    if not unique_tickers:
        return positions

    market_map = await fetch_markets(unique_tickers)

    enriched: list[Position] = []
    for p in positions:
        info = symbol_map.get(p.symbol)
        if info is not None:
            ticker, side = info
            market = market_map.get(ticker)
            if market is not None:
                # Settled markets: use the settlement value when present, else
                # fall back to $1/$0 by result (binary /markets payloads often
                # omit settlement_value); a void market marks at entry. This
                # matches the reconciliation path.
                # DETERMINED counts too: positions are priced at settlement value
                # through the dispute window. Recording a settlement waits for
                # FINALIZED (_SETTLED_STATUSES in reconcile.py).
                if market.status in RESOLVED_MARKET_STATUSES and market.result in (
                    MarketResult.YES,
                    MarketResult.NO,
                    MarketResult.VOID,
                ):
                    # settlement_value defaults to 0 when the binary /markets
                    # payload omits it — treat that as "unset" so the $1/$0
                    # result fallback kicks in.
                    value = market.settlement_value if market.settlement_value > ZERO else None
                    settled_price = settlement_price(
                        market.result,
                        side,
                        avg_entry_price=p.avg_entry_price,
                        settlement_value=value,
                    )
                    if settled_price is not None:
                        enriched.append(_with_timing(enrich_position(p, settled_price), market))
                        continue

                # Closed markets with empty order books: skip stale fallbacks.
                # Prevents phantom equity from last_price/complement when
                # trading ended but settlement hasn't occurred yet.
                if market.status == MarketStatus.CLOSED:
                    bid = market.yes_bid if side == ContractSide.YES else market.no_bid
                    ask = market.yes_ask if side == ContractSide.YES else market.no_ask
                    if bid <= ZERO and ask <= ZERO:
                        enriched.append(_with_timing(p, market))
                        continue

                # Active/closed markets: use price fallback chain
                bid = market.yes_bid if side == ContractSide.YES else market.no_bid
                price = _resolve_price(market, side)
                if price > ZERO:
                    if bid <= ZERO:
                        logger.debug(
                            "enrichment_price_fallback",
                            ticker=ticker,
                            side=side.value,
                            resolved_price=str(price),
                        )
                    enriched.append(_with_timing(enrich_position(p, price), market))
                    continue
                enriched.append(_with_timing(p, market))
                continue
        enriched.append(p)
    return enriched
