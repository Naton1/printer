"""Multi-timeframe technical structure for broad-market indices and held positions.

Fetches 1Hour/1Day/1Week bars per symbol and computes a technical snapshot at
each timeframe (reusing :func:`printer.trading.technicals.compute_technicals`),
plus period returns (1d/1w/1m/3m) and the 52-week range. Injected into the
cycle prompt as a timestamped structural snapshot — every snapshot carries its
``fetched_at`` so the prompt can show its age and the agent can judge staleness
(and pull finer/fresher data via ``get_stock_technicals`` when its cadence
needs it).

Best-effort: a failed symbol or timeframe is omitted, never raised. Cached
per-symbol in-memory with a short TTL so a frequently-waking session doesn't
re-fetch every cycle, while staying fresh enough that even fast (sub-TTL)
cadences see at most a few minutes of drift. The cache is keyed by symbol
alone (the data is global), so concurrent sessions share it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import structlog
from pydantic import BaseModel, ConfigDict

from printer.brokers import classify_symbol, market_data_for
from printer.config import Settings
from printer.support.cache import TtlCacheMany
from printer.support.types import MarketType
from printer.support.utils import ZERO, Dec, error_text, underlying_symbol
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import Bar, Position
from printer.trading.technicals import TechnicalSnapshot, compute_technicals

logger = structlog.get_logger(__name__)

# Bar depth per timeframe. Daily covers SMA200 (200) + the 3m return lookback
# (~63 trading days) with headroom; weekly covers a 52-week range + 20w SMA;
# hourly covers RSI/EMA21 with room for an intraday read.
_DAILY_LIMIT = 260
_WEEKLY_LIMIT = 60
_HOURLY_LIMIT = 200

# Alpaca's bars endpoint returns nothing without a start, so bound each request
# to a window comfortably older than `limit` bars (sort=desc + limit still caps
# the count; the window only sets the floor). Generous so weekends/holidays and
# crypto's 24/7 cadence still clear the limit.
_DAILY_LOOKBACK = timedelta(days=400)
_WEEKLY_LOOKBACK = timedelta(days=450)
_HOURLY_LOOKBACK = timedelta(days=60)

_FETCH_TIMEOUT_SECONDS = 8.0
# Short enough that even a sub-interval scalper sees only minutes of drift on
# the hourly read (and the prompt shows each snapshot's age regardless). Daily/
# weekly tolerate this easily; refetching them this often is cheap.
_CACHE_TTL_SECONDS = 300  # 5 min

# Largest N positions (by |market value|) that get an inline tech line in the
# prompt. Shared by the cycle's live-state fetch (fetch set) and the builder
# (render set).
MAX_POSITION_TECH = 15

# Period-return tolerances: the reference bar must fall within this many days of
# the target lookback, else the return is omitted (avoids labelling a 1-month
# move "3m" when history is short). Mirrors the macro snapshot's _nearest bound.
_TOL_1W_DAYS = 4
_TOL_1M_DAYS = 12
_TOL_3M_DAYS = 35


class SymbolTechSnapshot(BaseModel):
    """Multi-timeframe technical structure for a single symbol."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    price: Dec
    fetched_at: datetime
    change_1d: float | None = None
    change_1w: float | None = None
    change_1m: float | None = None
    change_3m: float | None = None
    high_52w: Dec | None = None
    low_52w: Dec | None = None
    rvol: float | None = None  # prior full session's volume / its 20-session average
    tech_1h: TechnicalSnapshot | None = None
    tech_1d: TechnicalSnapshot | None = None
    tech_1w: TechnicalSnapshot | None = None


# ── Return / range helpers ──────────────────────────────────────────────────


def _pct_change_1d(bars: list[Bar]) -> float | None:
    """Latest close vs the immediately prior bar — the overview's daily-bar change."""
    if len(bars) < 2:
        return None
    prev = bars[-2].close
    if prev <= ZERO:
        return None
    return float((bars[-1].close - prev) / prev)


def _pct_change(bars: list[Bar], target_days: int, tol_days: int) -> float | None:
    """Latest close vs the bar nearest *target_days* before it (within *tol_days*).

    Date-based rather than index-based so it works for both stocks (trading days)
    and crypto (calendar days) without separate offsets.
    """
    if len(bars) < 2:
        return None
    last = bars[-1]
    target = last.timestamp - timedelta(days=target_days)
    best_delta: float | None = None
    best_close: Decimal | None = None
    for b in bars[:-1]:
        delta = abs((b.timestamp - target).total_seconds())
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_close = b.close
    if best_delta is None or best_close is None:
        return None
    if best_delta > tol_days * 86400:
        return None
    if best_close <= ZERO:
        return None
    return float((last.close - best_close) / best_close)


# A 52-week range is only labelled as such with a full year of history; a
# short window (newly-listed / thin coverage) would otherwise be mislabelled.
_WEEKS_PER_YEAR = 52
_TRADING_DAYS_PER_YEAR = 252


def _high_52w(weekly_bars: list[Bar], daily_bars: list[Bar]) -> Decimal | None:
    """52-week high from weekly closes (market-agnostic); falls back to ~1y of dailies.

    Uses closes, not intraday highs: a single erroneous high/low tick (common in
    free-tier OHLCV) would otherwise blow up the range. Returns None unless a
    full year of history exists, so a short window is never mislabelled "52w".
    """
    if len(weekly_bars) >= _WEEKS_PER_YEAR:
        return max(b.close for b in weekly_bars[-_WEEKS_PER_YEAR:])
    if len(daily_bars) >= _TRADING_DAYS_PER_YEAR:
        return max(b.close for b in daily_bars[-_TRADING_DAYS_PER_YEAR:])
    return None


def _low_52w(weekly_bars: list[Bar], daily_bars: list[Bar]) -> Decimal | None:
    """52-week low from weekly closes (market-agnostic); falls back to ~1y of dailies.

    Uses closes for robustness — see :func:`_high_52w`. Returns None unless a
    full year of history exists.
    """
    if len(weekly_bars) >= _WEEKS_PER_YEAR:
        return min(b.close for b in weekly_bars[-_WEEKS_PER_YEAR:])
    if len(daily_bars) >= _TRADING_DAYS_PER_YEAR:
        return min(b.close for b in daily_bars[-_TRADING_DAYS_PER_YEAR:])
    return None


_RVOL_WINDOW = 20


def _rvol(daily_bars: list[Bar]) -> float | None:
    """Prior full session's volume relative to its trailing 20-session average.

    Uses ``bars[-2]`` — the last guaranteed-complete session — because
    ``bars[-1]`` may be an in-progress (partial) day whose volume would read
    misleadingly low against a full-day average.
    """
    if len(daily_bars) < _RVOL_WINDOW + 2:
        return None
    ref = daily_bars[-2].volume
    window = daily_bars[-(_RVOL_WINDOW + 2) : -2]
    avg = sum((b.volume for b in window), ZERO) / len(window)
    if avg <= ZERO:
        return None
    return float(ref / avg)


# ── Position-symbol selection ───────────────────────────────────────────────


def _abs_market_value(p: Position) -> Decimal:
    """Position size for ranking — market value if enriched, else cost basis."""
    value = p.market_value if p.market_value is not None else p.cost_basis
    return abs(value)


def tech_eligible_underlyings(
    positions: Sequence[Position], *, limit: int, exclude: set[str] | None = None
) -> list[str]:
    """Underlyings of the top-*limit* non-prediction positions by |market value|.

    Options collapse to their underlying (one fetch per underlying, deduped,
    order preserved). Underlyings in *exclude* (e.g. broad-market indices, which
    are fetched and rendered separately) are skipped before the cap. Used by
    both the cycle's live-state fetch (to build the fetch set) and the prompt
    builder (to decide which positions render a tech line) so the two never
    diverge.
    """
    skip = exclude or set()
    ranked = sorted(positions, key=_abs_market_value, reverse=True)
    out: list[str] = []
    seen: set[str] = set()
    for p in ranked:
        if classify_symbol(p.symbol) == MarketType.PREDICTION:
            continue
        under = underlying_symbol(p.symbol)
        if under in seen or under in skip:
            continue
        seen.add(under)
        out.append(under)
        if len(out) >= limit:
            break
    return out


# Per-symbol cache: global (the data is global; sessions share it), keyed by
# symbol, fetched in one batch per cycle, serve-stale on per-symbol failure.
_cache: TtlCacheMany[SymbolTechSnapshot] = TtlCacheMany(_CACHE_TTL_SECONDS, name="symbol_tech")


# ── Fetchers ────────────────────────────────────────────────────────────────


async def _fetch_one(client: MarketDataProtocol, symbol: str) -> SymbolTechSnapshot | None:
    """Fetch 1h/1d/1w bars for one symbol and assemble its snapshot. None on failure."""
    now = datetime.now(UTC)
    try:
        async with asyncio.timeout(_FETCH_TIMEOUT_SECONDS):
            daily_r, weekly_r, hourly_r = await asyncio.gather(
                client.get_bars(
                    symbol, timeframe="1Day", start=now - _DAILY_LOOKBACK, limit=_DAILY_LIMIT
                ),
                client.get_bars(
                    symbol, timeframe="1Week", start=now - _WEEKLY_LOOKBACK, limit=_WEEKLY_LIMIT
                ),
                client.get_bars(
                    symbol, timeframe="1Hour", start=now - _HOURLY_LOOKBACK, limit=_HOURLY_LIMIT
                ),
                return_exceptions=True,
            )
    except Exception as e:
        logger.debug("symbol_tech_fetch_failed", symbol=symbol, error=error_text(e))
        return None

    daily = daily_r if isinstance(daily_r, list) else []
    weekly = weekly_r if isinstance(weekly_r, list) else []
    hourly = hourly_r if isinstance(hourly_r, list) else []
    if not daily:
        # Daily is the anchor (price, returns, daily technicals). Without it,
        # skip the symbol rather than render a partial line.
        return None

    return SymbolTechSnapshot(
        symbol=symbol,
        price=daily[-1].close,
        fetched_at=datetime.now(UTC),
        change_1d=_pct_change_1d(daily),
        change_1w=_pct_change(daily, 7, _TOL_1W_DAYS),
        change_1m=_pct_change(daily, 30, _TOL_1M_DAYS),
        change_3m=_pct_change(daily, 91, _TOL_3M_DAYS),
        high_52w=_high_52w(weekly, daily),
        low_52w=_low_52w(weekly, daily),
        rvol=_rvol(daily),
        tech_1h=compute_technicals(hourly, symbol, "1Hour") if hourly else None,
        tech_1d=compute_technicals(daily, symbol, "1Day"),
        tech_1w=compute_technicals(weekly, symbol, "1Week") if weekly else None,
    )


async def _fetch_uncached(
    settings: Settings,
    symbols: list[str],
    market_data: Mapping[MarketType, MarketDataProtocol],
) -> dict[str, SymbolTechSnapshot]:
    """Fetch snapshots for *symbols* not in cache. Builds missing clients, closes its own."""
    md = dict(market_data)
    owned: list[MarketDataProtocol] = []

    by_market: dict[MarketType, list[str]] = {}
    for sym in symbols:
        mt = classify_symbol(sym)
        if mt is None or mt == MarketType.PREDICTION:
            continue
        by_market.setdefault(mt, []).append(sym)

    try:
        for mt in by_market:
            if mt not in md:
                client = market_data_for(settings, mt)
                if client is not None:
                    md[mt] = client
                    owned.append(client)

        tasks: list[asyncio.Task[SymbolTechSnapshot | None]] = []
        order: list[str] = []
        for mt, syms in by_market.items():
            client = md.get(mt)
            if client is None:
                continue
            for sym in syms:
                tasks.append(asyncio.ensure_future(_fetch_one(client, sym)))
                order.append(sym)

        if not tasks:
            return {}

        results = await asyncio.gather(*tasks, return_exceptions=True)
        out: dict[str, SymbolTechSnapshot] = {}
        for sym, r in zip(order, results, strict=True):
            if isinstance(r, BaseException):
                logger.debug("symbol_tech_failed", symbol=sym, error=error_text(r))
                continue
            if r is not None:
                out[sym] = r
        return out
    finally:
        for client in owned:
            with contextlib.suppress(Exception):
                await client.close()


async def fetch_symbol_tech(
    settings: Settings,
    symbols: Sequence[str],
    *,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> dict[str, SymbolTechSnapshot]:
    """Return multi-timeframe technicals for *symbols*, fresh-cached per symbol.

    Best-effort: returns whatever could be fetched or served from cache. Never
    raises. Symbols whose market has no data client (or that are prediction
    markets) are silently skipped.
    """
    md = dict(market_data or {})
    return await _cache.get_many(symbols, lambda stale: _fetch_uncached(settings, stale, md))
