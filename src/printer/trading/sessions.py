"""US-equity trading-session classification, anchored to the Alpaca calendar.

The Alpaca clock reports only the regular session (09:30-16:00 ET). To know
whether the pre-market, after-hours, or overnight (Blue Ocean ATS) session is
live, we derive the session from the trading calendar's real per-day boundaries
plus the fixed overnight window. All wall-clock comparisons are in Eastern Time.
"""

from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import structlog

from printer.support.utils import error_text
from printer.trading.models import MarketClock, MarketSession, TradingDay

if TYPE_CHECKING:
    from printer.brokers.base import StockBroker

logger = structlog.get_logger()

ET = ZoneInfo("America/New_York")

# Blue Ocean ATS overnight session: a fixed 20:00-04:00 ET, the full 8h even on
# half-days (the trading calendar does not enumerate these bounds).
# https://docs.alpaca.markets/us/docs/245-trading
_OVERNIGHT_OPEN = time(20, 0)
_OVERNIGHT_CLOSE = time(4, 0)
_DEFAULT_PRE_OPEN = time(4, 0)
_DEFAULT_POST_CLOSE = time(20, 0)

# Calendar window classify_session needs around `now` to resolve the overnight
# evening/morning bands (which look one trading day forward/back) with margin.
_CALENDAR_LOOKBACK_DAYS = 4
_CALENDAR_LOOKAHEAD_DAYS = 6
# Calendar span searched for the latest completed session: longer than any closure on record.
_COMPLETED_SESSION_LOOKBACK = timedelta(days=14)


def _parse_hhmm(value: str) -> time:
    """Parse Alpaca's 'HHMM' or 'HH:MM' Eastern-Time string.

    Splits on the colon (or last two digits for the colon-less form) so a
    non-zero-padded hour like '9:30' parses instead of mis-slicing to '93'.
    """
    parts = value.split(":")
    hh, mm = (parts[0], parts[1]) if len(parts) >= 2 else (value[:-2], value[-2:])
    return time(int(hh), int(mm))


def trading_date(ts: datetime) -> date:
    """ET calendar date a timestamp belongs to — the market date rolls at ET midnight."""
    return ts.astimezone(ET).date()


def et_midnight(day: date) -> datetime:
    """UTC instant a market date opens — ET midnight, the boundary dates are read on."""
    return datetime(day.year, day.month, day.day, tzinfo=ET).astimezone(UTC)


def trade_date_start(day: date) -> datetime:
    """UTC instant trade date *day* begins: 20:00 ET the evening before, when its
    overnight session opens. A fill before it trades on an earlier date."""
    return datetime.combine(day - timedelta(days=1), _OVERNIGHT_OPEN, ET).astimezone(UTC)


def trading_day_anchor(now: datetime) -> datetime:
    """UTC instant of the most recent ET midnight — the start of today's market date.

    Used as the per-session "today" P&L boundary. ET (not UTC) so the day rolls at a
    sensible US time; uniform across stocks, crypto, and prediction markets so the
    cross-session "Today" aggregate sums over one coherent wall-clock window.
    """
    return et_midnight(trading_date(now))


def calendar_window(at: datetime) -> tuple[str, str]:
    """``(start, end)`` YYYY-MM-DD ET dates to fetch for classifying the session at ``at``."""
    et_date = at.astimezone(ET).date()
    return (
        (et_date - timedelta(days=_CALENDAR_LOOKBACK_DAYS)).isoformat(),
        (et_date + timedelta(days=_CALENDAR_LOOKAHEAD_DAYS)).isoformat(),
    )


def latest_completed_session_open(now: datetime, calendar: list[TradingDay]) -> datetime:
    """When the newest regular session in *calendar* that closed by *now* opened."""
    closed = [
        d
        for d in calendar
        if datetime.combine(date.fromisoformat(d.date), _parse_hhmm(d.close_time), ET) <= now
    ]
    if not closed:
        raise ValueError(f"No trading session closed by {now.isoformat()} in the calendar")
    day = max(closed, key=lambda d: d.date)
    return datetime.combine(date.fromisoformat(day.date), _parse_hhmm(day.open_time), ET)


async def fetch_latest_session_open(stock_broker: StockBroker) -> datetime:
    """When the latest completed regular session opened, read from the broker's calendar."""
    now = datetime.now(UTC)
    calendar = await stock_broker.get_calendar(
        start=trading_date(now - _COMPLETED_SESSION_LOOKBACK).isoformat(),
        end=trading_date(now).isoformat(),
    )
    return latest_completed_session_open(now, calendar)


def classify_session(now: datetime, calendar: list[TradingDay]) -> MarketSession:
    """Classify the current US-equity session from an aware timestamp + calendar.

    Within-day bands use each trading day's real open/close/session_open/
    session_close, so half-days resolve exactly. The overnight band is the fixed
    20:00-04:00 ET window gated on real trading nights: the evening side runs
    only when the next day trades; the morning side only when today trades.
    """
    et = now.astimezone(ET)
    by_date = {d.date: d for d in calendar}
    t = et.time()
    today_iso = et.date().isoformat()

    # Overnight morning (00:00-04:00 ET) belongs to today's session.
    if t < _OVERNIGHT_CLOSE:
        return MarketSession.OVERNIGHT if today_iso in by_date else MarketSession.CLOSED

    # Overnight evening (>=20:00 ET) belongs to the next trading day's session.
    if t >= _OVERNIGHT_OPEN:
        tomorrow = (et.date() + timedelta(days=1)).isoformat()
        return MarketSession.OVERNIGHT if tomorrow in by_date else MarketSession.CLOSED

    # Daytime bands (04:00-20:00 ET) require today to be a trading day.
    today = by_date.get(today_iso)
    if today is None:
        return MarketSession.CLOSED
    reg_open = _parse_hhmm(today.open_time)
    reg_close = _parse_hhmm(today.close_time)
    pre_open = _parse_hhmm(today.session_open) if today.session_open else _DEFAULT_PRE_OPEN
    post_close = _parse_hhmm(today.session_close) if today.session_close else _DEFAULT_POST_CLOSE

    if reg_open <= t < reg_close:
        return MarketSession.REGULAR
    if pre_open <= t < reg_open:
        return MarketSession.PRE_MARKET
    if reg_close <= t < post_close:
        return MarketSession.AFTER_HOURS
    return MarketSession.CLOSED


def overnight_session_date(now: datetime) -> date:
    """ET date identifying the overnight session active at ``now`` — its opening evening.

    The overnight session spans midnight (20:00 ET → 04:00 ET next day), so the
    early-morning hours belong to the prior evening's session.
    """
    et = now.astimezone(ET)
    if et.time() < _OVERNIGHT_CLOSE:
        return et.date() - timedelta(days=1)
    return et.date()


def uses_overnight_feed(now: datetime) -> bool:
    """Whether stock market-data requests should target the overnight feed.

    A pure wall-clock 20:00-04:00 ET check (no calendar) — kept low-level so the
    data client needn't reach the trading-API calendar. Decision-bearing logic
    (prompt, watcher gating) uses calendar-anchored ``classify_session`` instead.
    On a non-session night the overnight feed returns a stale (but timestamped)
    quote rather than self-correcting; callers judge staleness from the timestamp.
    """
    t = now.astimezone(ET).time()
    return t >= _OVERNIGHT_OPEN or t < _OVERNIGHT_CLOSE


async def resolve_market_session(
    stock_broker: StockBroker, clock: MarketClock
) -> MarketSession | None:
    """Classify the live equity session for ``clock``; ``None`` if it can't be determined.

    ``is_open`` ⟺ the regular session, resolved without a calendar round-trip; only a
    closed clock needs the calendar to tell pre-market/after-hours/overnight/closed apart.
    Best-effort: a calendar hiccup degrades to ``None`` so callers fall back to the clock.
    """
    if clock.is_open:
        return MarketSession.REGULAR
    try:
        start, end = calendar_window(clock.timestamp)
        calendar = await stock_broker.get_calendar(start=start, end=end)
        return classify_session(clock.timestamp, calendar)
    except Exception as e:
        logger.warning("market_session_classify_failed", error=error_text(e))
        return None
