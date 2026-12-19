"""Tests for calendar-anchored market-session classification."""

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from printer.trading.models import MarketClock, MarketSession, TradingDay
from printer.trading.sessions import (
    calendar_window,
    classify_session,
    latest_completed_session_open,
    overnight_session_date,
    resolve_market_session,
    uses_overnight_feed,
)

ET = ZoneInfo("America/New_York")


def _day(
    date: str,
    *,
    open_time: str = "09:30",
    close_time: str = "16:00",
    session_open: str | None = "0400",
    session_close: str | None = "2000",
) -> TradingDay:
    return TradingDay(
        date=date,
        open_time=open_time,
        close_time=close_time,
        session_open=session_open,
        session_close=session_close,
    )


def _et(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ET)


# A normal trading week: Mon 2026-06-22 .. Tue 2026-06-30 (incl. the next Mon/Tue).
_NORMAL_WEEK = [
    _day("2026-06-22"),
    _day("2026-06-23"),
    _day("2026-06-24"),
    _day("2026-06-25"),
    _day("2026-06-26"),
    _day("2026-06-29"),
    _day("2026-06-30"),
]


class TestNormalDayBands:
    def test_pre_market(self) -> None:
        assert classify_session(_et(2026, 6, 24, 5), _NORMAL_WEEK) is MarketSession.PRE_MARKET

    def test_regular(self) -> None:
        assert classify_session(_et(2026, 6, 24, 10), _NORMAL_WEEK) is MarketSession.REGULAR

    def test_after_hours(self) -> None:
        assert classify_session(_et(2026, 6, 24, 17), _NORMAL_WEEK) is MarketSession.AFTER_HOURS

    def test_overnight_evening(self) -> None:
        assert classify_session(_et(2026, 6, 24, 21), _NORMAL_WEEK) is MarketSession.OVERNIGHT

    def test_overnight_morning(self) -> None:
        assert classify_session(_et(2026, 6, 24, 2), _NORMAL_WEEK) is MarketSession.OVERNIGHT

    def test_band_boundaries(self) -> None:
        # 04:00 pre-market; 09:30 regular; 16:00 after-hours; 20:00 overnight.
        assert classify_session(_et(2026, 6, 24, 3, 59), _NORMAL_WEEK) is MarketSession.OVERNIGHT
        assert classify_session(_et(2026, 6, 24, 4, 0), _NORMAL_WEEK) is MarketSession.PRE_MARKET
        assert classify_session(_et(2026, 6, 24, 9, 29), _NORMAL_WEEK) is MarketSession.PRE_MARKET
        assert classify_session(_et(2026, 6, 24, 9, 30), _NORMAL_WEEK) is MarketSession.REGULAR
        assert classify_session(_et(2026, 6, 24, 15, 59), _NORMAL_WEEK) is MarketSession.REGULAR
        assert classify_session(_et(2026, 6, 24, 16, 0), _NORMAL_WEEK) is MarketSession.AFTER_HOURS
        assert classify_session(_et(2026, 6, 24, 19, 59), _NORMAL_WEEK) is MarketSession.AFTER_HOURS
        assert classify_session(_et(2026, 6, 24, 20, 0), _NORMAL_WEEK) is MarketSession.OVERNIGHT

    def test_utc_input_is_converted(self) -> None:
        # 2026-06-24 18:00 UTC == 14:00 EDT -> regular.
        assert (
            classify_session(datetime(2026, 6, 24, 18, tzinfo=UTC), _NORMAL_WEEK)
            is MarketSession.REGULAR
        )


class TestWeekendBoundaries:
    def test_friday_evening_closed(self) -> None:
        # Fri 20:00 -> tomorrow (Sat) is not a trading day -> no overnight.
        assert classify_session(_et(2026, 6, 26, 21), _NORMAL_WEEK) is MarketSession.CLOSED

    def test_saturday_closed(self) -> None:
        assert classify_session(_et(2026, 6, 27, 2), _NORMAL_WEEK) is MarketSession.CLOSED
        assert classify_session(_et(2026, 6, 27, 10), _NORMAL_WEEK) is MarketSession.CLOSED

    def test_sunday_evening_opens_overnight(self) -> None:
        # Sun 20:00 -> tomorrow (Mon 06-29) trades -> overnight, even though Sunday is absent.
        assert classify_session(_et(2026, 6, 28, 21), _NORMAL_WEEK) is MarketSession.OVERNIGHT

    def test_monday_morning_overnight(self) -> None:
        assert classify_session(_et(2026, 6, 29, 2), _NORMAL_WEEK) is MarketSession.OVERNIGHT


# Half-day: Fri 2026-11-27 (close 13:00, session_close 17:00). Thanksgiving 11-26 is absent.
_HALF_DAY_WEEK = [
    _day("2026-11-25"),
    _day("2026-11-27", close_time="13:00", session_close="1700"),
    _day("2026-11-30"),
]


class TestHalfDay:
    def test_after_hours_uses_real_early_close(self) -> None:
        assert classify_session(_et(2026, 11, 27, 14), _HALF_DAY_WEEK) is MarketSession.AFTER_HOURS

    def test_gap_after_early_post_close_is_closed(self) -> None:
        # 17:00 post-close .. 20:00 overnight open -> no venue open.
        assert classify_session(_et(2026, 11, 27, 18), _HALF_DAY_WEEK) is MarketSession.CLOSED

    def test_friday_half_day_evening_closed(self) -> None:
        # 11-27 is a Friday; tomorrow (Sat) absent -> no overnight.
        assert classify_session(_et(2026, 11, 27, 21), _HALF_DAY_WEEK) is MarketSession.CLOSED

    def test_overnight_into_half_day_runs_full(self) -> None:
        # Thanksgiving night (11-26 absent) into the half-day morning: tomorrow 11-27 trades.
        assert classify_session(_et(2026, 11, 26, 22), _HALF_DAY_WEEK) is MarketSession.OVERNIGHT
        assert classify_session(_et(2026, 11, 27, 2), _HALF_DAY_WEEK) is MarketSession.OVERNIGHT


# Holiday: Fri 2026-07-03 (observed July 4) is absent.
_HOLIDAY_WEEK = [
    _day("2026-07-02"),
    _day("2026-07-06"),
    _day("2026-07-07"),
]


class TestHoliday:
    def test_eve_evening_no_overnight(self) -> None:
        # 07-02 evening -> tomorrow 07-03 is a holiday (absent) -> closed.
        assert classify_session(_et(2026, 7, 2, 21), _HOLIDAY_WEEK) is MarketSession.CLOSED

    def test_holiday_fully_closed(self) -> None:
        assert classify_session(_et(2026, 7, 3, 2), _HOLIDAY_WEEK) is MarketSession.CLOSED
        assert classify_session(_et(2026, 7, 3, 10), _HOLIDAY_WEEK) is MarketSession.CLOSED

    def test_sunday_into_monday_after_holiday(self) -> None:
        assert classify_session(_et(2026, 7, 5, 21), _HOLIDAY_WEEK) is MarketSession.OVERNIGHT
        assert classify_session(_et(2026, 7, 6, 2), _HOLIDAY_WEEK) is MarketSession.OVERNIGHT


class TestTimezoneOffsets:
    def test_est_winter_day(self) -> None:
        # Mon 2026-01-05 10:00 EST -> regular (exercises the EST offset).
        cal = [_day("2026-01-05"), _day("2026-01-06")]
        assert classify_session(_et(2026, 1, 5, 10), cal) is MarketSession.REGULAR

    def test_edt_overnight_after_spring_forward(self) -> None:
        # Mon 2026-03-09 (day after spring-forward) 02:30 EDT exists -> overnight morning.
        cal = [_day("2026-03-06"), _day("2026-03-09"), _day("2026-03-10")]
        assert classify_session(_et(2026, 3, 9, 2, 30), cal) is MarketSession.OVERNIGHT


class TestMissingSessionFields:
    def test_defaults_to_standard_extended_bounds(self) -> None:
        cal = [_day("2026-06-24", session_open=None, session_close=None)]
        assert classify_session(_et(2026, 6, 24, 5), cal) is MarketSession.PRE_MARKET
        assert classify_session(_et(2026, 6, 24, 18), cal) is MarketSession.AFTER_HOURS

    def test_non_zero_padded_times_parse(self) -> None:
        # A non-zero-padded open ("9:30") must parse, not mis-slice to hour 93 and blank the day.
        cal = [_day("2026-06-24", open_time="9:30", session_open="400")]
        assert classify_session(_et(2026, 6, 24, 5), cal) is MarketSession.PRE_MARKET
        assert classify_session(_et(2026, 6, 24, 10), cal) is MarketSession.REGULAR


class TestCalendarWindow:
    def test_spans_lookback_and_lookahead(self) -> None:
        start, end = calendar_window(_et(2026, 6, 24, 12))
        assert (start, end) == ("2026-06-20", "2026-06-30")  # -4 / +6 days

    def test_uses_et_date_across_utc_boundary(self) -> None:
        # 2026-06-25 02:00 UTC == 2026-06-24 22:00 ET, so the ET date is the 24th.
        start, end = calendar_window(datetime(2026, 6, 25, 2, tzinfo=UTC))
        assert (start, end) == ("2026-06-20", "2026-06-30")


class TestOvernightSessionDate:
    def test_evening_is_its_own_date(self) -> None:
        assert overnight_session_date(_et(2026, 6, 24, 22)) == date(2026, 6, 24)
        assert overnight_session_date(_et(2026, 6, 24, 20, 0)) == date(2026, 6, 24)

    def test_morning_belongs_to_prior_evening(self) -> None:
        # 00:00-04:00 ET belongs to the session that opened the previous evening.
        assert overnight_session_date(_et(2026, 6, 25, 0, 1)) == date(2026, 6, 24)
        assert overnight_session_date(_et(2026, 6, 25, 2, 0)) == date(2026, 6, 24)
        assert overnight_session_date(_et(2026, 6, 25, 3, 59)) == date(2026, 6, 24)


class TestUsesOvernightFeed:
    def test_inside_window(self) -> None:
        assert uses_overnight_feed(_et(2026, 6, 24, 21)) is True
        assert uses_overnight_feed(_et(2026, 6, 24, 2)) is True

    def test_outside_window(self) -> None:
        assert uses_overnight_feed(_et(2026, 6, 24, 10)) is False  # regular
        assert uses_overnight_feed(_et(2026, 6, 24, 17)) is False  # after-hours

    def test_pre_and_post_market_stay_off_overnight_feed(self) -> None:
        # Pre-market (4:00-9:30) and after-hours (16:00-20:00) use the account default
        # feed (SIP/IEX), not the overnight feed — the 04:00/20:00 boundaries are exclusive.
        assert uses_overnight_feed(_et(2026, 6, 24, 4, 0)) is False  # pre-market open
        assert uses_overnight_feed(_et(2026, 6, 24, 6, 30)) is False  # mid pre-market
        assert uses_overnight_feed(_et(2026, 6, 24, 19, 59)) is False  # late after-hours
        assert uses_overnight_feed(_et(2026, 6, 24, 20, 0)) is True  # overnight opens


class _FakeCalendarBroker:
    def __init__(self, calendar: list[TradingDay], *, error: bool = False) -> None:
        self._calendar = calendar
        self._error = error

    async def get_calendar(self, *, start: str, end: str) -> list[TradingDay]:
        if self._error:
            raise RuntimeError("calendar unavailable")
        return self._calendar


def _clock(ts: datetime, *, is_open: bool = False) -> MarketClock:
    return MarketClock(timestamp=ts, is_open=is_open, next_open=ts, next_close=ts)


class TestResolveMarketSession:
    async def test_returns_classified_session(self) -> None:
        broker = _FakeCalendarBroker(_NORMAL_WEEK)
        result = await resolve_market_session(broker, _clock(_et(2026, 6, 24, 21)))  # type: ignore[arg-type]
        assert result is MarketSession.OVERNIGHT

    async def test_open_clock_is_regular_without_calendar(self) -> None:
        # is_open ⟺ the regular session; the calendar (which would raise here) is not consulted.
        broker = _FakeCalendarBroker([], error=True)
        clock = _clock(_et(2026, 6, 24, 12), is_open=True)
        result = await resolve_market_session(broker, clock)  # type: ignore[arg-type]
        assert result is MarketSession.REGULAR

    async def test_degrades_to_none_on_calendar_error(self) -> None:
        broker = _FakeCalendarBroker([], error=True)
        result = await resolve_market_session(broker, _clock(_et(2026, 6, 24, 21)))  # type: ignore[arg-type]
        assert result is None


class TestLatestCompletedSessionOpen:
    def test_during_a_session_the_prior_day_is_the_latest_completed(self) -> None:
        assert latest_completed_session_open(_et(2026, 6, 29, 10), _NORMAL_WEEK) == _et(
            2026, 6, 26, 9, 30
        )

    def test_after_the_close_today_is_completed(self) -> None:
        assert latest_completed_session_open(_et(2026, 6, 29, 16), _NORMAL_WEEK) == _et(
            2026, 6, 29, 9, 30
        )

    def test_half_day_completes_at_its_early_close(self) -> None:
        calendar = [_day("2026-11-25"), _day("2026-11-27", close_time="13:00")]
        assert latest_completed_session_open(_et(2026, 11, 27, 13, 30), calendar) == _et(
            2026, 11, 27, 9, 30
        )
