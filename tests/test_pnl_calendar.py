"""Tests for the day-by-day P&L calendar (store window, day bucketing, routes)."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI

from printer.dashboard.formatters import fmt_pnl_compact
from printer.dashboard.routes._calendar import (
    build_calendar_context,
    build_portfolio_calendar,
    build_session_calendar,
)
from printer.dashboard.routes._data import (
    LiveSessionMetrics,
    build_session_rows,
    build_summary,
    home_figures,
)
from printer.support.utils import AGGREGATE_SESSION_ID
from printer.tracking.metrics import daily_pnl
from printer.tracking.models import Session, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.sessions import ET, trading_date
from tests.conftest import dashboard_client as _client
from tests.helpers import (
    at_et,
    backdate_session,
    seed_cycle,
    seed_session,
    seed_snapshot_at,
)


def _cell(cal: dict[str, Any], day_num: int) -> dict[str, Any]:
    return next(
        c
        for week in cal["weeks"]
        for c in week["days"]
        if c["in_month"] and c["day_num"] == day_num
    )


class TestDailyPnl:
    def test_carry_forward_deltas(self):
        days = [date(2024, 6, 3), date(2024, 6, 4), date(2024, 6, 5)]
        series = [(at_et(days[0]), Decimal("110")), (at_et(days[2]), Decimal("90"))]
        result = daily_pnl(Decimal("100"), series, days)
        assert result == {days[0]: Decimal("10"), days[1]: None, days[2]: Decimal("-20")}

    def test_last_point_of_day_wins(self):
        day = date(2024, 6, 3)
        series = [(at_et(day, 10), Decimal("50")), (at_et(day, 15), Decimal("-25"))]
        assert daily_pnl(Decimal("0"), series, [day]) == {day: Decimal("-25")}

    def test_no_baseline_counts_from_zero(self):
        """A series born in the window starts at zero, its P&L at birth, so a first
        snapshot taken after a fill still counts that fill's move."""
        day = date(2024, 6, 3)
        series = [(at_et(day, 10), Decimal("5")), (at_et(day, 15), Decimal("12"))]
        assert daily_pnl(None, series, [day]) == {day: Decimal("12")}

    def test_empty_series_all_none(self):
        days = [date(2024, 6, 3), date(2024, 6, 4)]
        assert daily_pnl(Decimal("100"), [], days) == {days[0]: None, days[1]: None}

    def test_buckets_by_et_date(self):
        # 02:00 UTC June 16 is 22:00 ET June 15
        days = [date(2024, 6, 15), date(2024, 6, 16)]
        series = [(datetime(2024, 6, 16, 2, 0, tzinfo=UTC), Decimal("10"))]
        result = daily_pnl(Decimal("0"), series, days)
        assert result == {days[0]: Decimal("10"), days[1]: None}

    def test_fall_back_dst_bucketing(self):
        # 04:30 UTC Nov 4 2024 is 23:30 ET Nov 3 (EST after the fall-back)
        days = [date(2024, 11, 3), date(2024, 11, 4)]
        series = [(datetime(2024, 11, 4, 4, 30, tzinfo=UTC), Decimal("42"))]
        result = daily_pnl(Decimal("0"), series, days)
        assert result == {days[0]: Decimal("42"), days[1]: None}


class TestDeletedSession:
    async def test_a_deleted_session_leaves_overall_with_its_days(
        self, tracking_store: TrackingStore
    ) -> None:
        """Overall adds up the sessions it has, so deleting one takes its days out of
        every month, with no step on the day it went."""
        sid_a = await seed_session(tracking_store)
        sid_b = await seed_session(tracking_store)
        day1, day2 = date(2024, 6, 3), date(2024, 6, 4)
        await seed_snapshot_at(tracking_store, sid_a, at_et(day1), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid_b, at_et(day1), Decimal("50"))
        await seed_snapshot_at(tracking_store, sid_a, at_et(day2), Decimal("100"))

        await tracking_store.complete_session(sid_b, SessionStatus.STOPPED)
        assert await tracking_store.delete_session(sid_b)

        ids = [s.id for s in await tracking_store.list_sessions(limit=None)]
        cal = await build_calendar_context(tracking_store, ids, month="2024-06", cal_url="/x")
        assert _cell(cal, 3)["pnl"]["value"] == "+$100.00"
        assert _cell(cal, 4)["pnl"]["value"] == "$0.00"


class TestFmtPnlCompact:
    def test_ranges(self):
        assert fmt_pnl_compact(Decimal("0")) == "$0"
        assert fmt_pnl_compact(Decimal("4.523")) == "+$4.5"
        assert fmt_pnl_compact(Decimal("-450.4")) == "-$450"
        assert fmt_pnl_compact(Decimal("1234.56")) == "+$1.2k"
        assert fmt_pnl_compact(Decimal("-12345")) == "-$12k"


def _june_days() -> list[tuple[datetime, datetime]]:
    return [
        (
            datetime(2024, 6, d, tzinfo=ET).astimezone(UTC),
            (datetime(2024, 6, d, tzinfo=ET) + timedelta(days=1)).astimezone(UTC),
        )
        for d in range(1, 31)
    ]


class TestGetDailyCloses:
    async def test_baseline_and_each_days_last_snapshot(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        days = _june_days()
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 20)), Decimal("80"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 10), 9), Decimal("105"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 10), 23), Decimal("110"))
        await seed_snapshot_at(tracking_store, sid, days[-1][1], Decimal("999"))  # July 1

        baseline, closes = (await tracking_store.get_daily_closes([sid], days))[sid]
        assert baseline == Decimal("100")
        assert closes == [(at_et(date(2024, 6, 10), 23), Decimal("110"))]

    async def test_tied_timestamps_close_on_the_last_written(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        for pnl in ("1", "2", "3"):
            await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal(pnl))
        _, closes = (await tracking_store.get_daily_closes([sid], _june_days()))[sid]
        assert closes == [(at_et(date(2024, 6, 3)), Decimal("3"))]

    async def test_no_pre_window_snapshot(self, tracking_store: TrackingStore):
        sid, other = await seed_session(tracking_store), await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 5)), Decimal("7"))
        closes = await tracking_store.get_daily_closes([sid, other], _june_days())
        assert closes == {sid: (None, [(at_et(date(2024, 6, 5)), Decimal("7"))]), other: (None, [])}


class TestBuildCalendarContext:
    async def test_month_grid_and_totals(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("110"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 5)), Decimal("90"))

        cal = await build_calendar_context(tracking_store, [sid], month="2024-06", cal_url="/x")
        assert cal["month_label"] == "June 2024"
        assert cal["month_total"] == {"value": "-$10.00", "css_class": "negative"}
        assert _cell(cal, 3)["pnl"]["value"] == "+$10.00"
        assert _cell(cal, 4)["pnl"] is None
        assert _cell(cal, 5)["pnl"]["value"] == "-$20.00"
        # -20 is the month's max |pnl| → strongest shading
        assert _cell(cal, 5)["intensity_pct"] > _cell(cal, 3)["intensity_pct"]
        assert cal["is_current_month"] is False
        assert cal["prev_url"] == "/x?month=2024-05"
        assert cal["next_url"] == "/x?month=2024-07"
        assert cal["refresh_url"] == "/x?month=2024-06"
        assert all(len(week["days"]) == 7 for week in cal["weeks"])

    async def test_totals_add_up_the_days_as_shown(self, tracking_store: TrackingStore):
        """Three days of +0.004 each: a day is the change in the cumulative rounded to
        the cent, so the day it crosses a half cent shows +$0.01, and the week and month
        add up to the total's change as shown, +$0.01."""
        sid = await seed_session(tracking_store)
        for day, total in ((31, "100"), (3, "100.004"), (4, "100.008"), (5, "100.012")):
            month = 5 if day == 31 else 6
            await seed_snapshot_at(
                tracking_store, sid, at_et(date(2024, month, day)), Decimal(total)
            )

        cal = await build_calendar_context(tracking_store, [sid], month="2024-06", cal_url="/x")
        assert [_cell(cal, d)["pnl"]["value"] for d in (3, 4, 5)] == ["$0.00", "+$0.01", "$0.00"]
        assert cal["month_total"]["value"] == "+$0.01"
        assert [w["total"]["value"] for w in cal["weeks"] if w["total"]] == ["+$0.01"]

    async def test_strong_days_read_in_body_color(self, tracking_store: TrackingStore):
        """Red text on a strong tint of its own red loses contrast, so a strong day
        is marked to read in the body color; a faint day keeps its P&L color."""
        sid = await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("80"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 4)), Decimal("81"))

        cal = await build_calendar_context(tracking_store, [sid], month="2024-06", cal_url="/x")
        assert _cell(cal, 3)["strong"] is True
        assert _cell(cal, 4)["strong"] is False

    async def test_garbage_and_future_months_fall_back_to_current(
        self, tracking_store: TrackingStore
    ):
        sid = await seed_session(tracking_store)
        now_et = datetime.now(UTC).astimezone(ET)
        current_key = f"{now_et.year:04d}-{now_et.month:02d}"
        for month in ("garbage", "2024-13", "2999-01", ""):
            cal = await build_calendar_context(tracking_store, [sid], month=month, cal_url="/x")
            assert cal["refresh_url"] == f"/x?month={current_key}"
            assert cal["is_current_month"] is True
            assert cal["next_url"] is None  # can't navigate past the current month

    async def test_empty_month(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(tracking_store, [sid], month="2024-06", cal_url="/x")
        assert cal["month_total"] is None
        assert all(c["pnl"] is None for week in cal["weeks"] for c in week["days"])

    async def test_live_point_fills_today(self, tracking_store: TrackingStore):
        # No snapshots at all: without the live point today would be blank.
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(
            tracking_store, [sid], cal_url="/x", live_pnl={sid: Decimal("123")}
        )
        today_cell = next(c for week in cal["weeks"] for c in week["days"] if c["is_today"])
        # Born today, so the live point measures from zero.
        assert today_cell["pnl"]["value"] == "+$123.00"

    async def test_query_string_cal_url_appends(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(
            tracking_store, [sid], month="2024-06", cal_url="/x?sid=abc"
        )
        assert cal["refresh_url"] == "/x?sid=abc&month=2024-06"


def _months(first: date, last: date) -> list[str]:
    """Each ET month from *first*'s to *last*'s, as the calendar's ``month`` param."""
    months, (y, m) = [], (first.year, first.month)
    while (y, m) <= (last.year, last.month):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def _amount(shown: dict[str, str] | None) -> Decimal:
    return Decimal(shown["value"].replace("$", "").replace(",", "")) if shown else Decimal(0)


class TestReconcilesWithTheTiles:
    async def test_days_add_up_to_the_rows_and_tiles_to_the_cent(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ):
        """Worked by hand. *born* opens in the window with its first snapshot already at
        +0.08 (a fill before it), so its first day counts from zero: +1.00, not +0.92.
        *older* carries a baseline from before the window. Cumulatives sit off the cent,
        so days are differences of the rounded cumulative and add up to the rounded total.
        The aggregate series misses *born*'s 23:55 snapshot, which counts on its own day
        in *born*'s calendar and so in Overall's. Every Overall day is the sessions' days
        added up, and the calendars add up to the rows' and tiles' Total and Today."""
        today = trading_date(datetime.now(UTC))
        d1, d2 = today - timedelta(days=2), today - timedelta(days=1)
        born, older = await seed_session(tracking_store), await seed_session(tracking_store)
        await backdate_session(tracking_store, born, at_et(d1, 11))
        await backdate_session(tracking_store, older, at_et(d1 - timedelta(days=40)))
        for sid, when, total in (
            (older, at_et(d1 - timedelta(days=40)), "0"),
            (older, at_et(d1 - timedelta(days=39)), "3.333"),
            (born, at_et(d1, 12), "0.08"),
            (born, at_et(d1, 15), "1.004"),
            (older, at_et(d1, 16), "5.005"),
            (born, at_et(d2, 23) + timedelta(minutes=55), "2.016"),
            (older, at_et(d2, 16), "4.994"),
            (AGGREGATE_SESSION_ID, at_et(d1, 16), "6.009"),
            (AGGREGATE_SESSION_ID, at_et(d2, 23), "6.004"),
        ):
            await seed_snapshot_at(tracking_store, sid, when, Decimal(total))
        live = LiveSessionMetrics(pnl={born: Decimal("2.019"), older: Decimal("5")}, exposure={})

        async def _live(_store: object, sessions: list[Session], _clients: object):
            return LiveSessionMetrics(pnl={s.id: live.pnl[s.id] for s in sessions}, exposure={})

        monkeypatch.setattr("printer.dashboard.routes._calendar.fetch_live_metrics_batch", _live)
        sessions = await tracking_store.list_sessions(limit=None)
        clients = MagicMock()
        months = _months(d1 - timedelta(days=40), today)

        async def calendars(session: Session | None) -> list[dict[str, Any]]:
            cals = []
            for m in months:
                cal = (
                    await build_session_calendar(tracking_store, clients, session, month=m)
                    if session is not None
                    else await build_portfolio_calendar(tracking_store, clients, month=m)
                )
                # A month before the session's start clamps up to its first: it has
                # no days there.
                shown = date(int(m[:4]), int(m[5:]), 1).strftime("%B %Y")
                same = cal["month_label"] == shown
                cals.append(
                    cal
                    if same
                    else await build_calendar_context(tracking_store, [], month=m, cal_url="/x")
                )
            return cals

        overall = await calendars(None)
        per = {s.id: await calendars(s) for s in sessions}
        days = [
            (i, c["day_num"])
            for i, cal in enumerate(overall)
            for week in cal["weeks"]
            for c in week["days"]
            if c["in_month"]
        ]

        def shown(cal: dict[str, Any], day_num: int) -> Decimal:
            return _amount(_cell(cal, day_num)["pnl"])

        for i, day_num in days:
            assert shown(overall[i], day_num) == sum(
                (shown(p[i], day_num) for p in per.values()), Decimal(0)
            ), (months[i], day_num)
        d1_month = months.index(f"{d1.year:04d}-{d1.month:02d}")
        assert _cell(per[born][d1_month], d1.day)["pnl"]["value"] == "+$1.00"

        figures = await home_figures(tracking_store, sessions, live)
        summary = await build_summary(tracking_store, sessions, figures)
        rows = {r["id"]: r for r in await build_session_rows(tracking_store, sessions, figures)}
        today_month = months.index(f"{today.year:04d}-{today.month:02d}")
        for sid, cals in per.items():
            assert sum((_amount(c["month_total"]) for c in cals), Decimal(0)) == _amount(
                rows[sid]["pnl"]
            ), sid
            assert shown(cals[today_month], today.day) == _amount(rows[sid]["today_pnl"]), sid
        assert sum((_amount(c["month_total"]) for c in overall), Decimal(0)) == _amount(
            summary["total_pnl"]
        )
        assert shown(overall[today_month], today.day) == _amount(summary["today_pnl"])


class TestMonthFloor:
    async def test_prev_disabled_at_start_month(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        started = at_et(date(2024, 5, 20))
        cal = await build_calendar_context(
            tracking_store, [sid], month="2024-05", cal_url="/x", started_at=started
        )
        assert cal["prev_url"] is None
        cal = await build_calendar_context(
            tracking_store, [sid], month="2024-06", cal_url="/x", started_at=started
        )
        assert cal["prev_url"] == "/x?month=2024-05"

    async def test_pre_start_month_clamps_to_start_month(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(
            tracking_store,
            [sid],
            month="2024-01",
            cal_url="/x",
            started_at=at_et(date(2024, 5, 20)),
        )
        assert cal["month_label"] == "May 2024"
        assert cal["prev_url"] is None

    async def test_started_this_month_disables_all_nav(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(
            tracking_store, [sid], cal_url="/x", started_at=datetime.now(UTC)
        )
        assert cal["prev_url"] is None
        assert cal["next_url"] is None

    async def test_no_started_at_leaves_nav_unbounded(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cal = await build_calendar_context(tracking_store, [sid], month="2024-06", cal_url="/x")
        assert cal["prev_url"] == "/x?month=2024-05"


class TestCalendarRoutes:
    async def test_session_calendar_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid, at_et(date(2024, 5, 20)))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("110"))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/calendar?month=2024-06")
            assert resp.status_code == 200
            assert "June 2024" in resp.text
            assert "+$10.00" in resp.text
            # Past months are immutable — they don't join the 30s refresh.
            assert "hx-trigger" not in resp.text

    async def test_unknown_session_renders_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/sessions/nope/calendar")
            assert resp.status_code == 200
            assert resp.text == ""

    async def test_portfolio_calendar_aggregate_with_switcher(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid, at_et(date(2024, 5, 1)))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("0"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("25"))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/portfolio/calendar?month=2024-06")
            assert resp.status_code == 200
            assert "Overall" in resp.text
            assert "test-strategy" in resp.text  # session switcher entry
            assert "+$25.00" in resp.text
            # month nav keeps the aggregate scope (no sid in urls)
            assert f"sid={sid}" in resp.text  # only on the switcher button

            # The current month joins the 30s refresh (visibility-filtered).
            resp = await client.get("/partials/portfolio/calendar")
            assert 'hx-trigger="refresh[' in resp.text
            assert "from:body" in resp.text

    async def test_portfolio_calendar_session_scope(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid, at_et(date(2024, 5, 20)))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("140"))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/portfolio/calendar?month=2024-06&sid={sid}")
            assert resp.status_code == 200
            assert "+$40.00" in resp.text
            # month nav preserves the session scope
            assert f"sid={sid}&amp;month=2024-05" in resp.text

    async def test_portfolio_calendar_stopped_session_sid_still_renders(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        # A stopped session isn't in the switcher by default, but a direct sid
        # link (e.g. an old browser tab) still renders it as the active scope.
        sid = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid, at_et(date(2024, 5, 20)))
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 5, 31)), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, at_et(date(2024, 6, 3)), Decimal("175"))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/portfolio/calendar?month=2024-06&sid={sid}")
            assert resp.status_code == 200
            assert "+$75.00" in resp.text
            assert "test-strategy" in resp.text

    async def test_session_calendar_floors_at_session_start(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid, at_et(date(2024, 5, 20)))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/calendar?month=2024-04")
            assert resp.status_code == 200
            assert "May 2024" in resp.text  # pre-start month clamps up to the start month
            assert 'disabled aria-label="Previous month"' in resp.text

    async def test_portfolio_aggregate_floors_at_earliest_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        # Stopped sessions still count — the aggregate series includes their history.
        sid_a = await seed_session(tracking_store)
        sid_b = await seed_session(tracking_store)
        await backdate_session(tracking_store, sid_a, at_et(date(2024, 6, 10)))
        await backdate_session(tracking_store, sid_b, at_et(date(2024, 4, 3)))
        await tracking_store.complete_session(sid_b, SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/portfolio/calendar?month=2024-02")
            assert resp.status_code == 200
            assert "April 2024" in resp.text
            assert 'disabled aria-label="Previous month"' in resp.text

    async def test_session_page_calendar_open_by_default_streams_in(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The accordion is open by default but holds a stub that streams in
        after first paint — the today cell costs a live broker fetch, which
        must not block page render, nor run for a viewer who keeps it closed."""
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "Daily P&amp;L" in resp.text
            assert '<details class="pnl-cal-details" open>' in resp.text
            assert f'hx-get="/partials/sessions/{sid}/calendar"' in resp.text
            assert (
                "hx-trigger=\"load[this.closest('details').open] once, "
                "toggle[this.closest('details').open] from:closest details once\""
            ) in resp.text
            # No eager calendar markup in the full page.
            assert "pnl-calendar" not in resp.text

    async def test_calendar_refresh_pauses_while_collapsed(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The swapped-in partial's 30s refresh must not fire from inside a
        re-collapsed <details> — that's a hidden broker poll."""
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/calendar")
            assert resp.status_code == 200
            assert "refresh[!this.closest('details') ||" in resp.text

    async def test_portfolio_page_has_calendar(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/portfolio")
            assert resp.status_code == 200
            assert "Daily P&amp;L" in resp.text
            assert "pnl-calendar" in resp.text
