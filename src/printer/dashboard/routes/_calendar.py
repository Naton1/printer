"""Day-by-day P&L calendar: context builders for the shared calendar partial."""

import calendar
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from printer.dashboard.deps import DashboardServices
from printer.dashboard.formatters import cents, fmt_pnl, fmt_pnl_compact
from printer.dashboard.routes._data import (
    DEFAULT_PAGE_SIZE,
    fetch_live_metrics_batch,
    list_summary_sessions,
)
from printer.dashboard.routes._formatting import session_labels
from printer.support.utils import ZERO
from printer.tracking.metrics import daily_pnl
from printer.tracking.models import Session, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.sessions import et_midnight, trading_date

# Cell background alpha range (percent) — scaled by |day pnl| / month max.
_MIN_INTENSITY = 8
_MAX_INTENSITY = 45
# From this tint up, red P&L text on its own tint falls under 4.5:1 contrast
# (2.7:1 at the max), so it reads in the body color; the tint carries the sign.
_STRONG_INTENSITY = 15


def _parse_month(month: str, today: date, floor: tuple[int, int] | None = None) -> tuple[int, int]:
    """Parse ``YYYY-MM``, falling back to the current ET month on garbage or future
    months and clamping months before ``floor`` up to it."""
    try:
        year_s, mon_s = month.split("-")
        year, mon = int(year_s), int(mon_s)
    except ValueError:
        return today.year, today.month
    if not (1 <= mon <= 12) or year < 1970 or (year, mon) > (today.year, today.month):
        return today.year, today.month
    if floor is not None and (year, mon) < floor:
        return floor
    return year, mon


def _floor_month(started_at: datetime | None) -> tuple[int, int] | None:
    if started_at is None:
        return None
    started = trading_date(started_at)
    return started.year, started.month


def _month_url(cal_url: str, year: int, mon: int) -> str:
    sep = "&" if "?" in cal_url else "?"
    return f"{cal_url}{sep}month={year:04d}-{mon:02d}"


async def build_calendar_context(
    store: TrackingStore,
    session_ids: list[str],
    month: str = "",
    cal_url: str = "",
    live_pnl: Mapping[str, Decimal] | None = None,
    switcher: list[dict[str, Any]] | None = None,
    started_at: datetime | None = None,
) -> dict[str, Any]:
    """Context for ``_shared/pnl_calendar.html``: one ET month of daily MTM P&L,
    added up across *session_ids* (one session's calendar, or Overall's).

    A session's day is the change in its cumulative P&L, which is zero at its birth,
    rounded to the cent at both ends: its days add up to its total as its row shows
    it, and Overall's days are the sessions' days added up. ``live_pnl`` (when given
    and the current month is shown) supplies each session's current cumulative so
    the today cell matches the live "Today P&L" elsewhere.
    ``cal_url`` is the partial route the component navigates/refreshes through;
    it may already carry a query string. ``started_at`` floors the viewable
    range at its ET month — earlier months clamp up and back-navigation stops
    there, mirroring the current-month ceiling.
    """
    now = datetime.now(UTC)
    today = trading_date(now)
    floor = _floor_month(started_at)
    year, mon = _parse_month(month, today, floor)

    next_year, next_mon = (year + 1, 1) if mon == 12 else (year, mon + 1)
    prev_year, prev_mon = (year - 1, 12) if mon == 1 else (year, mon - 1)
    first = date(year, mon, 1)

    is_current_month = (year, mon) == (today.year, today.month)
    month_days = [date(year, mon, d) for d in range(1, calendar.monthrange(year, mon)[1] + 1)]
    spans = [(et_midnight(d), et_midnight(d + timedelta(days=1))) for d in month_days]
    windows = await store.get_daily_closes(session_ids, spans)
    day_pnl: dict[date, Decimal | None] = dict.fromkeys(month_days)
    for sid, (baseline, series) in windows.items():
        points = [(at, cents(pnl)) for at, pnl in series]
        if live_pnl is not None and is_current_month and sid in live_pnl:
            points.append((now, cents(live_pnl[sid])))
        opening = cents(baseline) if baseline is not None else None
        for day, value in daily_pnl(opening, points, month_days).items():
            if value is not None:
                day_pnl[day] = (day_pnl[day] or ZERO) + value

    active = [v for v in day_pnl.values() if v is not None]
    max_abs = max((abs(v) for v in active), default=ZERO)

    weeks: list[dict[str, Any]] = []
    for grid_week in calendar.Calendar(firstweekday=0).monthdatescalendar(year, mon):
        cells: list[dict[str, Any]] = []
        week_values: list[Decimal] = []
        for day in grid_week:
            in_month = day.month == mon
            value = day_pnl.get(day) if in_month else None
            if value is not None:
                week_values.append(value)
            intensity = 0
            if value is not None and value != 0:
                scale = abs(value) / max_abs
                intensity = round(_MIN_INTENSITY + scale * (_MAX_INTENSITY - _MIN_INTENSITY))
            cells.append(
                {
                    "day_num": day.day,
                    "in_month": in_month,
                    "is_today": day == today,
                    "pnl": fmt_pnl(value) if value is not None else None,
                    "pnl_compact": fmt_pnl_compact(value) if value is not None else None,
                    "intensity_pct": intensity,
                    "strong": intensity >= _STRONG_INTENSITY,
                }
            )
        week_total = sum(week_values, ZERO) if week_values else None
        weeks.append(
            {"days": cells, "total": fmt_pnl(week_total) if week_total is not None else None}
        )

    month_total = sum(active, ZERO) if active else None
    at_floor = floor is not None and (prev_year, prev_mon) < floor
    return {
        "month_label": first.strftime("%B %Y"),
        "weeks": weeks,
        "month_total": fmt_pnl(month_total) if month_total is not None else None,
        "is_current_month": is_current_month,
        "refresh_url": _month_url(cal_url, year, mon),
        "prev_url": None if at_floor else _month_url(cal_url, prev_year, prev_mon),
        "next_url": None if is_current_month else _month_url(cal_url, next_year, next_mon),
        "switcher": switcher,
    }


async def build_session_calendar(
    store: TrackingStore,
    clients: DashboardServices,
    session: Session,
    month: str = "",
    cal_url: str = "",
    switcher: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Calendar context for one session, on the live P&L basis.

    Fetches the live cumulative for the today cell only when the current month
    is shown — past months are immutable, so their renders skip the broker.
    """
    live_pnl: Mapping[str, Decimal] | None = None
    today = trading_date(datetime.now(UTC))
    if _parse_month(month, today, _floor_month(session.started_at)) == (today.year, today.month):
        live_pnl = (await fetch_live_metrics_batch(store, [session], clients)).pnl
    return await build_calendar_context(
        store,
        [session.id],
        month=month,
        cal_url=cal_url,
        live_pnl=live_pnl,
        switcher=switcher,
        started_at=session.started_at,
    )


async def build_portfolio_calendar(
    store: TrackingStore,
    clients: DashboardServices,
    month: str = "",
    sid: str = "",
) -> dict[str, Any]:
    """Calendar context for the portfolio surface.

    Shows Overall by default, or one session when ``sid`` is given, with an
    Overall/per-session switcher across non-stopped sessions (plus the targeted
    session itself, so stale links still render).

    Overall adds up every session's calendar, stopped ones included, on the live
    basis the summary tiles use, so its days add up to their Total and Today P&L.
    """
    sessions = await store.list_sessions(limit=DEFAULT_PAGE_SIZE)
    candidates = [s for s in sessions if s.status is not SessionStatus.STOPPED]
    target = next((s for s in candidates if s.id == sid), None)
    if sid and target is None:
        target = await store.get_session(sid)
        if target is not None:
            candidates.append(target)

    base = "/partials/portfolio/calendar"
    labels = session_labels(candidates)
    switcher: list[dict[str, Any]] = [
        {"label": "Overall", "url": base, "active": target is None},
        *(
            {
                "label": labels[s.id],
                "url": f"{base}?sid={s.id}",
                "active": target is not None and s.id == target.id,
            }
            for s in candidates
        ),
    ]

    if target is not None:
        return await build_session_calendar(
            store,
            clients,
            target,
            month=month,
            cal_url=f"{base}?sid={target.id}",
            switcher=switcher,
        )
    everyone = await list_summary_sessions(store)
    # Overall's history includes stopped sessions — floor at the earliest start ever.
    now = datetime.now(UTC)
    earliest = min((s.started_at for s in everyone), default=now)
    live_pnl: Mapping[str, Decimal] | None = None
    today = trading_date(now)
    if _parse_month(month, today, _floor_month(earliest)) == (today.year, today.month):
        live_pnl = (await fetch_live_metrics_batch(store, everyone, clients)).pnl
    return await build_calendar_context(
        store,
        [s.id for s in everyone],
        month=month,
        cal_url=base,
        live_pnl=live_pnl,
        switcher=switcher,
        started_at=earliest,
    )
