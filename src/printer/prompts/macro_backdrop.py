"""The FRED snapshot's part of the Macro Backdrop section: last prints with
their recent changes."""

from collections.abc import Callable
from datetime import datetime
from decimal import Decimal

from printer.trading.macro import (
    DailyIndicator,
    MacroSnapshot,
    WeeklyIndicator,
    YoyIndicator,
    pct_change,
)

_MONTH_ABBR = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def month_abbr(d: datetime) -> str:
    """Locale-proof three-letter English month abbreviation."""
    return _MONTH_ABBR[d.month - 1]


def _fmt_month_year(d: datetime) -> str:
    """Month and two-digit year: ``Oct '25``."""
    return f"{month_abbr(d)} '{d.strftime('%y')}"


def _fmt_as_of(d: datetime) -> str:
    """Compact as-of tag for daily macro indicators: ``as of May 16``."""
    return f"as of {month_abbr(d)} {d.day}"


def _fmt_bps_change(current: Decimal, past: Decimal | None, label: str) -> str | None:
    """Format a daily-indicator change as basis points (yields, OAS, breakeven).

    FRED quotes these in percent (e.g. 4.31), so 1pp = 100 bps.
    """
    if past is None:
        return None
    return f"{label} {round((current - past) * Decimal(100)):+d}bps"


def _fmt_abs_change(current: Decimal, past: Decimal | None, label: str) -> str | None:
    """Format a daily-indicator absolute change (e.g. VIX points)."""
    if past is None:
        return None
    return f"{label} {current - past:+.1f}"


def _fmt_pct_change(current: Decimal, past: Decimal | None, label: str) -> str | None:
    """Format a daily-indicator percent change (e.g. USD index)."""
    change = pct_change(current, past)
    if change is None:
        return None
    return f"{label} {change:+.1f}%"


def _fmt_yoy_part(label: str, m: YoyIndicator | None) -> str | None:
    """Render a YoY % indicator: ``Label X.X% YoY (Mar, prior Y.Y%)``.

    With no year-ago value for the latest month:
    ``Label n/a YoY (Oct, prior Y.Y%; Oct '25 not published)``.
    """
    if m is None:
        return None
    month = month_abbr(m.period)
    prior = f", prior {m.prior_value:.1f}%" if m.prior_value is not None else ""
    if m.value is None:
        year_ago = m.period.replace(year=m.period.year - 1)
        return f"{label} n/a YoY ({month}{prior}; {_fmt_month_year(year_ago)} not published)"
    return f"{label} {m.value:.1f}% YoY ({month}{prior})"


def _fmt_thousands(d: Decimal) -> str:
    return f"{round(d / Decimal(1000))}k"


def _fmt_claims_part(w: WeeklyIndicator | None) -> str | None:
    """Render initial jobless claims: ``Initial claims 235k (4w avg 238k, prior 240k)``.

    Levels rendered in thousands ('k') — ICSA prints raw weekly claim counts.
    """
    if w is None:
        return None
    parts: list[str] = []
    if w.avg_4w is not None:
        parts.append(f"4w avg {_fmt_thousands(w.avg_4w)}")
    if w.prior_value is not None:
        parts.append(f"prior {_fmt_thousands(w.prior_value)}")
    suffix = f" ({', '.join(parts)})" if parts else ""
    return f"Initial claims {_fmt_thousands(w.value)}{suffix}"


def _daily_row(
    label: str,
    ind: DailyIndicator,
    value: str,
    change: Callable[[Decimal, Decimal | None, str], str | None],
    *,
    windows: tuple[str, ...] = ("1w", "1m"),
) -> str:
    """``<label> <value> (as of …, ±chg 1w, ±chg 1m)`` — one daily-series row."""
    ago = {"1w": ind.value_1w_ago, "1m": ind.value_1m_ago}
    parts = [_fmt_as_of(ind.as_of)]
    parts.extend(p for w in windows if (p := change(ind.value, ago[w], w)) is not None)
    return f"{label} {value} ({', '.join(parts)})"


def _bps_level(ind: DailyIndicator, *, signed: bool) -> str:
    """A percent-quoted series rendered as bps (e.g. spreads: 3.12 → 312bps)."""
    bps = round(ind.value * Decimal(100))
    return f"{bps:+d}bps" if signed else f"{bps:d}bps"


def format_macro_snapshot(snap: MacroSnapshot) -> str:
    """Format the FRED macro snapshot into a compact prompt section.

    Hint-framed: lead line tells the agent these are last prints, not the
    full picture. Daily indicators show 1w/1m changes; monthly show
    last + prior month.
    """
    lines: list[str] = [
        "Last prints — directional context only; pull tools/news for specifics.",
    ]

    # Policy
    if snap.fed_funds is not None:
        ff = snap.fed_funds
        held = ""
        if ff.last_change_date is not None:
            held = f" (held since {_fmt_month_year(ff.last_change_date)})"
        lines.append(f"Policy: Fed funds {ff.value:.2f}%{held}")

    # Yields
    yield_parts = [
        _daily_row(label, ind, f"{ind.value:.2f}%", _fmt_bps_change)
        for label, ind in (
            ("3M", snap.yield_3m),
            ("2Y", snap.yield_2y),
            ("10Y", snap.yield_10y),
        )
        if ind is not None
    ]
    if yield_parts:
        lines.append("Yields: " + ", ".join(yield_parts))

    # Curve — value rendered in bps
    curve_parts = [
        _daily_row(label, ind, _bps_level(ind, signed=True), _fmt_bps_change, windows=("1m",))
        for label, ind in (
            ("2s10s", snap.spread_2s10s),
            ("3m10y", snap.spread_3m10y),
        )
        if ind is not None
    ]
    if curve_parts:
        lines.append("Curve: " + ", ".join(curve_parts))

    # Inflation
    inflation_parts: list[str] = [
        p
        for p in (
            _fmt_yoy_part("Core PCE", snap.core_pce_yoy),
            _fmt_yoy_part("CPI", snap.cpi_yoy),
        )
        if p is not None
    ]
    if snap.breakeven_10y is not None:
        b = snap.breakeven_10y
        inflation_parts.append(
            _daily_row("10y breakeven", b, f"{b.value:.2f}%", _fmt_bps_change, windows=("1m",))
        )
    if inflation_parts:
        lines.append("Inflation: " + " | ".join(inflation_parts))

    # Jobs
    jobs_parts: list[str] = []
    if snap.nfp_mom is not None:
        n = snap.nfp_mom
        prior = f", prior {int(n.prior_value):+d}k" if n.prior_value is not None else ""
        jobs_parts.append(f"NFP {int(n.value):+d}k ({month_abbr(n.period)}{prior})")
    if snap.unemployment is not None:
        u = snap.unemployment
        prior = f" (prior {u.prior_value:.1f}%)" if u.prior_value is not None else ""
        jobs_parts.append(f"Unemployment {u.value:.1f}%{prior}")
    claims_part = _fmt_claims_part(snap.jobless_claims)
    if claims_part is not None:
        jobs_parts.append(claims_part)
    if jobs_parts:
        lines.append("Jobs: " + " | ".join(jobs_parts))

    # Credit — OAS series quoted in percent (e.g. 3.12 = 312bps)
    credit_parts = [
        _daily_row(label, ind, _bps_level(ind, signed=False), _fmt_bps_change)
        for label, ind in (
            ("HY OAS", snap.hy_oas),
            ("IG OAS", snap.ig_oas),
        )
        if ind is not None
    ]
    if credit_parts:
        lines.append("Credit: " + " | ".join(credit_parts))

    # Commodities
    commodity_parts = [
        _daily_row(label, ind, f"${ind.value:.2f}", _fmt_pct_change)
        for label, ind in (
            ("WTI", snap.oil_wti),
            ("NatGas", snap.nat_gas),
        )
        if ind is not None
    ]
    if commodity_parts:
        lines.append("Commodities: " + " | ".join(commodity_parts))

    # Vol — VIX as absolute level points
    if snap.vix is not None:
        v = snap.vix
        lines.append("Vol: " + _daily_row("VIX", v, f"{v.value:.1f}", _fmt_abs_change))

    # Dollar — broad index, percent change
    if snap.usd_broad is not None:
        d = snap.usd_broad
        lines.append(
            "Dollar: " + _daily_row("USD broad index", d, f"{d.value:.1f}", _fmt_pct_change)
        )

    lines.append(f"Snapshot fetched {snap.fetched_at.strftime('%Y-%m-%d %H:%M UTC')}.")
    return "\n".join(lines)
