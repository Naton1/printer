"""FRED-backed macro indicator snapshot for cycle prompt injection.

Best-effort and never raises. Each series' rows are cached in-process for 6h and
shared by every session (macro data is global). A series whose refresh fails keeps
serving its last good rows and is retried on the next call; with no key, or nothing
fetched yet, the snapshot is ``None``. A process restart re-fetches.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

import httpx
import structlog
from pydantic import BaseModel, ConfigDict

from printer.config import Settings
from printer.support.cache import TtlCacheMany
from printer.support.retry import AsyncHttpClient

logger = structlog.get_logger(__name__)

_FRED_BASE_URL = "https://api.stlouisfed.org"
_FRED_OBS_PATH = "/fred/series/observations"
_CACHE_TTL_SECONDS = 6 * 60 * 60
_FETCH_TIMEOUT_SECONDS = 5.0
_HTTPX_TIMEOUT = httpx.Timeout(connect=2.0, read=3.0, write=3.0, pool=3.0)

_DAILY_OBS = 30
# Latest month back to the prior month's year-ago base. FRED counts '.' rows
# toward the limit, so these are 14 consecutive calendar months.
_MONTHLY_OBS = 14
_WEEKLY_OBS = 10
# ~2y so a long Fed hold doesn't get truncated to the window edge.
_FED_FUNDS_OBS = 730

_Obs = tuple[datetime, Decimal]


class DailyIndicator(BaseModel):
    """Daily-frequency series — latest level + raw 1w/1m-ago values."""

    model_config = ConfigDict(frozen=True)

    value: Decimal
    as_of: datetime
    value_1w_ago: Decimal | None = None
    value_1m_ago: Decimal | None = None


class MonthlyIndicator(BaseModel):
    """Monthly-frequency series — latest + prior month."""

    model_config = ConfigDict(frozen=True)

    value: Decimal
    period: datetime
    prior_value: Decimal | None = None


class YoyIndicator(BaseModel):
    """Year-over-year % change of a monthly level series — latest month + prior month."""

    model_config = ConfigDict(frozen=True)

    period: datetime
    # None when the source has no value for the same month a year earlier.
    value: Decimal | None
    prior_value: Decimal | None = None


class WeeklyIndicator(BaseModel):
    """Weekly-frequency series — latest week + 4-week trailing average + prior week.

    The 4-week average dampens single-week noise that's common in jobless-claims
    style series; the prior week shows the latest direction.
    """

    model_config = ConfigDict(frozen=True)

    value: Decimal
    period: datetime
    avg_4w: Decimal | None = None
    prior_value: Decimal | None = None


class FedFundsLevel(BaseModel):
    """Fed funds upper bound — current level + earliest date of the current run."""

    model_config = ConfigDict(frozen=True)

    value: Decimal
    last_change_date: datetime | None = None


class MacroSnapshot(BaseModel):
    """FRED macro indicator snapshot, injected into cycle prompts."""

    model_config = ConfigDict(frozen=True)

    fed_funds: FedFundsLevel | None = None
    yield_3m: DailyIndicator | None = None
    yield_2y: DailyIndicator | None = None
    yield_10y: DailyIndicator | None = None
    spread_2s10s: DailyIndicator | None = None
    spread_3m10y: DailyIndicator | None = None
    breakeven_10y: DailyIndicator | None = None
    hy_oas: DailyIndicator | None = None
    ig_oas: DailyIndicator | None = None
    vix: DailyIndicator | None = None
    usd_broad: DailyIndicator | None = None
    cpi_yoy: YoyIndicator | None = None
    core_pce_yoy: YoyIndicator | None = None
    nfp_mom: MonthlyIndicator | None = None
    unemployment: MonthlyIndicator | None = None
    jobless_claims: WeeklyIndicator | None = None
    oil_wti: DailyIndicator | None = None
    nat_gas: DailyIndicator | None = None
    # Display only (prompt staleness line): when the oldest series here was fetched.
    # Cache freshness is gated by the cache's own timestamps.
    fetched_at: datetime


# ── FRED client ────────────────────────────────────────────────────────────


class FredClient(AsyncHttpClient):
    """Async client for the FRED REST API.

    https://fred.stlouisfed.org/docs/api/fred/
    """

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.fred_api_key.get_secret_value()
        self._http = httpx.AsyncClient(base_url=_FRED_BASE_URL, timeout=_HTTPX_TIMEOUT)
        self._log = logger.bind(component="fred_client")

    async def get_observations(self, series_id: str, limit: int) -> list[_Obs]:
        """Fetch ``limit`` newest observations for a series.

        Skips ``.`` placeholders (FRED's marker for missing/holiday values). An HTTP
        failure raises ``RuntimeError`` without the request URL, which holds the API key.
        """
        try:
            response = await self._http.get(
                _FRED_OBS_PATH,
                params={
                    "series_id": series_id,
                    "api_key": self._api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": str(limit),
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"FRED {series_id}: HTTP {e.response.status_code}") from None
        except httpx.HTTPError as e:
            raise RuntimeError(f"FRED {series_id}: {type(e).__name__}") from None
        payload = response.json()
        out: list[_Obs] = []
        for o in payload.get("observations", []):
            raw = o.get("value")
            if raw in (".", None, ""):
                continue
            try:
                value = Decimal(str(raw))
            except InvalidOperation, ValueError:
                continue
            try:
                d = datetime.strptime(o["date"], "%Y-%m-%d").replace(tzinfo=UTC)
            except ValueError, KeyError:
                continue
            out.append((d, value))
        return out


# ── Indicator builders ─────────────────────────────────────────────────────


def _nearest(
    obs: list[_Obs], target: datetime, *, max_delta: timedelta | None = None
) -> Decimal | None:
    """Return obs value closest in date to target, optionally bounded."""
    best: tuple[float, Decimal] | None = None
    for d, v in obs:
        delta = abs((d - target).total_seconds())
        if best is None or delta < best[0]:
            best = (delta, v)
    if best is None:
        return None
    if max_delta is not None and best[0] > max_delta.total_seconds():
        return None
    return best[1]


_DAILY_TOLERANCE_1W = timedelta(days=4)
_DAILY_TOLERANCE_1M = timedelta(days=10)
# FRED daily series are EOD with publication lag; a stale-but-recent value still
# renders (the prompt tags each with its as-of date). Only a dead series drops.
_DAILY_STALENESS_THRESHOLD = timedelta(days=30)


def _build_daily(
    obs: list[_Obs], now: datetime | None = None, *, series_id: str
) -> DailyIndicator | None:
    if not obs:
        return None
    if now is None:
        now = datetime.now(UTC)
    latest_date, latest_value = obs[0]
    if now - latest_date > _DAILY_STALENESS_THRESHOLD:
        logger.debug(
            "macro_series_stale",
            series_id=series_id,
            as_of=latest_date.isoformat(),
            now=now.isoformat(),
        )
        return None
    return DailyIndicator(
        value=latest_value,
        as_of=latest_date,
        value_1w_ago=_nearest(
            obs[1:], latest_date - timedelta(days=7), max_delta=_DAILY_TOLERANCE_1W
        ),
        value_1m_ago=_nearest(
            obs[1:], latest_date - timedelta(days=30), max_delta=_DAILY_TOLERANCE_1M
        ),
    )


def _month_index(d: datetime) -> int:
    """Calendar-month ordinal: consecutive months differ by exactly 1."""
    return d.year * 12 + d.month - 1


def pct_change(new: Decimal | None, base: Decimal | None) -> Decimal | None:
    """Percent change from *base* to *new*; None when either is missing or *base* is 0."""
    if new is None or base is None or base == 0:
        return None
    return (new - base) / base * Decimal(100)


def _build_yoy(obs: list[_Obs]) -> YoyIndicator | None:
    """YoY % change of a monthly level series for its latest month and the month before.

    Each compares the same calendar month a year earlier; a month FRED has no value
    for (a filtered ``.`` row) leaves that change ``None`` instead of borrowing a
    neighbouring month.
    """
    if not obs:
        return None
    latest = obs[0][0]
    level = {_month_index(d): v for d, v in obs}
    m = _month_index(latest)
    return YoyIndicator(
        period=latest,
        value=pct_change(level.get(m), level.get(m - 12)),
        prior_value=pct_change(level.get(m - 1), level.get(m - 13)),
    )


def _build_mom_diff(obs: list[_Obs]) -> MonthlyIndicator | None:
    """MoM diff from a level series (e.g., PAYEMS — total nonfarm employment)."""
    if len(obs) < 2:
        return None
    latest_date, latest = obs[0]
    prev = obs[1][1]
    mom = latest - prev

    prior_mom: Decimal | None = None
    if len(obs) >= 3:
        prior_mom = prev - obs[2][1]

    return MonthlyIndicator(value=mom, period=latest_date, prior_value=prior_mom)


def _build_level_monthly(obs: list[_Obs]) -> MonthlyIndicator | None:
    """Monthly indicator that's already a level/rate (e.g., UNRATE)."""
    if not obs:
        return None
    latest_date, latest = obs[0]
    prior = obs[1][1] if len(obs) >= 2 else None
    return MonthlyIndicator(value=latest, period=latest_date, prior_value=prior)


def _build_weekly_with_4w_avg(obs: list[_Obs]) -> WeeklyIndicator | None:
    """Weekly indicator: latest level + 4-week trailing avg + prior-week level.

    Newest observation first.  Returns None when no observations are available.
    The trailing average covers up to the four most recent weeks (fewer if
    we only have a partial window).
    """
    if not obs:
        return None
    latest_date, latest = obs[0]
    prior = obs[1][1] if len(obs) >= 2 else None
    window = [v for _, v in obs[:4]]
    avg_4w = sum(window) / Decimal(len(window)) if window else None
    return WeeklyIndicator(
        value=latest,
        period=latest_date,
        avg_4w=avg_4w,
        prior_value=prior,
    )


def _build_fed_funds(obs: list[_Obs]) -> FedFundsLevel | None:
    """Walk back through the contiguous run of the current value to find when
    the rate became the current level. If the run extends past the fetch
    window, returns the oldest date in-window."""
    if not obs:
        return None
    latest_value = obs[0][1]
    last_change_date = obs[0][0]
    for d, v in obs:
        if v != latest_value:
            break
        last_change_date = d
    return FedFundsLevel(value=latest_value, last_change_date=last_change_date)


class _SeriesRows(NamedTuple):
    fetched_at: datetime
    obs: list[_Obs]


# Process-global per-series rows — macro data is global, shared across sessions.
# Tests reset via ``_cache.clear()``.
_cache: TtlCacheMany[_SeriesRows] = TtlCacheMany(_CACHE_TTL_SECONDS, name="macro")


# ── Top-level fetcher ──────────────────────────────────────────────────────


_SERIES_OBS_LIMITS: dict[str, int] = {
    "DGS3MO": _DAILY_OBS,
    "DGS2": _DAILY_OBS,
    "DGS10": _DAILY_OBS,
    "T10Y2Y": _DAILY_OBS,
    "T10Y3M": _DAILY_OBS,
    "T10YIE": _DAILY_OBS,
    "BAMLH0A0HYM2": _DAILY_OBS,
    "BAMLC0A0CM": _DAILY_OBS,
    "VIXCLS": _DAILY_OBS,
    "DTWEXBGS": _DAILY_OBS,
    "CPIAUCSL": _MONTHLY_OBS,
    "PCEPILFE": _MONTHLY_OBS,
    "PAYEMS": 3,
    "UNRATE": 2,
    "ICSA": _WEEKLY_OBS,
    "DFEDTARU": _FED_FUNDS_OBS,
    "DCOILWTICO": _DAILY_OBS,
    "DHHNGSP": _DAILY_OBS,
}


async def _fetch_series(settings: Settings, series_ids: list[str]) -> dict[str, _SeriesRows]:
    """Fetch the given series in parallel. A series that fails or returns no rows is
    logged and left out, so the cache keeps serving its previous rows."""
    async with asyncio.timeout(_FETCH_TIMEOUT_SECONDS), FredClient(settings) as client:
        results: list[list[_Obs] | BaseException] = await asyncio.gather(
            *(client.get_observations(sid, _SERIES_OBS_LIMITS[sid]) for sid in series_ids),
            return_exceptions=True,
        )
    fetched_at = datetime.now(UTC)
    rows: dict[str, _SeriesRows] = {}
    failures: dict[str, str] = {}
    for sid, r in zip(series_ids, results, strict=True):
        if isinstance(r, BaseException):
            failures[sid] = str(r)
        elif r:
            rows[sid] = _SeriesRows(fetched_at, r)
        else:
            failures[sid] = "no observations"
    if failures:
        logger.warning("macro_series_failed", failures=failures)
    return rows


def _assemble(series: Mapping[str, _SeriesRows]) -> MacroSnapshot:
    """Build the snapshot from per-series rows; a missing series leaves its field ``None``."""
    now = datetime.now(UTC)

    def obs(sid: str) -> list[_Obs]:
        s = series.get(sid)
        return s.obs if s is not None else []

    def daily(sid: str) -> DailyIndicator | None:
        return _build_daily(obs(sid), now, series_id=sid)

    return MacroSnapshot(
        fetched_at=min(s.fetched_at for s in series.values()),
        yield_3m=daily("DGS3MO"),
        yield_2y=daily("DGS2"),
        yield_10y=daily("DGS10"),
        spread_2s10s=daily("T10Y2Y"),
        spread_3m10y=daily("T10Y3M"),
        breakeven_10y=daily("T10YIE"),
        hy_oas=daily("BAMLH0A0HYM2"),
        ig_oas=daily("BAMLC0A0CM"),
        vix=daily("VIXCLS"),
        usd_broad=daily("DTWEXBGS"),
        cpi_yoy=_build_yoy(obs("CPIAUCSL")),
        core_pce_yoy=_build_yoy(obs("PCEPILFE")),
        nfp_mom=_build_mom_diff(obs("PAYEMS")),
        unemployment=_build_level_monthly(obs("UNRATE")),
        jobless_claims=_build_weekly_with_4w_avg(obs("ICSA")),
        fed_funds=_build_fed_funds(obs("DFEDTARU")),
        oil_wti=daily("DCOILWTICO"),
        nat_gas=daily("DHHNGSP"),
    )


async def fetch_macro_snapshot(settings: Settings) -> MacroSnapshot | None:
    """Return the snapshot from cached FRED rows, refreshing series older than 6h.

    A series whose refresh fails keeps its last good rows. Returns ``None`` when FRED
    isn't configured or no series has ever been fetched. Never raises.
    """
    if not settings.has_fred:
        return None
    series = await _cache.get_many(
        list(_SERIES_OBS_LIMITS), lambda stale: _fetch_series(settings, stale)
    )
    if not series:
        return None
    return _assemble(series)
