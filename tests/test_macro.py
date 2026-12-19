"""Tests for the FRED macro snapshot fetcher and prompt formatter."""

import asyncio
import traceback
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
import structlog
from pydantic import SecretStr

import printer.trading.macro as macro_mod
from printer.config import Settings
from printer.prompts.macro_backdrop import format_macro_snapshot
from printer.trading.macro import (
    DailyIndicator,
    FedFundsLevel,
    MacroSnapshot,
    MonthlyIndicator,
    WeeklyIndicator,
    YoyIndicator,
    _build_daily,
    _build_fed_funds,
    _build_level_monthly,
    _build_mom_diff,
    _build_weekly_with_4w_avg,
    _build_yoy,
    fetch_macro_snapshot,
)
from tests.helpers import mock_response


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    macro_mod._cache.clear()


def _settings_with_fred(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    return Settings()


def _obs(date: str, value: str) -> dict[str, str]:
    return {"realtime_start": date, "realtime_end": date, "date": date, "value": value}


def _payload(*observations: dict[str, str]) -> dict[str, Any]:
    return {"observations": list(observations)}


# CPIAUCSL as FRED serves it (2026-12-12): Oct 2025 was never published.
_CPI_ROWS: list[tuple[str, str]] = [
    ("2026-11-01", "337.196"),
    ("2026-10-01", "337.476"),
    ("2026-09-01", "336.298"),
    ("2026-08-01", "334.131"),
    ("2026-07-01", "332.813"),
    ("2026-06-01", "332.568"),
    ("2026-05-01", "333.979"),
    ("2026-04-01", "332.407"),
    ("2026-03-01", "330.293"),
    ("2026-02-01", "327.460"),
    ("2026-01-01", "326.588"),
    ("2025-12-01", "326.031"),
    ("2025-11-01", "325.063"),
    ("2025-10-01", "."),
    ("2025-09-01", "324.245"),
    ("2025-08-01", "323.291"),
    ("2025-07-01", "322.169"),
    ("2025-06-01", "321.435"),
]


class _FakeFred:
    """Stands in for ``httpx.AsyncClient.get``, cutting each series' rows to the
    request's ``limit`` the way FRED does (before ``.`` rows are dropped).

    ``series`` starts as 30 current daily rows for every series; a series missing
    from it has no observations.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        today = datetime.now(UTC).date()
        daily = [
            ((today - timedelta(days=i)).isoformat(), f"{4.30 + i * 0.01:.2f}") for i in range(30)
        ]
        self.series = dict.fromkeys(macro_mod._SERIES_OBS_LIMITS, daily)
        self.errors: dict[str, int] = {}
        self.down = False
        self.slow: set[str] = set()
        self.requested: list[str] = []
        monkeypatch.setattr(httpx.AsyncClient, "get", self._get)

    async def _get(self, url: str, **kwargs: Any) -> httpx.Response:
        params = kwargs["params"]
        sid = params["series_id"]
        self.requested.append(sid)
        if sid in self.slow:
            await asyncio.sleep(1)
        if self.down or sid in self.errors:
            return mock_response(503 if self.down else self.errors[sid])
        rows = self.series.get(sid, [])[: int(params["limit"])]
        return mock_response(json_data=_payload(*(_obs(d, v) for d, v in rows)))


def _expire_macro_cache() -> None:
    """Age every cached series past the TTL, leaving its rows' ``fetched_at`` as is."""
    entries = macro_mod._cache._entries
    for sid, (at, rows) in list(entries.items()):
        entries[sid] = (at - timedelta(hours=7), rows)


# ── Builders ───────────────────────────────────────────────────────────────

# 14 consecutive month starts, newest first: a monthly window as FRED dates it.
_MAR26_TO_FEB25 = [datetime(2026, m, 1, tzinfo=UTC) for m in (3, 2, 1)] + [
    datetime(2025, m, 1, tzinfo=UTC) for m in range(12, 1, -1)
]


class TestBuilders:
    def test_build_daily_with_history(self) -> None:
        latest = datetime(2026, 5, 4, tzinfo=UTC)
        obs = [
            (latest, Decimal("4.45")),
            (latest - timedelta(days=7), Decimal("4.35")),
            (latest - timedelta(days=30), Decimal("4.20")),
        ]
        ind = _build_daily(obs, now=latest, series_id="DGS3MO")
        assert ind is not None
        assert ind.value == Decimal("4.45")
        assert ind.value_1w_ago == Decimal("4.35")
        assert ind.value_1m_ago == Decimal("4.20")

    def test_build_daily_empty_returns_none(self) -> None:
        assert _build_daily([], series_id="DGS3MO") is None

    def test_build_daily_drops_when_dead(self) -> None:
        """Latest observation more than 30 days old → drop (return None)."""
        now = datetime(2026, 5, 24, tzinfo=UTC)
        latest = now - timedelta(days=31)
        obs = [(latest, Decimal("112.25"))]
        assert _build_daily(obs, now=now, series_id="DGS3MO") is None

    def test_build_daily_keeps_stale_but_recent_obs(self) -> None:
        """A week-old EOD value renders (as-of tag labels it) instead of vanishing."""
        now = datetime(2026, 5, 24, tzinfo=UTC)
        latest = now - timedelta(days=8)
        obs = [(latest, Decimal("112.25"))]
        ind = _build_daily(obs, now=now, series_id="DGS3MO")
        assert ind is not None
        assert ind.value == Decimal("112.25")
        assert ind.as_of == latest

    def test_build_daily_keeps_recent_obs(self) -> None:
        now = datetime(2026, 5, 24, tzinfo=UTC)
        latest = now - timedelta(days=3)
        obs = [(latest, Decimal("97.10"))]
        ind = _build_daily(obs, now=now, series_id="DGS3MO")
        assert ind is not None
        assert ind.value == Decimal("97.10")
        assert ind.as_of == latest

    def test_build_yoy_prior_none_when_previous_month_missing(self) -> None:
        """A missing month drops only the change that needs it; nothing shifts onto
        a neighbouring month."""
        mar_26, feb_26, mar_25 = _MAR26_TO_FEB25[0], _MAR26_TO_FEB25[1], _MAR26_TO_FEB25[12]
        level = {d: Decimal(330) - Decimal(i) for i, d in enumerate(_MAR26_TO_FEB25)}
        obs = [(d, v) for d, v in level.items() if d != feb_26]

        ind = _build_yoy(obs)
        assert ind is not None
        assert ind.period == mar_26
        assert ind.value == (level[mar_26] - level[mar_25]) / level[mar_25] * Decimal(100)
        assert ind.prior_value is None

    def test_build_yoy_zero_baseline_is_none(self) -> None:
        obs = [(_MAR26_TO_FEB25[0], Decimal("330"))]
        obs += [(d, Decimal("0")) for d in _MAR26_TO_FEB25[1:]]
        ind = _build_yoy(obs)
        assert ind is not None
        assert ind.value is None and ind.prior_value is None

    def test_build_mom_diff(self) -> None:
        latest = datetime(2026, 3, 1, tzinfo=UTC)
        obs = [
            (latest, Decimal("156000")),
            (latest - timedelta(days=30), Decimal("155822")),
            (latest - timedelta(days=60), Decimal("155955")),
        ]
        ind = _build_mom_diff(obs)
        assert ind is not None
        assert ind.value == Decimal("178")  # 156000 - 155822
        assert ind.prior_value == Decimal("-133")  # 155822 - 155955

    def test_build_level_monthly(self) -> None:
        latest = datetime(2026, 3, 1, tzinfo=UTC)
        obs = [(latest, Decimal("4.3")), (latest - timedelta(days=30), Decimal("4.4"))]
        ind = _build_level_monthly(obs)
        assert ind is not None
        assert ind.value == Decimal("4.3")
        assert ind.prior_value == Decimal("4.4")

    def test_build_weekly_with_4w_avg(self) -> None:
        latest = datetime(2026, 5, 1, tzinfo=UTC)
        obs = [
            (latest, Decimal("220000")),
            (latest - timedelta(days=7), Decimal("230000")),
            (latest - timedelta(days=14), Decimal("240000")),
            (latest - timedelta(days=21), Decimal("250000")),
            (latest - timedelta(days=28), Decimal("260000")),
        ]
        ind = _build_weekly_with_4w_avg(obs)
        assert ind is not None
        assert ind.value == Decimal("220000")
        assert ind.prior_value == Decimal("230000")
        # 4w avg over the four most recent obs
        assert ind.avg_4w == Decimal("235000")
        assert ind.period == latest

    def test_build_weekly_with_4w_avg_partial_window(self) -> None:
        """Fewer than 4 obs — avg over what's available, no error."""
        latest = datetime(2026, 5, 1, tzinfo=UTC)
        obs = [
            (latest, Decimal("220000")),
            (latest - timedelta(days=7), Decimal("260000")),
        ]
        ind = _build_weekly_with_4w_avg(obs)
        assert ind is not None
        assert ind.value == Decimal("220000")
        assert ind.prior_value == Decimal("260000")
        assert ind.avg_4w == Decimal("240000")

    def test_build_weekly_with_4w_avg_empty_returns_none(self) -> None:
        assert _build_weekly_with_4w_avg([]) is None

    def test_build_fed_funds_finds_run_start(self) -> None:
        """Walks back through contiguous run; last_change is oldest in run."""
        # Rate 3.75% held for last 30 days, 4.00% before that
        obs: list[tuple[datetime, Decimal]] = []
        for i in range(30):
            obs.append((datetime(2026, 5, 4, tzinfo=UTC) - timedelta(days=i), Decimal("3.75")))
        for i in range(30, 90):
            obs.append((datetime(2026, 5, 4, tzinfo=UTC) - timedelta(days=i), Decimal("4.00")))

        ff = _build_fed_funds(obs)
        assert ff is not None
        assert ff.value == Decimal("3.75")
        assert ff.last_change_date == datetime(2026, 5, 4, tzinfo=UTC) - timedelta(days=29)

    def test_build_fed_funds_run_extends_past_window(self) -> None:
        """If the contiguous run fills the entire fetch window, last_change_date
        is the oldest date in the window — the actual change happened earlier."""
        latest = datetime(2026, 5, 4, tzinfo=UTC)
        obs = [(latest - timedelta(days=i), Decimal("3.75")) for i in range(730)]

        ff = _build_fed_funds(obs)
        assert ff is not None
        assert ff.value == Decimal("3.75")
        assert ff.last_change_date == latest - timedelta(days=729)


# ── Fetcher (mocked httpx) ─────────────────────────────────────────────────


class TestFredClient:
    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("fail", "message"),
        [("status", "FRED DGS10: HTTP 500"), ("transport", "FRED DGS10: ConnectError")],
    )
    async def test_errors_leave_out_the_api_key(
        self, monkeypatch: pytest.MonkeyPatch, fail: str, message: str
    ) -> None:
        """The request URL carries the API key, so no error text or traceback holds it."""

        def handler(request: httpx.Request) -> httpx.Response:
            assert "test-fred-key" in str(request.url)
            if fail == "transport":
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(500, request=request)

        async with macro_mod.FredClient(_settings_with_fred(monkeypatch)) as client:
            await client._http.aclose()
            client._http = httpx.AsyncClient(
                base_url=macro_mod._FRED_BASE_URL, transport=httpx.MockTransport(handler)
            )
            with pytest.raises(RuntimeError) as exc_info:
                await client.get_observations("DGS10", limit=5)

        assert str(exc_info.value) == message
        assert "test-fred-key" not in "".join(traceback.format_exception(exc_info.value))


class TestFetchMacroSnapshot:
    @pytest.mark.anyio
    async def test_no_key_returns_none(self) -> None:
        settings = Settings(fred_api_key=SecretStr(""))
        assert not settings.has_fred
        result = await fetch_macro_snapshot(settings)
        assert result is None

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("rows", "line"),
        [
            (_CPI_ROWS[1:], "Inflation: CPI n/a YoY (Oct, prior 3.7%; Oct '25 not published)"),
            (_CPI_ROWS, "Inflation: CPI 3.7% YoY (Nov)"),
            (
                [("2026-12-01", "337.500"), *_CPI_ROWS],
                "Inflation: CPI 3.5% YoY (Dec, prior 3.7%)",
            ),
        ],
        ids=["oct-latest", "nov-latest", "dec-latest"],
    )
    async def test_cpi_yoy_line_uses_exact_year_ago_month(
        self, monkeypatch: pytest.MonkeyPatch, rows: list[tuple[str, str]], line: str
    ) -> None:
        """Each YoY compares the same calendar month a year earlier; a month with no
        value at source is n/a, never a neighbouring month's 11- or 13-month change."""
        settings = _settings_with_fred(monkeypatch)
        _FakeFred(monkeypatch).series = {"CPIAUCSL": rows}
        snap = await fetch_macro_snapshot(settings)
        assert snap is not None
        assert line in format_macro_snapshot(snap).splitlines()

    @pytest.mark.anyio
    async def test_holiday_dot_value_filtered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FRED returns '.' for holidays/missing data — must not crash."""
        settings = _settings_with_fred(monkeypatch)
        # 30 obs anchored at "today" so the staleness guard in _build_daily
        # doesn't drop the latest, half are "."
        today = datetime.now(UTC).date()
        dotted = [
            (
                (today - timedelta(days=i)).isoformat(),
                "." if i % 2 == 0 else f"{4.30 + i * 0.01:.2f}",
            )
            for i in range(30)
        ]
        _FakeFred(monkeypatch).series = dict.fromkeys(macro_mod._SERIES_OBS_LIMITS, dotted)
        snap = await fetch_macro_snapshot(settings)
        assert snap is not None
        # Daily indicators should be present (filtering "." still leaves enough obs)
        assert snap.yield_10y is not None
        assert snap.fetched_at is not None

    @pytest.mark.anyio
    async def test_per_series_failure_drops_row_keeps_snapshot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One series 500-ing should drop just that row; other series render."""
        settings = _settings_with_fred(monkeypatch)
        _FakeFred(monkeypatch).errors["DGS10"] = 500
        snap = await fetch_macro_snapshot(settings)
        assert snap is not None
        assert snap.yield_10y is None  # the 500 series
        assert snap.yield_2y is not None  # other series rendered

    @pytest.mark.anyio
    async def test_failed_series_serves_last_good_rows_and_retries_next_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings_with_fred(monkeypatch)
        fred = _FakeFred(monkeypatch)
        first = await fetch_macro_snapshot(settings)
        assert first is not None and first.yield_10y is not None

        _expire_macro_cache()
        fred.errors["DGS10"] = 500
        with structlog.testing.capture_logs() as logs:
            second = await fetch_macro_snapshot(settings)
        assert second is not None
        assert second.yield_10y == first.yield_10y
        assert second.fetched_at == first.fetched_at
        assert second.yield_2y is not None
        [failed] = [e for e in logs if e["event"] == "macro_series_failed"]
        assert failed["log_level"] == "warning"
        assert failed["failures"] == {"DGS10": "FRED DGS10: HTTP 500"}
        assert "test-fred-key" not in repr(logs)

        fred.requested.clear()
        await fetch_macro_snapshot(settings)
        assert fred.requested == ["DGS10"]

        fred.requested.clear()
        del fred.errors["DGS10"]
        recovered = await fetch_macro_snapshot(settings)
        assert fred.requested == ["DGS10"]
        assert recovered is not None
        assert recovered.fetched_at > first.fetched_at

    @pytest.mark.anyio
    async def test_empty_response_is_logged_and_served_stale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings_with_fred(monkeypatch)
        fred = _FakeFred(monkeypatch)
        first = await fetch_macro_snapshot(settings)
        assert first is not None and first.yield_10y is not None

        _expire_macro_cache()
        fred.series["DGS10"] = []
        with structlog.testing.capture_logs() as logs:
            snap = await fetch_macro_snapshot(settings)
        assert snap is not None
        assert snap.yield_10y == first.yield_10y
        [failed] = [e for e in logs if e["event"] == "macro_series_failed"]
        assert failed["log_level"] == "warning"
        assert failed["failures"] == {"DGS10": "no observations"}

    @pytest.mark.anyio
    async def test_total_failure_serves_last_good_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings_with_fred(monkeypatch)
        fred = _FakeFred(monkeypatch)
        first = await fetch_macro_snapshot(settings)
        assert first is not None

        _expire_macro_cache()
        fred.down = True
        assert await fetch_macro_snapshot(settings) == first

    @pytest.mark.anyio
    async def test_cold_cache_total_failure_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings_with_fred(monkeypatch)
        _FakeFred(monkeypatch).down = True
        assert await fetch_macro_snapshot(settings) is None

    @pytest.mark.anyio
    async def test_slow_series_times_out_the_whole_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = _settings_with_fred(monkeypatch)
        fred = _FakeFred(monkeypatch)
        first = await fetch_macro_snapshot(settings)
        assert first is not None

        _expire_macro_cache()
        fred.slow.add("DGS10")
        monkeypatch.setattr(macro_mod, "_FETCH_TIMEOUT_SECONDS", 0.05)
        with structlog.testing.capture_logs() as logs:
            assert await fetch_macro_snapshot(settings) == first
        [failed] = [e for e in logs if e["event"] == "ttl_cache_many_refresh_failed"]
        assert failed["cache"] == "macro"

    @pytest.mark.anyio
    async def test_fresh_cache_skips_fetch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = _settings_with_fred(monkeypatch)
        fred = _FakeFred(monkeypatch)
        first = await fetch_macro_snapshot(settings)
        assert first is not None
        assert len(fred.requested) == len(macro_mod._SERIES_OBS_LIMITS)

        # Second call within TTL — should hit the cache, no new fetches
        fred.requested.clear()
        second = await fetch_macro_snapshot(settings)
        assert second == first
        assert fred.requested == []


# ── Formatter ──────────────────────────────────────────────────────────────


def _make_snapshot(**overrides: Any) -> MacroSnapshot:
    """Build a fully-populated snapshot for golden formatter tests."""
    now = datetime(2026, 5, 5, 14, 0, tzinfo=UTC)
    defaults: dict[str, Any] = {
        "fetched_at": now,
        "fed_funds": FedFundsLevel(
            value=Decimal("4.50"), last_change_date=datetime(2024, 12, 18, tzinfo=UTC)
        ),
        "yield_3m": DailyIndicator(
            value=Decimal("4.32"),
            as_of=now,
            value_1w_ago=Decimal("4.29"),
            value_1m_ago=Decimal("4.37"),
        ),
        "yield_2y": DailyIndicator(
            value=Decimal("4.18"),
            as_of=now,
            value_1w_ago=Decimal("4.20"),
            value_1m_ago=Decimal("4.30"),
        ),
        "yield_10y": DailyIndicator(
            value=Decimal("4.31"),
            as_of=now,
            value_1w_ago=Decimal("4.30"),
            value_1m_ago=Decimal("4.39"),
        ),
        "spread_2s10s": DailyIndicator(
            value=Decimal("0.13"),
            as_of=now,
            value_1m_ago=Decimal("0.09"),
        ),
        "spread_3m10y": DailyIndicator(
            value=Decimal("-0.01"),
            as_of=now,
            value_1m_ago=Decimal("0.12"),
        ),
        "breakeven_10y": DailyIndicator(
            value=Decimal("2.34"), as_of=now, value_1m_ago=Decimal("2.29")
        ),
        "hy_oas": DailyIndicator(
            value=Decimal("3.12"),
            as_of=now,
            value_1w_ago=Decimal("2.94"),
            value_1m_ago=Decimal("2.70"),
        ),
        "ig_oas": DailyIndicator(
            value=Decimal("0.98"),
            as_of=now,
            value_1w_ago=Decimal("0.94"),
            value_1m_ago=Decimal("0.89"),
        ),
        "vix": DailyIndicator(
            value=Decimal("14.1"),
            as_of=now,
            value_1w_ago=Decimal("13.3"),
            value_1m_ago=Decimal("15.3"),
        ),
        "usd_broad": DailyIndicator(
            value=Decimal("121.4"),
            as_of=now,
            value_1w_ago=Decimal("121.8"),
            value_1m_ago=Decimal("120.4"),
        ),
        "cpi_yoy": YoyIndicator(
            value=Decimal("3.2"),
            period=datetime(2026, 3, 1, tzinfo=UTC),
            prior_value=Decimal("3.1"),
        ),
        "core_pce_yoy": YoyIndicator(
            value=Decimal("2.8"),
            period=datetime(2026, 2, 1, tzinfo=UTC),
            prior_value=Decimal("2.9"),
        ),
        "nfp_mom": MonthlyIndicator(
            value=Decimal("254"),
            period=datetime(2026, 3, 1, tzinfo=UTC),
            prior_value=Decimal("180"),
        ),
        "unemployment": MonthlyIndicator(
            value=Decimal("3.9"),
            period=datetime(2026, 3, 1, tzinfo=UTC),
            prior_value=Decimal("3.8"),
        ),
        "jobless_claims": WeeklyIndicator(
            value=Decimal("220000"),
            period=datetime(2026, 5, 1, tzinfo=UTC),
            avg_4w=Decimal("235000"),
            prior_value=Decimal("230000"),
        ),
        "oil_wti": DailyIndicator(
            value=Decimal("72.30"),
            as_of=now,
            value_1w_ago=Decimal("71.45"),
            value_1m_ago=Decimal("74.85"),
        ),
        "nat_gas": DailyIndicator(
            value=Decimal("2.65"),
            as_of=now,
            value_1w_ago=Decimal("2.73"),
            value_1m_ago=Decimal("2.51"),
        ),
    }
    defaults.update(overrides)
    return MacroSnapshot(**defaults)


class TestFormatter:
    def test_full_snapshot_renders_all_sections(self) -> None:
        out = format_macro_snapshot(_make_snapshot())
        assert "Last prints — directional context only" in out
        assert "Fed funds 4.50%" in out
        assert "3M 4.32% (as of May 5," in out
        assert "2s10s +13bps (as of May 5," in out
        assert "Core PCE 2.8% YoY" in out
        assert "CPI 3.2% YoY" in out
        assert "10y breakeven 2.34% (as of May 5," in out
        assert "NFP +254k" in out
        assert "Unemployment 3.9%" in out
        assert "Initial claims 220k" in out
        assert "4w avg 235k" in out
        assert "HY OAS 312bps (as of May 5," in out
        assert "IG OAS 98bps (as of May 5," in out
        assert "VIX 14.1 (as of May 5," in out
        assert "USD broad index 121.4 (as of May 5," in out
        assert "WTI $72.30 (as of May 5," in out
        assert "NatGas $2.65 (as of May 5," in out
        assert out.splitlines()[-1].startswith("Snapshot fetched ")

    def test_partial_snapshot_omits_missing_sections(self) -> None:
        snap = _make_snapshot(
            hy_oas=None,
            ig_oas=None,
            vix=None,
            usd_broad=None,
            oil_wti=None,
            nat_gas=None,
        )
        out = format_macro_snapshot(snap)
        assert "Credit:" not in out
        assert "Vol:" not in out
        assert "Dollar:" not in out
        assert "Commodities:" not in out
        # Non-omitted sections still render
        assert "Yields:" in out
        assert "Inflation:" in out

    def test_negative_changes_use_minus_glyph(self) -> None:
        out = format_macro_snapshot(_make_snapshot())
        # Yield 3m 1m back was 4.37, current 4.32 → -5bps
        assert "-5bps" in out
        # 3m10y went from +12bps to -1bps → 1m -13bps
        assert "-13bps" in out

    def test_change_omitted_when_history_missing(self) -> None:
        snap = _make_snapshot(
            yield_10y=DailyIndicator(
                value=Decimal("4.31"),
                as_of=datetime(2026, 5, 5, tzinfo=UTC),
                # no value_1w_ago, no value_1m_ago
            ),
        )
        out = format_macro_snapshot(snap)
        # Yield row still renders with the as-of tag even when change history is missing
        assert "10Y 4.31% (as of May 5)" in out
