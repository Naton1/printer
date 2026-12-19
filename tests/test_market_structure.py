"""Tests for multi-timeframe market structure snapshots."""

from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import cast
from unittest.mock import MagicMock

import pytest

from printer.support.types import MarketType
from printer.trading import market_structure as ms
from printer.trading.market_data import MarketDataProtocol
from printer.trading.market_structure import (
    SymbolTechSnapshot,
    fetch_symbol_tech,
    tech_eligible_underlyings,
)
from printer.trading.models import Bar, OrderSide, Position

_END = datetime(2026, 5, 1, tzinfo=UTC)


def _bars(
    closes: list[float],
    *,
    symbol: str = "SPY",
    step_days: int = 1,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    vols: list[float] | None = None,
) -> list[Bar]:
    """Ascending daily bars; timestamps step back from ``_END`` by ``step_days``."""
    n = len(closes)
    hs = highs if highs is not None else [c + 1 for c in closes]
    los = lows if lows is not None else [c - 1 for c in closes]
    vs = vols if vols is not None else [1000.0] * n
    out: list[Bar] = []
    for i, (c, h, lo, v) in enumerate(zip(closes, hs, los, vs, strict=True)):
        ts = _END - timedelta(days=step_days * (n - 1 - i))
        out.append(
            Bar(
                symbol=symbol,
                timestamp=ts,
                open=Decimal(str(c)),
                high=Decimal(str(h)),
                low=Decimal(str(lo)),
                close=Decimal(str(c)),
                volume=Decimal(str(v)),
            )
        )
    return out


def _pos(
    symbol: str,
    *,
    market_value: str | None = None,
    cost_basis: str = "1000",
    qty: str = "1",
) -> Position:
    q = Decimal(qty)
    return Position(
        symbol=symbol,
        qty=q,
        side=OrderSide.BUY if q >= 0 else OrderSide.SELL,
        avg_entry_price=Decimal("100"),
        cost_basis=Decimal(cost_basis),
        realized_pnl=Decimal("0"),
        market_value=Decimal(market_value) if market_value is not None else None,
    )


class _FakeClient:
    """Minimal MarketDataProtocol stand-in: only get_bars/close are exercised."""

    def __init__(
        self,
        bars_by_tf: dict[str, list[Bar]] | None = None,
        fail_tfs: set[str] = frozenset(),  # type: ignore[assignment]
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self._bars_by_tf = bars_by_tf or {}
        self._fail = set(fail_tfs)

    async def get_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 30,
    ) -> list[Bar]:
        self.calls.append((symbol, timeframe))
        # Mirror the real contract: Alpaca's bars endpoint returns nothing
        # without a start, so a caller that drops it must fail loudly here.
        assert start is not None, "get_bars must be called with a start window"
        if timeframe in self._fail:
            raise RuntimeError("boom")
        return self._bars_by_tf.get(timeframe, _bars([100.0] * 60, symbol=symbol))

    async def close(self) -> None:  # pragma: no cover - never built-and-closed in tests
        pass


def _md(client: _FakeClient) -> Mapping[MarketType, MarketDataProtocol]:
    """Type-checked single-market mapping for the fake client (stocks)."""
    return {MarketType.STOCKS: cast(MarketDataProtocol, client)}


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    ms._cache.clear()
    yield
    ms._cache.clear()


# ── Return helpers ───────────────────────────────────────────────────────────


class TestReturns:
    def test_pct_change_1d(self) -> None:
        assert ms._pct_change_1d(_bars([100, 110])) == pytest.approx(0.10)

    def test_pct_change_1d_insufficient(self) -> None:
        assert ms._pct_change_1d(_bars([100])) is None

    def test_pct_change_1d_zero_prev(self) -> None:
        assert ms._pct_change_1d(_bars([0, 110])) is None

    def test_pct_change_within_tolerance(self) -> None:
        # 8 daily bars; the bar 7 days before the last is index 0 (close 100).
        bars = _bars([100, 101, 102, 103, 104, 105, 106, 110])
        assert ms._pct_change(bars, 7, 4) == pytest.approx(0.10)

    def test_pct_change_outside_tolerance(self) -> None:
        # Only ~2 days of history; a 30-day lookback is far outside tolerance.
        assert ms._pct_change(_bars([100, 101, 102]), 30, 12) is None

    def test_pct_change_insufficient(self) -> None:
        assert ms._pct_change(_bars([100]), 7, 4) is None


class TestRange:
    def test_high_low_from_weekly_closes(self) -> None:
        closes = [100.0] * 52
        closes[10] = 125.0  # max close
        closes[20] = 85.0  # min close
        weekly = _bars(closes, step_days=7)
        assert ms._high_52w(weekly, []) == 125.0
        assert ms._low_52w(weekly, []) == 85.0

    def test_ignores_bad_high_low_ticks(self) -> None:
        # A single erroneous intraday high/low must NOT corrupt the range —
        # closes drive it (regression guard for a bad low tick far below the closes).
        closes = [100.0] * 52
        highs = [101.0] * 52
        highs[5] = 9999.0  # garbage spike
        lows = [99.0] * 52
        lows[7] = 1.0  # garbage crash
        weekly = _bars(closes, step_days=7, highs=highs, lows=lows)
        assert ms._high_52w(weekly, []) == 100.0
        assert ms._low_52w(weekly, []) == 100.0

    def test_falls_back_to_daily_closes(self) -> None:
        closes = [100.0] * 252
        closes[5] = 125.0
        closes[7] = 85.0
        daily = _bars(closes)
        assert ms._high_52w([], daily) == 125.0
        assert ms._low_52w([], daily) == 85.0

    def test_short_window_returns_none(self) -> None:
        # Fewer than a full year of either timeframe → not labelled "52w".
        weekly = _bars([100.0] * 10, step_days=7)
        daily = _bars([100.0] * 100)
        assert ms._high_52w(weekly, daily) is None
        assert ms._low_52w(weekly, daily) is None

    def test_empty(self) -> None:
        assert ms._high_52w([], []) is None
        assert ms._low_52w([], []) is None


class TestRvol:
    def test_uses_prior_complete_session(self) -> None:
        # bars[-2] is the reference (prior complete session); bars[-1] may be an
        # in-progress partial day and must NOT affect the ratio.
        vols = [1000.0] * 23
        vols[21] = 1400.0  # bars[-2]: prior complete session
        vols[22] = 99999.0  # bars[-1]: in-progress partial — ignored
        bars = _bars([100.0] * 23, vols=vols)
        assert ms._rvol(bars) == pytest.approx(1.4)

    def test_insufficient_bars(self) -> None:
        assert ms._rvol(_bars([100.0] * 21)) is None  # needs >= 22

    def test_zero_average(self) -> None:
        vols = [0.0] * 23
        vols[21] = 1400.0
        assert ms._rvol(_bars([100.0] * 23, vols=vols)) is None


# ── Position selection ─────────────────────────────────────────────────────


class TestEligibleUnderlyings:
    def test_ranks_by_market_value(self) -> None:
        positions = [
            _pos("AAPL", market_value="500"),
            _pos("NVDA", market_value="2000"),
            _pos("MSFT", market_value="1000"),
        ]
        assert tech_eligible_underlyings(positions, limit=10) == ["NVDA", "MSFT", "AAPL"]

    def test_options_collapse_to_underlying(self) -> None:
        positions = [_pos("SPY250516C00490000", market_value="3000")]
        assert tech_eligible_underlyings(positions, limit=10) == ["SPY"]

    def test_dedup_underlying(self) -> None:
        positions = [
            _pos("SPY250516C00490000", market_value="3000"),
            _pos("SPY250516P00480000", market_value="2000"),
            _pos("QQQ", market_value="100"),
        ]
        assert tech_eligible_underlyings(positions, limit=10) == ["SPY", "QQQ"]

    def test_excludes_prediction(self) -> None:
        positions = [
            _pos("TRUMP-2024:yes", market_value="5000"),
            _pos("AAPL", market_value="100"),
        ]
        assert tech_eligible_underlyings(positions, limit=10) == ["AAPL"]

    def test_respects_cap(self) -> None:
        positions = [
            _pos("AAA", market_value="30"),
            _pos("BBB", market_value="20"),
            _pos("CCC", market_value="10"),
        ]
        assert tech_eligible_underlyings(positions, limit=2) == ["AAA", "BBB"]

    def test_falls_back_to_cost_basis(self) -> None:
        positions = [
            _pos("AAPL", cost_basis="500"),
            _pos("NVDA", cost_basis="2000"),
        ]
        assert tech_eligible_underlyings(positions, limit=10) == ["NVDA", "AAPL"]

    def test_exclude_frees_cap_slot_for_real_holding(self) -> None:
        # A held index (SPY) plus 15 non-index underlyings. Without exclusion the
        # index eats a cap slot and the 15th holding is dropped; excluding it (as
        # the orchestrator does, since indices are fetched separately) frees the
        # slot so every real holding makes the cut — matching what the builder
        # renders, so fetch set and render set never diverge.
        stocks = [_pos(f"S{i:02d}", market_value=str(100 - i)) for i in range(15)]
        positions = [_pos("SPY", market_value="10000"), *stocks]

        without = tech_eligible_underlyings(positions, limit=15)
        assert "SPY" in without and "S14" not in without  # index took a slot, S14 dropped

        with_exclude = tech_eligible_underlyings(positions, limit=15, exclude={"SPY"})
        assert "SPY" not in with_exclude
        assert with_exclude == [f"S{i:02d}" for i in range(15)]  # all 15 holdings present


# ── Fetcher ────────────────────────────────────────────────────────────────


class TestFetchSymbolTech:
    async def test_returns_snapshot_with_all_timeframes(self) -> None:
        client = _FakeClient()
        result = await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(client))
        assert "SPY" in result
        snap = result["SPY"]
        assert isinstance(snap, SymbolTechSnapshot)
        assert snap.symbol == "SPY"
        assert snap.price == 100.0
        assert snap.tech_1d is not None
        assert snap.tech_1w is not None
        assert snap.tech_1h is not None
        assert {tf for _, tf in client.calls} == {"1Day", "1Week", "1Hour"}

    async def test_cache_hit_skips_refetch(self) -> None:
        client = _FakeClient()
        settings = MagicMock()
        await fetch_symbol_tech(settings, ["SPY"], market_data=_md(client))
        first = len(client.calls)
        assert first == 3
        await fetch_symbol_tech(settings, ["SPY"], market_data=_md(client))
        assert len(client.calls) == first  # served from cache, no new fetches

    async def test_partial_timeframe_failure_omits_that_timeframe(self) -> None:
        client = _FakeClient(fail_tfs={"1Week"})
        result = await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(client))
        snap = result["SPY"]
        assert snap.tech_1d is not None
        assert snap.tech_1h is not None
        assert snap.tech_1w is None  # weekly failed → omitted, never raised

    async def test_daily_failure_skips_symbol(self) -> None:
        client = _FakeClient(fail_tfs={"1Day"})
        result = await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(client))
        assert "SPY" not in result  # daily is the anchor

    async def test_prediction_symbol_skipped(self) -> None:
        client = _FakeClient()
        result = await fetch_symbol_tech(MagicMock(), ["TRUMP-2024:yes"], market_data=_md(client))
        assert result == {}
        assert client.calls == []

    async def test_empty_symbols_returns_empty(self) -> None:
        assert await fetch_symbol_tech(MagicMock(), []) == {}

    async def test_dedupes_requested_symbols(self) -> None:
        client = _FakeClient()
        await fetch_symbol_tech(MagicMock(), ["SPY", "SPY"], market_data=_md(client))
        # 3 timeframes fetched once, not twice
        assert len(client.calls) == 3

    async def test_computes_real_returns(self) -> None:
        # Distinct closes → real 1d return: (110 - 105) / 105.
        daily = _bars([100, 101, 102, 103, 104, 105, 106, 110])
        client = _FakeClient(bars_by_tf={"1Day": daily, "1Week": daily, "1Hour": daily})
        result = await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(client))
        assert result["SPY"].change_1d == pytest.approx((110 - 106) / 106)

    async def test_serves_stale_on_refetch_failure(self) -> None:
        # Seed a fresh entry, force it stale, then fail the refetch.
        await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(_FakeClient()))
        ts, snap = ms._cache._entries["SPY"]
        ms._cache._entries["SPY"] = (ts - timedelta(seconds=ms._CACHE_TTL_SECONDS + 1), snap)
        bad = _FakeClient(fail_tfs={"1Day", "1Week", "1Hour"})
        result = await fetch_symbol_tech(MagicMock(), ["SPY"], market_data=_md(bad))
        assert result["SPY"] is snap  # served stale rather than dropped
