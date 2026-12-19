"""Tests for technical indicator computations."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from printer.trading.models import Bar
from printer.trading.technicals import (
    BollingerBands,
    MACDResult,
    TechnicalSnapshot,
    atr,
    bollinger_bands,
    compute_technicals,
    ema,
    macd,
    rsi,
    sma,
)

_TS = datetime(2024, 6, 15, 14, 30, tzinfo=UTC)


def _d(values: list[float]) -> list[Decimal]:
    """Helper to create Decimal lists from floats."""
    return [Decimal(str(v)) for v in values]


def _make_bars(
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[int] | None = None,
) -> list[Bar]:
    """Create Bar objects from close prices, optionally with highs/lows/volumes."""
    if highs is None:
        highs = [c + 1.0 for c in closes]
    if lows is None:
        lows = [c - 1.0 for c in closes]
    if volumes is None:
        volumes = [1000] * len(closes)
    return [
        Bar(
            symbol="TEST",
            timestamp=_TS,
            open=Decimal(str(c)),
            high=Decimal(str(h)),
            low=Decimal(str(lo)),
            close=Decimal(str(c)),
            volume=Decimal(v),
        )
        for c, h, lo, v in zip(closes, highs, lows, volumes, strict=True)
    ]


# ── SMA ──────────────────────────────────────────────────────────────────────


class TestSMA:
    def test_basic(self) -> None:
        closes = _d([10.0, 20.0, 30.0, 40.0, 50.0])
        result = sma(closes, 5)
        assert result == pytest.approx(30.0)

    def test_uses_last_n(self) -> None:
        closes = _d([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(closes, 3)
        assert result == pytest.approx(4.0)  # avg of 3, 4, 5

    def test_not_enough_data(self) -> None:
        closes = _d([10.0, 20.0])
        assert sma(closes, 5) is None

    def test_period_equals_length(self) -> None:
        closes = _d([10.0, 20.0, 30.0])
        result = sma(closes, 3)
        assert result == pytest.approx(20.0)


# ── EMA ──────────────────────────────────────────────────────────────────────


class TestEMA:
    def test_basic(self) -> None:
        # EMA seeded with SMA of first N values, then smoothed
        closes = _d([22.0, 22.5, 23.0, 22.5, 23.5, 24.0, 23.0, 24.0, 24.5, 25.0])
        result = ema(closes, 5)
        assert result is not None
        assert isinstance(result, float)

    def test_not_enough_data(self) -> None:
        closes = _d([10.0, 20.0])
        assert ema(closes, 5) is None

    def test_single_period_equals_last_value(self) -> None:
        # EMA(1) should converge to last value since multiplier = 1.0
        closes = _d([10.0, 20.0, 30.0])
        result = ema(closes, 1)
        assert result == pytest.approx(30.0)

    def test_ema_responds_to_recent_prices(self) -> None:
        # EMA should be closer to recent prices than SMA
        closes = _d([10.0] * 10 + [20.0] * 5)
        ema_val = ema(closes, 10)
        sma_val = sma(closes, 10)
        assert ema_val is not None
        assert sma_val is not None
        # EMA reacts faster to the jump to 20
        assert ema_val > sma_val


# ── RSI ──────────────────────────────────────────────────────────────────────


class TestRSI:
    def test_all_gains(self) -> None:
        # Monotonically increasing → RSI = 100
        closes = _d([float(i) for i in range(1, 20)])
        result = rsi(closes)
        assert result == pytest.approx(100.0)

    def test_all_losses(self) -> None:
        # Monotonically decreasing → RSI = 0
        closes = _d([float(i) for i in range(20, 1, -1)])
        result = rsi(closes)
        assert result == pytest.approx(0.0)

    def test_neutral(self) -> None:
        # Alternating equal gains and losses → RSI ≈ 50
        closes = _d(
            [
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
                101.0,
                100.0,
            ]
        )
        result = rsi(closes)
        assert result is not None
        assert 45.0 <= result <= 55.0  # Should be near 50

    def test_not_enough_data(self) -> None:
        closes = _d([10.0] * 10)
        assert rsi(closes, 14) is None

    def test_minimum_data(self) -> None:
        # Exactly period + 1 values should work
        closes = _d([float(i) for i in range(15)])  # 15 values, period=14
        result = rsi(closes, 14)
        assert result is not None

    def test_range(self) -> None:
        # RSI should always be in [0, 100]
        closes = _d(
            [
                100.0,
                105.0,
                102.0,
                108.0,
                103.0,
                110.0,
                107.0,
                115.0,
                112.0,
                118.0,
                114.0,
                120.0,
                116.0,
                122.0,
                119.0,
                125.0,
            ]
        )
        result = rsi(closes)
        assert result is not None
        assert 0.0 <= result <= 100.0


# ── MACD ─────────────────────────────────────────────────────────────────────


class TestMACD:
    def test_not_enough_data(self) -> None:
        closes = _d([10.0] * 30)
        assert macd(closes, fast=12, slow=26, signal_period=9) is None  # needs 35

    def test_basic(self) -> None:
        # 40 data points should be enough (26 + 9 = 35 minimum)
        closes = _d([float(100 + i * 0.5) for i in range(40)])
        result = macd(closes)
        assert result is not None
        assert isinstance(result, MACDResult)
        # In an uptrend, MACD should be positive (fast EMA > slow EMA)
        assert result.value > 0
        assert result.histogram == pytest.approx(result.value - result.signal)

    def test_histogram_is_difference(self) -> None:
        closes = _d([float(100 + i * 0.3 + (i % 5) * 0.2) for i in range(50)])
        result = macd(closes)
        assert result is not None
        assert result.histogram == pytest.approx(result.value - result.signal)


# ── Bollinger Bands ──────────────────────────────────────────────────────────


class TestBollingerBands:
    def test_not_enough_data(self) -> None:
        closes = _d([10.0] * 10)
        assert bollinger_bands(closes, period=20) is None

    def test_flat_prices(self) -> None:
        # All same price → bands collapse to same value
        closes = _d([100.0] * 20)
        result = bollinger_bands(closes)
        assert result is not None
        assert result.upper == pytest.approx(100.0)
        assert result.middle == pytest.approx(100.0)
        assert result.lower == pytest.approx(100.0)

    def test_symmetric(self) -> None:
        # Upper and lower should be equidistant from middle
        closes = _d([float(100 + i * 0.5) for i in range(25)])
        result = bollinger_bands(closes)
        assert result is not None
        upper_dist = result.upper - result.middle
        lower_dist = result.middle - result.lower
        assert upper_dist == pytest.approx(lower_dist)

    def test_ordering(self) -> None:
        closes = _d(
            [
                100.0,
                102.0,
                98.0,
                103.0,
                97.0,
                104.0,
                96.0,
                105.0,
                95.0,
                106.0,
                94.0,
                107.0,
                93.0,
                108.0,
                92.0,
                109.0,
                91.0,
                110.0,
                90.0,
                111.0,
            ]
        )
        result = bollinger_bands(closes)
        assert result is not None
        assert result.lower < result.middle < result.upper


# ── ATR ──────────────────────────────────────────────────────────────────────


class TestATR:
    def test_not_enough_data(self) -> None:
        h = _d([11.0] * 10)
        lo = _d([9.0] * 10)
        c = _d([10.0] * 10)
        assert atr(h, lo, c, period=14) is None

    def test_basic(self) -> None:
        # Consistent range of 2 (high=11, low=9) → ATR ≈ 2
        h = _d([11.0] * 20)
        lo = _d([9.0] * 20)
        c = _d([10.0] * 20)
        result = atr(h, lo, c, period=14)
        assert result is not None
        assert result == pytest.approx(2.0)

    def test_with_gaps(self) -> None:
        # True range includes gap from previous close
        h = _d([11.0, 11.0, 15.0])  # gap up on bar 3
        lo = _d([9.0, 9.0, 13.0])
        c = _d([10.0, 10.0, 14.0])
        result = atr(h, lo, c, period=2)
        assert result is not None
        # Bar 2: TR = max(2, |11-10|, |9-10|) = 2
        # Bar 3: TR = max(2, |15-10|, |13-10|) = 5
        # SMA seed: (2) → then Wilder smooth: (2 * 1 + 5) / 2 = 3.5
        assert result == pytest.approx(3.5)


# ── TechnicalSnapshot ────────────────────────────────────────────────────────


class TestTechnicalSnapshot:
    def _make_snapshot(self, **kwargs: object) -> TechnicalSnapshot:
        defaults: dict[str, object] = {
            "symbol": "TEST",
            "timeframe": "1Day",
            "price": 100.0,
            "sma_20": None,
            "sma_50": None,
            "sma_200": None,
            "ema_9": None,
            "ema_21": None,
            "rsi_14": None,
            "macd_result": None,
            "bbands": None,
            "atr_14": None,
            "avg_volume_20": None,
        }
        defaults.update(kwargs)
        return TechnicalSnapshot(**defaults)  # type: ignore[arg-type]

    def test_model_dump_minimal(self) -> None:
        snap = self._make_snapshot()
        d = snap.model_dump()
        assert d["symbol"] == "TEST"
        assert d["timeframe"] == "1Day"
        assert d["price"] == 100.0
        # Raw numeric fields only — no pre-interpreted prose signals.
        assert "trend" not in d
        assert "momentum" not in d
        assert "volatility" not in d

    def test_model_dump_full(self) -> None:
        snap = self._make_snapshot(
            sma_20=95.0,
            rsi_14=55.0,
            macd_result=MACDResult(value=1.5, signal=1.0, histogram=0.5),
            bbands=BollingerBands(upper=110.0, middle=100.0, lower=90.0),
            atr_14=2.5,
        )
        d = snap.model_dump()
        assert d["sma_20"] == 95.0
        assert d["rsi_14"] == 55.0
        assert d["macd_result"]["value"] == 1.5
        assert d["bbands"]["upper"] == 110.0
        assert d["atr_14"] == 2.5

    def test_json_rounds_indicators_to_six_significant_figures(self) -> None:
        snap = self._make_snapshot(
            sma_50=218.87849999999997,
            atr_14=0.0000123456789,  # a sub-cent price scale keeps its digits
            avg_volume_20=12345678.9,
            macd_result=MACDResult(value=-2.3933784861295306, signal=1.0, histogram=0.5),
            bbands=BollingerBands(upper=110.123456789, middle=100.0, lower=90.0),
        )
        d = snap.model_dump(mode="json")
        assert d["sma_50"] == 218.878
        assert d["atr_14"] == 1.23457e-05
        assert d["avg_volume_20"] == 12345700.0
        assert d["macd_result"]["value"] == -2.39338
        assert d["bbands"]["upper"] == 110.123
        assert d["sma_20"] is None
        # Rounding applies to JSON output only; the in-process model keeps full precision.
        assert snap.sma_50 == 218.87849999999997


# ── compute_technicals integration ───────────────────────────────────────────


class TestComputeTechnicals:
    def test_with_enough_bars(self) -> None:
        # 250 bars to have all indicators computed
        closes = [100.0 + i * 0.1 for i in range(250)]
        bars = _make_bars(closes)
        result = compute_technicals(bars, "AAPL")
        assert result.symbol == "AAPL"
        assert result.timeframe == "1Day"
        # Exact Decimal from the bar close — quoted prices are never floats.
        assert result.price == Decimal(str(closes[-1]))
        assert result.sma_20 is not None
        assert result.sma_50 is not None
        assert result.sma_200 is not None
        assert result.ema_9 is not None
        assert result.ema_21 is not None
        assert result.rsi_14 is not None
        assert result.macd_result is not None
        assert result.bbands is not None
        assert result.atr_14 is not None
        assert result.avg_volume_20 == pytest.approx(1000.0)

    def test_avg_volume_covers_the_20_bars_before_the_latest(self) -> None:
        # The latest bar may still be forming — its partial volume stays out.
        volumes = [999_999] * 4 + [100 * i for i in range(1, 21)] + [5]
        result = compute_technicals(_make_bars([100.0] * 25, volumes=volumes), "AAPL")
        assert result.avg_volume_20 == pytest.approx(1050.0)
        assert compute_technicals(_make_bars([100.0] * 20), "AAPL").avg_volume_20 is None

    def test_with_minimal_bars(self) -> None:
        # Only 5 bars — most indicators should be None
        bars = _make_bars([100.0, 101.0, 102.0, 103.0, 104.0])
        result = compute_technicals(bars, "SPY", "1Hour")
        assert result.symbol == "SPY"
        assert result.timeframe == "1Hour"
        assert result.price == pytest.approx(104.0)
        assert result.sma_20 is None  # Not enough data
        assert result.sma_50 is None
        assert result.sma_200 is None
        assert result.rsi_14 is None
        assert result.avg_volume_20 is None

    def test_empty_bars_raises(self) -> None:
        with pytest.raises(ValueError, match="No bar data"):
            compute_technicals([], "AAPL")

    def test_serialization_roundtrip(self) -> None:
        closes = [100.0 + i * 0.1 for i in range(250)]
        bars = _make_bars(closes)
        result = compute_technicals(bars, "MSFT")
        # Verify model_dump_json roundtrip
        serialized = result.model_dump_json()
        assert isinstance(serialized, str)
        parsed = TechnicalSnapshot.model_validate_json(serialized)
        assert parsed.symbol == "MSFT"
        assert parsed.rsi_14 == result.rsi_14
