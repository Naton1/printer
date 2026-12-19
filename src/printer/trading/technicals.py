"""Technical indicator computations from OHLCV bar data.

All functions operate on lists of Decimal close/high/low prices extracted
from Bar objects.  The high-level ``compute_technicals`` function takes
Bar objects directly and returns a complete indicator snapshot.
"""

from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, Field, PlainSerializer

from printer.support.utils import Dec
from printer.trading.models import Bar

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _round_sig(value: float) -> float:
    return float(f"{value:.6g}")


# Serialized at six significant figures: digits past that are float noise
# (218.87849999999997), and a fixed decimal count would erase sub-cent prices.
Indicator = Annotated[float, PlainSerializer(_round_sig, return_type=float, when_used="json")]


def _to_floats(values: list[Decimal]) -> list[float]:
    """Convert Decimal list to float list for arithmetic."""
    return [float(v) for v in values]


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------


def sma(closes: list[Decimal], period: int) -> float | None:
    """Simple moving average.  Returns None if not enough data."""
    if len(closes) < period:
        return None
    window = _to_floats(closes[-period:])
    return sum(window) / period


def _ema_series(data: list[float], period: int) -> list[float]:
    """EMA at each point from index ``period - 1`` on, seeded with the SMA of the first *period*."""
    multiplier = 2.0 / (period + 1)
    result = [sum(data[:period]) / period]
    for price in data[period:]:
        result.append((price - result[-1]) * multiplier + result[-1])
    return result


def ema(closes: list[Decimal], period: int) -> float | None:
    """Exponential moving average.  Returns None if not enough data."""
    if len(closes) < period:
        return None
    return _ema_series(_to_floats(closes), period)[-1]


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------


def rsi(closes: list[Decimal], period: int = 14) -> float | None:
    """Relative Strength Index (Wilder smoothing).

    Returns a value in [0, 100] or None if not enough data.
    Requires at least ``period + 1`` data points.
    """
    if len(closes) < period + 1:
        return None

    vals = _to_floats(closes)
    deltas = [vals[i] - vals[i - 1] for i in range(1, len(vals))]

    # Seed averages with SMA of first *period* deltas
    gains = [max(d, 0.0) for d in deltas[:period]]
    losses = [max(-d, 0.0) for d in deltas[:period]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    # Wilder smoothing for remaining deltas
    for d in deltas[period:]:
        avg_gain = (avg_gain * (period - 1) + max(d, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-d, 0.0)) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------


class MACDResult(BaseModel):
    """MACD line, signal line, and histogram."""

    value: Indicator
    signal: Indicator
    histogram: Indicator


def macd(
    closes: list[Decimal],
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> MACDResult | None:
    """MACD (Moving Average Convergence Divergence).

    Requires at least ``slow + signal_period`` data points.
    """
    needed = slow + signal_period
    if len(closes) < needed:
        return None

    vals = _to_floats(closes)
    ema_fast = _ema_series(vals, fast)
    ema_slow = _ema_series(vals, slow)

    # Align: ema_fast starts at index fast-1, ema_slow at slow-1
    # MACD line = fast EMA - slow EMA, aligned to slow EMA's range
    offset = slow - fast
    macd_line = [ema_fast[offset + i] - ema_slow[i] for i in range(len(ema_slow))]

    signal_line = _ema_series(macd_line, signal_period)

    macd_val = macd_line[-1]
    signal_val = signal_line[-1]
    return MACDResult(
        value=macd_val,
        signal=signal_val,
        histogram=macd_val - signal_val,
    )


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------


class BollingerBands(BaseModel):
    """Upper, middle (SMA), and lower Bollinger Bands."""

    upper: Indicator
    middle: Indicator
    lower: Indicator


def bollinger_bands(
    closes: list[Decimal],
    period: int = 20,
    num_std: float = 2.0,
) -> BollingerBands | None:
    """Bollinger Bands.  Returns None if not enough data."""
    if len(closes) < period:
        return None

    window = _to_floats(closes[-period:])
    middle = sum(window) / period
    variance = sum((x - middle) ** 2 for x in window) / period
    std = variance**0.5

    return BollingerBands(
        upper=middle + num_std * std,
        middle=middle,
        lower=middle - num_std * std,
    )


# ---------------------------------------------------------------------------
# ATR (Average True Range)
# ---------------------------------------------------------------------------


def atr(
    highs: list[Decimal],
    lows: list[Decimal],
    closes: list[Decimal],
    period: int = 14,
) -> float | None:
    """Average True Range (Wilder smoothing).

    Requires at least ``period + 1`` bars (need previous close for true range).
    """
    if len(closes) < period + 1:
        return None

    h = _to_floats(highs)
    lo = _to_floats(lows)
    c = _to_floats(closes)

    # True range: max(high-low, |high-prev_close|, |low-prev_close|)
    true_ranges = [
        max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, len(c))
    ]

    # Seed with SMA of first *period* true ranges
    result = sum(true_ranges[:period]) / period
    for tr in true_ranges[period:]:
        result = (result * (period - 1) + tr) / period
    return result


# ---------------------------------------------------------------------------
# High-level interface
# ---------------------------------------------------------------------------


class TechnicalSnapshot(BaseModel):
    """Complete technical indicator snapshot for a symbol."""

    symbol: str
    timeframe: str
    price: Dec

    # Moving averages
    sma_20: Indicator | None
    sma_50: Indicator | None
    sma_200: Indicator | None
    ema_9: Indicator | None
    ema_21: Indicator | None

    # Momentum
    rsi_14: Indicator | None
    macd_result: MACDResult | None

    # Volatility
    bbands: BollingerBands | None
    atr_14: Indicator | None

    # Liquidity
    avg_volume_20: Indicator | None

    # Set only when the newest bar predates the latest completed session, and
    # omitted otherwise so live rows stay as they were.
    last_bar_date: date | None = Field(default=None, exclude_if=lambda v: v is None)


def compute_technicals(
    bars: list[Bar],
    symbol: str,
    timeframe: str = "1Day",
) -> TechnicalSnapshot:
    """Compute all technical indicators from a list of Bar objects.

    Bars should be sorted oldest-first (ascending timestamp).
    """
    if not bars:
        msg = "No bar data to compute technicals"
        raise ValueError(msg)

    closes = [b.close for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    price = closes[-1]

    return TechnicalSnapshot(
        symbol=symbol,
        timeframe=timeframe,
        price=price,
        sma_20=sma(closes, 20),
        sma_50=sma(closes, 50),
        sma_200=sma(closes, 200),
        ema_9=ema(closes, 9),
        ema_21=ema(closes, 21),
        rsi_14=rsi(closes),
        macd_result=macd(closes),
        bbands=bollinger_bands(closes),
        atr_14=atr(highs, lows, closes),
        # The 20 bars before the latest: a still-forming bar's partial volume
        # would drag the average down.
        avg_volume_20=sma([b.volume for b in bars[-21:-1]], 20),
    )
