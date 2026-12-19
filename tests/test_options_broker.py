"""Unit tests for the Alpaca options broker integration.

Covers OCC parsing, market classification, fee math, agent notes, and
the position_unit_price helper. No HTTP — all calls operate on pure
data or mocked broker structures.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from printer.brokers import classify_symbol
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.fees import (
    OPTION_FEE_PER_CONTRACT,
    compute_alpaca_option_fee,
    estimate_alpaca_order_fee,
)
from printer.support.types import MarketType
from printer.support.utils import (
    is_crypto_symbol,
    is_options_symbol,
    parse_occ,
    position_unit_price,
    share_price,
)
from printer.trading.models import Order, OrderSide, OrderStatus, OrderType, TimeInForce
from tests.helpers import make_settings

# ── OCC symbol parsing ────────────────────────────────────────────────────


class TestParseOcc:
    def test_call_basic(self) -> None:
        underlying, expiry, opt_type, strike = parse_occ("SPY250127C00608000")
        assert underlying == "SPY"
        assert expiry == date(2025, 1, 27)
        assert opt_type == "call"
        assert strike == Decimal("608")

    def test_put_with_fractional_strike(self) -> None:
        underlying, expiry, opt_type, strike = parse_occ("AAPL241115P00187500")
        assert underlying == "AAPL"
        assert expiry == date(2024, 11, 15)
        assert opt_type == "put"
        assert strike == Decimal("187.5")

    def test_six_char_root(self) -> None:
        underlying, _, _, _ = parse_occ("BRKB250117C00400000")
        assert underlying == "BRKB"

    def test_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Not an OCC option symbol"):
            parse_occ("SPY")
        with pytest.raises(ValueError, match="Not an OCC option symbol"):
            parse_occ("BTC/USD")
        with pytest.raises(ValueError, match="Not an OCC option symbol"):
            parse_occ("KXSEN-26FEB28-D49:yes")


# ── Symbol classification ────────────────────────────────────────────────


class TestSymbolClassification:
    def test_is_options_symbol_positive(self) -> None:
        assert is_options_symbol("SPY250127C00608000")
        assert is_options_symbol("AAPL241115P00187500")
        assert is_options_symbol("BRKB250117C00400000")

    def test_is_options_symbol_negative(self) -> None:
        assert not is_options_symbol("SPY")
        assert not is_options_symbol("AAPL")
        assert not is_options_symbol("BRK.B")  # class shares use dot
        assert not is_options_symbol("BTC/USD")
        assert not is_options_symbol("KXSEN-26FEB28-D49:yes")

    def test_is_options_symbol_rejects_invalid_dates(self) -> None:
        # Regex matches the shape but real-calendar validation must reject these
        # so parse_occ never sees an unparseable date.
        assert not is_options_symbol("SPY250230C00608000")  # Feb 30
        assert not is_options_symbol("SPY251301C00608000")  # month 13
        assert not is_options_symbol("SPY250132C00608000")  # day 32
        assert not is_options_symbol("SPY250431C00608000")  # April 31

    def test_is_options_symbol_rejects_near_misses(self) -> None:
        # Off-by-one in the strike block (only 7 digits instead of 8) — the
        # regex must reject these since parse_occ would slice into the wrong
        # fields and corrupt the underlying.
        assert not is_options_symbol("SPY250127C0060800")  # 7-digit strike
        assert not is_options_symbol("SPY250127C006080000")  # 9-digit strike
        assert not is_options_symbol("SPY250127X00608000")  # neither C nor P

    def test_alpaca_classify_market(self) -> None:
        assert AlpacaBroker.classify_market("SPY250127C00608000") == MarketType.OPTIONS
        assert AlpacaBroker.classify_market("BTC/USD") == MarketType.CRYPTO
        assert AlpacaBroker.classify_market("SPY") == MarketType.STOCKS
        assert AlpacaBroker.classify_market("KXSEN-26FEB28-D49:yes") is None

    def test_top_level_classify_symbol(self) -> None:
        assert classify_symbol("SPY250127C00608000") == MarketType.OPTIONS
        assert classify_symbol("BTC/USD") == MarketType.CRYPTO
        assert classify_symbol("SPY") == MarketType.STOCKS

    def test_is_crypto_symbol_does_not_match_options(self) -> None:
        # OCC contains no slash, so the legacy crypto helper should reject it.
        assert not is_crypto_symbol("SPY250127C00608000")


# ── position_unit_price helper ───────────────────────────────────────────


class TestPositionUnitPrice:
    def test_options_multiplied_by_100(self) -> None:
        assert position_unit_price("SPY250127C00608000", Decimal("1.50")) == Decimal("150.00")
        assert position_unit_price("AAPL241115P00187500", Decimal("0.05")) == Decimal("5.00")

    def test_stocks_unchanged(self) -> None:
        assert position_unit_price("AAPL", Decimal("180.50")) == Decimal("180.50")

    def test_crypto_unchanged(self) -> None:
        assert position_unit_price("BTC/USD", Decimal("50000")) == Decimal("50000")

    def test_none_returns_none(self) -> None:
        assert position_unit_price("SPY250127C00608000", None) is None
        assert position_unit_price("AAPL", None) is None


class TestSharePrice:
    """share_price is the inverse of position_unit_price — round-trip must hold."""

    def test_options_divided_by_100(self) -> None:
        assert share_price("SPY250127C00608000", Decimal("150")) == Decimal("1.5")

    def test_stocks_unchanged(self) -> None:
        assert share_price("AAPL", Decimal("180.50")) == Decimal("180.50")

    def test_none_returns_none(self) -> None:
        assert share_price("SPY250127C00608000", None) is None

    def test_roundtrip(self) -> None:
        for sym in ("SPY250127C00608000", "AAPL", "BTC/USD"):
            for raw in (Decimal("0.05"), Decimal("1.50"), Decimal("180.5")):
                assert share_price(sym, position_unit_price(sym, raw)) == raw


# ── Fees ─────────────────────────────────────────────────────────────────


class TestOptionFees:
    def test_constant_is_dime(self) -> None:
        # Conservative pre-exchange estimate.
        assert Decimal("0.10") == OPTION_FEE_PER_CONTRACT

    def test_compute_fee_per_contract(self) -> None:
        assert compute_alpaca_option_fee(Decimal("1")) == Decimal("0.10")
        assert compute_alpaca_option_fee(Decimal("10")) == Decimal("1.00")

    def test_compute_fee_zero_qty(self) -> None:
        assert compute_alpaca_option_fee(Decimal("0")) == Decimal("0")
        assert compute_alpaca_option_fee(Decimal("-1")) == Decimal("0")

    def test_compute_fee_partial_fill(self) -> None:
        # Locks the partial-fill path: fee scales with filled_qty, not order qty.
        assert compute_alpaca_option_fee(Decimal("2")) == Decimal("0.20")

    def test_alpaca_broker_estimate_fee_options(self) -> None:
        broker = AlpacaBroker(make_settings())
        fee = broker.estimate_fee(
            filled_qty=Decimal("5"),
            filled_avg_price=Decimal("1.50"),  # ignored for options
            side=OrderSide.BUY,
            market=MarketType.OPTIONS,
        )
        assert fee == Decimal("0.50")

    def test_alpaca_broker_estimate_fee_options_no_fill_price(self) -> None:
        # Options fee doesn't depend on price; should still compute even if price is None.
        broker = AlpacaBroker(make_settings())
        fee = broker.estimate_fee(
            filled_qty=Decimal("5"),
            filled_avg_price=None,
            side=OrderSide.BUY,
            market=MarketType.OPTIONS,
        )
        assert fee == Decimal("0.50")

    def test_estimate_alpaca_order_fee_options(self) -> None:
        order = Order(
            id="o1",
            symbol="SPY250127C00608000",
            qty=Decimal("3"),
            filled_qty=Decimal("3"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            limit_price=Decimal("1.50"),
            filled_avg_price=Decimal("1.50"),
        )
        assert estimate_alpaca_order_fee(order) == Decimal("0.30")

    def test_estimate_alpaca_order_fee_stocks(self) -> None:
        order = Order(
            id="o2",
            symbol="AAPL",
            qty=Decimal("100"),
            filled_qty=Decimal("100"),
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("180"),
        )
        # Should hit equity branch — non-zero fee on a sell.
        fee = estimate_alpaca_order_fee(order)
        assert fee is not None
        assert fee > Decimal("0")

    def test_estimate_alpaca_order_fee_crypto(self) -> None:
        order = Order(
            id="o3",
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            filled_qty=Decimal("0.5"),
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("50000"),
        )
        # Should hit crypto branch.
        fee = estimate_alpaca_order_fee(order)
        assert fee is not None
        assert fee > Decimal("0")

    def test_estimate_alpaca_order_fee_crypto_buy_is_zero(self) -> None:
        # Crypto buy fees are taken in the base asset — a USD estimate here
        # would book a fee that is never charged in USD.
        order = Order(
            id="o4",
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            filled_qty=Decimal("0.5"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("50000"),
        )
        assert estimate_alpaca_order_fee(order) == Decimal("0")


# ── Broker-spec hooks ────────────────────────────────────────────────────


class TestAlpacaBrokerOptionsHooks:
    def test_options_in_markets(self) -> None:
        assert MarketType.OPTIONS in AlpacaBroker.markets

    def test_default_index_symbol_is_spy(self) -> None:
        assert AlpacaBroker.default_index_symbol(MarketType.OPTIONS) == "SPY"

    def test_agent_notes_present(self) -> None:
        notes = AlpacaBroker.agent_notes(MarketType.OPTIONS)
        assert notes is not None
        assert "OCC" in notes
        # The premium-notional convention is the agent-facing critical detail.
        assert "premium" in notes.lower()
        assert "100" in notes
