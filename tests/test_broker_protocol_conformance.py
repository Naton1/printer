"""Protocol-conformance tests — each adapter satisfies the protocols it claims.

Runs ``isinstance`` checks against the ``@runtime_checkable`` protocols so a
missing attribute (adapter forgets to implement a new protocol method) fails
the suite immediately.  Signature-level drift (parameter rename, dropped
``async``, return-type change) is caught by mypy-strict at import time via
``uv run mypy src/`` — ``@runtime_checkable`` only checks attribute
*presence*, not signatures.  Alpaca satisfies both ``StockBroker`` and
``CryptoBroker`` because its API shape is the same for both markets.
"""

from __future__ import annotations

import pytest

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.base import Broker, CryptoBroker, PredictionBroker, StockBroker
from printer.brokers.kalshi.broker import KalshiBroker
from printer.support.types import MarketType
from tests.helpers import kalshi_test_pem, make_kalshi_settings, make_settings


@pytest.fixture
def alpaca() -> AlpacaBroker:
    return AlpacaBroker(make_settings())


@pytest.fixture
def kalshi() -> KalshiBroker:
    return KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))


class TestAlpacaBrokerConformance:
    def test_is_broker(self, alpaca: AlpacaBroker) -> None:
        assert isinstance(alpaca, Broker)

    def test_is_stock_broker(self, alpaca: AlpacaBroker) -> None:
        assert isinstance(alpaca, StockBroker)

    def test_is_crypto_broker(self, alpaca: AlpacaBroker) -> None:
        """Same adapter satisfies both — Alpaca's API shape is uniform across stocks and crypto."""
        assert isinstance(alpaca, CryptoBroker)

    def test_not_prediction_broker(self, alpaca: AlpacaBroker) -> None:
        assert not isinstance(alpaca, PredictionBroker)

    def test_metadata(self, alpaca: AlpacaBroker) -> None:
        assert alpaca.name == "alpaca"
        assert MarketType.STOCKS in alpaca.markets
        assert MarketType.CRYPTO in alpaca.markets
        assert MarketType.PREDICTION not in alpaca.markets

    def test_classifies_stock(self, alpaca: AlpacaBroker) -> None:
        assert alpaca.classify_market("AAPL") == MarketType.STOCKS

    def test_classifies_crypto(self, alpaca: AlpacaBroker) -> None:
        assert alpaca.classify_market("BTC/USD") == MarketType.CRYPTO

    def test_rejects_kalshi_symbol(self, alpaca: AlpacaBroker) -> None:
        assert alpaca.classify_market("PRES-2024-DEM:yes") is None

    def test_agent_notes_populated(self, alpaca: AlpacaBroker) -> None:
        assert alpaca.agent_notes(MarketType.STOCKS)
        assert alpaca.agent_notes(MarketType.CRYPTO)
        assert alpaca.agent_notes(MarketType.PREDICTION) is None

    def test_error_types_populated(self, alpaca: AlpacaBroker) -> None:
        assert ConnectionError in alpaca.error_types
        assert TimeoutError in alpaca.error_types


class TestKalshiBrokerConformance:
    def test_is_broker(self, kalshi: KalshiBroker) -> None:
        assert isinstance(kalshi, Broker)

    def test_is_prediction_broker(self, kalshi: KalshiBroker) -> None:
        assert isinstance(kalshi, PredictionBroker)

    def test_not_stock_broker(self, kalshi: KalshiBroker) -> None:
        assert not isinstance(kalshi, StockBroker)

    def test_not_crypto_broker(self, kalshi: KalshiBroker) -> None:
        assert not isinstance(kalshi, CryptoBroker)

    def test_metadata(self, kalshi: KalshiBroker) -> None:
        assert kalshi.name == "kalshi"
        assert kalshi.markets == frozenset({MarketType.PREDICTION})

    def test_classifies_kalshi_symbol(self, kalshi: KalshiBroker) -> None:
        assert kalshi.classify_market("PRES-2024-DEM:yes") == MarketType.PREDICTION

    def test_rejects_stock_symbol(self, kalshi: KalshiBroker) -> None:
        assert kalshi.classify_market("AAPL") is None

    def test_rejects_crypto_symbol(self, kalshi: KalshiBroker) -> None:
        assert kalshi.classify_market("BTC/USD") is None

    def test_agent_notes_populated(self, kalshi: KalshiBroker) -> None:
        assert kalshi.agent_notes(MarketType.PREDICTION)
        assert kalshi.agent_notes(MarketType.STOCKS) is None

    def test_error_types_populated(self, kalshi: KalshiBroker) -> None:
        assert ConnectionError in kalshi.error_types
        assert TimeoutError in kalshi.error_types
