"""Registry tests — BROKERS, broker_for_market, classify_symbol, uses_broker.

These were added as follow-ups to PR #1's initial review: the registry
functions were untested in isolation, which becomes risky the moment
dispatch code starts relying on them (PRs #2+).
"""

from __future__ import annotations

import pytest

from printer.brokers import (
    BROKERS,
    BrokerName,
    BrokerSpec,
    SessionBrokers,
    broker_for_market,
    classify_symbol,
    market_data_for,
    uses_broker,
    validate_broker_protocols,
)
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.base import CryptoBroker, PredictionBroker, StockBroker
from printer.brokers.kalshi.broker import KalshiBroker
from printer.config import Settings
from printer.support.types import MarketType
from tests.helpers import kalshi_test_pem, make_kalshi_settings, make_settings


def _settings_for(name: BrokerName) -> Settings:
    """Build a Settings with valid credentials for the given broker name."""
    match name:
        case BrokerName.ALPACA:
            return make_settings()
        case BrokerName.KALSHI:
            return make_kalshi_settings(kalshi_private_key=kalshi_test_pem())
        case _:
            msg = f"No test settings factory for broker {name.value}"
            raise ValueError(msg)


class TestBrokersRegistry:
    def test_contains_alpaca_and_kalshi(self) -> None:
        assert set(BROKERS) == {BrokerName.ALPACA, BrokerName.KALSHI}

    def test_alpaca_spec_metadata_mirrors_adapter(self) -> None:
        """BrokerSpec should not re-declare metadata that lives on the adapter."""
        spec = BROKERS[BrokerName.ALPACA]
        assert spec.name == BrokerName.ALPACA
        assert spec.markets is AlpacaBroker.markets
        assert spec.classify_market is AlpacaBroker.classify_market

    def test_kalshi_spec_metadata_mirrors_adapter(self) -> None:
        spec = BROKERS[BrokerName.KALSHI]
        assert spec.name == BrokerName.KALSHI
        assert spec.markets is KalshiBroker.markets
        assert spec.classify_market is KalshiBroker.classify_market


class TestBrokerForMarket:
    def test_stocks_returns_alpaca(self) -> None:
        spec = broker_for_market(MarketType.STOCKS)
        assert spec.name == BrokerName.ALPACA

    def test_crypto_returns_alpaca(self) -> None:
        spec = broker_for_market(MarketType.CRYPTO)
        assert spec.name == BrokerName.ALPACA

    def test_prediction_returns_kalshi(self) -> None:
        spec = broker_for_market(MarketType.PREDICTION)
        assert spec.name == BrokerName.KALSHI

    def test_multiple_brokers_for_same_market_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two specs claiming the same market must raise at lookup time."""
        conflicting = BrokerSpec(
            name=BrokerName.KALSHI,
            markets=frozenset({MarketType.CRYPTO, MarketType.PREDICTION}),
            creds_ok=lambda _s: False,
            env_keys=(),
            build=KalshiBroker,
            classify_market=KalshiBroker.classify_market,
            agent_notes=KalshiBroker.agent_notes,
            default_index_symbol=KalshiBroker.default_index_symbol,
            build_market_data=None,
        )
        monkeypatch.setattr(
            "printer.brokers.BROKERS",
            {BrokerName.ALPACA: BROKERS[BrokerName.ALPACA], BrokerName.KALSHI: conflicting},
        )
        with pytest.raises(RuntimeError, match="Multiple brokers"):
            broker_for_market(MarketType.CRYPTO)

    def test_no_broker_for_market_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With the EVENTS-serving broker removed, EVENTS lookup fails fast."""
        monkeypatch.setattr(
            "printer.brokers.BROKERS",
            {BrokerName.ALPACA: BROKERS[BrokerName.ALPACA]},
        )
        with pytest.raises(RuntimeError, match="No broker registered"):
            broker_for_market(MarketType.PREDICTION)


class TestClassifySymbol:
    def test_stock_ticker(self) -> None:
        assert classify_symbol("AAPL") == MarketType.STOCKS

    def test_crypto_pair(self) -> None:
        assert classify_symbol("BTC/USD") == MarketType.CRYPTO

    def test_kalshi_vbook_symbol(self) -> None:
        assert classify_symbol("PRES-2024-DEM:yes") == MarketType.PREDICTION

    def test_unknown_symbol_stays_with_alpaca_default(self) -> None:
        """Alpaca claims every non-``:`` symbol as STOCKS (by design)."""
        assert classify_symbol("random-junk") == MarketType.STOCKS

    def test_malformed_colon_symbol_unclaimed(self) -> None:
        """Neither broker claims a ``:``-containing symbol that isn't a valid vbook symbol.

        Alpaca skips any ``:``; the stricter Kalshi check rejects the bad side.
        """
        assert classify_symbol("FOO:garbage") is None
        assert classify_symbol(":yes") is None

    def test_multi_claim_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If two brokers both claim a symbol, classify_symbol fails fast."""
        # Swap Kalshi's classify_market to claim every symbol as EVENTS;
        # Alpaca will still claim plain tickers as STOCKS → ambiguous.
        conflicting = BrokerSpec(
            name=BrokerName.KALSHI,
            markets=KalshiBroker.markets,
            creds_ok=lambda _s: False,
            env_keys=(),
            build=KalshiBroker,
            classify_market=lambda _sym: MarketType.PREDICTION,
            agent_notes=KalshiBroker.agent_notes,
            default_index_symbol=KalshiBroker.default_index_symbol,
            build_market_data=None,
        )
        monkeypatch.setattr(
            "printer.brokers.BROKERS",
            {BrokerName.ALPACA: BROKERS[BrokerName.ALPACA], BrokerName.KALSHI: conflicting},
        )
        with pytest.raises(RuntimeError, match="claimed by multiple brokers"):
            classify_symbol("AAPL")


class TestUsesBroker:
    def test_alpaca_with_stocks(self) -> None:
        assert uses_broker(BrokerName.ALPACA, frozenset({MarketType.STOCKS}))

    def test_alpaca_with_crypto(self) -> None:
        assert uses_broker(BrokerName.ALPACA, frozenset({MarketType.CRYPTO}))

    def test_alpaca_with_prediction_is_false(self) -> None:
        assert not uses_broker(BrokerName.ALPACA, frozenset({MarketType.PREDICTION}))

    def test_kalshi_with_events(self) -> None:
        assert uses_broker(BrokerName.KALSHI, frozenset({MarketType.PREDICTION}))

    def test_kalshi_with_stocks_is_false(self) -> None:
        assert not uses_broker(BrokerName.KALSHI, frozenset({MarketType.STOCKS}))

    def test_mixed_markets_match_either(self) -> None:
        mixed = frozenset({MarketType.STOCKS, MarketType.PREDICTION})
        assert uses_broker(BrokerName.ALPACA, mixed)
        assert uses_broker(BrokerName.KALSHI, mixed)

    def test_empty_markets_matches_nothing(self) -> None:
        assert not uses_broker(BrokerName.ALPACA, frozenset())
        assert not uses_broker(BrokerName.KALSHI, frozenset())


class TestMarketDataFor:
    """``market_data_for`` is the registry-dispatched market-data builder."""

    def test_stocks_returns_equity_client(self) -> None:
        from printer.brokers.alpaca.market_data import MarketDataClient

        client = market_data_for(make_settings(), MarketType.STOCKS)
        assert isinstance(client, MarketDataClient)

    def test_crypto_returns_crypto_client(self) -> None:
        from printer.brokers.alpaca.crypto_market_data import CryptoMarketDataClient

        client = market_data_for(make_settings(), MarketType.CRYPTO)
        assert isinstance(client, CryptoMarketDataClient)

    def test_prediction_returns_none(self) -> None:
        """Kalshi has no market-data factory — prediction discovery lives on the broker."""

        assert market_data_for(make_kalshi_settings(), MarketType.PREDICTION) is None

    def test_missing_credentials_returns_none(self) -> None:

        # Kalshi creds are set; Alpaca creds are not → no market data for stocks.
        assert market_data_for(make_kalshi_settings(), MarketType.STOCKS) is None

    def test_missing_credentials_logs_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Missing creds warn on first call only — avoid log spam on repeat calls."""
        from unittest.mock import patch

        import printer.brokers as brokers_pkg

        monkeypatch.setattr(brokers_pkg, "_MD_MISSING_CREDS_WARNED", set())

        settings = make_kalshi_settings()
        with patch("structlog.get_logger") as get_logger:
            warn = get_logger.return_value.warning
            assert market_data_for(settings, MarketType.STOCKS) is None
            assert market_data_for(settings, MarketType.STOCKS) is None
            assert warn.call_count == 1

    def test_prediction_broker_no_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Prediction brokers have no factory by design — never warn."""
        from unittest.mock import patch

        import printer.brokers as brokers_pkg

        monkeypatch.setattr(brokers_pkg, "_MD_MISSING_CREDS_WARNED", set())
        settings = _settings_for(BrokerName.KALSHI)
        with patch("structlog.get_logger") as get_logger:
            assert market_data_for(settings, MarketType.PREDICTION) is None
            get_logger.return_value.warning.assert_not_called()


class TestRegistryProtocolInvariant:
    """Each spec's ``markets`` must be backed by the matching protocol on the adapter."""

    @pytest.mark.parametrize("spec", BROKERS.values(), ids=lambda s: s.name.value)
    def test_spec_markets_match_protocol_implementation(self, spec: BrokerSpec) -> None:
        broker = spec.build(_settings_for(spec.name), None)
        if MarketType.STOCKS in spec.markets:
            assert isinstance(broker, StockBroker), (
                f"{spec.name.value} claims STOCKS but isn't a StockBroker"
            )
        if MarketType.CRYPTO in spec.markets:
            assert isinstance(broker, CryptoBroker), (
                f"{spec.name.value} claims CRYPTO but isn't a CryptoBroker"
            )
        if MarketType.PREDICTION in spec.markets:
            assert isinstance(broker, PredictionBroker), (
                f"{spec.name.value} claims EVENTS but isn't a PredictionBroker"
            )


class TestValidateBrokerProtocols:
    """Host-start invariant: the (MarketType → Broker) map respects each protocol."""

    def test_real_registry_brokers_pass(self) -> None:
        """The live adapters must satisfy the invariant — fail the test if they regress."""
        alpaca = AlpacaBroker(make_settings())
        kalshi = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
        brokers = {
            MarketType.STOCKS: alpaca,
            MarketType.CRYPTO: alpaca,
            MarketType.PREDICTION: kalshi,
        }
        validate_broker_protocols(brokers)

    def test_stock_slot_with_prediction_only_broker_raises(self) -> None:
        """A prediction-only broker registered under STOCKS fails loud."""
        kalshi = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
        with pytest.raises(RuntimeError, match="does not implement StockBroker"):
            validate_broker_protocols({MarketType.STOCKS: kalshi})

    def test_prediction_slot_with_spot_only_broker_raises(self) -> None:
        """An equity broker registered under EVENTS fails loud."""
        alpaca = AlpacaBroker(make_settings())
        with pytest.raises(RuntimeError, match="does not implement PredictionBroker"):
            validate_broker_protocols({MarketType.PREDICTION: alpaca})


class TestSessionBrokers:
    def test_same_instance_under_stocks_and_crypto_dedupes(self) -> None:
        """Alpaca serves both markets from one instance — ``by_name`` sees it once."""
        alpaca = AlpacaBroker(make_settings())
        sb = SessionBrokers(stocks=alpaca, crypto=alpaca)
        assert list(sb.by_name) == [BrokerName.ALPACA]
        assert sb.by_name[BrokerName.ALPACA] is alpaca

    def test_conflicting_instances_same_name_raises(self) -> None:
        """Two distinct AlpacaBroker instances sharing a name is a registry bug — fail loud."""
        alpaca_a = AlpacaBroker(make_settings())
        alpaca_b = AlpacaBroker(make_settings())
        with pytest.raises(RuntimeError, match="Conflicting instances for broker alpaca"):
            SessionBrokers(stocks=alpaca_a, crypto=alpaca_b)
