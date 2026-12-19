"""Async wrapper around the Alpaca Crypto Market Data REST API."""

from printer.brokers.alpaca.data_common import CRYPTO_PATHS, BaseMarketDataClient
from printer.config import Settings


class CryptoMarketDataClient(BaseMarketDataClient):
    """Async wrapper around the Alpaca Crypto Market Data API, returning our domain models."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, paths=CRYPTO_PATHS, component="crypto_market_data")
