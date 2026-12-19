"""Tests for the crypto market data client."""

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest

from printer.brokers.alpaca.crypto_market_data import CryptoMarketDataClient
from tests.helpers import make_settings
from tests.helpers import mock_response as _mock_response

_NOW = datetime.now(UTC).isoformat()


def _make_client() -> CryptoMarketDataClient:
    """Create a CryptoMarketDataClient with mocked httpx.AsyncClient."""
    with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
        return CryptoMarketDataClient(make_settings())


class TestCryptoMarketDataClient:
    async def test_get_latest_quote(self) -> None:
        client = _make_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "quotes": {
                        "BTC/USD": {"bp": 50000.0, "ap": 50001.0, "bs": 1.0, "as": 2.0, "t": _NOW}
                    }
                }
            )
        )
        quote = await client.get_latest_quote("BTC/USD")
        assert quote.symbol == "BTC/USD"
        assert quote.bid_price == Decimal("50000.0")

    async def test_get_latest_quote_missing(self) -> None:
        client = _make_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"quotes": {}}))
        with pytest.raises(ValueError, match="No quote data"):
            await client.get_latest_quote("BTC/USD")

    async def test_get_latest_quotes(self) -> None:
        client = _make_client()
        client._http.get = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "quotes": {
                        "BTC/USD": {"bp": 50000.0, "ap": 50001.0, "bs": 1.0, "as": 2.0, "t": _NOW}
                    }
                }
            )
        )
        quotes = await client.get_latest_quotes(["BTC/USD", "ETH/USD"])
        assert len(quotes) == 1
        assert quotes[0].symbol == "BTC/USD"

    async def test_get_bars(self) -> None:
        client = _make_client()
        bar_data = {
            "t": _NOW,
            "o": 50000.0,
            "h": 51000.0,
            "l": 49000.0,
            "c": 50500.0,
            "v": 100.0,
            "vw": 50250.0,
        }
        client._http.get = AsyncMock(
            return_value=_mock_response(json_data={"bars": {"BTC/USD": [bar_data]}})
        )
        bars = await client.get_bars("BTC/USD", timeframe="1Day", limit=10)
        assert len(bars) == 1
        assert bars[0].symbol == "BTC/USD"
        assert bars[0].close == Decimal("50500.0")

    async def test_get_bars_empty(self) -> None:
        client = _make_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"bars": {}}))
        bars = await client.get_bars("BTC/USD")
        assert bars == []

    async def test_get_snapshot(self) -> None:
        client = _make_client()
        snap_data = {
            "latestTrade": {"p": 50000.0, "s": 0.5, "t": _NOW},
            "latestQuote": {"bp": 49999.0, "ap": 50001.0, "bs": 1.0, "as": 2.0},
        }
        client._http.get = AsyncMock(
            return_value=_mock_response(json_data={"snapshots": {"BTC/USD": snap_data}})
        )
        snapshot = await client.get_snapshot("BTC/USD")
        assert snapshot.symbol == "BTC/USD"
        assert snapshot.latest_trade_price == Decimal("50000.0")

    async def test_get_snapshot_missing(self) -> None:
        client = _make_client()
        client._http.get = AsyncMock(return_value=_mock_response(json_data={"snapshots": {}}))
        with pytest.raises(ValueError, match="No snapshot data"):
            await client.get_snapshot("BTC/USD")

    async def test_get_bars_paginates(self) -> None:
        client = _make_client()
        # Mock data in descending order (as Alpaca returns with sort=desc)
        bar1 = {
            "t": _NOW,
            "o": 50500.0,
            "h": 52000.0,
            "l": 50000.0,
            "c": 51000.0,
            "v": 120.0,
            "vw": 51000.0,
        }
        bar2 = {
            "t": _NOW,
            "o": 50000.0,
            "h": 51000.0,
            "l": 49000.0,
            "c": 50500.0,
            "v": 100.0,
            "vw": 50250.0,
        }
        page1 = _mock_response(
            json_data={
                "bars": {"BTC/USD": [bar1]},
                "next_page_token": "tok1",
            }
        )
        page2 = _mock_response(
            json_data={
                "bars": {"BTC/USD": [bar2]},
            }
        )
        client._http.get = AsyncMock(side_effect=[page1, page2])
        bars = await client.get_bars("BTC/USD", timeframe="1Day", limit=30)
        assert len(bars) == 2
        # After reversal: ascending order
        assert bars[0].close == Decimal("50500.0")
        assert bars[1].close == Decimal("51000.0")
        assert client._http.get.call_count == 2

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_retries_transient_then_succeeds(self, _sleep: AsyncMock) -> None:
        """A transient ConnectionError on the first call recovers on the second."""
        client = _make_client()
        good_response = _mock_response(
            json_data={
                "quotes": {
                    "BTC/USD": {"bp": 50000.0, "ap": 50001.0, "bs": 1.0, "as": 2.0, "t": _NOW}
                }
            }
        )
        client._http.get = AsyncMock(side_effect=[ConnectionError("reset"), good_response])
        quote = await client.get_latest_quote("BTC/USD")
        assert quote.symbol == "BTC/USD"
        assert client._http.get.call_count == 2
