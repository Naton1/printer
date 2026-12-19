"""MarketClock model tests."""

from datetime import UTC, datetime

from printer.trading.models import MarketClock


class TestMarketClock:
    def test_basic_construction(self) -> None:
        now = datetime.now(UTC)
        clock = MarketClock(
            timestamp=now,
            is_open=True,
            next_open=now,
            next_close=now,
        )
        assert clock.is_open is True
        assert clock.timestamp == now

    def test_market_closed(self) -> None:
        now = datetime.now(UTC)
        clock = MarketClock(
            timestamp=now,
            is_open=False,
            next_open=now,
            next_close=now,
        )
        assert clock.is_open is False

    def test_serialization(self) -> None:
        now = datetime.now(UTC)
        clock = MarketClock(
            timestamp=now,
            is_open=True,
            next_open=now,
            next_close=now,
        )
        data = clock.model_dump(mode="json")
        assert "is_open" in data
        assert "next_open" in data
        assert "next_close" in data
        assert data["is_open"] is True
