"""KalshiClient tests with httpx response mocking."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import structlog

from printer.brokers.kalshi.client import (
    KalshiAPIError,
    KalshiClient,
    _is_retryable_kalshi,
    _parse_candlestick,
    _search_matches,
)
from printer.trading.prediction import (
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractPosition,
    ContractSide,
    ContractTimeInForce,
    Event,
    Fill,
    Market,
    MarketMatch,
    Settlement,
    Trade,
)

# ── Helpers ────────────────────────────────────────────────────────────────


def _json_response(data: dict[str, Any], status: int = 200) -> httpx.Response:
    """Build a mock httpx.Response from a dict."""
    return httpx.Response(
        status_code=status,
        content=json.dumps(data).encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("GET", "https://test"),
    )


def _mock_client() -> KalshiClient:
    """Create a KalshiClient with mocked internals (no real auth)."""
    client = KalshiClient.__new__(KalshiClient)
    client._base_url = "https://test-api.kalshi.co/trade-api/v2"
    client._auth = AsyncMock()  # type: ignore[assignment]
    client._auth.create_auth_headers = lambda method, url: {}
    client._http = AsyncMock(spec=httpx.AsyncClient)
    client._log = __import__("structlog").get_logger()
    return client


# ── Parser tests ──────────────────────────────────────────────────────────


class TestParseEvent:
    def test_basic_event(self) -> None:
        event = Event.model_validate(
            {
                "event_ticker": "PRES-2024",
                "title": "2024 Presidential Election",
                "category": "politics",
                "sub_title": "Who will win?",
                "mutually_exclusive": True,
            }
        )
        assert event.event_ticker == "PRES-2024"
        assert event.title == "2024 Presidential Election"
        assert event.category == "politics"
        assert event.mutually_exclusive is True

    def test_missing_fields(self) -> None:
        event = Event.model_validate({"event_ticker": "E1", "title": "Test"})
        assert event.category == ""
        assert event.mutually_exclusive is False


class TestParseMarket:
    def test_dollar_fields(self) -> None:
        market = Market.model_validate(
            {
                "ticker": "PRES-2024-DEM",
                "event_ticker": "PRES-2024",
                "title": "Democratic win",
                "status": "active",
                "yes_bid_dollars": "0.55",
                "yes_ask_dollars": "0.57",
                "no_bid_dollars": "0.43",
                "no_ask_dollars": "0.45",
                "last_price_dollars": "0.56",
                "volume_fp": "10000.00",
                "open_interest_fp": "5000.00",
            }
        )
        assert market.ticker == "PRES-2024-DEM"
        assert market.yes_bid == Decimal("0.55")
        assert market.yes_ask == Decimal("0.57")
        assert market.no_bid == Decimal("0.43")
        assert market.last_price == Decimal("0.56")
        assert market.volume == 10000
        assert market.open_interest == 5000

    def test_implied_probability(self) -> None:
        market = Market.model_validate(
            {
                "ticker": "T",
                "event_ticker": "E",
                "title": "",
                "status": "active",
                "yes_bid_dollars": "0.54",
                "yes_ask_dollars": "0.56",
            }
        )
        # mid = (0.54 + 0.56) / 2 = 0.55
        assert market.implied_probability == Decimal("0.55")


class TestParseOrder:
    def test_basic_order(self) -> None:
        order = ContractOrder.model_validate(
            {
                "order_id": "ord-123",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "type": "limit",
                "status": "resting",
                "yes_price_dollars": "0.65",
                "no_price_dollars": "0.35",
                "initial_count_fp": "10.00",
                "remaining_count_fp": "10.00",
                "fill_count_fp": "0.00",
                "client_order_id": "ptr-test-abc123",
            }
        )
        assert order.order_id == "ord-123"
        assert order.action == ContractAction.BUY
        assert order.side == ContractSide.YES
        assert order.yes_price == Decimal("0.65")
        assert order.count == 10
        assert order.fill_price_for(ContractSide.YES) is None

    def test_filled_order_fill_price(self) -> None:
        order = ContractOrder.model_validate(
            {
                "order_id": "ord-456",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "type": "limit",
                "status": "executed",
                "yes_price_dollars": "0.65",
                "no_price_dollars": "0.35",
                "initial_count_fp": "10.00",
                "remaining_count_fp": "3.00",
                "fill_count_fp": "7.00",
                "taker_fill_cost_dollars": "4.55",
                "maker_fill_cost_dollars": "0",
                "book_side": "bid",
                "outcome_side": "yes",
            }
        )
        assert order.filled_count == 7
        assert order.taker_fill_cost == Decimal("4.55")
        assert order.fill_price_for(ContractSide.YES) == Decimal("4.55") / Decimal("7")

    def test_fees_parsed_from_api(self) -> None:
        order = ContractOrder.model_validate(
            {
                "order_id": "ord-789",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "type": "limit",
                "status": "executed",
                "yes_price_dollars": "0.50",
                "no_price_dollars": "0.50",
                "initial_count_fp": "10.00",
                "remaining_count_fp": "0.00",
                "fill_count_fp": "10.00",
                "taker_fill_cost_dollars": "5.00",
                "maker_fill_cost_dollars": "0",
                "taker_fees_dollars": "0.35",
                "maker_fees_dollars": "0.05",
                "book_side": "bid",
                "outcome_side": "yes",
            }
        )
        assert order.taker_fees == Decimal("0.35")
        assert order.maker_fees == Decimal("0.05")
        assert order.total_fees == Decimal("0.40")
        # The fill price does NOT include fees
        assert order.fill_price_for(ContractSide.YES) == Decimal("0.50")

    def test_fees_default_to_zero(self) -> None:
        """Orders without fee fields (e.g. older API versions) default to 0."""
        order = ContractOrder.model_validate(
            {
                "order_id": "ord-old",
                "ticker": "T",
                "action": "buy",
                "side": "yes",
                "type": "limit",
                "status": "resting",
                "yes_price_dollars": "0.50",
                "no_price_dollars": "0.50",
                "initial_count_fp": "5.00",
                "remaining_count_fp": "5.00",
                "fill_count_fp": "0.00",
            }
        )
        assert order.taker_fees == Decimal("0")
        assert order.maker_fees == Decimal("0")
        assert order.total_fees == Decimal("0")


class TestParsePosition:
    def test_yes_position(self) -> None:
        pos = ContractPosition.model_validate(
            {
                "ticker": "T",
                "position_fp": "5.00",
                "market_exposure_dollars": "3.25",
                "realized_pnl_dollars": "1.00",
            }
        )
        assert pos.ticker == "T"
        assert pos.yes_count == 5
        assert pos.no_count == 0
        assert pos.market_exposure == Decimal("3.25")
        assert pos.realized_pnl == Decimal("1.00")

    def test_no_position(self) -> None:
        pos = ContractPosition.model_validate({"ticker": "T", "position_fp": "-3.00"})
        assert pos.yes_count == 0
        assert pos.no_count == 3

    def test_zero_position(self) -> None:
        pos = ContractPosition.model_validate({"ticker": "T"})
        assert pos.yes_count == 0
        assert pos.no_count == 0


class TestParseFill:
    def test_basic_fill(self) -> None:
        fill = Fill.model_validate(
            {
                "fill_id": "fill-1",
                "trade_id": "trade-1",
                "ticker": "T",
                "side": "yes",
                "action": "buy",
                "count_fp": "3.00",
                "yes_price_dollars": "0.60",
                "no_price_dollars": "0.40",
                "order_id": "ord-1",
            }
        )
        assert fill.fill_id == "fill-1"
        assert fill.trade_id == "trade-1"
        assert fill.count == 3
        assert fill.yes_price == Decimal("0.60")


class TestParseTrade:
    def test_basic_trade(self) -> None:
        trade = Trade.model_validate(
            {
                "trade_id": "t-1",
                "ticker": "T",
                "taker_side": "yes",
                "count_fp": "5.00",
                "yes_price_dollars": "0.70",
                "no_price_dollars": "0.30",
            }
        )
        assert trade.trade_id == "t-1"
        assert trade.taker_side == ContractSide.YES
        assert trade.count == 5
        assert trade.yes_price == Decimal("0.70")
        assert trade.no_price == Decimal("0.30")

    def test_no_taker_side(self) -> None:
        trade = Trade.model_validate(
            {
                "trade_id": "t-2",
                "ticker": "T",
                "taker_side": "no",
                "count_fp": "2.00",
                "yes_price_dollars": "0.40",
                "no_price_dollars": "0.60",
            }
        )
        assert trade.taker_side == ContractSide.NO

    @pytest.mark.parametrize(
        "sides",
        [
            {"taker_outcome_side": "NO"},
            {"taker_outcome_side": "no", "taker_side": "no"},
            {"taker_side": "no"},
        ],
        ids=["the new field alone", "both", "the old field alone"],
    )
    def test_taker_side_reads_from_either_field(self, sides: dict[str, str]) -> None:
        """Read from neither, a trade would count as a YES taker's."""
        trade = Trade.model_validate({"trade_id": "t-1", "ticker": "T", **sides})
        assert trade.taker_side is ContractSide.NO
        assert trade.model_dump(mode="json")["taker_side"] == "no"

    def test_unknown_taker_side_raises(self) -> None:
        with pytest.raises(ValueError, match="Input should be"):
            Trade.model_validate(
                {
                    "trade_id": "t-3",
                    "ticker": "T",
                    "taker_side": "unknown",
                    "count_fp": "1.00",
                    "yes_price_dollars": "0.50",
                    "no_price_dollars": "0.50",
                }
            )

    def test_uppercase_taker_side_normalized(self) -> None:
        trade = Trade.model_validate(
            {
                "trade_id": "t-4",
                "ticker": "T",
                "taker_side": "YES",
                "count_fp": "3.00",
                "yes_price_dollars": "0.60",
                "no_price_dollars": "0.40",
            }
        )
        assert trade.taker_side == ContractSide.YES


class TestParseCandlestick:
    def test_dollar_fields(self) -> None:
        candle = _parse_candlestick(
            "T",
            {
                "end_period_ts": 1700000000,
                "price": {
                    "open_dollars": "0.55",
                    "high_dollars": "0.60",
                    "low_dollars": "0.50",
                    "close_dollars": "0.58",
                },
                "volume_fp": "1000.00",
            },
        )
        assert candle.ticker == "T"
        assert candle.end_period_ts == 1700000000
        assert candle.open == Decimal("0.55")
        assert candle.high == Decimal("0.60")
        assert candle.close == Decimal("0.58")
        assert candle.volume == 1000

    def test_missing_price(self) -> None:
        candle = _parse_candlestick("T", {"end_period_ts": 1700000000})
        assert candle.open == Decimal("0")
        assert candle.high == Decimal("0")


class TestParseSettlement:
    def test_converts_cents_to_dollars(self) -> None:
        settlement = Settlement.model_validate(
            {
                "ticker": "T",
                "event_ticker": "E",
                "market_result": "yes",
                "yes_count_fp": "10.00",
                "yes_total_cost": 650,  # 650 cents = $6.50
                "no_count_fp": "5.00",
                "no_total_cost": 175,  # 175 cents = $1.75
                "revenue": 1000,  # 1000 cents = $10.00
                "settled_time": None,
                "fee_cost": "0.50",
            }
        )
        assert settlement.yes_count == 10
        assert settlement.yes_total_cost == Decimal("6.50")
        assert settlement.no_count == 5
        assert settlement.no_total_cost == Decimal("1.75")
        assert settlement.revenue == Decimal("10.00")
        assert settlement.fee_cost == Decimal("0.50")

    def test_parses_dollar_fields(self) -> None:
        """Preferred _dollars fields take precedence over deprecated cents fields."""
        settlement = Settlement.model_validate(
            {
                "ticker": "T",
                "event_ticker": "E",
                "market_result": "no",
                "yes_count_fp": "3.00",
                "yes_total_cost_dollars": "1.95",
                "yes_total_cost": 195,  # deprecated cents — should be ignored
                "no_count_fp": "7.00",
                "no_total_cost_dollars": "4.55",
                "no_total_cost": 455,  # deprecated cents — should be ignored
                "revenue": 700,  # cents (no _dollars variant exists yet)
                "settled_time": None,
                "fee_cost": "0.30",
            }
        )
        assert settlement.yes_count == 3
        assert settlement.yes_total_cost == Decimal("1.95")
        assert settlement.no_count == 7
        assert settlement.no_total_cost == Decimal("4.55")
        assert settlement.revenue == Decimal("7.00")
        assert settlement.fee_cost == Decimal("0.30")


# ── Retryability ──────────────────────────────────────────────────────────


class TestIsRetryable:
    def test_connection_error(self) -> None:
        assert _is_retryable_kalshi(ConnectionError("timeout"))

    def test_timeout_error(self) -> None:
        assert _is_retryable_kalshi(TimeoutError())

    def test_os_error(self) -> None:
        assert _is_retryable_kalshi(OSError("network"))

    def test_429_status(self) -> None:
        assert _is_retryable_kalshi(KalshiAPIError(429, "rate limited"))

    def test_503_status(self) -> None:
        assert _is_retryable_kalshi(KalshiAPIError(503, "unavailable"))

    def test_500_retryable(self) -> None:
        assert _is_retryable_kalshi(KalshiAPIError(500, "internal error"))

    def test_502_retryable(self) -> None:
        assert _is_retryable_kalshi(KalshiAPIError(502, "bad gateway"))

    def test_httpx_read_error_retryable(self) -> None:
        assert _is_retryable_kalshi(httpx.ReadError("broken pipe"))

    def test_httpx_write_error_retryable(self) -> None:
        assert _is_retryable_kalshi(httpx.WriteError("write failed"))

    def test_value_error_not_retryable(self) -> None:
        assert not _is_retryable_kalshi(ValueError("bad input"))

    def test_header_timestamp_expired_retryable(self) -> None:
        body = '{"error":{"code":"header_timestamp_expired","message":"header timestamp expired"}}'
        assert _is_retryable_kalshi(KalshiAPIError(401, body))

    def test_other_401_not_retryable(self) -> None:
        body = '{"error":{"code":"invalid_api_key","message":"invalid key"}}'
        assert not _is_retryable_kalshi(KalshiAPIError(401, body))

    def test_401_malformed_body_not_retryable(self) -> None:
        assert not _is_retryable_kalshi(KalshiAPIError(401, "not json"))

    def test_cloudfront_403_retryable(self) -> None:
        html = "<HTML><BODY><H1>403 ERROR</H1>Request blocked.</BODY></HTML>"
        assert _is_retryable_kalshi(KalshiAPIError(403, html))

    def test_real_kalshi_403_not_retryable(self) -> None:
        body = '{"error":{"code":"forbidden","message":"not allowed"}}'
        assert not _is_retryable_kalshi(KalshiAPIError(403, body))


# ── Client integration tests ──────────────────────────────────────────────


class TestKalshiClientGetEvents:
    async def test_unwraps_events_list(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "events": [
                        {"event_ticker": "PRES-2024", "title": "Election", "category": "politics"},
                        {"event_ticker": "PRES-2024", "title": "Election", "category": "politics"},
                    ]
                }
            )
        )

        events, next_cursor = await client.get_events(series_ticker="KXPOLITICS", limit=10)
        assert len(events) == 2
        assert events[0].event_ticker == "PRES-2024"
        assert next_cursor is None


def _receipt(**overrides: Any) -> dict[str, Any]:
    """A minimal Kalshi V2 create-order receipt, override as needed."""
    return {
        "order_id": "ord-1",
        "fill_count": "0.00",
        "remaining_count": "1.00",
        "ts_ms": 1,
        **overrides,
    }


def _sent(client: KalshiClient) -> tuple[str, str, dict[str, Any]]:
    """Return (method, url, json_body) from the last mocked request call."""
    call = client._http.request.call_args
    return call.args[0], call.args[1], call.kwargs.get("json") or {}


class TestKalshiClientSubmitOrder:
    async def test_v2_create_buy_yes_body_and_path(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(order_id="ord-1", client_order_id="ptr-test-abc", remaining_count="10.00")
            )
        )
        request = ContractOrderRequest(
            ticker="PRES-2024-DEM",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            yes_price=Decimal("0.65"),
            client_order_id="ptr-test-abc",
        )
        order = await client.submit_order(request)

        method, url, body = _sent(client)
        assert method == "POST"
        assert url.endswith("/portfolio/events/orders")
        assert body == {
            "ticker": "PRES-2024-DEM",
            "side": "bid",
            "count": "10.00",
            "price": "0.65",
            "time_in_force": "good_till_canceled",
            "self_trade_prevention_type": "taker_at_cross",
            "client_order_id": "ptr-test-abc",
        }
        # Reconstructed from request + minimal receipt (no echoed fields).
        assert order.order_id == "ord-1"
        assert order.ticker == "PRES-2024-DEM"
        assert order.action == ContractAction.BUY
        assert order.side == ContractSide.YES
        assert order.yes_price == Decimal("0.65")
        assert order.status == ContractOrderStatus.RESTING
        assert order.filled_count == 0
        assert order.fill_price_for(ContractSide.YES) is None

    async def test_rate_limited_submit_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A 429 is a pre-acceptance rejection — the order never reached the
        matching engine, so retrying can't double-execute. Prod drew these on
        rapid-fire submissions."""
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        client = _mock_client()
        client._http.request = AsyncMock(
            side_effect=[
                _json_response({"error": {"code": "too_many_requests"}}, status=429),
                _json_response(_receipt(remaining_count="3.00")),
            ]
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=3,
            yes_price=Decimal("0.40"),
        )
        order = await client.submit_order(request)
        assert order.order_id == "ord-1"
        assert client._http.request.call_count == 2

    async def test_server_error_submit_does_not_retry(self) -> None:
        """A 5xx may mean the order WAS accepted — mutations must not replay."""
        client = _mock_client()
        client._http.request = AsyncMock(
            side_effect=[_json_response({"error": "boom"}, status=500)]
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=3,
            yes_price=Decimal("0.40"),
        )
        with pytest.raises(KalshiAPIError):
            await client.submit_order(request)
        assert client._http.request.call_count == 1

    @pytest.mark.parametrize(
        ("action", "side", "expected"),
        [
            (ContractAction.BUY, ContractSide.YES, "bid"),
            (ContractAction.SELL, ContractSide.YES, "ask"),
            (ContractAction.BUY, ContractSide.NO, "ask"),
            (ContractAction.SELL, ContractSide.NO, "bid"),
        ],
    )
    async def test_book_side_mapping(
        self, action: ContractAction, side: ContractSide, expected: str
    ) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(remaining_count="3.00"))
        )
        request = ContractOrderRequest(
            ticker="T", action=action, side=side, count=3, yes_price=Decimal("0.40")
        )
        await client.submit_order(request)

        _, _, body = _sent(client)
        assert body["side"] == expected
        assert body["price"] == "0.40"  # always the YES-equivalent price
        assert body["count"] == "3.00"
        assert "client_order_id" not in body

    async def test_single_decimal_place_price_quantized(self) -> None:
        """Prices like Decimal('0.5') must serialize as '0.50'."""
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response(_receipt()))
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            yes_price=Decimal("0.5"),
        )
        await client.submit_order(request)

        _, _, body = _sent(client)
        assert body["price"] == "0.50"

    @pytest.mark.parametrize(
        ("tif", "expected"),
        [
            (ContractTimeInForce.GTC, "good_till_canceled"),
            (ContractTimeInForce.IOC, "immediate_or_cancel"),
            (ContractTimeInForce.FOK, "fill_or_kill"),
        ],
    )
    async def test_time_in_force_always_sent(self, tif: ContractTimeInForce, expected: str) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(remaining_count="5.00"))
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.65"),
            tif=tif,
        )
        await client.submit_order(request)

        _, _, body = _sent(client)
        assert body["time_in_force"] == expected

    async def test_executed_receipt_prices_yes_fill(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(
                    order_id="ord-x",
                    fill_count="5.00",
                    remaining_count="0.00",
                    average_fill_price="0.40",
                    average_fee_paid="0.01",
                )
            )
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.40"),
        )
        order = await client.submit_order(request)
        assert order.status == ContractOrderStatus.EXECUTED
        assert order.filled_count == 5
        assert order.fill_price_for(ContractSide.YES) == Decimal("0.40")
        assert order.total_fees == Decimal("0.05")

    async def test_fractional_receipt_keeps_its_remainder_open(self) -> None:
        """A 0.21-contract remainder still rests: the order isn't executed yet."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(fill_count="139.79", remaining_count="0.21", average_fill_price="0.17")
            )
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            count=Decimal("140"),
            yes_price=Decimal("0.17"),
        )
        order = await client.submit_order(request)
        assert order.status == ContractOrderStatus.RESTING
        assert (order.filled_count, order.remaining_count) == (Decimal("139.79"), Decimal("0.21"))
        assert order.fill_price_for(ContractSide.NO) == Decimal("0.83")

    async def test_fractional_count_is_sent_exactly(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(remaining_count="4.15"))
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.NO,
            count=Decimal("4.15"),
            yes_price=Decimal("0.10"),
            tif=ContractTimeInForce.GTC,
        )
        await client.submit_order(request)
        _, _, body = _sent(client)
        assert body["count"] == "4.15"

    async def test_executed_receipt_prices_no_fill(self) -> None:
        """average_fill_price is YES-equivalent; a NO fill reports its 1 - price cost."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(fill_count="4.00", remaining_count="0.00", average_fill_price="0.40")
            )
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            count=4,
            yes_price=Decimal("0.40"),
        )
        order = await client.submit_order(request)
        assert order.fill_price_for(ContractSide.NO) == Decimal("0.60")

    @pytest.mark.parametrize(
        ("action", "side", "outcome", "held_price"),
        [
            (ContractAction.BUY, ContractSide.YES, ContractSide.YES, "0.40"),
            (ContractAction.SELL, ContractSide.NO, ContractSide.YES, "0.60"),
            (ContractAction.SELL, ContractSide.YES, ContractSide.NO, "0.40"),
            (ContractAction.BUY, ContractSide.NO, ContractSide.NO, "0.60"),
        ],
    )
    async def test_receipt_prices_every_intent_per_held_contract(
        self,
        action: ContractAction,
        side: ContractSide,
        outcome: ContractSide,
        held_price: str,
    ) -> None:
        """A receipt stamps the acquired contract, matching how reads report fill costs."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(fill_count="4.00", remaining_count="0.00", average_fill_price="0.40")
            )
        )
        request = ContractOrderRequest(
            ticker="T", action=action, side=side, count=4, yes_price=Decimal("0.40")
        )
        order = await client.submit_order(request)
        assert order.outcome_side == outcome
        assert order.fill_price_for(side) == Decimal(held_price)
        assert order.no_price == Decimal("0.60")

    async def test_ioc_no_fill_marked_canceled(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(remaining_count="5.00"))
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.65"),
            tif=ContractTimeInForce.IOC,
        )
        order = await client.submit_order(request)
        assert order.status == ContractOrderStatus.CANCELED
        assert order.filled_count == 0

    @pytest.mark.parametrize(
        "fill",
        [
            {},
            # filled up to the account's own resting order, the rest canceled
            {"fill_count": "2.00", "average_fill_price": "0.40"},
        ],
    )
    async def test_gtc_receipt_with_nothing_remaining_is_canceled(
        self, fill: dict[str, str]
    ) -> None:
        """Self-trade prevention cancels at placement whatever hasn't filled; with
        nothing remaining the order is over at the receipt."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(remaining_count="0.00", **fill))
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.40"),
        )
        order = await client.submit_order(request)
        assert order.status == ContractOrderStatus.CANCELED
        assert order.filled_count == Decimal(fill.get("fill_count", "0"))
        assert order.remaining_count == 0

    @pytest.mark.parametrize(
        ("fill", "status"),
        [
            ({}, ContractOrderStatus.RESTING),
            ({"fill_count": "5.00", "average_fill_price": "0.40"}, ContractOrderStatus.EXECUTED),
        ],
    )
    async def test_gtc_receipt_without_remaining_count_derives_it_from_the_fill(
        self, fill: dict[str, str], status: ContractOrderStatus
    ) -> None:
        receipt = {k: v for k, v in _receipt(**fill).items() if k != "remaining_count"}
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response(receipt))
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.40"),
        )
        order = await client.submit_order(request)
        assert order.status == status
        assert order.remaining_count == 5 - order.filled_count

    @pytest.mark.parametrize(
        ("tif", "fill_count", "status"),
        [
            # partial — the rest was canceled
            (ContractTimeInForce.IOC, "3.00", ContractOrderStatus.CANCELED),
            (ContractTimeInForce.IOC, "5.00", ContractOrderStatus.EXECUTED),
            (ContractTimeInForce.FOK, "5.00", ContractOrderStatus.EXECUTED),
        ],
    )
    async def test_immediate_receipt_status_follows_fills_not_remaining(
        self, tif: ContractTimeInForce, fill_count: str, status: ContractOrderStatus
    ) -> None:
        """An IOC receipt reads remaining 0 whether or not everything filled
        (live-verified on the demo exchange)."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                _receipt(fill_count=fill_count, remaining_count="0.00", average_fill_price="0.40")
            )
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.40"),
            tif=tif,
        )
        order = await client.submit_order(request)
        assert order.status == status
        assert order.filled_count == Decimal(fill_count)
        assert order.fill_price_for(ContractSide.YES) == Decimal("0.40")

    @pytest.mark.parametrize(
        ("action", "side", "tif", "reduce_only"),
        [
            (ContractAction.SELL, ContractSide.YES, ContractTimeInForce.IOC, True),
            (ContractAction.SELL, ContractSide.NO, ContractTimeInForce.IOC, True),
            (ContractAction.BUY, ContractSide.NO, ContractTimeInForce.IOC, False),
            (ContractAction.SELL, ContractSide.NO, ContractTimeInForce.GTC, False),
            (ContractAction.SELL, ContractSide.NO, ContractTimeInForce.FOK, False),
        ],
    )
    async def test_ioc_sells_are_reduce_only(
        self,
        action: ContractAction,
        side: ContractSide,
        tif: ContractTimeInForce,
        reduce_only: bool,
    ) -> None:
        """A sale past the account's holding would buy the other contract; Kalshi
        accepts reduce_only on IOC orders only."""
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response(_receipt()))
        request = ContractOrderRequest(
            ticker="T", action=action, side=side, count=2, yes_price=Decimal("0.50"), tif=tif
        )
        await client.submit_order(request)
        _, _, body = _sent(client)
        assert body.get("reduce_only", False) is reduce_only

    async def test_unpriced_fill_stays_resting_for_reconciliation(self) -> None:
        """A fill the receipt doesn't price must stay non-terminal so
        pending-order reconciliation recovers the economics."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(_receipt(fill_count="5.00", remaining_count="0.00"))
        )
        request = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.65"),
        )
        order = await client.submit_order(request)
        assert order.status == ContractOrderStatus.RESTING
        assert order.filled_count == 0  # no economics to record yet


class TestKalshiClientCancelOrder:
    async def test_cancel_uses_v2_events_path(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"order_id": "ord-1", "reduced_by": "1.00", "ts_ms": 1})
        )
        result = await client.cancel_order("ord-1", ticker="KXT-1")

        method, url, _ = _sent(client)
        assert method == "DELETE"
        assert url.endswith("/portfolio/events/orders/ord-1")
        assert result == Decimal("1.00")

    async def test_cancel_routes_by_market_ticker(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"order_id": "ord-1", "reduced_by": "1.00", "ts_ms": 1})
        )
        await client.cancel_order("ord-1", ticker="KXT-1")

        _, url, _ = _sent(client)
        assert url.endswith("/portfolio/events/orders/ord-1")
        assert client._http.request.call_args.kwargs["params"] == {"market_ticker": "KXT-1"}

    async def test_cancel_that_canceled_nothing_is_unconfirmed(self) -> None:
        """A receipt with nothing canceled doesn't say how the order ended."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"order_id": "ord-1", "reduced_by": "0.00", "ts_ms": 1})
        )
        assert await client.cancel_order("ord-1", ticker="KXT-1") is None

    async def test_cancel_of_a_gone_order_is_unconfirmed(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"error": {"code": "market_not_found"}}, status=404)
        )
        with structlog.testing.capture_logs() as logs:
            assert await client.cancel_order("ord-1", ticker="KXT-1") is None

        [gone] = [e for e in logs if e["event"] == "cancel_order_gone"]
        assert (gone["ticker"], gone["code"]) == ("KXT-1", "market_not_found")

    async def test_cancel_receipt_without_reduced_by_raises(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({"order_id": "ord-1"}))
        with pytest.raises(KalshiAPIError, match="reduced_by"):
            await client.cancel_order("ord-1", ticker="KXT-1")


class TestGetPages:
    """Tests for the _get_pages multi-page pagination helper."""

    async def test_single_page_returns_cursor(self) -> None:
        """max_pages=1 fetches one page and returns the next cursor."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "markets": [
                        {
                            "ticker": "M1",
                            "event_ticker": "E",
                            "title": "Market 1",
                            "status": "active",
                        },
                    ],
                    "cursor": "page2",
                }
            )
        )

        markets, cursor = await client.get_markets(limit=10, max_pages=1)
        assert len(markets) == 1
        assert cursor == "page2"
        assert client._http.request.call_count == 1

    async def test_multi_page_accumulates(self) -> None:
        """max_pages=3 fetches up to 3 pages and accumulates results."""
        client = _mock_client()
        client._http.request = AsyncMock(
            side_effect=[
                _json_response(
                    {
                        "markets": [
                            {
                                "ticker": "M1",
                                "event_ticker": "E",
                                "title": "M1",
                                "status": "active",
                            },
                        ],
                        "cursor": "page2",
                    }
                ),
                _json_response(
                    {
                        "markets": [
                            {
                                "ticker": "M2",
                                "event_ticker": "E",
                                "title": "M2",
                                "status": "active",
                            },
                        ],
                        "cursor": "page3",
                    }
                ),
                _json_response(
                    {
                        "markets": [
                            {
                                "ticker": "M3",
                                "event_ticker": "E",
                                "title": "M3",
                                "status": "active",
                            },
                        ],
                        "cursor": "page4",
                    }
                ),
            ]
        )

        markets, cursor = await client.get_markets(limit=1, max_pages=3)
        assert len(markets) == 3
        assert [m.ticker for m in markets] == ["M1", "M2", "M3"]
        # Stopped after 3 pages even though there's a page4 cursor
        assert cursor == "page4"
        assert client._http.request.call_count == 3

    async def test_early_exhaustion(self) -> None:
        """Stops before max_pages if no more cursor."""
        client = _mock_client()
        client._http.request = AsyncMock(
            side_effect=[
                _json_response(
                    {
                        "markets": [
                            {
                                "ticker": "M1",
                                "event_ticker": "E",
                                "title": "M1",
                                "status": "active",
                            },
                        ],
                        "cursor": "page2",
                    }
                ),
                _json_response(
                    {
                        "markets": [
                            {
                                "ticker": "M2",
                                "event_ticker": "E",
                                "title": "M2",
                                "status": "active",
                            },
                        ],
                    }
                ),
            ]
        )

        markets, cursor = await client.get_markets(limit=1, max_pages=5)
        assert len(markets) == 2
        assert cursor is None
        assert client._http.request.call_count == 2

    async def test_get_all_pages_fetches_everything(self) -> None:
        """_get_all_pages (used by get_orders etc.) fetches all pages."""
        client = _mock_client()
        client._http.request = AsyncMock(
            side_effect=[
                _json_response(
                    {
                        "market_positions": [
                            {"ticker": "T1", "position_fp": "5.00"},
                        ],
                        "cursor": "next",
                    }
                ),
                _json_response(
                    {
                        "market_positions": [
                            {"ticker": "T2", "position_fp": "3.00"},
                        ],
                    }
                ),
            ]
        )

        positions = await client.get_positions()
        assert len(positions) == 2
        assert positions[0].ticker == "T1"
        assert positions[1].ticker == "T2"


class TestKalshiClientGetOrders:
    async def test_passes_min_ts_and_max_ts_through(self) -> None:
        """Time bounds on /portfolio/orders are forwarded as query params."""
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({"orders": []}))

        await client.get_orders(min_ts=1_700_000_000, max_ts=1_700_900_000)

        params = client._http.request.call_args.kwargs["params"]
        assert params["min_ts"] == 1_700_000_000
        assert params["max_ts"] == 1_700_900_000

    async def test_status_filter_forwarded(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({"orders": []}))

        await client.get_orders(status="resting")

        params = client._http.request.call_args.kwargs["params"]
        assert params["status"] == "resting"

    async def test_omitted_filters_are_not_sent(self) -> None:
        """Defaults (None) must not appear as ``min_ts=None`` in the params dict."""
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({"orders": []}))

        await client.get_orders()

        params = client._http.request.call_args.kwargs["params"]
        assert "min_ts" not in params
        assert "max_ts" not in params
        assert "status" not in params


class TestKalshiClientGetOrderbook:
    async def test_sorts_best_first_from_ascending_source(self) -> None:
        """Kalshi returns levels ascending by price; client surfaces best-first."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "orderbook_fp": {
                        "yes_dollars": [["0.19", 200], ["0.54", 300], ["0.55", 100]],
                        "no_dollars": [["0.01", 5], ["0.45", 150]],
                    }
                }
            )
        )

        book = await client.get_orderbook("PRES-2024-DEM")
        assert book.ticker == "PRES-2024-DEM"
        assert book.yes_bids == [
            (Decimal("0.55"), Decimal(100)),
            (Decimal("0.54"), Decimal(300)),
            (Decimal("0.19"), Decimal(200)),
        ]
        assert book.no_bids == [(Decimal("0.45"), Decimal(150)), (Decimal("0.01"), Decimal(5))]

    async def test_keeps_fractional_quantities(self) -> None:
        """Kalshi resting orders go down to 0.01 contracts — a 0.32-contract
        level must not truncate to a phantom quantity of 0."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "orderbook_fp": {
                        "yes_dollars": [["0.66", "417.12"], ["0.67", "0.32"]],
                        "no_dollars": [["0.10", "1910.15"]],
                    }
                }
            )
        )

        book = await client.get_orderbook("KXSAMPLEVISITS-27MAR12-T2104733")
        assert book.yes_bids == [
            (Decimal("0.67"), Decimal("0.32")),
            (Decimal("0.66"), Decimal("417.12")),
        ]
        assert book.no_bids == [(Decimal("0.10"), Decimal("1910.15"))]

    async def test_dated_read_carries_the_exchanges_clock(self) -> None:
        response = _json_response({"orderbook_fp": {"yes_dollars": [["0.55", "100.00"]]}})
        response.headers["Date"] = "Thu, 24 Dec 2026 15:00:07 GMT"
        client = _mock_client()
        client._http.request = AsyncMock(return_value=response)

        book, at = await client.get_orderbook_at("KXEXAMPLE-A")

        assert book.yes_bids == [(Decimal("0.55"), Decimal(100))]
        assert at == datetime(2026, 12, 24, 15, 0, 7, tzinfo=UTC)


class TestKalshiClientExchangeStatus:
    async def test_a_pause_is_read_per_index(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "exchange_active": True,
                    "trading_active": True,
                    "exchange_index_statuses": [
                        {"exchange_index": 0, "trading_active": True},
                        {"exchange_index": 2, "trading_active": False},
                    ],
                }
            )
        )

        status = await client.get_exchange_status()

        assert [status.trading_on(index) for index in (None, 0, 2, 7)] == [True, True, False, True]


class TestKalshiClientGetBalance:
    async def test_converts_cents_to_dollars(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"balance": 12345, "portfolio_value": 67890})
        )

        balance = await client.get_balance()
        assert balance.balance == Decimal("123.45")
        assert balance.portfolio_value == Decimal("678.90")


class TestKalshiClientRetry:
    async def test_retries_on_429(self) -> None:
        err_resp = httpx.Response(
            429, text="rate limited", request=httpx.Request("GET", "https://test")
        )
        ok_resp = _json_response({"events": []})
        client = _mock_client()
        client._http.request = AsyncMock(side_effect=[err_resp, ok_resp])

        with patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock):
            events, _ = await client.get_events()
        assert events == []
        assert client._http.request.call_count == 2

    async def test_no_retry_on_400(self) -> None:
        err_resp = httpx.Response(
            400,
            content=b'{"error": "bad"}',
            headers={"content-type": "application/json"},
            request=httpx.Request("GET", "https://test"),
        )
        client = _mock_client()
        client._http.request = AsyncMock(return_value=err_resp)

        with pytest.raises(KalshiAPIError) as exc_info:
            await client.get_events()
        assert exc_info.value.status_code == 400
        assert client._http.request.call_count == 1


class TestKalshiClientGetMarkets:
    async def test_forwards_new_params(self) -> None:
        """Verify series_ticker, tickers, and timestamp params are forwarded."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"markets": [], "cursor": None})
        )

        await client.get_markets(
            series_ticker="KXBTC",
            tickers="M1,M2",
            min_close_ts=1000,
            max_close_ts=2000,
            min_created_ts=500,
            max_created_ts=1500,
        )

        call_args = client._http.request.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert params["series_ticker"] == "KXBTC"
        assert params["tickers"] == "M1,M2"
        assert params["min_close_ts"] == 1000
        assert params["max_close_ts"] == 2000
        assert params["min_created_ts"] == 500
        assert params["max_created_ts"] == 1500

    async def test_omits_none_params(self) -> None:
        """None-valued optional params are not sent to the API."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"markets": [], "cursor": None})
        )

        await client.get_markets(status="open")

        call_args = client._http.request.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert "series_ticker" not in params
        assert "tickers" not in params
        assert "min_close_ts" not in params
        assert params["status"] == "open"

    async def test_forwards_mve_filter(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"markets": [], "cursor": None})
        )

        await client.get_markets(status="open", mve_filter="exclude")
        assert client._http.request.call_args.kwargs["params"]["mve_filter"] == "exclude"

        await client.get_markets(status="open")
        assert "mve_filter" not in client._http.request.call_args.kwargs["params"]


class TestKalshiClientGetSeriesTickers:
    async def test_get_series_tickers(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {"series": [{"ticker": "KXCPI", "title": "CPI"}, {"ticker": "KXGDP"}]}
            )
        )

        assert await client.get_series_tickers("Economics") == ["KXCPI", "KXGDP"]
        call = client._http.request.call_args
        assert call.args[1].endswith("/series")
        assert call.kwargs["params"] == {"category": "Economics"}


class TestKalshiClientGetTagsByCategories:
    async def test_returns_category_map(self) -> None:
        client = _mock_client()
        # Kalshi's payload key is tags_by_categories, and some categories
        # arrive with a null tag list.
        mock_data = {
            "tags_by_categories": {
                "Politics": ["elections", "policy"],
                "Economics": ["inflation", "gdp", "jobs"],
                "Companies": None,
            }
        }
        client._http.request = AsyncMock(return_value=_json_response(mock_data))

        result = await client.get_tags_by_categories()
        assert result["Politics"] == ["elections", "policy"]
        assert result["Economics"] == ["inflation", "gdp", "jobs"]
        assert result["Companies"] == []

    async def test_empty_response(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({}))

        result = await client.get_tags_by_categories()
        assert result == {}


class TestKalshiClientGetCandlesticks:
    async def test_returns_parsed_candles(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "candlesticks": [
                        {
                            "end_period_ts": 1700000000,
                            "price": {
                                "open_dollars": "0.40",
                                "high_dollars": "0.45",
                                "low_dollars": "0.38",
                                "close_dollars": "0.42",
                            },
                            "volume_fp": "500.00",
                        },
                        {
                            "end_period_ts": 1700086400,
                            "price": {
                                "open_dollars": "0.42",
                                "high_dollars": "0.50",
                                "low_dollars": "0.41",
                                "close_dollars": "0.48",
                            },
                            "volume_fp": "750.00",
                        },
                    ]
                }
            )
        )

        candles = await client.get_candlesticks("KXBTC", "KXBTC-24-001")
        assert len(candles) == 2
        assert candles[0].ticker == "KXBTC-24-001"
        assert candles[0].end_period_ts == 1700000000
        assert candles[0].open == Decimal("0.40")
        assert candles[0].high == Decimal("0.45")
        assert candles[0].close == Decimal("0.42")
        assert candles[0].volume == 500
        assert candles[1].close == Decimal("0.48")
        assert candles[1].volume == 750

    async def test_time_window_calculation(self) -> None:
        """start_ts should be computed from current time with 2x buffer."""
        client = _mock_client()
        client._http.request = AsyncMock(return_value=_json_response({"candlesticks": []}))
        fake_now = 1700000000
        with patch("printer.brokers.kalshi.client.time") as mock_time:
            mock_time.time.return_value = fake_now
            await client.get_candlesticks("KXBTC", "KXBTC-24-001", period_minutes=1440, limit=10)

        call_kwargs = client._http.request.call_args
        params = call_kwargs.kwargs.get("params") or call_kwargs[1].get("params", {})
        expected_start = fake_now - (1440 * 60 * 10 * 2)
        assert params["start_ts"] == expected_start
        assert params["end_ts"] == fake_now
        assert params["period_interval"] == 1440

    async def test_slices_to_limit(self) -> None:
        """When API returns more candles than limit, only last N are kept."""
        client = _mock_client()
        # Return 5 candles, request limit=2 — should get last 2
        candle_data = [
            {
                "end_period_ts": 1700000000 + i * 86400,
                "price": {
                    "open_dollars": "0.50",
                    "high_dollars": "0.55",
                    "low_dollars": "0.45",
                    "close_dollars": "0.52",
                },
                "volume_fp": f"{100 * (i + 1)}.00",
            }
            for i in range(5)
        ]
        client._http.request = AsyncMock(return_value=_json_response({"candlesticks": candle_data}))

        candles = await client.get_candlesticks("KXBTC", "KXBTC-24-001", limit=2)
        assert len(candles) == 2
        # Should be the last 2 candles (index 3 and 4)
        assert candles[0].end_period_ts == 1700000000 + 3 * 86400
        assert candles[1].end_period_ts == 1700000000 + 4 * 86400


class TestKalshiClientGetSeries:
    async def test_returns_parsed_series(self) -> None:
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "series": {
                        "ticker": "KXBTC",
                        "frequency": "daily",
                        "title": "Bitcoin Price",
                        "category": "crypto",
                        "tags": ["bitcoin", "crypto"],
                        "settlement_sources": [
                            {"name": "CoinGecko", "url": "https://coingecko.com"}
                        ],
                        "contract_url": "https://kalshi.com/contracts/kxbtc",
                        "fee_type": "standard",
                        "fee_multiplier": "1.00",
                        "volume_fp": "25000.00",
                    }
                }
            )
        )

        series = await client.get_series("KXBTC")
        assert series.ticker == "KXBTC"
        assert series.frequency == "daily"
        assert series.title == "Bitcoin Price"
        assert series.category == "crypto"
        assert series.tags == ["bitcoin", "crypto"]
        assert len(series.settlement_sources) == 1
        assert series.settlement_sources[0].name == "CoinGecko"
        assert series.volume == 25000

    async def test_volume_fp_conversion(self) -> None:
        """volume_fp should be converted to integer volume via _normalize_api_fields."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"series": {"ticker": "KXETH", "volume_fp": "12345.00"}})
        )

        series = await client.get_series("KXETH")
        assert series.volume == 12345

    async def test_none_volume_fp_stays_none(self) -> None:
        """volume_fp=None should result in volume=None."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response({"series": {"ticker": "KXETH", "volume_fp": None}})
        )

        series = await client.get_series("KXETH")
        assert series.volume is None

    async def test_none_lists_normalized_to_empty(self) -> None:
        """None values for list fields should become empty lists."""
        client = _mock_client()
        client._http.request = AsyncMock(
            return_value=_json_response(
                {
                    "series": {
                        "ticker": "KXTEST",
                        "tags": None,
                        "settlement_sources": None,
                        "additional_prohibitions": None,
                    }
                }
            )
        )

        series = await client.get_series("KXTEST")
        assert series.tags == []
        assert series.settlement_sources == []
        assert series.additional_prohibitions == []


class TestSearchMatches:
    """The open markets of v1 search rows, as the adapter parses them."""

    @staticmethod
    def _series(event_title: str, *markets: dict[str, object]) -> dict[str, Any]:
        return {"event_ticker": "E", "event_title": event_title, "markets": list(markets)}

    def test_a_ticker_in_two_series_is_kept_once(self) -> None:
        rows = [
            self._series("This month?", {"ticker": "DUP"}, {"ticker": "A"}),
            self._series("Next month?", {"ticker": "DUP"}, {"ticker": "B"}),
        ]
        assert [(m.ticker, m.title) for m in _search_matches(rows)] == [
            ("DUP", "This month?"),
            ("A", "This month?"),
            ("B", "Next month?"),
        ]

    def test_settled_and_closed_markets_are_left_out(self) -> None:
        future = "2099-01-01T00:00:00Z"
        rows = [
            self._series(
                "Temperature today?",
                {"ticker": "OPEN", "close_ts": future},
                {"ticker": "SETTLED", "close_ts": future, "result": "yes"},
                {"ticker": "CLOSED", "close_ts": "2020-01-01T00:00:00Z"},
            )
        ]
        assert [m.ticker for m in _search_matches(rows)] == ["OPEN"]

    def test_title_adds_the_yes_subtitle_when_there_is_one(self) -> None:
        rows = [
            self._series(
                "Gas prices this month?",
                {"ticker": "PLAIN", "yes_subtitle": ""},
                {"ticker": "SUB", "yes_subtitle": "Above $3"},
            )
        ]
        assert [m.title for m in _search_matches(rows)] == [
            "Gas prices this month?",
            "Gas prices this month? — Above $3",
        ]

    def test_close_times_come_back_in_utc(self) -> None:
        rows = [self._series("Fed?", {"ticker": "A", "close_ts": "2099-04-07T21:00:00-04:00"})]
        [match] = _search_matches(rows)
        assert match.close_time == datetime(2099, 4, 8, 1, tzinfo=UTC)
        assert match.close_time.tzinfo is UTC

    def test_a_row_that_wont_parse_fails_the_search(self) -> None:
        rows = [self._series("Fed?", {"ticker": "A"}, {"ticker": "B", "yes_ask_dollars": "?"})]
        with pytest.raises(ArithmeticError):
            _search_matches(rows)


class TestKalshiClientSearchMarkets:
    async def test_parses_each_series_open_markets(self) -> None:
        client = _mock_client()
        client._search_host = "https://test-search.kalshi.co"
        client._http.get = AsyncMock(
            return_value=_json_response(
                {
                    "current_page": [
                        {
                            "series_ticker": "KXBTC",
                            "event_ticker": "KXBTC-26-APR07",
                            "event_title": "Bitcoin above $80k?",
                            "category": "Crypto",
                            "active_market_count": 3,
                            "markets": [
                                {
                                    "ticker": "KXBTC-26-APR07-T80",
                                    "yes_subtitle": "$80,000 or above",
                                    "yes_bid_dollars": "0.4500",
                                    "yes_ask_dollars": "0.4700",
                                    "volume": 501,
                                    "close_ts": "2099-04-07T21:00:00Z",
                                },
                                {"ticker": "KXBTC-26-APR07-T70", "result": "yes"},
                            ],
                        },
                        {
                            "series_ticker": "KXETH",
                            "event_ticker": "KXETH-26-APR07",
                            "event_title": "Ethereum above $3k?",
                            "active_market_count": 2,
                            "markets": [{"ticker": "KXBTC-26-APR07-T80"}],
                        },
                    ]
                }
            )
        )

        [match] = await client.search_markets("bitcoin")

        assert match == MarketMatch(
            ticker="KXBTC-26-APR07-T80",
            event_ticker="KXBTC-26-APR07",
            series_ticker="KXBTC",
            title="Bitcoin above $80k? — $80,000 or above",
            category="Crypto",
            volume=Decimal("250.5"),  # v1 counts both sides of each trade
            yes_bid=Decimal("0.45"),
            yes_ask=Decimal("0.47"),
            implied_probability=Decimal("0.46"),
            close_time=datetime(2099, 4, 7, 21, tzinfo=UTC),
        )

    async def test_an_http_error_still_raises(self) -> None:
        client = _mock_client()
        client._search_host = "https://test-search.kalshi.co"
        client._http.get = AsyncMock(return_value=_json_response({"error": "bad"}, status=400))

        with pytest.raises(KalshiAPIError):
            await client.search_markets("crypto")

    async def test_uses_search_host_and_v1_path(self) -> None:
        """Should use _search_host with /v1/search/series, not the trade API base URL."""
        client = _mock_client()
        client._search_host = "https://test-search.kalshi.co"
        client._http.get = AsyncMock(return_value=_json_response({"current_page": []}))

        await client.search_markets("crypto")

        call_args = client._http.get.call_args
        url = call_args.args[0] if call_args.args else call_args[0][0]
        assert url == "https://test-search.kalshi.co/v1/search/series"
        params = call_args.kwargs.get("params") or call_args[1].get("params", {})
        assert params["query"] == "crypto"
        assert params["order_by"] == "querymatch"
        assert params["fuzzy_threshold"] == 4
        assert params["page_size"] == 100
        assert params["page_number"] == 1
