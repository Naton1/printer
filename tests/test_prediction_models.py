"""Prediction market domain model tests."""

from decimal import Decimal
from typing import ClassVar

import pytest

from printer.trading.prediction import (
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractOrderType,
    ContractPosition,
    ContractSide,
    ContractTimeInForce,
    Event,
    Market,
    MarketDetail,
    MarketQuote,
    MarketStatus,
    PriceBand,
    off_grid_neighbors,
)

_PRICE = Decimal("0.50")


class TestEnumValues:
    def test_contract_side(self) -> None:
        assert ContractSide.YES.value == "yes"
        assert ContractSide.NO.value == "no"

    def test_contract_action(self) -> None:
        assert ContractAction.BUY.value == "buy"
        assert ContractAction.SELL.value == "sell"

    def test_contract_order_type(self) -> None:
        assert ContractOrderType.LIMIT.value == "limit"

    def test_contract_tif(self) -> None:
        assert ContractTimeInForce.GTC.value == "gtc"
        assert ContractTimeInForce.IOC.value == "ioc"
        assert ContractTimeInForce.FOK.value == "fok"

    def test_contract_order_status(self) -> None:
        assert ContractOrderStatus.RESTING.value == "resting"
        assert ContractOrderStatus.EXECUTED.value == "executed"

    def test_market_status(self) -> None:
        assert MarketStatus.ACTIVE.value == "active"
        assert MarketStatus.CLOSED.value == "closed"
        assert MarketStatus.FINALIZED.value == "finalized"


class TestContractOrderRequest:
    def test_valid_order(self) -> None:
        req = ContractOrderRequest(
            ticker="PRES-2024-YES",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            yes_price=Decimal("0.65"),
        )
        assert req.count == 5
        assert req.yes_price == Decimal("0.65")

    def test_fractional_count_in_cent_steps(self) -> None:
        def request(count: str) -> ContractOrderRequest:
            return ContractOrderRequest(
                ticker="T",
                action=ContractAction.SELL,
                side=ContractSide.NO,
                count=Decimal(count),
                yes_price=Decimal("0.10"),
            )

        assert request("4.15").count == Decimal("4.15")
        with pytest.raises(ValueError, match=r"0\.01-contract steps"):
            request("4.155")

    def test_zero_count_rejected(self) -> None:
        with pytest.raises(ValueError, match="count must be positive"):
            ContractOrderRequest(
                ticker="T",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                count=0,
                yes_price=_PRICE,
            )

    def test_negative_count_rejected(self) -> None:
        with pytest.raises(ValueError, match="count must be positive"):
            ContractOrderRequest(
                ticker="T",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                count=-1,
                yes_price=_PRICE,
            )

    @pytest.mark.parametrize("price", ["0", "1.00", "-0.10"])
    def test_price_outside_open_unit_interval_rejected(self, price: str) -> None:
        with pytest.raises(ValueError, match=r"between 0 and 1 dollars"):
            ContractOrderRequest(
                ticker="T",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                count=1,
                yes_price=Decimal(price),
            )

    def test_price_past_four_places_rejected(self) -> None:
        with pytest.raises(ValueError, match="at most 4 decimal places"):
            ContractOrderRequest(
                ticker="T",
                action=ContractAction.BUY,
                side=ContractSide.YES,
                count=1,
                yes_price=Decimal("0.84501"),
            )

    @pytest.mark.parametrize("price", ["0.01", "0.99", "0.845", "0.0005", "0.9995"])
    def test_price_kept_exactly(self, price: str) -> None:
        """Sub-cent prices are valid on finer market grids — never snapped to the cent."""
        req = ContractOrderRequest(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            yes_price=Decimal(price),
        )
        assert str(req.yes_price) == price


class TestOffGridNeighbors:
    _TAPERED: ClassVar[list[PriceBand]] = [
        PriceBand(start=Decimal("0.0000"), end=Decimal("0.1000"), step=Decimal("0.0010")),
        PriceBand(start=Decimal("0.1000"), end=Decimal("0.9000"), step=Decimal("0.0100")),
        PriceBand(start=Decimal("0.9000"), end=Decimal("1.0000"), step=Decimal("0.0010")),
    ]

    @pytest.mark.parametrize("price", ["0.007", "0.10", "0.15", "0.905"])
    def test_on_grid(self, price: str) -> None:
        assert off_grid_neighbors(Decimal(price), self._TAPERED) is None

    @pytest.mark.parametrize(
        ("price", "step", "nearest"),
        [
            ("0.155", "0.01", ["0.15", "0.16"]),
            ("0.0075", "0.001", ["0.007", "0.008"]),
            ("0.0005", "0.001", ["0.001"]),  # $0 is not tradeable
        ],
    )
    def test_off_grid(self, price: str, step: str, nearest: list[str]) -> None:
        assert off_grid_neighbors(Decimal(price), self._TAPERED) == (
            Decimal(step),
            [Decimal(n) for n in nearest],
        )


class TestMarketModel:
    def test_implied_probability(self) -> None:
        market = Market(
            ticker="T",
            event_ticker="E",
            title="Test",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.60"),
            yes_ask=Decimal("0.62"),
            no_bid=Decimal("0.38"),
            no_ask=Decimal("0.40"),
            last_price=Decimal("0.61"),
            volume=1000,
            open_interest=500,
        )
        assert market.yes_mid == Decimal("0.6100")
        assert market.implied_probability == Decimal("0.61")

    def test_implied_probability_low(self) -> None:
        market = Market(
            ticker="T",
            event_ticker="E",
            title="Test",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.05"),
            yes_ask=Decimal("0.07"),
            no_bid=Decimal("0.93"),
            no_ask=Decimal("0.95"),
            last_price=Decimal("0.06"),
            volume=100,
            open_interest=50,
        )
        assert market.yes_mid == Decimal("0.0600")
        assert market.implied_probability == Decimal("0.06")

    def test_exchange_index_parses_and_defaults_to_none(self) -> None:
        assert Market.model_validate({"ticker": "T", "exchange_index": 2}).exchange_index == 2
        assert Market.model_validate({"ticker": "T"}).exchange_index is None


class TestContractOrderFees:
    """Verify fee fields and total_fees property on ContractOrder."""

    def _make_order(
        self,
        *,
        taker_fill_cost: str = "0",
        maker_fill_cost: str = "0",
        taker_fees: str = "0",
        maker_fees: str = "0",
        filled_count: int = 0,
    ) -> ContractOrder:
        return ContractOrder(
            order_id="ord-1",
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.50"),
            no_price=Decimal("0.50"),
            count=10,
            remaining_count=10 - filled_count,
            filled_count=filled_count,
            taker_fill_cost=Decimal(taker_fill_cost),
            maker_fill_cost=Decimal(maker_fill_cost),
            taker_fees=Decimal(taker_fees),
            maker_fees=Decimal(maker_fees),
        )

    def test_total_fees_zero_by_default(self) -> None:
        order = self._make_order()
        assert order.total_fees == Decimal("0")

    def test_total_fees_taker_only(self) -> None:
        order = self._make_order(taker_fees="0.35")
        assert order.total_fees == Decimal("0.35")

    def test_total_fees_both(self) -> None:
        order = self._make_order(taker_fees="0.25", maker_fees="0.10")
        assert order.total_fees == Decimal("0.35")

    def test_fill_price_excludes_fees(self) -> None:
        """The fill price is the raw execution price, not including fees."""
        order = self._make_order(
            taker_fill_cost="5.00",
            taker_fees="0.35",
            filled_count=10,
        ).model_copy(update={"outcome_side": ContractSide.YES})
        assert order.fill_price_for(ContractSide.YES) == Decimal("0.50")
        assert order.total_fees == Decimal("0.35")


def _v2_read(
    action: str, book_side: str, outcome_side: str, filled: str, taker: str, maker: str = "0"
) -> ContractOrder:
    """A Kalshi v1 read of a V2-created order, shaped like the live API."""
    return ContractOrder.model_validate(
        {
            "order_id": "ord",
            "ticker": "T",
            "action": action,
            "side": "yes",
            "book_side": book_side,
            "outcome_side": outcome_side,
            "status": "executed",
            "fill_count_fp": filled,
            "taker_fill_cost_dollars": taker,
            "maker_fill_cost_dollars": maker,
        }
    )


class TestFillPriceFor:
    """Reads carry YES-leg action/side, so the held side comes from the order's record."""

    @pytest.mark.parametrize(
        ("read", "held", "expected"),
        [
            # One read per intent, in the live API's shape.
            (_v2_read("buy", "bid", "yes", "2.00", "1.68"), ContractSide.YES, "0.84"),  # buy YES
            (_v2_read("buy", "bid", "yes", "200.00", "24.00"), ContractSide.NO, "0.88"),  # sell NO
            # sell YES
            (_v2_read("sell", "ask", "no", "120.00", "0", "42.0"), ContractSide.YES, "0.65"),
            (_v2_read("sell", "ask", "no", "40.00", "4.80"), ContractSide.NO, "0.12"),  # buy NO
            # A fractional maker fill on a resting NO buy.
            (_v2_read("sell", "ask", "no", "4.15", "0", "3.569"), ContractSide.NO, "0.86"),
        ],
    )
    def test_held_side_price_from_real_read_shapes(
        self, read: ContractOrder, held: ContractSide, expected: str
    ) -> None:
        assert read.fill_price_for(held) == Decimal(expected)

    def test_unfilled_is_none(self) -> None:
        assert _v2_read("buy", "bid", "yes", "0.00", "0").fill_price_for(ContractSide.NO) is None

    def test_filled_without_outcome_side_raises(self) -> None:
        order = ContractOrder(order_id="ord", filled_count=5, taker_fill_cost=Decimal("2.50"))
        with pytest.raises(ValueError, match="no outcome_side"):
            order.fill_price_for(ContractSide.YES)

    def test_outcome_side_normalized(self) -> None:
        assert ContractOrder.model_validate({"outcome_side": "NO"}).outcome_side == ContractSide.NO
        assert ContractOrder.model_validate({"outcome_side": ""}).outcome_side is None

    def test_outcome_side_not_serialized(self) -> None:
        order = _v2_read("buy", "bid", "yes", "1.00", "0.86")
        assert "outcome_side" not in order.model_dump()

    def test_opposite(self) -> None:
        assert ContractSide.YES.opposite == ContractSide.NO
        assert ContractSide.NO.opposite == ContractSide.YES


class TestContractOrderTimestamps:
    """Verify expiration_time and last_update_time on ContractOrder."""

    def test_timestamps_from_api_dict(self) -> None:
        data = {
            "order_id": "ord-1",
            "ticker": "T",
            "action": "buy",
            "side": "yes",
            "type": "limit",
            "status": "resting",
            "yes_price_dollars": "0.50",
            "no_price_dollars": "0.50",
            "initial_count_fp": "10.00",
            "remaining_count_fp": "10.00",
            "fill_count_fp": "0.00",
            "taker_fill_cost_dollars": "0",
            "maker_fill_cost_dollars": "0",
            "taker_fees_dollars": "0",
            "maker_fees_dollars": "0",
            "created_time": "2026-03-16T12:00:00Z",
            "expiration_time": "2026-03-17T12:00:00Z",
            "last_update_time": "2026-03-16T12:30:00Z",
        }
        order = ContractOrder.model_validate(data)
        assert order.expiration_time is not None
        assert order.last_update_time is not None

    def test_timestamps_absent(self) -> None:
        order = ContractOrder(order_id="ord-1", ticker="T")
        assert order.expiration_time is None
        assert order.last_update_time is None


class TestContractPositionFields:
    """Verify total_traded and fees_paid on ContractPosition."""

    def test_fields_from_api_dict(self) -> None:
        data = {
            "ticker": "T",
            "position_fp": "5.00",
            "market_exposure_dollars": "2.50",
            "realized_pnl_dollars": "0.75",
            "total_traded_dollars": "10.00",
            "fees_paid_dollars": "0.35",
        }
        pos = ContractPosition.model_validate(data)
        assert pos.total_traded == Decimal("10.00")
        assert pos.fees_paid == Decimal("0.35")
        assert pos.yes_count == 5
        assert pos.realized_pnl == Decimal("0.75")

    def test_fractional_net_position_is_exact(self) -> None:
        pos = ContractPosition.model_validate({"ticker": "T", "position_fp": "-163.50"})
        assert (pos.yes_count, pos.no_count) == (Decimal("0"), Decimal("163.50"))

    def test_fields_default_to_zero(self) -> None:
        pos = ContractPosition(ticker="T")
        assert pos.total_traded == Decimal("0")
        assert pos.fees_paid == Decimal("0")


class TestMarketFields:
    """Verify new Market fields parse from API dicts."""

    def test_subtitles_and_rules(self) -> None:
        data = {
            "ticker": "KXBTC-26MAR14-T58000",
            "event_ticker": "KXBTC-26MAR14",
            "title": "Bitcoin above $58,000?",
            "yes_sub_title": "Above $58,000",
            "no_sub_title": "Below $58,000",
            "rules_primary": "Settles based on CoinDesk BPI at 4pm ET.",
            "status": "active",
            "market_type": "binary",
            "yes_bid_dollars": "0.55",
            "yes_ask_dollars": "0.57",
            "no_bid_dollars": "0.43",
            "no_ask_dollars": "0.45",
            "last_price_dollars": "0.56",
            "previous_price_dollars": "0.52",
            "volume_fp": "1200.00",
            "volume_24h_fp": "350.00",
            "open_interest_fp": "500.00",
            "open_time": "2026-03-14T09:00:00Z",
            "close_time": "2026-03-14T16:00:00Z",
            "expected_expiration_time": "2026-03-14T16:30:00Z",
            "can_close_early": True,
            "settlement_value_dollars": "0",
        }
        m = Market.model_validate(data)
        assert m.yes_sub_title == "Above $58,000"
        assert m.no_sub_title == "Below $58,000"
        assert m.rules_primary == "Settles based on CoinDesk BPI at 4pm ET."
        assert m.previous_price == Decimal("0.52")
        assert m.volume_24h == 350
        assert m.open_time is not None
        assert m.expected_expiration_time is not None
        assert m.can_close_early is True
        assert m.settlement_value == Decimal("0")

    def test_new_fields_default(self) -> None:
        m = Market(ticker="T")
        assert m.yes_sub_title == ""
        assert m.no_sub_title == ""
        assert m.rules_primary == ""
        assert m.volume_24h == 0
        assert m.previous_price == Decimal("0")
        assert m.open_time is None
        assert m.expected_expiration_time is None
        assert m.can_close_early is False
        assert m.settlement_value == Decimal("0")

    def test_rules_secondary_parsed_and_category_defaults(self) -> None:
        m = MarketDetail.model_validate(
            {
                "ticker": "T",
                "rules_primary": "If visits exceed X.",
                "rules_secondary": "Drills will not count.",
            }
        )
        assert m.rules_secondary == "Drills will not count."
        # Kalshi's market payload carries no category; the broker fills it from the event.
        assert m.category == ""


class TestMarketQuote:
    """Verify MarketQuote parses from API dicts (same aliases as Market)."""

    def test_parse_from_api_dict(self) -> None:
        data = {
            "ticker": "KXBTC-26MAR14-T58000",
            "yes_bid_dollars": "0.55",
            "yes_ask_dollars": "0.57",
            "no_bid_dollars": "0.43",
            "no_ask_dollars": "0.45",
            "last_price_dollars": "0.56",
            "previous_price_dollars": "0.52",
            "volume_fp": "1200.00",
            "volume_24h_fp": "300.00",
            "open_interest_fp": "500.00",
            # Extra fields should be ignored
            "title": "Bitcoin above $58,000?",
            "rules_primary": "Settles based on CoinDesk BPI at 4pm ET.",
        }
        q = MarketQuote.model_validate(data)
        assert q.ticker == "KXBTC-26MAR14-T58000"
        assert q.yes_bid == Decimal("0.55")
        assert q.yes_ask == Decimal("0.57")
        assert q.no_bid == Decimal("0.43")
        assert q.no_ask == Decimal("0.45")
        assert q.last_price == Decimal("0.56")
        assert q.previous_price == Decimal("0.52")
        assert q.volume == 1200
        assert q.volume_24h == 300
        assert q.open_interest == 500

    def test_defaults(self) -> None:
        q = MarketQuote()
        assert q.ticker == ""
        assert q.yes_bid == Decimal("0")
        assert q.no_bid == Decimal("0")
        assert q.previous_price == Decimal("0")
        assert q.volume == 0
        assert q.volume_24h == 0


class TestEventFields:
    """Verify new Event fields parse from API dicts."""

    def test_series_ticker(self) -> None:
        data = {
            "event_ticker": "KXBTC-26MAR14",
            "series_ticker": "KXBTC",
            "title": "Bitcoin Price Range",
            "category": "Crypto",
            "sub_title": "March 14",
            "mutually_exclusive": True,
        }
        e = Event.model_validate(data)
        assert e.series_ticker == "KXBTC"
        assert e.mutually_exclusive is True

    def test_series_ticker_default(self) -> None:
        e = Event(event_ticker="T")
        assert e.series_ticker == ""
