"""Tests for the Tier 1 numeric trigger evaluator."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from printer.agents.sleep.feed_streams import FeedStreamManager
from printer.agents.sleep.numeric_triggers import (
    AlpacaNewsFeedTrigger,
    FeedPollTrigger,
    OrderFillTrigger,
    OrderTerminalTrigger,
    PriceTrigger,
    TruthSocialFeedTrigger,
)
from printer.agents.sleep.trigger_eval import (
    StockSessionState,
    TierOneClients,
    TriggerOutcome,
    describe_as_evaluated,
    evaluate_order_fills,
    evaluate_order_terminal,
    evaluate_triggers,
    price_trigger_interval,
    prune_implausible_price_triggers,
    prune_unavailable_feed_triggers,
)
from printer.brokers.base import PredictionBroker
from printer.mcp.tools.research.truth_social import TruthSocialAccountNotFoundError
from printer.support.types import MarketType
from printer.tracking.models import FillEvent, OrderLog
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import MarketClock, MarketSession, OrderSide, Quote
from printer.trading.prediction import Market, MarketStatus, Orderbook


def _stock_trigger(
    symbol: str, threshold: str, direction: str = "below", *, regular_hours_only: bool = False
) -> PriceTrigger:
    return PriceTrigger(
        market="stocks",
        symbol=symbol,
        price_side="mid",
        direction=direction,  # type: ignore[arg-type]
        threshold=Decimal(threshold),
        regular_hours_only=regular_hours_only,
    )


def _crypto_trigger(symbol: str, threshold: str, direction: str = "above") -> PriceTrigger:
    return PriceTrigger(
        market="crypto",
        symbol=symbol,
        price_side="mid",
        direction=direction,  # type: ignore[arg-type]
        threshold=Decimal(threshold),
    )


def _prediction_trigger(
    ticker: str, threshold: str, direction: str = "above", contract_side: str = "yes"
) -> PriceTrigger:
    return PriceTrigger(
        market="prediction",
        symbol=ticker,
        contract_side=contract_side,  # type: ignore[arg-type]
        price_side="mid",
        direction=direction,  # type: ignore[arg-type]
        threshold=Decimal(threshold),
    )


def _fresh_quote(
    symbol: str, bid: str, ask: str, *, bid_size: str = "100", ask_size: str = "100"
) -> Quote:
    return Quote(
        symbol=symbol,
        bid_price=Decimal(bid),
        ask_price=Decimal(ask),
        bid_size=Decimal(bid_size),
        ask_size=Decimal(ask_size),
        timestamp=datetime.now(UTC),
    )


def _stale_quote(symbol: str, bid: str, ask: str, age_seconds: int = 120) -> Quote:
    return Quote(
        symbol=symbol,
        bid_price=Decimal(bid),
        ask_price=Decimal(ask),
        bid_size=Decimal("100"),
        ask_size=Decimal("100"),
        timestamp=datetime.now(UTC) - timedelta(seconds=age_seconds),
    )


def _raising_prediction_broker(exc: Exception, status_code: int | None) -> PredictionBroker:
    """Prediction broker: ``get_market`` raises ``exc``; ``error_status_code`` → ``status_code``."""
    broker = AsyncMock(spec=PredictionBroker)
    broker.get_market.side_effect = exc
    broker.error_status_code = MagicMock(return_value=status_code)
    return cast(PredictionBroker, broker)


def _prediction_market(ticker: str, yes_bid: str, yes_ask: str) -> Market:
    return Market(
        ticker=ticker,
        event_ticker="EV",
        title="t",
        status=MarketStatus.ACTIVE,
        market_type="binary",
        yes_bid=Decimal(yes_bid),  # type: ignore[arg-type]
        yes_ask=Decimal(yes_ask),  # type: ignore[arg-type]
        no_bid=Decimal("0.10"),  # type: ignore[arg-type]
        no_ask=Decimal("0.15"),  # type: ignore[arg-type]
        last_price=Decimal("0.50"),  # type: ignore[arg-type]
    )


class _StubClients:
    """Minimal TierOneClients stub that returns canned quote/market data."""

    def __init__(
        self,
        *,
        stock_quote: Quote | None = None,
        crypto_quote: Quote | None = None,
        prediction_market: Market | None = None,
        stock_md: MarketDataProtocol | None = None,
        crypto_md: MarketDataProtocol | None = None,
        prediction_broker: PredictionBroker | None = None,
        truth_social_client: Any = None,
    ) -> None:
        from printer.support.types import MarketType

        self._stock_md = stock_md or self._mock_md(stock_quote)
        self._crypto_md = crypto_md or self._mock_md(crypto_quote)
        self._prediction_broker = prediction_broker or self._mock_prediction_broker(
            prediction_market
        )
        self._truth_social_client = truth_social_client
        self._market_data: dict[MarketType, MarketDataProtocol | None] = {
            MarketType.STOCKS: self._stock_md,
            MarketType.CRYPTO: self._crypto_md,
        }

    @staticmethod
    def _mock_md(quote: Quote | None) -> MarketDataProtocol:
        md = AsyncMock(spec=MarketDataProtocol)
        if quote is None:
            md.get_latest_quote.side_effect = RuntimeError("not configured")
        else:
            md.get_latest_quote.return_value = quote
        return cast(MarketDataProtocol, md)

    @staticmethod
    def _mock_prediction_broker(market: Market | None) -> PredictionBroker | None:
        if market is None:
            return None
        broker = AsyncMock(spec=PredictionBroker)
        broker.get_market.return_value = market
        # Deep book by default so the phantom-depth guard doesn't suppress fires.
        broker.get_orderbook.return_value = Orderbook(
            ticker=market.ticker,
            yes_bids=[(market.yes_bid, 100)],
            no_bids=[(market.no_bid, 100)],
        )
        return cast(PredictionBroker, broker)

    async def get_quote_client(self, market: Any) -> MarketDataProtocol | None:
        return self._market_data.get(market)

    async def get_prediction_broker(self) -> PredictionBroker | None:
        return self._prediction_broker

    async def get_truth_social_client(self) -> Any:
        return self._truth_social_client

    async def close(self) -> None:
        pass


async def _run(
    triggers: list[PriceTrigger],
    clients: _StubClients,
    stock_tradeable: bool = True,
    *,
    relaxed_quote_rules: bool = False,
    session: MarketSession | None = None,
    polls: int = 1,
    streak_state: dict[int, int] | None = None,
    vetoed_state: dict[int, datetime] | None = None,
):
    """Run ``polls`` consecutive evaluations; non-prediction markets fire on first cross."""
    streak = streak_state if streak_state is not None else {}
    outcome: TriggerOutcome | None = None
    for _ in range(polls):
        outcome = await evaluate_triggers(
            triggers,
            cast(TierOneClients, clients),
            stock_state=StockSessionState(stock_tradeable, relaxed_quote_rules, session),
            log=MagicMock(),
            streak_state=streak,
            vetoed_state=vetoed_state,
        )
    return outcome


class TestEvaluateTriggers:
    async def test_stock_fires_below_threshold(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients)
        assert outcome is not None
        assert outcome.trigger.symbol == "SPY"
        assert outcome.observed_value == Decimal("718.1000")  # mid

    async def test_stock_does_not_fire_above_threshold(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "725.00", "725.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients)
        assert outcome is None

    async def test_stock_skipped_when_market_closed(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, stock_tradeable=False)
        assert outcome is None

    async def test_stale_quote_skipped(self) -> None:
        clients = _StubClients(stock_quote=_stale_quote("SPY", "718.00", "718.20", age_seconds=60))
        outcome = await _run([_stock_trigger("SPY", "720")], clients)
        assert outcome is None  # 60s > 30s stock staleness ceiling

    async def test_crypto_fires_above_threshold(self) -> None:
        clients = _StubClients(crypto_quote=_fresh_quote("BTC/USD", "72100", "72200"))
        outcome = await _run([_crypto_trigger("BTC/USD", "72000")], clients)
        assert outcome is not None

    async def test_crypto_stale_ceiling_60s(self) -> None:
        # 50s old: still fresh enough for crypto (limit 60s)
        clients = _StubClients(
            crypto_quote=_stale_quote("BTC/USD", "72100", "72200", age_seconds=50)
        )
        outcome = await _run([_crypto_trigger("BTC/USD", "72000")], clients)
        assert outcome is not None

    async def test_prediction_market_yes_bid_fires(self) -> None:
        clients = _StubClients(prediction_market=_prediction_market("KXFOO", "0.35", "0.40"))
        trigger = PriceTrigger(
            market="prediction",
            symbol="KXFOO",
            contract_side="yes",
            price_side="bid",
            direction="above",
            threshold=Decimal("0.30"),
        )
        outcome = await _run([trigger], clients, polls=2)
        assert outcome is not None
        assert outcome.observed_value == Decimal("0.35")

    async def test_returns_first_fire_across_multiple_triggers(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        triggers = [
            _stock_trigger("SPY", "700"),  # 718 > 700, no fire on below
            _stock_trigger("SPY", "720"),  # 718 < 720, fires
        ]
        outcome = await _run(triggers, clients)
        assert outcome is not None
        assert outcome.trigger.threshold == Decimal("720")

    async def test_quote_fetch_error_continues(self) -> None:
        """One trigger errors; loop returns None (not crash)."""
        clients = _StubClients()  # no stock_quote configured → raises
        outcome = await _run([_stock_trigger("SPY", "720")], clients)
        assert outcome is None

    async def test_empty_triggers_returns_none(self) -> None:
        clients = _StubClients()
        outcome = await _run([], clients)
        assert outcome is None


class TestExtendedHoursConservativeSide:
    """In extended sessions, an ambiguous ('mid') stock trigger keys off the conservative
    side (ask for 'below', bid for 'above') so a stale side can't drag the mid across a level."""

    async def test_wide_spread_below_does_not_fire_on_dragged_mid(self) -> None:
        # A stale-low bid drags the mid below the level, but the ask is not below.
        clients = _StubClients(stock_quote=_fresh_quote("ABC", "20.00", "23.06"))
        outcome = await _run(
            [_stock_trigger("ABC", "21.55", "below")], clients, relaxed_quote_rules=True
        )
        assert outcome is None

    async def test_wide_spread_above_does_not_fire_on_dragged_mid(self) -> None:
        # A high ask drags the mid above the level, but the bid is not above.
        clients = _StubClients(stock_quote=_fresh_quote("XYZ", "13.34", "14.86"))
        outcome = await _run(
            [_stock_trigger("XYZ", "14.465", "above")], clients, relaxed_quote_rules=True
        )
        assert outcome is None

    async def test_tight_spread_below_fires_on_ask(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "717.90", "718.10"))
        outcome = await _run(
            [_stock_trigger("SPY", "720", "below")], clients, relaxed_quote_rules=True
        )
        assert outcome is not None
        assert outcome.observed_value == Decimal("718.10")  # ask, not mid
        assert " ask " in outcome.reason

    async def test_tight_spread_above_fires_on_bid(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "720.50", "720.70"))
        outcome = await _run(
            [_stock_trigger("SPY", "720", "above")], clients, relaxed_quote_rules=True
        )
        assert outcome is not None
        assert outcome.observed_value == Decimal("720.50")  # bid, not mid
        assert " bid " in outcome.reason

    async def test_regular_hours_still_fires_on_midpoint(self) -> None:
        # Same wide quote in regular hours fires on the midpoint — behavior unchanged.
        clients = _StubClients(stock_quote=_fresh_quote("ABC", "20.00", "23.06"))
        outcome = await _run([_stock_trigger("ABC", "21.55", "below")], clients)
        assert outcome is not None
        assert outcome.observed_value == Decimal("21.5300")  # mid

    async def test_explicit_bid_side_honored_in_extended_hours(self) -> None:
        # Explicit price_side is the agent's deliberate choice — never overridden.
        clients = _StubClients(stock_quote=_fresh_quote("ABC", "20.00", "23.06"))
        trigger = PriceTrigger(
            market="stocks",
            symbol="ABC",
            price_side="bid",
            direction="below",
            threshold=Decimal("21.55"),
        )
        outcome = await _run([trigger], clients, relaxed_quote_rules=True)
        assert outcome is not None
        assert outcome.observed_value == Decimal("20.00")  # bid, honored

    async def test_crypto_unaffected_by_extended_hours_flag(self) -> None:
        # extended_hours_active never applies to crypto; the mid is used as usual.
        clients = _StubClients(crypto_quote=_fresh_quote("BTC/USD", "72100", "72200"))
        outcome = await _run(
            [_crypto_trigger("BTC/USD", "72000")], clients, relaxed_quote_rules=True
        )
        assert outcome is not None
        assert outcome.observed_value == Decimal("72150.0000")  # mid


class TestRegularHoursOnly:
    """A level the agent scoped to regular hours never fires on the extended tape."""

    async def test_skipped_in_extended_session(self) -> None:
        # Crossed on the overnight tape, but scoped to regular hours.
        clients = _StubClients(stock_quote=_fresh_quote("SHY", "81.70", "81.72"))
        outcome = await _run(
            [_stock_trigger("SHY", "81.8", regular_hours_only=True)],
            clients,
            relaxed_quote_rules=True,
        )
        assert outcome is None
        # The skip precedes the quote fetch — no API call spent on it.
        cast(AsyncMock, clients._stock_md.get_latest_quote).assert_not_called()

    async def test_fires_in_regular_hours(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SHY", "81.70", "81.72"))
        outcome = await _run([_stock_trigger("SHY", "81.8", regular_hours_only=True)], clients)
        assert outcome is not None

    async def test_skip_follows_session_identity_not_the_policy_flag(self) -> None:
        # A quote-policy retune could relax rules with extended_hours_active
        # outside extended sessions — the scope must key on the session itself.
        clients = _StubClients(stock_quote=_fresh_quote("SHY", "81.70", "81.72"))
        outcome = await _run(
            [_stock_trigger("SHY", "81.8", regular_hours_only=True)],
            clients,
            relaxed_quote_rules=False,
            session=MarketSession.AFTER_HOURS,
        )
        assert outcome is None

    async def test_regular_session_evaluates_even_with_relaxed_rules(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SHY", "81.70", "81.72"))
        outcome = await _run(
            [_stock_trigger("SHY", "81.8", regular_hours_only=True)],
            clients,
            relaxed_quote_rules=True,
            session=MarketSession.REGULAR,
        )
        assert outcome is not None

    async def test_unscoped_trigger_still_fires_extended(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SHY", "81.70", "81.72"))
        outcome = await _run([_stock_trigger("SHY", "81.8")], clients, relaxed_quote_rules=True)
        assert outcome is not None

    async def test_kept_by_prune_when_unobservable(self) -> None:
        # Overnight spawn: unscoped, this gross cross would be pruned as
        # implausible — scoped, it's unobservable and survives for RTH polls.
        trigger = _stock_trigger("WTI", "90", regular_hours_only=True)
        clients = _StubClients(stock_quote=_fresh_quote("WTI", "4.77", "4.78"))
        kept = await _prune([trigger], clients, relaxed_quote_rules=True)
        assert kept == [trigger]


class TestPredictionDebounce:
    """Prediction markets require N consecutive crosses; stocks/crypto fire on first."""

    async def test_prediction_single_cross_does_not_fire(self) -> None:
        clients = _StubClients(prediction_market=_prediction_market("KX", "0.35", "0.40"))
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=1)
        assert outcome is None

    async def test_prediction_two_consecutive_crosses_fire(self) -> None:
        clients = _StubClients(prediction_market=_prediction_market("KX", "0.35", "0.40"))
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=2)
        assert outcome is not None

    async def test_prediction_streak_resets_on_non_cross(self) -> None:
        streak: dict[int, int] = {}
        crossing = _StubClients(prediction_market=_prediction_market("KX", "0.35", "0.40"))
        not_crossing = _StubClients(prediction_market=_prediction_market("KX", "0.20", "0.25"))
        trigger = _prediction_trigger("KX", "0.30")

        assert await _run([trigger], crossing, polls=1, streak_state=streak) is None
        assert await _run([trigger], not_crossing, polls=1, streak_state=streak) is None
        assert await _run([trigger], crossing, polls=1, streak_state=streak) is None

    async def test_stocks_fire_on_first_cross(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, polls=1)
        assert outcome is not None

    async def test_crypto_fires_on_first_cross(self) -> None:
        clients = _StubClients(crypto_quote=_fresh_quote("BTC/USD", "72100", "72200"))
        outcome = await _run([_crypto_trigger("BTC/USD", "72000")], clients, polls=1)
        assert outcome is not None


class TestPredictionPhantomDepth:
    """Crossed prediction prices need real top-of-book depth behind them."""

    @staticmethod
    def _clients_with_book(yes_qty: int, no_qty: int) -> _StubClients:
        market = _prediction_market("KX", "0.35", "0.40")
        broker = AsyncMock(spec=PredictionBroker)
        broker.get_market.return_value = market
        broker.get_orderbook.return_value = Orderbook(
            ticker="KX",
            yes_bids=[(Decimal("0.35"), yes_qty)] if yes_qty else [],
            no_bids=[(Decimal("0.60"), no_qty)] if no_qty else [],
        )
        return _StubClients(prediction_broker=cast(PredictionBroker, broker))

    async def test_one_lot_phantom_suppressed(self) -> None:
        clients = self._clients_with_book(yes_qty=1, no_qty=1)
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=2)
        assert outcome is None

    async def test_empty_book_suppressed(self) -> None:
        clients = self._clients_with_book(yes_qty=0, no_qty=0)
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=2)
        assert outcome is None

    async def test_real_depth_fires(self) -> None:
        clients = self._clients_with_book(yes_qty=50, no_qty=50)
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=2)
        assert outcome is not None

    async def test_orderbook_error_fails_open(self) -> None:
        market = _prediction_market("KX", "0.35", "0.40")
        broker = AsyncMock(spec=PredictionBroker)
        broker.get_market.return_value = market
        broker.get_orderbook.side_effect = RuntimeError("api down")
        clients = _StubClients(prediction_broker=cast(PredictionBroker, broker))
        outcome = await _run([_prediction_trigger("KX", "0.30")], clients, polls=2)
        assert outcome is not None


class TestVetoedState:
    """Advisor-vetoed triggers stay quiet while crossed; un-cross re-arms them."""

    async def test_vetoed_trigger_suppressed_while_crossed(self) -> None:
        vetoed = {0: datetime.now(UTC)}
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, polls=1, vetoed_state=vetoed)
        assert outcome is None
        assert 0 in vetoed

    async def test_uncross_clears_veto_and_recross_fires(self) -> None:
        vetoed = {0: datetime.now(UTC)}
        streak: dict[int, int] = {}
        trigger = _stock_trigger("SPY", "720")
        above = _StubClients(stock_quote=_fresh_quote("SPY", "725.00", "725.20"))
        below = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))

        assert (
            await _run([trigger], above, polls=1, streak_state=streak, vetoed_state=vetoed) is None
        )
        assert 0 not in vetoed  # un-crossed → veto cleared
        outcome = await _run([trigger], below, polls=1, streak_state=streak, vetoed_state=vetoed)
        assert outcome is not None

    async def test_expired_veto_fires_again(self) -> None:
        vetoed = {0: datetime.now(UTC) - timedelta(minutes=31)}
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, polls=1, vetoed_state=vetoed)
        assert outcome is not None
        assert 0 not in vetoed

    @pytest.mark.parametrize(
        ("clients", "stock_tradeable"),
        [
            pytest.param(
                _StubClients(stock_quote=_stale_quote("SPY", "718.00", "718.20", age_seconds=400)),
                True,
                id="stale-quote",
            ),
            pytest.param(_StubClients(stock_quote=None), True, id="quote-error"),
            pytest.param(
                _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20")),
                False,
                id="untradeable-session",
            ),
        ],
    )
    async def test_unobservable_poll_keeps_veto(
        self, clients: _StubClients, stock_tradeable: bool
    ) -> None:
        """A poll that can't see the price says nothing about the level.

        Prod regression: on thin overnight tape the quote went stale between
        polls, the veto was dropped as if the level had un-crossed, and the
        next usable (still-crossed, identical) quote re-consulted the advisor
        inside the cooldown.
        """
        vetoed = {0: datetime.now(UTC)}
        outcome = await _run(
            [_stock_trigger("SPY", "720")],
            clients,
            stock_tradeable,
            relaxed_quote_rules=True,
            vetoed_state=vetoed,
        )
        assert outcome is None
        assert 0 in vetoed

    async def test_prediction_phantom_depth_keeps_veto(self) -> None:
        """Crossed on price but no real book behind it is not an un-cross."""
        vetoed = {0: datetime.now(UTC)}
        clients = TestPredictionPhantomDepth._clients_with_book(yes_qty=1, no_qty=1)
        assert (
            await _run([_prediction_trigger("KX", "0.30")], clients, polls=2, vetoed_state=vetoed)
            is None
        )
        assert 0 in vetoed

    async def test_prediction_uncross_clears_veto(self) -> None:
        vetoed = {0: datetime.now(UTC)}
        clients = _StubClients(prediction_market=_prediction_market("KX", "0.20", "0.25"))
        assert (
            await _run([_prediction_trigger("KX", "0.30")], clients, polls=1, vetoed_state=vetoed)
            is None
        )
        assert 0 not in vetoed

    async def test_fire_carries_trigger_index(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "718.00", "718.20"))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, polls=1)
        assert outcome is not None
        assert outcome.trigger_index == 0


class TestReasonFormat:
    """Trigger reasons must include the market prefix so trigger_details is self-diagnosing."""

    async def test_stocks_reason_prefixed_with_market(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("WTI", "4.77", "4.78"))
        outcome = await _run([_stock_trigger("WTI", "90")], clients)
        assert outcome is not None
        assert outcome.reason.startswith("stocks:WTI ")

    async def test_crypto_reason_prefixed_with_market(self) -> None:
        clients = _StubClients(crypto_quote=_fresh_quote("BTC/USD", "72100", "72200"))
        outcome = await _run([_crypto_trigger("BTC/USD", "72000")], clients)
        assert outcome is not None
        assert outcome.reason.startswith("crypto:BTC/USD ")

    async def test_prediction_reason_prefixed_with_market(self) -> None:
        clients = _StubClients(prediction_market=_prediction_market("KXFOO", "0.35", "0.40"))
        outcome = await _run([_prediction_trigger("KXFOO", "0.30")], clients, polls=2)
        assert outcome is not None
        assert outcome.reason.startswith("prediction:KXFOO ")

    async def test_stock_fire_carries_the_quote(self) -> None:
        """The whole book rides on the fire so spread and size are visible downstream."""
        quote = _fresh_quote("SHY", "81.56", "81.75", ask_size="200")
        clients = _StubClients(stock_quote=quote)
        outcome = await _run([_stock_trigger("SHY", "81.80")], clients, relaxed_quote_rules=True)
        assert outcome is not None
        assert outcome.reason == "stocks:SHY ask 81.75 below 81.80"
        assert outcome.quote is quote


class _StubStore:
    """Minimal store stub returning canned rows for the order-event queries."""

    def __init__(
        self,
        fills: list[FillEvent] | None = None,
        orders: list[OrderLog] | None = None,
        raise_on_query: bool = False,
    ) -> None:
        self._fills = fills or []
        self._orders = orders or []
        self._raise = raise_on_query

    async def get_fill_events_since(self, session_id: str, since: datetime) -> list[FillEvent]:
        if self._raise:
            raise RuntimeError("DB unavailable")
        return self._fills

    async def get_orders_terminal_since(self, session_id: str, since: datetime) -> list[OrderLog]:
        if self._raise:
            raise RuntimeError("DB unavailable")
        return self._orders


def _fill(symbol: str, fill_id: str = "f1") -> FillEvent:
    return FillEvent(
        id=fill_id,
        session_id="s1",
        order_id="o1",
        symbol=symbol,
        side=OrderSide.BUY,
        fill_qty=Decimal("10"),
        fill_price=Decimal("100"),
        total_filled_qty=Decimal("10"),
        total_qty=Decimal("10"),
    )


class TestEvaluateOrderFills:
    async def test_fires_on_any_fill(self) -> None:
        store = _StubStore([_fill("AAPL")])
        outcome = await evaluate_order_fills(
            [OrderFillTrigger()],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is not None
        assert "AAPL" in outcome.reason

    async def test_option_fill_reads_per_share(self) -> None:
        fill = _fill("SPY250127C00608000").model_copy(update={"fill_price": Decimal("145")})
        outcome = await evaluate_order_fills(
            [OrderFillTrigger()],
            store=cast(Any, _StubStore([fill])),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is not None
        assert "@ 1.45 " in outcome.reason

    async def test_filters_by_symbol_match(self) -> None:
        store = _StubStore([_fill("AAPL")])
        outcome = await evaluate_order_fills(
            [OrderFillTrigger(symbol="AAPL")],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is not None

    async def test_filters_by_symbol_no_match(self) -> None:
        store = _StubStore([_fill("AAPL")])
        outcome = await evaluate_order_fills(
            [OrderFillTrigger(symbol="MSFT")],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is None

    async def test_no_fills_returns_none(self) -> None:
        store = _StubStore([])
        outcome = await evaluate_order_fills(
            [OrderFillTrigger()],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is None

    async def test_empty_triggers_returns_none(self) -> None:
        store = _StubStore([_fill("AAPL")])
        outcome = await evaluate_order_fills(
            [],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is None

    async def test_db_error_returns_none(self) -> None:
        store = _StubStore([_fill("AAPL")], raise_on_query=True)
        outcome = await evaluate_order_fills(
            [OrderFillTrigger()],
            store=cast(Any, store),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert outcome is None

    # Prediction fills carry the contract side; the optimizer arms the bare ticker.
    @pytest.mark.parametrize(
        ("trigger_symbol", "fill_symbol", "fires"),
        [
            ("KXCPI-26SEP", "KXCPI-26SEP:no", True),
            ("KXCPI-26SEP:yes", "KXCPI-26SEP:no", False),
            ("KXCPI-26SEP", "KXCPI-26OCT:yes", False),
        ],
    )
    async def test_prediction_ticker_scope(
        self, trigger_symbol: str, fill_symbol: str, fires: bool
    ) -> None:
        outcome = await evaluate_order_fills(
            [OrderFillTrigger(symbol=trigger_symbol)],
            store=cast(Any, _StubStore([_fill(fill_symbol)])),
            session_id="s1",
            watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
            log=MagicMock(),
        )
        assert (outcome is not None) is fires


def _terminal_order(symbol: str, status: str = "canceled") -> OrderLog:
    return OrderLog(
        order_id="o1-full-id",
        session_id="s1",
        symbol=symbol,
        side=OrderSide.SELL,
        qty=Decimal("5"),
        status=status,
        order_type="limit",
    )


async def _run_terminal(
    triggers: list[OrderTerminalTrigger],
    orders: list[OrderLog],
    *,
    raise_on_query: bool = False,
) -> TriggerOutcome | None:
    store = _StubStore(orders=orders, raise_on_query=raise_on_query)
    return await evaluate_order_terminal(
        triggers,
        store=cast(Any, store),
        session_id="s1",
        watcher_start=datetime(2020, 1, 1, tzinfo=UTC),
        log=MagicMock(),
    )


class TestEvaluateOrderTerminal:
    async def test_fires_on_any_terminal_order(self) -> None:
        outcome = await _run_terminal([OrderTerminalTrigger()], [_terminal_order("ADBE")])
        assert outcome is not None
        assert "ADBE" in outcome.reason
        assert "canceled" in outcome.reason
        # The full ID: an abbreviation of a time-ordered ID can match several orders.
        assert "order o1-full-id is now" in outcome.reason
        # trigger_index stays None: hard-fact fire, skips advisor verification.
        assert outcome.trigger_index is None

    async def test_filters_by_symbol_match(self) -> None:
        outcome = await _run_terminal(
            [OrderTerminalTrigger(symbol="ADBE")], [_terminal_order("ADBE", status="expired")]
        )
        assert outcome is not None
        assert "expired" in outcome.reason

    async def test_filters_by_symbol_no_match(self) -> None:
        outcome = await _run_terminal(
            [OrderTerminalTrigger(symbol="MSFT")], [_terminal_order("ADBE")]
        )
        assert outcome is None

    async def test_bare_prediction_ticker_covers_contract_sides(self) -> None:
        outcome = await _run_terminal(
            [OrderTerminalTrigger(symbol="KXCPI-26SEP")], [_terminal_order("KXCPI-26SEP:no")]
        )
        assert outcome is not None

    async def test_no_transitions_returns_none(self) -> None:
        assert await _run_terminal([OrderTerminalTrigger()], []) is None

    async def test_empty_triggers_returns_none(self) -> None:
        assert await _run_terminal([], [_terminal_order("ADBE")]) is None

    async def test_db_error_returns_none(self) -> None:
        outcome = await _run_terminal(
            [OrderTerminalTrigger()], [_terminal_order("ADBE")], raise_on_query=True
        )
        assert outcome is None


class TestTriggerInterval:
    def test_crypto_always_30s(self) -> None:
        interval = price_trigger_interval(
            [_crypto_trigger("BTC/USD", "70000")], stock_tradeable=False
        )
        assert interval == timedelta(seconds=30)

    def test_prediction_always_30s(self) -> None:
        interval = price_trigger_interval(
            [_prediction_trigger("KX", "0.30")], stock_tradeable=False
        )
        assert interval == timedelta(seconds=30)

    def test_stock_only_market_open_30s(self) -> None:
        interval = price_trigger_interval([_stock_trigger("SPY", "720")], stock_tradeable=True)
        assert interval == timedelta(seconds=30)

    def test_stock_only_market_closed_slower(self) -> None:
        interval = price_trigger_interval([_stock_trigger("SPY", "720")], stock_tradeable=False)
        assert interval == timedelta(seconds=300)

    def test_mixed_uses_fast_cadence(self) -> None:
        interval = price_trigger_interval(
            [_stock_trigger("SPY", "720"), _crypto_trigger("BTC/USD", "70000")],
            stock_tradeable=False,
        )
        assert interval == timedelta(seconds=30)  # crypto pulls cadence up


class TestDescribeAsEvaluated:
    """The summary phrase names the quote side the window's passes compared."""

    @pytest.mark.parametrize(
        ("trigger", "relaxed_seen", "phrase"),
        [
            (
                _stock_trigger("AAPL", "210", "above"),
                {False, True},
                "AAPL mid above 210 (bid outside regular hours)",
            ),
            (
                _stock_trigger("AAPL", "210", regular_hours_only=True),
                {False, True},
                "AAPL mid below 210 (regular hours)",
            ),
            (
                _stock_trigger("AAPL", "210").model_copy(update={"price_side": "bid"}),
                {True},
                "AAPL bid below 210",
            ),
            (_crypto_trigger("BTC/USD", "70000"), {True}, "BTC/USD mid above 70000"),
            (_stock_trigger("AAPL", "210"), set(), "AAPL mid below 210"),
        ],
    )
    def test_phrase(self, trigger: PriceTrigger, relaxed_seen: set[bool], phrase: str) -> None:
        assert describe_as_evaluated(trigger, relaxed_seen) == phrase


class TestIsStockMarketOpen:
    @staticmethod
    def _clock(*, is_open: bool, next_open_offset: int, next_close_offset: int) -> MarketClock:
        now = datetime.now(UTC)
        return MarketClock(
            timestamp=now,
            is_open=is_open,
            next_open=now + timedelta(seconds=next_open_offset),
            next_close=now + timedelta(seconds=next_close_offset),
        )

    async def test_no_creds_returns_open(self) -> None:
        """When no broker is available, fail open so we never silently slow down."""
        clients = TierOneClients(
            cast(Any, MagicMock()), FeedStreamManager()
        )  # settings unused on this path
        # No stocks broker is buildable — _get_stock_broker returns None.
        clients._stocks_attempted = True
        assert await clients.is_stock_market_open() is True

    async def test_broker_error_returns_open(self) -> None:
        clients = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        broker = AsyncMock()
        broker.get_clock.side_effect = ConnectionError("boom")
        clients._stocks = cast(Any, broker)
        clients._stocks_attempted = True
        assert await clients.is_stock_market_open() is True

    async def test_open_cached_until_next_close(self) -> None:
        clients = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        broker = AsyncMock()
        broker.get_clock.return_value = self._clock(
            is_open=True, next_open_offset=-100, next_close_offset=3600
        )
        clients._stocks = cast(Any, broker)
        clients._stocks_attempted = True
        assert await clients.is_stock_market_open() is True
        assert await clients.is_stock_market_open() is True
        assert broker.get_clock.await_count == 1

    async def test_closed_cached_until_next_open(self) -> None:
        clients = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        broker = AsyncMock()
        broker.get_clock.return_value = self._clock(
            is_open=False, next_open_offset=3600, next_close_offset=10000
        )
        clients._stocks = cast(Any, broker)
        clients._stocks_attempted = True
        assert await clients.is_stock_market_open() is False
        assert await clients.is_stock_market_open() is False
        assert broker.get_clock.await_count == 1

    async def test_broker_build_error_returns_open(self, monkeypatch: Any) -> None:
        """Construction failure (e.g. settings/auth error) must not crash the watcher loop."""
        clients = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())

        async def boom() -> None:
            raise RuntimeError("settings init failed")

        monkeypatch.setattr(clients, "_get_stock_broker", boom)
        assert await clients.is_stock_market_open() is True

    async def test_clock_cache_refetches_after_transition(self) -> None:
        """Once refresh_at has passed, the next call refetches the clock."""
        clients = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        broker = AsyncMock()
        # First clock: is_open=True, next_close already in the past → refresh_at also in the past.
        broker.get_clock.side_effect = [
            self._clock(is_open=True, next_open_offset=-100, next_close_offset=-1),
            self._clock(is_open=False, next_open_offset=3600, next_close_offset=7200),
        ]
        clients._stocks = cast(Any, broker)
        clients._stocks_attempted = True

        first = await clients.is_stock_market_open()
        second = await clients.is_stock_market_open()
        assert first is True
        assert second is False
        assert broker.get_clock.await_count == 2


class TestStreamAcquire:
    """Concurrent acquires on a shared TierOneClients must not double-attach.

    Two feed_loop tasks for the same trigger feed share one TierOneClients;
    they call ``get_alpaca_news_stream`` concurrently. Without local
    serialization, both pass the ``is None`` check before either assigns and
    each calls the manager's ``acquire_*`` — refcount goes up twice but
    ``close()`` only releases once, leaking a refcount and a poll task.
    """

    async def test_concurrent_get_alpaca_news_stream_acquires_only_once(self) -> None:
        manager = FeedStreamManager()
        manager._alpaca_news_md = cast(MarketDataProtocol, AsyncMock())
        clients = TierOneClients(cast(Any, MagicMock()), manager)
        try:
            # Two concurrent callers race the check-then-acquire path.
            s1, s2 = await asyncio.gather(
                clients.get_alpaca_news_stream(),
                clients.get_alpaca_news_stream(),
            )
            assert s1 is not None
            assert s1 is s2
            # Exactly one attach on the manager — not two.
            assert s1.refcount == 1
        finally:
            await clients.close()
            await manager.shutdown()

    async def test_concurrent_get_truth_social_stream_acquires_only_once(self) -> None:
        manager = FeedStreamManager()
        ts_client = AsyncMock()
        ts_client.get_posts.return_value = MagicMock(posts=[])
        manager._truth_social_client = cast(Any, ts_client)
        clients = TierOneClients(cast(Any, MagicMock()), manager)
        try:
            s1, s2 = await asyncio.gather(
                clients.get_truth_social_stream("realDonaldTrump"),
                clients.get_truth_social_stream("realDonaldTrump"),
            )
            assert s1 is s2
            assert s1.refcount == 1
        finally:
            await clients.close()
            await manager.shutdown()


async def _prune(
    triggers: list[PriceTrigger],
    clients: _StubClients,
    stock_tradeable: bool = True,
    log: MagicMock | None = None,
    *,
    relaxed_quote_rules: bool = False,
) -> list[PriceTrigger]:
    return await prune_implausible_price_triggers(
        triggers,
        cast(TierOneClients, clients),
        stock_state=StockSessionState(stock_tradeable, relaxed_quote_rules, None),
        log=log or MagicMock(),
    )


def _logged_events(log: MagicMock, name: str) -> list[dict[str, Any]]:
    """Keyword payloads of every ``log.info(name, ...)`` call."""
    return [c.kwargs for c in log.info.call_args_list if c.args and c.args[0] == name]


class TestPruneImplausiblePriceTriggers:
    def test_drops_grossly_crossed_stock(self) -> None:
        # An optimizer that means oil can resolve the equity WTI (a few dollars)
        # against a "$90 oil" threshold: grossly crossed at setup.
        clients = _StubClients(stock_quote=_fresh_quote("WTI", "4.77", "4.78"))
        kept = asyncio.run(_prune([_stock_trigger("WTI", "90", "below")], clients))
        assert kept == []

    def test_drops_grossly_crossed_above(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("FOO", "200", "200"))
        kept = asyncio.run(_prune([_stock_trigger("FOO", "90", "above")], clients))
        assert kept == []

    def test_keeps_near_money_already_crossed(self) -> None:
        # BTC at 69k vs "below 70k" — legitimately already met by ~1%, not gross.
        clients = _StubClients(crypto_quote=_fresh_quote("BTC/USD", "69000", "69000"))
        trigger = _crypto_trigger("BTC/USD", "70000", "below")
        assert asyncio.run(_prune([trigger], clients)) == [trigger]

    def test_keeps_not_yet_crossed(self) -> None:
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "720", "720"))
        trigger = _stock_trigger("SPY", "700", "below")
        assert asyncio.run(_prune([trigger], clients)) == [trigger]

    def test_keeps_unquotable_trigger(self) -> None:
        # Can't validate (no quote) — keep; Tier 1 simply never fires it, and with
        # no observation there's nothing to call crossed-at-arm either.
        log = MagicMock()
        clients = _StubClients(stock_quote=None)
        trigger = _stock_trigger("WTI", "90", "below")
        assert asyncio.run(_prune([trigger], clients, log=log)) == [trigger]
        assert _logged_events(log, "watcher_trigger_armed_crossed") == []

    def test_keeps_valid_prediction_ticker(self) -> None:
        clients = _StubClients(prediction_market=_prediction_market("MKT", "0.05", "0.06"))
        trigger = _prediction_trigger("MKT", "0.90", "below")
        assert asyncio.run(_prune([trigger], clients)) == [trigger]

    def test_drops_unknown_prediction_ticker(self) -> None:
        # A wrong-prefix ticker 404s on every poll, leaving Tier 1 blind.
        broker = _raising_prediction_broker(RuntimeError("Kalshi API error 404: not_found"), 404)
        clients = _StubClients(prediction_broker=broker)
        trigger = _prediction_trigger("KXSAMPLEHIKE-27JUN30", "0.40", "below")
        assert asyncio.run(_prune([trigger], clients)) == []

    def test_logs_a_level_already_crossed_at_arm(self) -> None:
        # SPY at 720 vs "above 700" — crossed before the watch starts, kept anyway.
        log = MagicMock()
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "720", "720"))
        trigger = _stock_trigger("SPY", "700", "above")
        assert asyncio.run(_prune([trigger], clients, log=log)) == [trigger]
        events = _logged_events(log, "watcher_trigger_armed_crossed")
        assert len(events) == 1
        assert events[0]["symbol"] == "SPY"
        assert events[0]["observed"] == "720.0000"
        assert events[0]["threshold"] == "700"

    def test_no_arm_crossed_log_when_level_is_ahead_of_spot(self) -> None:
        log = MagicMock()
        clients = _StubClients(stock_quote=_fresh_quote("SPY", "720", "720"))
        asyncio.run(_prune([_stock_trigger("SPY", "700", "below")], clients, log=log))
        assert _logged_events(log, "watcher_trigger_armed_crossed") == []

    def test_grossly_crossed_drop_does_not_also_log_arm_crossed(self) -> None:
        # A grossly crossed level is a bad trigger, not a stale one — it drops, and only warns.
        log = MagicMock()
        clients = _StubClients(stock_quote=_fresh_quote("WTI", "4.77", "4.78"))
        assert asyncio.run(_prune([_stock_trigger("WTI", "90", "below")], clients, log=log)) == []
        assert _logged_events(log, "watcher_trigger_armed_crossed") == []

    def test_drops_finalized_prediction_market(self) -> None:
        # A settled market (Kalshi's archive serves it now instead of a 404) never moves again.
        market = _prediction_market("KXSAMPLEGDP-25-B3.1", "0", "0")
        market.status = MarketStatus.FINALIZED
        clients = _StubClients(prediction_market=market)
        trigger = _prediction_trigger("KXSAMPLEGDP-25-B3.1", "0.40", "below")
        assert asyncio.run(_prune([trigger], clients)) == []

    def test_keeps_prediction_on_transient_error(self) -> None:
        # Non-404 (transient) error must not drop a potentially-valid watch.
        broker = _raising_prediction_broker(RuntimeError("connection reset"), None)
        clients = _StubClients(prediction_broker=broker)
        trigger = _prediction_trigger("SAMPLEHIKE-27JUN30", "0.40", "below")
        assert asyncio.run(_prune([trigger], clients)) == [trigger]


def _truth_social_client(*, account_id: str = "123", exc: Exception | None = None) -> Any:
    client = AsyncMock()
    if exc is not None:
        client.get_account_id.side_effect = exc
    else:
        client.get_account_id.return_value = account_id
    return client


async def _prune_feed(
    triggers: list[FeedPollTrigger], clients: _StubClients
) -> list[FeedPollTrigger]:
    return await prune_unavailable_feed_triggers(
        triggers, cast(TierOneClients, clients), log=MagicMock()
    )


class TestPruneUnavailableFeedTriggers:
    def test_drops_not_found_truth_social_handle(self) -> None:
        # A handle that 404s on every poll.
        client = _truth_social_client(exc=TruthSocialAccountNotFoundError("404 — not found"))
        clients = _StubClients(truth_social_client=client)
        trigger = TruthSocialFeedTrigger(acct="JDVance")
        assert asyncio.run(_prune_feed([trigger], clients)) == []

    def test_keeps_resolvable_handle(self) -> None:
        client = _truth_social_client(account_id="107780257626128497")
        clients = _StubClients(truth_social_client=client)
        trigger = TruthSocialFeedTrigger(acct="realDonaldTrump")
        assert asyncio.run(_prune_feed([trigger], clients)) == [trigger]

    def test_keeps_handle_on_transient_error(self) -> None:
        # A setup-time blip (rate limit / anti-bot) must not drop a valid watch.
        client = _truth_social_client(exc=RuntimeError("Truth Social rate limit exceeded"))
        clients = _StubClients(truth_social_client=client)
        trigger = TruthSocialFeedTrigger(acct="realDonaldTrump")
        assert asyncio.run(_prune_feed([trigger], clients)) == [trigger]

    def test_passes_alpaca_news_through_untouched(self) -> None:
        # Alpaca news has no resolvable handle — never validated, never dropped.
        client = _truth_social_client(exc=TruthSocialAccountNotFoundError("404 — not found"))
        clients = _StubClients(truth_social_client=client)
        trigger = AlpacaNewsFeedTrigger(symbols="AAPL")
        assert asyncio.run(_prune_feed([trigger], clients)) == [trigger]

    def test_drops_only_dead_handle_in_mixed_list(self) -> None:
        good = TruthSocialFeedTrigger(acct="realDonaldTrump")
        dead = TruthSocialFeedTrigger(acct="JDVance")
        news = AlpacaNewsFeedTrigger(symbols="TSLA")

        async def resolve(acct: str) -> str:
            if acct == "JDVance":
                raise TruthSocialAccountNotFoundError("404 — not found")
            return "id"

        client = AsyncMock()
        client.get_account_id.side_effect = resolve
        clients = _StubClients(truth_social_client=client)
        assert asyncio.run(_prune_feed([good, dead, news], clients)) == [good, news]


class TestStockTradeableState:
    @staticmethod
    def _clients(
        monkeypatch: Any, *, raw_open: bool, session: MarketSession | None, overnight: bool
    ) -> TierOneClients:
        # extended_hours_active follows the classified session, falling back to
        # uses_overnight_feed (the feed-selection predicate) when classification
        # fails — tests pin the wall clock explicitly rather than depending on run time.
        c = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        c.is_stock_market_open = AsyncMock(return_value=raw_open)  # type: ignore[method-assign]
        c.current_session = AsyncMock(return_value=session)  # type: ignore[method-assign]
        monkeypatch.setattr(
            "printer.agents.sleep.trigger_eval.uses_overnight_feed", lambda _now: overnight
        )
        return c

    async def test_regular_open_classifies_for_identity(self, monkeypatch: Any) -> None:
        # The clock fails open on errors, so "open" alone can't assert REGULAR —
        # the session is classified even on the open path (calendar is day-cached).
        c = self._clients(
            monkeypatch, raw_open=True, session=MarketSession.REGULAR, overnight=False
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            True, False, MarketSession.REGULAR
        )

    async def test_overnight_session_is_tradeable(self, monkeypatch: Any) -> None:
        # Overnight: tradeable, relaxed_quote_rules=True (looser staleness for the thin tape).
        c = self._clients(
            monkeypatch, raw_open=False, session=MarketSession.OVERNIGHT, overnight=True
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            True, True, MarketSession.OVERNIGHT
        )

    async def test_pre_market_gets_relaxed_rules(self, monkeypatch: Any) -> None:
        # Pre-market: tradeable AND extended_hours_active — the pre-market tape is
        # thin too, so the 30s RTH ceiling would discard ~95% of its quotes
        # (overnight=False proves the classified session wins over the wall clock).
        c = self._clients(
            monkeypatch, raw_open=False, session=MarketSession.PRE_MARKET, overnight=False
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            True, True, MarketSession.PRE_MARKET
        )

    async def test_after_hours_gets_relaxed_rules(self, monkeypatch: Any) -> None:
        # After-hours: tradeable AND extended_hours_active (earnings drop here; the
        # relaxed ceiling and conservative mid-side both apply).
        c = self._clients(
            monkeypatch, raw_open=False, session=MarketSession.AFTER_HOURS, overnight=False
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            True, True, MarketSession.AFTER_HOURS
        )

    async def test_closed_not_tradeable(self, monkeypatch: Any) -> None:
        c = self._clients(
            monkeypatch, raw_open=False, session=MarketSession.CLOSED, overnight=False
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            False, False, MarketSession.CLOSED
        )

    async def test_clock_error_overnight_keeps_loose_staleness(self, monkeypatch: Any) -> None:
        # is_stock_market_open fails open to True mid-overnight (clock error): extended_hours_active
        # still follows the feed window, so the thin tape keeps its 180s ceiling (not 30s).
        c = self._clients(monkeypatch, raw_open=True, session=None, overnight=True)
        assert await c.stock_tradeable_state() == StockSessionState(True, True, None)

    async def test_calendar_error_fails_open(self, monkeypatch: Any) -> None:
        # current_session() -> None (calendar hiccup): fail open to tradeable rather than
        # going dark; extended_hours_active follows the feed window (180s vs 30s staleness).
        c = self._clients(monkeypatch, raw_open=False, session=None, overnight=True)
        assert await c.stock_tradeable_state() == StockSessionState(True, True, None)
        c2 = self._clients(monkeypatch, raw_open=False, session=None, overnight=False)
        assert await c2.stock_tradeable_state() == StockSessionState(True, False, None)

    async def test_calendar_failure_negative_cached(self) -> None:
        # A broken calendar must not re-block every pass on the fetch's retry
        # ladder — the failure is held for _CALENDAR_FAILURE_RETRY.
        c = TierOneClients(cast(Any, MagicMock()), FeedStreamManager())
        broker = AsyncMock()
        broker.get_calendar = AsyncMock(side_effect=RuntimeError("down"))
        c._get_stock_broker = AsyncMock(return_value=broker)  # type: ignore[method-assign]
        assert await c.current_session() is None
        assert await c.current_session() is None
        broker.get_calendar.assert_awaited_once()

    async def test_clock_lie_with_working_calendar_gets_identity(self, monkeypatch: Any) -> None:
        # Clock errored open mid-overnight but the calendar classifies: session
        # identity comes through, so a regular-hours-only trigger stays scoped.
        c = self._clients(
            monkeypatch, raw_open=True, session=MarketSession.OVERNIGHT, overnight=True
        )
        assert await c.stock_tradeable_state() == StockSessionState(
            True, True, MarketSession.OVERNIGHT
        )


class TestExtendedStaleness:
    """A thin extended-session quote (stale by regular-hours limits) still fires
    when extended_hours_active is set."""

    async def test_stale_stock_quote_skipped_in_regular_hours(self) -> None:
        clients = _StubClients(stock_quote=_stale_quote("SPY", "718.00", "718.20", age_seconds=120))
        outcome = await _run([_stock_trigger("SPY", "720")], clients)
        assert outcome is None  # 120s exceeds the 30s regular-hours staleness limit

    async def test_stale_stock_quote_accepted_in_extended_hours(self) -> None:
        clients = _StubClients(stock_quote=_stale_quote("SPY", "718.00", "718.20", age_seconds=120))
        outcome = await _run([_stock_trigger("SPY", "720")], clients, relaxed_quote_rules=True)
        assert outcome is not None  # 120s within the 180s extended-session staleness limit
