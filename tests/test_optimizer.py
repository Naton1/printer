"""Tests for the watcher optimizer — extraction + failure modes."""

from __future__ import annotations

import json
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from printer.agents.sleep.numeric_triggers import (
    AlpacaNewsFeedTrigger,
    KalshiResolutionFeedTrigger,
    OptimizedWatcher,
    OrderFillTrigger,
    PriceTrigger,
    TruthSocialFeedTrigger,
)
from printer.agents.sleep.optimizer import optimize_watcher
from printer.agents.sleep.watcher_spec import WatcherSpec
from printer.harnesses.base import AgentResult
from printer.mcp.run_context import RunContextRegistry
from printer.support.types import MarketType
from printer.tracking.store import TrackingStore
from tests.helpers import make_settings


@pytest.fixture
def spec() -> WatcherSpec:
    return WatcherSpec(
        prompt="Wake me if SPY drops below $720 or Iran deal news breaks",
        symbols=["SPY"],
        baseline="SPY at 735, no Iran news.",
    )


async def _invoke(
    harness: AsyncMock, store: TrackingStore, watcher: WatcherSpec
) -> tuple[OptimizedWatcher | None, str | None]:
    return await optimize_watcher(
        watcher=watcher,
        optimizer_harness=harness,
        store=store,
        settings=make_settings(),
        session_id="test-session",
        cycle_id="test-cycle",
        run_context_registry=RunContextRegistry(),
        mcp_http_url="http://127.0.0.1:0/mcp",
    )


async def _invoke_ok(
    harness: AsyncMock, store: TrackingStore, watcher: WatcherSpec
) -> tuple[OptimizedWatcher, str | None]:
    """_invoke for success paths — asserts the run produced a plan."""
    plan, run_id = await _invoke(harness, store, watcher)
    assert plan is not None
    return plan, run_id


class TestOptimizeWatcher:
    async def test_extracts_triggers(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        plan = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market="stocks",
                    symbol="SPY",
                    price_side="mid",
                    direction="below",
                    threshold=Decimal("720"),
                ),
            ]
        )
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)

        result, run_id = await _invoke_ok(mock_harness, tracking_store, spec)

        assert len(result.price_triggers) == 1
        assert result.price_triggers[0].symbol == "SPY"
        assert result.price_triggers[0].threshold == Decimal("720")
        assert run_id is not None

    async def test_empty_triggers_returned_when_optimizer_returns_empty(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=0, structured_output=OptimizedWatcher(price_triggers=[])
        )
        result, run_id = await _invoke_ok(mock_harness, tracking_store, spec)
        assert result.price_triggers == []
        assert run_id is not None

    async def test_harness_error_returns_none_plan(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """ConnectionError (in EXPECTED_AGENT_ERRORS) → None plan, so the caller
        can tell a failed extraction from a legitimately-empty one."""
        mock_harness.run.side_effect = ConnectionError("optimizer unreachable")
        result, run_id = await _invoke(mock_harness, tracking_store, spec)
        assert result is None
        # run_id is set because the agent_run row was created before the failure.
        assert run_id is not None

    async def test_malformed_structured_output_returns_none_plan(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=None)
        result, _ = await _invoke(mock_harness, tracking_store, spec)
        assert result is None

    async def test_extracts_order_fill_trigger(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        plan = OptimizedWatcher(order_fill_triggers=[OrderFillTrigger(symbol="AAPL")])
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)
        result, run_id = await _invoke_ok(mock_harness, tracking_store, spec)
        assert result.price_triggers == []
        assert len(result.order_fill_triggers) == 1
        assert result.order_fill_triggers[0].symbol == "AAPL"
        assert run_id is not None

    async def test_extracts_feed_poll_trigger(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """The optimizer routes 'monitor Truth Social' prompts into feed_poll_triggers."""
        plan = OptimizedWatcher(feed_poll_triggers=[TruthSocialFeedTrigger(acct="realDonaldTrump")])
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)
        result, run_id = await _invoke_ok(mock_harness, tracking_store, spec)
        assert result.price_triggers == []
        assert result.order_fill_triggers == []
        assert len(result.feed_poll_triggers) == 1
        ft = result.feed_poll_triggers[0]
        assert isinstance(ft, TruthSocialFeedTrigger)
        assert ft.acct == "realDonaldTrump"
        assert run_id is not None

    async def test_price_trigger_extraction_unaffected_by_new_bucket(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """Regression guard: adding feed_poll_triggers can't pollute price extraction.

        A price-only plan must still round-trip with feed_poll_triggers empty —
        validates that the new bucket is additive, not coupled.
        """
        plan = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market="stocks",
                    symbol="SPY",
                    price_side="mid",
                    direction="below",
                    threshold=Decimal("720"),
                )
            ]
        )
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)
        result, _ = await _invoke_ok(mock_harness, tracking_store, spec)
        assert len(result.price_triggers) == 1
        assert result.price_triggers[0].symbol == "SPY"
        assert result.order_fill_triggers == []
        assert result.feed_poll_triggers == []

    async def test_extracts_all_three_buckets(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """A single watcher prompt can produce triggers in all three buckets simultaneously."""
        plan = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market="stocks",
                    symbol="SPY",
                    price_side="mid",
                    direction="below",
                    threshold=Decimal("720"),
                )
            ],
            order_fill_triggers=[OrderFillTrigger(symbol="AAPL")],
            feed_poll_triggers=[TruthSocialFeedTrigger(acct="realDonaldTrump")],
        )
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)
        result, _ = await _invoke_ok(mock_harness, tracking_store, spec)
        assert len(result.price_triggers) == 1
        assert len(result.order_fill_triggers) == 1
        assert len(result.feed_poll_triggers) == 1

    async def test_sdk_harness_registers_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """The SDK routes structured output through submit_output (needs_output_model),
        so even the no-tool optimizer registers a scoped MCP session for it. submit_output
        is visible to the SDK, so the 1-tool session doesn't abort."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        plan = OptimizedWatcher()
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)

        await optimize_watcher(
            watcher=spec,
            optimizer_harness=mock_harness,
            store=tracking_store,
            settings=make_settings(),
            session_id="test-session",
            cycle_id="test-cycle",
            run_context_registry=RunContextRegistry(),
            mcp_http_url="http://127.0.0.1:0/mcp",
        )
        mock_harness.run.assert_awaited_once()
        call_kwargs = mock_harness.run.await_args.kwargs
        assert not call_kwargs["mcp_config"].is_empty

    async def test_native_channel_harness_skips_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """Codex keeps its native --output-schema channel, so the no-tool optimizer skips
        the MCP session — registering submit_output (hidden for codex) would leave an empty
        allowlist and abort with a misleading 'trading server failed' error."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CODEX
        plan = OptimizedWatcher()
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)

        registry = RunContextRegistry()
        await optimize_watcher(
            watcher=spec,
            optimizer_harness=mock_harness,
            store=tracking_store,
            settings=make_settings(),
            session_id="test-session",
            cycle_id="test-cycle",
            run_context_registry=registry,
            mcp_http_url="http://127.0.0.1:0/mcp",
        )
        assert len(registry) == 0
        call_kwargs = mock_harness.run.await_args.kwargs
        assert call_kwargs["mcp_config"].is_empty

    async def test_submit_output_harness_still_registers_mcp_session(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, spec: WatcherSpec
    ) -> None:
        """An SDK optimizer keeps its scoped MCP run context — submit_output is the
        channel it actually uses to deliver structured output."""
        from printer.support.types import AgentHarnessType

        mock_harness.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        plan = OptimizedWatcher()
        mock_harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=plan)

        await optimize_watcher(
            watcher=spec,
            optimizer_harness=mock_harness,
            store=tracking_store,
            settings=make_settings(),
            session_id="test-session",
            cycle_id="test-cycle",
            run_context_registry=RunContextRegistry(),
            mcp_http_url="http://127.0.0.1:0/mcp",
        )
        mock_harness.run.assert_awaited_once()
        call_kwargs = mock_harness.run.await_args.kwargs
        # MCP config is populated (trading server entry) on the submit_output path.
        assert not call_kwargs["mcp_config"].is_empty


class TestPriceTriggerValidators:
    def test_prediction_requires_contract_side(self) -> None:
        with pytest.raises(ValueError, match="Prediction markets require contract_side"):
            PriceTrigger(
                market="prediction",
                symbol="KXFOO",
                price_side="mid",
                direction="above",
                threshold=Decimal("0.30"),
            )

    def test_stocks_rejects_contract_side(self) -> None:
        with pytest.raises(ValueError, match="contract_side is only valid for market='prediction'"):
            PriceTrigger(
                market="stocks",
                symbol="SPY",
                contract_side="yes",
                price_side="mid",
                direction="below",
                threshold=Decimal("720"),
            )

    def test_regular_hours_only_rejected_off_stocks(self) -> None:
        with pytest.raises(
            ValueError, match="regular_hours_only is only valid for market='stocks'"
        ):
            PriceTrigger(
                market="crypto",
                symbol="BTC/USD",
                price_side="mid",
                direction="below",
                threshold=Decimal("72000"),
                regular_hours_only=True,
            )

    def test_prediction_threshold_must_be_0_to_1(self) -> None:
        with pytest.raises(ValueError, match="Prediction markets threshold must be in"):
            PriceTrigger(
                market="prediction",
                symbol="KXFOO",
                contract_side="yes",
                price_side="mid",
                direction="above",
                threshold=Decimal("5"),
            )

    def test_lowercase_normalization(self) -> None:
        """Uppercase enum values from the model are lowercased."""
        t = PriceTrigger(
            market="STOCKS",  # type: ignore[arg-type]
            symbol="SPY",
            price_side="MID",  # type: ignore[arg-type]
            direction="BELOW",  # type: ignore[arg-type]
            threshold=Decimal("720"),
        )
        assert t.market == MarketType.STOCKS
        assert t.price_side == "mid"
        assert t.direction == "below"

    def test_prediction_with_valid_shape(self) -> None:
        t = PriceTrigger(
            market="prediction",
            symbol="KXFOO",
            contract_side="yes",
            price_side="bid",
            direction="above",
            threshold=Decimal("0.30"),
        )
        assert t.contract_side == "yes"
        assert t.threshold == Decimal("0.30")


class TestOptimizedWatcher:
    def test_empty_triggers_valid(self) -> None:
        plan = OptimizedWatcher()
        assert plan.price_triggers == []

    def test_max_20_triggers(self) -> None:
        triggers = [
            PriceTrigger(
                market="stocks",
                symbol=f"SYM{i}",
                price_side="mid",
                direction="below",
                threshold=Decimal("100"),
            )
            for i in range(21)
        ]
        with pytest.raises(ValueError):
            OptimizedWatcher(price_triggers=triggers)

    def test_model_dump_json_round_trips_both_buckets(self) -> None:
        plan = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market="stocks",
                    symbol="SPY",
                    price_side="mid",
                    direction="below",
                    threshold=Decimal("720"),
                )
            ],
            order_fill_triggers=[OrderFillTrigger(symbol="BTC/USD")],
        )
        payload = json.loads(plan.model_dump_json())
        assert payload["price_triggers"][0]["symbol"] == "SPY"
        assert payload["price_triggers"][0]["threshold"] == "720"
        assert payload["order_fill_triggers"][0]["symbol"] == "BTC/USD"

    def test_model_dump_json_empty(self) -> None:
        assert json.loads(OptimizedWatcher().model_dump_json()) == {
            "price_triggers": [],
            "order_fill_triggers": [],
            "order_terminal_triggers": [],
            "feed_poll_triggers": [],
            "residual_conditions": [],
        }

    def test_model_dump_json_round_trips_feed_poll_triggers(self) -> None:
        plan = OptimizedWatcher(feed_poll_triggers=[TruthSocialFeedTrigger(acct="realDonaldTrump")])
        payload = json.loads(plan.model_dump_json())
        assert payload["feed_poll_triggers"][0]["feed"] == "truth_social"
        assert payload["feed_poll_triggers"][0]["acct"] == "realDonaldTrump"

    def test_max_5_feed_poll_triggers(self) -> None:
        triggers = [TruthSocialFeedTrigger(acct=f"user{i}") for i in range(6)]
        with pytest.raises(ValueError):
            OptimizedWatcher(feed_poll_triggers=triggers)


class TestFeedPollTriggerVariants:
    def test_truth_social_default_acct(self) -> None:
        t = TruthSocialFeedTrigger()
        assert t.acct == "realDonaldTrump"

    def test_truth_social_frozen(self) -> None:
        t = TruthSocialFeedTrigger(acct="x")
        with pytest.raises(ValueError):
            t.acct = "y"  # type: ignore[misc]

    def test_alpaca_news_with_symbols(self) -> None:
        t = AlpacaNewsFeedTrigger(symbols="AAPL,TSLA")
        assert t.symbols == "AAPL,TSLA"
        assert t.feed.value == "alpaca_news"


class TestTriggerDescribe:
    """describe() renders each trigger as an agent-readable watch phrase."""

    def test_stock_price_trigger(self) -> None:
        t = PriceTrigger(
            market=MarketType.STOCKS,
            symbol="AAPL",
            price_side="mid",
            direction="below",
            threshold=Decimal("210"),
        )
        assert t.describe() == "AAPL mid below 210"

    def test_stock_price_trigger_regular_hours(self) -> None:
        t = PriceTrigger(
            market=MarketType.STOCKS,
            symbol="SHY",
            price_side="mid",
            direction="below",
            threshold=Decimal("81.8"),
            regular_hours_only=True,
        )
        assert t.describe() == "SHY mid below 81.8 (regular hours)"

    def test_prediction_price_trigger_names_the_side(self) -> None:
        t = PriceTrigger(
            market=MarketType.PREDICTION,
            symbol="KXFED-25DEC-T3.75",
            contract_side="yes",
            price_side="mid",
            direction="above",
            threshold=Decimal("0.30"),
        )
        assert t.describe() == "KXFED-25DEC-T3.75 YES mid above 0.30"

    def test_price_side_is_visible(self) -> None:
        """The quote side the fast path actually reads must reach the agent — a
        prompt asking for a last trade gets a quote side, and the two diverge on
        thin books."""
        t = PriceTrigger(
            market=MarketType.PREDICTION,
            symbol="KXSAMPLE-27MAR05-T350",
            contract_side="yes",
            price_side="bid",
            direction="below",
            threshold=Decimal("0.35"),
        )
        assert t.describe() == "KXSAMPLE-27MAR05-T350 YES bid below 0.35"

    def test_order_fill_trigger(self) -> None:
        assert OrderFillTrigger().describe() == "any order fill"
        assert OrderFillTrigger(symbol="SPY").describe() == "SPY order fills"

    def test_truth_social_trigger(self) -> None:
        assert TruthSocialFeedTrigger(acct="JDVance").describe() == "new @JDVance posts"

    def test_alpaca_news_trigger_scoped_and_firehose(self) -> None:
        assert AlpacaNewsFeedTrigger(symbols="AAPL,TSLA").describe() == "news on AAPL,TSLA"
        firehose = AlpacaNewsFeedTrigger(relevance_query="Fed emergency rate action")
        assert firehose.describe() == "market news matching 'Fed emergency rate action'"

    def test_long_relevance_query_is_clipped(self) -> None:
        t = TruthSocialFeedTrigger(acct="x", relevance_query="tariff " * 40)
        desc = t.describe()
        assert desc.startswith("new @x posts matching '")
        assert len(desc) < 120

    def test_kalshi_resolution_trigger(self) -> None:
        t = KalshiResolutionFeedTrigger(tickers="KXFED-25DEC-T3.75")
        assert t.describe() == "resolution of KXFED-25DEC-T3.75"
