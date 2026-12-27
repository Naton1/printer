"""Config and model validation tests."""

import re
from decimal import Decimal
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import SecretStr, ValidationError
from pydantic_settings import SettingsError

from printer.config import (
    PortfolioRiskLimits,
    RiskLimits,
    ScheduleConfig,
    Settings,
    bounded_only_by_account,
    secret_env_keys,
)
from printer.core.strategy import Strategy
from printer.support.types import AgentHarnessType, KalshiVenue, MarketType, TradingMode
from printer.support.utils import format_validation_error
from printer.trading.models import (
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderType,
    Position,
    StopLoss,
    TakeProfit,
    TimeInForce,
    enrich_position,
)
from tests.helpers import make_kalshi_settings, make_settings, make_strategy


class TestSettings:
    def test_defaults(self) -> None:
        s = make_settings()
        assert s.trading_mode == TradingMode.PAPER
        assert s.is_paper is True

    def test_risk_defaults(self) -> None:
        s = make_settings()
        assert s.risk.blocked_symbols == []
        assert s.risk.allowed_symbols == []

    def test_no_broker_configured_allowed(self) -> None:
        s = Settings(
            alpaca_api_key="",
            alpaca_secret_key="",
            kalshi_api_key_id="",
            kalshi_private_key="",
        )  # type: ignore[arg-type]
        assert s.has_alpaca is False
        assert s.has_kalshi is False

    def test_alpaca_only(self) -> None:
        s = make_settings()
        assert s.has_alpaca is True
        assert s.has_kalshi is False

    def test_kalshi_only(self) -> None:
        s = make_kalshi_settings()
        assert s.has_alpaca is False
        assert s.has_kalshi is True

    def test_both_brokers(self) -> None:
        s = make_settings(
            kalshi_api_key_id="k-key",
            kalshi_private_key="k-secret",
        )
        assert s.has_alpaca is True
        assert s.has_kalshi is True

    def test_live_mode(self) -> None:
        s = make_settings(trading_mode="live")
        assert s.trading_mode == TradingMode.LIVE
        assert s.is_paper is False

    def test_the_paper_venue_is_simulated_unless_the_demo_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = make_settings()
        assert settings.kalshi_venue is KalshiVenue.SIMULATED
        assert settings.kalshi_paper_balance == Decimal(100_000)

        monkeypatch.setenv("KALSHI_PAPER_VENUE", "demo")
        monkeypatch.setenv("KALSHI_PAPER_BALANCE", "2500")
        settings = make_settings()
        assert settings.kalshi_venue is KalshiVenue.DEMO
        assert settings.kalshi_paper_balance == Decimal(2500)

    @pytest.mark.parametrize("venue", ["live", "Demo"])
    def test_any_other_paper_venue_is_refused_with_the_two_to_type(self, venue: str) -> None:
        """Start and setup tell people to type this line, and paper can't name the live one."""
        with pytest.raises(ValidationError) as refused:
            make_settings(kalshi_paper_venue=venue)
        [error] = refused.value.errors()
        assert error["loc"] == ("kalshi_paper_venue",)
        assert error["msg"] == "Input should be 'demo' or 'simulated'"

    @pytest.mark.parametrize(
        ("disabled", "native"),
        [([], True), (["fetch_webpage"], True), (["research"], False), ([".*"], False)],
    )
    def test_native_web_search_goes_with_the_research_tools(
        self, disabled: list[str], native: bool
    ) -> None:
        settings = make_settings(disabled_tools=disabled)
        assert settings.native_web_search is native
        assert all(settings.web_search_for(harness) is native for harness in AgentHarnessType)

    def test_the_spend_alert_reads_its_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DAILY_API_SPEND_ALERT_USD", "25")
        assert Settings().daily_api_spend_alert_usd == Decimal("25")  # type: ignore[call-arg]


class TestScheduleConfig:
    def test_defaults(self) -> None:
        config = ScheduleConfig()
        assert config.default_interval_seconds == 900

    def test_custom(self) -> None:
        config = ScheduleConfig(default_interval_seconds=300)
        assert config.default_interval_seconds == 300

    def test_settings_schedule_default(self) -> None:
        s = make_settings()
        assert s.schedule.default_interval_seconds == 900

    def test_zero_interval_rejected(self) -> None:
        with pytest.raises(ValueError):
            ScheduleConfig(default_interval_seconds=0)

    def test_negative_interval_rejected(self) -> None:
        with pytest.raises(ValueError):
            ScheduleConfig(default_interval_seconds=-1)


class TestRiskLimits:
    def test_custom_limits(self) -> None:
        limits = RiskLimits(
            blocked_symbols=["GME"],
        )
        assert "GME" in limits.blocked_symbols

    def test_merge_applies_overrides(self) -> None:
        base = RiskLimits(blocked_symbols=["GME"], allowed_symbols=["AAPL"])
        overrides = RiskLimits(allowed_symbols=["MSFT"])
        merged = base.merge(overrides)
        assert merged.allowed_symbols == ["MSFT"]
        assert merged.blocked_symbols == ["GME"]  # preserved from base

    def test_merge_skips_defaults(self) -> None:
        base = RiskLimits(blocked_symbols=["GME"], allowed_symbols=["AAPL"])
        overrides = RiskLimits()  # all defaults
        merged = base.merge(overrides)
        assert merged.blocked_symbols == ["GME"]
        assert merged.allowed_symbols == ["AAPL"]

    def test_unknown_field_rejected(self) -> None:
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            RiskLimits(max_exposur=5000)  # type: ignore[call-arg]

    def test_block_and_allow_overlap_is_caught_across_spellings(self) -> None:
        with pytest.raises(ValidationError, match=r"both blocked and allowed lists: \['BTCUSD'\]"):
            RiskLimits(allowed_symbols=["BTC/USD"], blocked_symbols=["btcusd"])
        with pytest.raises(ValidationError, match=r"both blocked and allowed lists: \['BRKB'\]"):
            RiskLimits(allowed_symbols=["BRK-B"], blocked_symbols=["BRK.B"])

    def test_merge_numeric_override(self) -> None:
        base = RiskLimits(max_exposure=Decimal("10000"))
        overrides = RiskLimits(max_exposure=Decimal("5000"))
        merged = base.merge(overrides)
        assert merged.max_exposure == Decimal("5000")

    def test_merge_explicit_none_overrides_global(self) -> None:
        base = RiskLimits(max_positions=5)
        overrides = RiskLimits(max_positions=None)
        merged = base.merge(overrides)
        assert merged.max_positions is None

    def test_merge_revalidates_cross_field_invariant(self) -> None:
        """A merge that inverts the DTE range fails loudly, not silently."""
        base = RiskLimits(max_dte_days=30)
        overrides = RiskLimits(min_dte_days=60)
        with pytest.raises(ValidationError):
            base.merge(overrides)

    @pytest.mark.parametrize(
        "field",
        [
            "max_position_value",
            "max_order_value",
            "max_exposure",
            "max_loss",
            "max_event_exposure",
            "max_positions",
        ],
    )
    def test_negative_absolute_limit_rejected(self, field: str) -> None:
        with pytest.raises(ValidationError, match=f"{field} must be >= 0"):
            RiskLimits.model_validate({field: -1})

    def test_zero_limits_accepted(self) -> None:
        limits = RiskLimits(
            max_position_value=Decimal(0),
            max_order_value=Decimal(0),
            max_exposure=Decimal(0),
            max_loss=Decimal(0),
            max_event_exposure=Decimal(0),
            max_positions=0,
        )
        assert limits.max_exposure == Decimal(0)
        assert limits.max_positions == 0

    def test_merge_result_preserves_fields_set_for_chained_merge(self) -> None:
        # A merge result reused as the overrides of a later merge must not wipe
        # globals it never restated — model_fields_set must reflect only the
        # fields actually set, so exclude_unset stays correct down the chain.
        resolved = RiskLimits().merge(RiskLimits(allowed_symbols=["AAPL"]))
        assert resolved.model_fields_set == {"allowed_symbols"}
        effective = RiskLimits(max_positions=5).merge(resolved)
        assert effective.max_positions == 5  # global survived
        assert effective.allowed_symbols == ["AAPL"]


class TestRiskLimitsPercentage:
    """Percentage-based risk limits — validation and resolution."""

    def test_pct_field_accepted(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("80"))
        assert limits.max_exposure_pct == Decimal("80")
        assert limits.max_exposure is None

    def test_pct_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_exposure_pct must be in"):
            RiskLimits(max_exposure_pct=Decimal("0"))

    def test_pct_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_order_value_pct must be in"):
            RiskLimits(max_order_value_pct=Decimal("-5"))

    def test_pct_over_100_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_position_value_pct must be in"):
            RiskLimits(max_position_value_pct=Decimal("101"))

    def test_pct_exactly_100_accepted(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("100"))
        assert limits.max_exposure_pct == Decimal("100")

    def test_has_percentage_limits(self) -> None:
        assert not RiskLimits().has_percentage_limits()
        assert not RiskLimits(max_exposure=Decimal("10000")).has_percentage_limits()
        assert RiskLimits(max_exposure_pct=Decimal("80")).has_percentage_limits()
        assert RiskLimits(max_position_value_pct=Decimal("10")).has_percentage_limits()

    def test_resolve_pct_only(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("80"))
        resolved, _ = limits.resolve_percentages(Decimal("50000"))
        assert resolved.max_exposure == Decimal("40000")
        assert resolved.max_exposure_pct is None

    def test_resolve_multiple_fields(self) -> None:
        limits = RiskLimits(
            max_position_value_pct=Decimal("10"),
            max_order_value_pct=Decimal("5"),
            max_exposure_pct=Decimal("80"),
        )
        resolved, _ = limits.resolve_percentages(Decimal("100000"))
        assert resolved.max_position_value == Decimal("10000")
        assert resolved.max_order_value == Decimal("5000")
        assert resolved.max_exposure == Decimal("80000")
        assert not resolved.has_percentage_limits()

    def test_resolve_max_event_exposure_pct(self) -> None:
        limits = RiskLimits(max_event_exposure_pct=Decimal("25"))
        resolved, _ = limits.resolve_percentages(Decimal("60"))
        assert resolved.max_event_exposure == Decimal("15")
        assert resolved.max_event_exposure_pct is None

    def test_max_event_exposure_pct_validation(self) -> None:
        with pytest.raises(ValueError, match="max_event_exposure_pct must be in"):
            RiskLimits(max_event_exposure_pct=Decimal("150"))

    def test_resolve_both_set_takes_min(self) -> None:
        """When both absolute and pct are set, stricter (min) wins."""
        # Pct resolves to $40k, absolute is $50k → min is $40k
        limits = RiskLimits(
            max_exposure=Decimal("50000"),
            max_exposure_pct=Decimal("80"),
        )
        resolved, _ = limits.resolve_percentages(Decimal("50000"))
        assert resolved.max_exposure == Decimal("40000")

    def test_resolve_both_set_absolute_is_stricter(self) -> None:
        """When absolute is stricter than pct, absolute wins."""
        # Pct resolves to $80k, absolute is $50k → min is $50k
        limits = RiskLimits(
            max_exposure=Decimal("50000"),
            max_exposure_pct=Decimal("80"),
        )
        resolved, _ = limits.resolve_percentages(Decimal("100000"))
        assert resolved.max_exposure == Decimal("50000")

    def test_sources_name_only_the_percentages_that_set_a_figure(self) -> None:
        limits = RiskLimits(
            max_exposure=Decimal("50000"),
            max_exposure_pct=Decimal("80"),
            max_event_exposure=Decimal("500"),
            max_event_exposure_pct=Decimal("25"),
            max_loss_pct=Decimal("10"),
        )
        # At $50k: exposure 80% = $40k beats $50k; event 25% = $12.5k loses to $500.
        _, sources = limits.resolve_percentages(Decimal("50000"))
        assert sources == {"max_exposure": Decimal("80"), "max_loss": Decimal("10")}
        # A tie names the percentage: it set the figure too.
        _, sources = limits.resolve_percentages(Decimal("2000"))
        assert "max_event_exposure" in sources

    def test_resolve_noop_when_no_pct(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("10000"))
        resolved, sources = limits.resolve_percentages(Decimal("50000"))
        assert resolved is limits  # Same object, no copy
        assert sources == {}

    def test_resolve_fails_zero_portfolio(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("80"))
        with pytest.raises(ValueError, match="portfolio value"):
            limits.resolve_percentages(Decimal("0"))

    def test_resolve_fails_negative_portfolio(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("80"))
        with pytest.raises(ValueError, match="portfolio value"):
            limits.resolve_percentages(Decimal("-1000"))

    def test_merge_preserves_pct(self) -> None:
        base = RiskLimits(max_positions=5)
        overrides = RiskLimits(max_exposure_pct=Decimal("80"))
        merged = base.merge(overrides)
        assert merged.max_positions == 5
        assert merged.max_exposure_pct == Decimal("80")

    def test_merge_pct_and_absolute_coexist(self) -> None:
        """Global sets absolute, strategy sets pct — both survive merge."""
        base = RiskLimits(max_exposure=Decimal("50000"))
        overrides = RiskLimits(max_exposure_pct=Decimal("80"))
        merged = base.merge(overrides)
        assert merged.max_exposure == Decimal("50000")
        assert merged.max_exposure_pct == Decimal("80")
        # Resolution takes the min
        resolved, _ = merged.resolve_percentages(Decimal("50000"))
        assert resolved.max_exposure == Decimal("40000")


class TestRiskLimitsCapitalBackstop:
    """Auto-derived max_exposure from a strategy's capital allocation budget."""

    def test_derives_from_allocation_and_realized(self) -> None:
        limits = RiskLimits()
        resolved = limits.with_capital_backstop(Decimal("1000"), Decimal("200"))
        assert resolved.max_exposure == Decimal("1200")

    def test_no_allocation_unchanged(self) -> None:
        limits = RiskLimits()
        resolved = limits.with_capital_backstop(None, Decimal("0"))
        assert resolved is limits
        assert resolved.max_exposure is None

    def test_explicit_max_exposure_opts_out(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("500"))
        resolved = limits.with_capital_backstop(Decimal("1000"), Decimal("200"))
        assert resolved is limits
        assert resolved.max_exposure == Decimal("500")

    def test_max_exposure_pct_opts_out(self) -> None:
        limits = RiskLimits(max_exposure_pct=Decimal("80"))
        resolved = limits.with_capital_backstop(Decimal("1000"), Decimal("200"))
        assert resolved is limits
        assert resolved.max_exposure is None

    def test_negative_budget_clamps_to_zero(self) -> None:
        limits = RiskLimits()
        resolved = limits.with_capital_backstop(Decimal("1000"), Decimal("-1200"))
        assert resolved.max_exposure == Decimal("0")

    def test_positive_realized_raises_cap_above_allocation(self) -> None:
        limits = RiskLimits()
        resolved = limits.with_capital_backstop(Decimal("1000"), Decimal("350"))
        assert resolved.max_exposure == Decimal("1350")


class TestMaxLossPct:
    """max_loss_pct field and resolution via _RISK_PCT_PAIRS."""

    def test_max_loss_pct_accepted(self) -> None:
        limits = RiskLimits(max_loss_pct=Decimal("10"))
        assert limits.max_loss_pct == Decimal("10")
        assert limits.has_percentage_limits()

    def test_max_loss_pct_resolved(self) -> None:
        limits = RiskLimits(max_loss_pct=Decimal("5"))
        resolved, _ = limits.resolve_percentages(Decimal("100000"))
        assert resolved.max_loss == Decimal("5000")
        assert resolved.max_loss_pct is None

    def test_max_loss_pct_and_absolute_takes_min(self) -> None:
        limits = RiskLimits(max_loss=Decimal("3000"), max_loss_pct=Decimal("5"))
        resolved, _ = limits.resolve_percentages(Decimal("100000"))
        # pct resolves to 5000, absolute is 3000 → min is 3000
        assert resolved.max_loss == Decimal("3000")

    def test_max_loss_pct_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_loss_pct must be in"):
            RiskLimits(max_loss_pct=Decimal("0"))

    def test_max_loss_pct_over_100_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_loss_pct must be in"):
            RiskLimits(max_loss_pct=Decimal("101"))


class TestCircuitBreakerHelpers:
    """max_loss_breached() and max_drawdown_breached() helper methods."""

    def test_max_loss_breached_when_exceeded(self) -> None:
        limits = RiskLimits(max_loss=Decimal("500"))
        assert limits.max_loss_breached(Decimal("-500"))
        assert limits.max_loss_breached(Decimal("-600"))

    def test_max_loss_not_breached_within_limit(self) -> None:
        limits = RiskLimits(max_loss=Decimal("500"))
        assert not limits.max_loss_breached(Decimal("-499.99"))
        assert not limits.max_loss_breached(Decimal("0"))
        assert not limits.max_loss_breached(Decimal("100"))  # positive P&L

    def test_max_loss_not_breached_when_no_limit(self) -> None:
        limits = RiskLimits()
        assert not limits.max_loss_breached(Decimal("-10000"))

    def test_max_drawdown_breached_when_exceeded(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.20"))
        assert limits.max_drawdown_breached(Decimal("0.20"))
        assert limits.max_drawdown_breached(Decimal("0.30"))

    def test_max_drawdown_not_breached_within_limit(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.20"))
        assert not limits.max_drawdown_breached(Decimal("0.19"))
        assert not limits.max_drawdown_breached(Decimal("0"))

    def test_max_drawdown_not_breached_when_no_limit(self) -> None:
        limits = RiskLimits()
        assert not limits.max_drawdown_breached(Decimal("0.99"))


class TestMaxDrawdownValidation:
    """max_drawdown field validation (ratio 0-1)."""

    def test_valid_drawdown_accepted(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.20"))
        assert limits.max_drawdown == Decimal("0.20")

    def test_exactly_one_accepted(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("1"))
        assert limits.max_drawdown == Decimal("1")

    def test_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_drawdown must be in"):
            RiskLimits(max_drawdown=Decimal("0"))

    def test_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_drawdown must be in"):
            RiskLimits(max_drawdown=Decimal("-0.1"))

    def test_over_one_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_drawdown must be in"):
            RiskLimits(max_drawdown=Decimal("1.5"))


class TestRiskOverridesRoundTrip:
    """Verify that risk overrides propagate identically through both paths:
    1. effective_risk_limits() — used for prompt building
    2. strategy.risk → _resolve_risk() — used for MCP server enforcement
    """

    def test_explicit_none_propagates_through_session_path(self) -> None:
        from printer.config import effective_risk_limits

        global_limits = RiskLimits(max_positions=5, max_exposure=Decimal("10000"))
        strategy = Strategy(
            name="test",
            harness="claude_agent_sdk",
            model="opus",
            strategy="test strategy",
            risk=RiskLimits(max_positions=None),
        )
        # Direct merge path (prompt building)
        effective = effective_risk_limits(make_settings(risk=global_limits), strategy)
        # Session path (MCP server enforcement) — RiskLimits passed directly
        session_limits = global_limits.merge(strategy.risk or RiskLimits())
        assert effective.max_positions == session_limits.max_positions
        assert effective.max_exposure == session_limits.max_exposure


class TestBoundedOnlyByAccount:
    """A strategy is bounded only by the broker account when no allocation, size or
    loss limit, or account-wide breaker applies to it."""

    def test_no_allocation_and_no_limits_is_bounded_only_by_the_account(self) -> None:
        symbols_only = RiskLimits(allowed_symbols=["SPY"], allow_short=True)
        assert bounded_only_by_account(make_settings(), make_strategy())
        assert bounded_only_by_account(make_settings(), make_strategy(risk=symbols_only))

    @pytest.mark.parametrize("limit", ["max_event_exposure", "max_event_exposure_pct"])
    def test_a_global_prediction_limit_bounds_only_prediction_strategies(self, limit: str) -> None:
        settings = make_settings(risk=RiskLimits.model_validate({limit: Decimal("5")}))
        stocks = make_strategy(markets=[MarketType.STOCKS])
        prediction = make_strategy(markets=[MarketType.PREDICTION])
        assert bounded_only_by_account(settings, stocks)
        assert not bounded_only_by_account(settings, prediction)

    @pytest.mark.parametrize(
        ("settings_fields", "strategy_fields"),
        [
            ({}, {"capital_allocation": Decimal("1000")}),
            ({}, {"risk": RiskLimits(max_order_value=Decimal("500"))}),
            ({}, {"risk": RiskLimits(max_exposure_pct=Decimal("10"))}),
            ({}, {"risk": RiskLimits(max_positions=3)}),
            ({"risk": RiskLimits(max_loss=Decimal("200"))}, {}),
            ({"portfolio_risk": PortfolioRiskLimits(max_account_drawdown=Decimal("0.3"))}, {}),
        ],
    )
    def test_any_allocation_limit_or_breaker_bounds_it(
        self, settings_fields: dict[str, object], strategy_fields: dict[str, object]
    ) -> None:
        settings = make_settings(**settings_fields)
        assert not bounded_only_by_account(settings, make_strategy(**strategy_fields))


class TestOrderRequestValidation:
    def test_market_order_no_prices_required(self) -> None:
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        assert order.order_type == OrderType.MARKET

    def test_notional_market_buy_accepted(self) -> None:
        order = OrderRequest(symbol="BTC/USD", notional=Decimal("500"), side=OrderSide.BUY)
        assert order.qty is None
        assert order.notional == Decimal("500")

    def test_exactly_one_of_qty_or_notional(self) -> None:
        with pytest.raises(ValueError, match="exactly one of qty or notional"):
            OrderRequest(symbol="AAPL", side=OrderSide.BUY)
        with pytest.raises(ValueError, match="exactly one of qty or notional"):
            OrderRequest(
                symbol="AAPL", qty=Decimal("1"), notional=Decimal("100"), side=OrderSide.BUY
            )

    def test_stock_notional_requires_day_tif(self) -> None:
        with pytest.raises(ValueError, match="time_in_force 'day'"):
            OrderRequest(
                symbol="AAPL",
                notional=Decimal("100"),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
            )
        # Crypto notional keeps its native GTC.
        order = OrderRequest(
            symbol="BTC/USD",
            notional=Decimal("100"),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
        )
        assert order.notional == Decimal("100")

    def test_notional_rejects_sells_limits_and_options(self) -> None:
        with pytest.raises(ValueError, match="buys"):
            OrderRequest(symbol="AAPL", notional=Decimal("100"), side=OrderSide.SELL)
        with pytest.raises(ValueError, match="market order"):
            OrderRequest(
                symbol="AAPL",
                notional=Decimal("100"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("10"),
            )
        with pytest.raises(ValueError, match="stocks and crypto"):
            OrderRequest(symbol="SPY250620C00500000", notional=Decimal("100"), side=OrderSide.BUY)

    def test_limit_order_requires_limit_price(self) -> None:
        with pytest.raises(ValueError, match="limit_price is required"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
            )

    def test_stop_order_requires_stop_price(self) -> None:
        with pytest.raises(ValueError, match="stop_price is required"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
            )

    def test_stop_limit_requires_both_prices(self) -> None:
        with pytest.raises(ValueError, match="Both limit_price and stop_price"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.STOP_LIMIT,
                limit_price=Decimal("150"),
            )

    def test_trailing_stop_requires_trail_percent(self) -> None:
        with pytest.raises(ValueError, match="trail_percent is required"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.TRAILING_STOP,
            )

    @pytest.mark.parametrize(
        ("order_type", "prices"),
        [
            (OrderType.MARKET, {}),
            (OrderType.STOP, {"stop_price": Decimal("160")}),
            (OrderType.TRAILING_STOP, {"trail_percent": Decimal("2")}),
        ],
    )
    def test_limit_price_refused_where_the_type_takes_none(
        self, order_type: OrderType, prices: dict[str, Decimal]
    ) -> None:
        # A buy is valued at its limit, which this order would fill without.
        with pytest.raises(ValueError, match="limit_price applies to LIMIT and STOP_LIMIT orders"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                order_type=order_type,
                limit_price=Decimal("1"),
                **prices,
            )

    @pytest.mark.parametrize(
        ("order_type", "order_class", "extra"),
        [
            (OrderType.LIMIT, OrderClass.SIMPLE, {}),
            (OrderType.STOP_LIMIT, OrderClass.SIMPLE, {"stop_price": Decimal("151")}),
            (
                OrderType.LIMIT,
                OrderClass.OCO,
                {"stop_loss": StopLoss(stop_price=Decimal("140"))},
            ),
            (
                OrderType.LIMIT,
                OrderClass.BRACKET,
                {
                    "take_profit": TakeProfit(limit_price=Decimal("170")),
                    "stop_loss": StopLoss(stop_price=Decimal("140"), limit_price=Decimal("139")),
                },
            ),
        ],
        ids=["limit", "stop-limit", "oco", "bracket"],
    )
    def test_limit_price_kept_where_it_applies(
        self, order_type: OrderType, order_class: OrderClass, extra: dict[str, Any]
    ) -> None:
        side = OrderSide.SELL if order_class is OrderClass.OCO else OrderSide.BUY
        order = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=side,
            order_type=order_type,
            order_class=order_class,
            limit_price=Decimal("150"),
            **extra,
        )
        assert order.limit_price == Decimal("150")

    def test_a_market_bracket_keeps_its_leg_limits(self) -> None:
        order = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfit(limit_price=Decimal("170")),
            stop_loss=StopLoss(stop_price=Decimal("140"), limit_price=Decimal("139")),
        )
        assert order.take_profit is not None and order.stop_loss is not None
        assert (order.take_profit.limit_price, order.stop_loss.limit_price) == (
            Decimal("170"),
            Decimal("139"),
        )

    def test_negative_qty_rejected(self) -> None:
        with pytest.raises(ValueError, match="qty must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("-10"),
                side=OrderSide.BUY,
            )

    def test_zero_qty_rejected(self) -> None:
        with pytest.raises(ValueError, match="qty must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("0"),
                side=OrderSide.BUY,
            )

    def test_negative_limit_price_rejected(self) -> None:
        with pytest.raises(ValueError, match="limit_price must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("-50"),
            )

    def test_zero_limit_price_rejected(self) -> None:
        with pytest.raises(ValueError, match="limit_price must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("0"),
            )

    def test_negative_stop_price_rejected(self) -> None:
        with pytest.raises(ValueError, match="stop_price must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                stop_price=Decimal("-100"),
            )

    def test_negative_trail_percent_rejected(self) -> None:
        with pytest.raises(ValueError, match="trail_percent must be positive"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.TRAILING_STOP,
                trail_percent=Decimal("-5"),
            )

    def test_extended_hours_limit_day_accepted(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
            extended_hours=True,
        )
        assert req.extended_hours is True

    def test_extended_hours_requires_limit(self) -> None:
        with pytest.raises(ValueError, match="extended_hours requires a limit order"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                extended_hours=True,
            )

    def test_extended_hours_gtc_accepted(self) -> None:
        # Alpaca accepts day OR gtc limit orders for extended/overnight sessions.
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
            time_in_force=TimeInForce.GTC,
            extended_hours=True,
        )
        assert req.extended_hours is True

    def test_extended_hours_rejects_ioc_tif(self) -> None:
        with pytest.raises(
            ValueError, match="extended_hours requires time_in_force 'day' or 'gtc'"
        ):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("150"),
                time_in_force=TimeInForce.IOC,
                extended_hours=True,
            )

    def test_extended_hours_requires_simple_class(self) -> None:
        with pytest.raises(ValueError, match="extended_hours requires a simple order"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("150"),
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfit(limit_price=Decimal("160")),
                stop_loss=StopLoss(stop_price=Decimal("140")),
                extended_hours=True,
            )

    def test_extended_hours_rejects_crypto(self) -> None:
        with pytest.raises(ValueError, match="extended_hours only applies to stock orders"):
            OrderRequest(
                symbol="BTC/USD",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("50000"),
                extended_hours=True,
            )

    def test_extended_hours_rejects_options(self) -> None:
        with pytest.raises(ValueError, match="extended_hours only applies to stock orders"):
            OrderRequest(
                symbol="SPY250127C00608000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.50"),
                extended_hours=True,
            )


class TestShortPositionEnrichment:
    @staticmethod
    def _short(qty: str = "-10", entry: str = "100") -> Position:
        return Position(
            symbol="SPY",
            qty=Decimal(qty),
            side=OrderSide.SELL,
            avg_entry_price=Decimal(entry),
            cost_basis=abs(Decimal(qty)) * Decimal(entry),
            realized_pnl=Decimal("0"),
        )

    def test_short_gains_when_price_drops(self) -> None:
        pos = enrich_position(self._short(), Decimal("90"))
        assert pos.unrealized_pnl == Decimal("100")  # -10 * (90 - 100)
        assert pos.unrealized_pnl_pct == Decimal("10.00")
        assert pos.market_value == Decimal("-900")
        assert pos.exposure == Decimal("900")

    def test_short_loses_when_price_rises(self) -> None:
        pos = enrich_position(self._short(), Decimal("115"))
        assert pos.unrealized_pnl == Decimal("-150")
        assert pos.unrealized_pnl_pct == Decimal("-15.00")


class TestRoleEnvOverrides:
    """Per-role model defaults resolve from MODELS__<ROLE>__<FIELD> env vars."""

    def test_webprobe_env_override_parses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODELS__WEBPROBE__MODEL", "haiku")
        monkeypatch.setenv("MODELS__WEBPROBE__EFFORT", "low")
        s = Settings()  # type: ignore[call-arg]
        assert s.models.webprobe.model == "haiku"
        assert s.models.webprobe.effort == "low"

    def test_single_word_role_env_override_parses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODELS__WATCHER__MODEL", "sonnet")
        s = Settings()  # type: ignore[call-arg]
        assert s.models.watcher.model == "sonnet"


class TestNestedEnvVarParsing:
    """Nested env vars use a double-underscore delimiter.

    With a single-underscore delimiter, ``RISK_MAX_ORDER_VALUE`` split into
    ``risk.max.order.value`` and crashed Settings() on every documented
    ``RISK_*`` / ``PORTFOLIO_RISK_*`` var (nested field names contain
    underscores). ``__`` makes every nested field addressable. Legacy
    single-underscore spellings are silently ignored (extra="ignore" at the
    top level) — .env files were audited at migration; typos AFTER the
    delimiter still fail loudly via the nested models' extra="forbid".
    """

    def test_legacy_single_underscore_names_are_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pins the migration contract: old spellings don't crash AND don't apply.
        monkeypatch.setenv("RISK_MAX_ORDER_VALUE", "123")
        monkeypatch.setenv("MODELS_WATCHER_MODEL", "legacy")
        s = Settings()  # type: ignore[call-arg]
        assert s.risk.max_order_value is None
        assert s.models.watcher.model is None

    def test_retired_setting_in_env_file_still_loads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A deployed .env can outlive a setting's removal; boot must not fail on it.
        env_file = tmp_path / ".env"
        env_file.write_text("AUTO_CLOSE_DRIFT=false\n")
        monkeypatch.setenv("AUTO_CLOSE_DRIFT", "false")
        s = Settings(_env_file=env_file)  # type: ignore[call-arg]
        assert "auto_close_drift" not in s.model_dump()

    def test_risk_absolute_and_pct_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RISK__MAX_ORDER_VALUE", "500")
        monkeypatch.setenv("RISK__MAX_ORDER_VALUE_PCT", "35")
        monkeypatch.setenv("RISK__MAX_LOSS_PCT", "40")
        monkeypatch.setenv("RISK__ALLOW_SHORT", "true")
        s = Settings()  # type: ignore[call-arg]
        assert s.risk.max_order_value == Decimal("500")
        assert s.risk.max_order_value_pct == Decimal("35")
        assert s.risk.max_loss_pct == Decimal("40")
        assert s.risk.allow_short is True

    def test_risk_list_field_json_decodes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RISK__BLOCKED_SYMBOLS", '["TSLA", "GME"]')
        s = Settings()  # type: ignore[call-arg]
        assert s.risk.blocked_symbols == ["TSLA", "GME"]

    def test_portfolio_risk_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PORTFOLIO_RISK__MAX_ACCOUNT_DRAWDOWN", "0.25")
        monkeypatch.setenv("PORTFOLIO_RISK__MAX_SYMBOL_EXPOSURE_PCT", "10")
        s = Settings()  # type: ignore[call-arg]
        assert s.portfolio_risk.max_account_drawdown == Decimal("0.25")
        assert s.portfolio_risk.max_symbol_exposure_pct == Decimal("10")

    def test_restricted_symbols_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PORTFOLIO_RISK__RESTRICTED_SYMBOLS", '["ACME"]')
        s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s.portfolio_risk.restricted_symbols == ["ACME"]

    def test_malformed_restricted_symbols_fails_loudly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The compliance block must stop boot, never load as an empty list.
        monkeypatch.setenv("PORTFOLIO_RISK__RESTRICTED_SYMBOLS", "[ACME]")
        with pytest.raises(SettingsError, match="portfolio_risk"):
            Settings(_env_file=None)  # type: ignore[call-arg]

    def test_unknown_nested_field_fails_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RISK__MAX_ODER_VALUE", "5")  # typo
        with pytest.raises(ValidationError, match="max_oder_value"):
            Settings()  # type: ignore[call-arg]

    def test_json_form_still_works(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RISK", '{"max_loss_pct": 40}')
        s = Settings()  # type: ignore[call-arg]
        assert s.risk.max_loss_pct == Decimal("40")


class TestSecretFieldsMasked:
    def test_credential_fields_never_leak_in_repr_or_dump(self) -> None:
        s = Settings(
            printer_password="hunter2",
            truth_social_proxy_url="http://user:pass@proxy:1080",
            alert_webhook_url="https://hooks.example.com/T000/secret",
        )
        rendered = f"{s!r} {s.model_dump()}"
        for raw in ("hunter2", "user:pass", "T000/secret"):
            assert raw not in rendered

    def test_resolved_accessors_unwrap(self) -> None:
        s = Settings(
            printer_password="hunter2",
            truth_social_proxy_url="http://user:pass@proxy:1080",
        )
        assert s.has_password
        assert s.truth_social_proxy == "http://user:pass@proxy:1080"
        assert Settings().truth_social_proxy is None

    def test_the_truth_social_proxy_is_read_by_its_own_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRUTH_SOCIAL_PROXY_URL", "http://user:pass@proxy:1080")

        assert Settings().truth_social_proxy == "http://user:pass@proxy:1080"  # type: ignore[call-arg]


class TestApiToken:
    _PASSWORD = "hunter2"

    @pytest.mark.parametrize(
        "token", ["changeme", "x" * 31, " " + "x" * 40, "x" * 40 + "\n"], ids=repr
    )
    def test_a_short_or_padded_token_is_a_configuration_error(self, token: str) -> None:
        with pytest.raises(ValidationError) as exc:
            Settings(printer_api_token=token, printer_password=self._PASSWORD)
        message = format_validation_error(exc.value)
        assert "PRINTER_API_TOKEN must be a long random value" in message
        assert "printer setup" in message
        assert token.strip() not in message

    def test_a_token_without_a_password_is_a_configuration_error(self) -> None:
        with pytest.raises(ValidationError) as exc:
            Settings(printer_api_token="x" * 32)
        assert "PRINTER_API_TOKEN is set without PRINTER_PASSWORD" in format_validation_error(
            exc.value
        )

    def test_an_empty_token_is_no_token_with_or_without_a_password(self) -> None:
        assert not Settings(printer_api_token="").has_password
        assert Settings(printer_api_token="", printer_password=self._PASSWORD).has_password

    def test_a_long_token_beside_a_password_loads(self) -> None:
        token = "x" * 32
        settings = Settings(printer_api_token=token, printer_password=self._PASSWORD)
        assert settings.printer_api_token.get_secret_value() == token


class TestAlertWebhookUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.telegram.org/botSECRET-TOKEN/sendMessage",
            "https://api.telegram.org/botSECRET-TOKEN/sendMessage?chat_id=",
            "https://api.telegram.org/botSECRET-TOKEN/getMe?chat_id=42",
        ],
        ids=["no-chat", "empty-chat", "not-sendMessage"],
    )
    def test_a_telegram_url_without_a_chat_is_a_configuration_error(self, url: str) -> None:
        with pytest.raises(ValidationError) as exc:
            Settings(alert_webhook_url=url)
        message = format_validation_error(exc.value)
        assert "ALERT_WEBHOOK_URL" in message
        assert "https://api.telegram.org/bot<token>/sendMessage?chat_id=<chat id>" in message
        assert "SECRET-TOKEN" not in message

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.telegram.org/bot1:A/sendMessage?chat_id=-100123",
            "https://api.telegram.org/bot1:A/sendmessage?chat_id=42",
            "https://hooks.slack.com/services/T/B/X",
        ],
    )
    def test_good_urls_load(self, url: str) -> None:
        assert Settings(alert_webhook_url=url).alert_webhook_url == SecretStr(url)


class TestSecretEnvKeys:
    def test_covers_every_settings_credential(self) -> None:
        keys = secret_env_keys()
        assert {
            "ALPACA_API_KEY",
            "ALPACA_SECRET_KEY",
            "KALSHI_API_KEY_ID",
            "KALSHI_PRIVATE_KEY",
            "FMP_API_KEY",
            "FRED_API_KEY",
            "SEMANTIC_SCHOLAR_API_KEY",
            "REDDIT_CLIENT_ID",
            "REDDIT_CLIENT_SECRET",
            "PRINTER_PASSWORD",
            "PRINTER_API_TOKEN",
            "ALERT_WEBHOOK_URL",
            "TRUTH_SOCIAL_PROXY_URL",
        } <= keys

    def test_secret_named_fields_must_be_secretstr(self) -> None:
        """Drift tripwire: a credential added as plain str would leak into agent
        subprocess envs — the denylist derives from SecretStr typing alone."""
        suspicious = re.compile(r"key|secret|token|password|webhook|auth|proxy", re.IGNORECASE)
        offenders = []
        for name, field in Settings.model_fields.items():
            if not suspicious.search(name):
                continue
            annotation = field.annotation
            if annotation is SecretStr or SecretStr in get_args(annotation):
                continue
            offenders.append(name)
        assert offenders == [], f"credential-looking Settings fields must be SecretStr: {offenders}"

    def test_nested_secretstr_fields_are_collected(self) -> None:
        """A SecretStr on a nested settings model resolves to its
        env_nested_delimiter-joined env name — the documented "type it
        SecretStr and it's stripped" contract holds at any depth."""
        from pydantic import BaseModel

        from printer.config import _collect_secret_field_env_names

        class Inner(BaseModel):
            api_key: SecretStr | None = None
            plain: str = ""

        class Outer(BaseModel):
            token: SecretStr | None = None
            models: Inner = Inner()

        keys: set[str] = set()
        _collect_secret_field_env_names(Outer, "", keys)
        assert keys == {"TOKEN", "MODELS__API_KEY"}
