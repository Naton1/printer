"""Tests for the unified agent prompt builder."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from printer.config import RiskLimits
from printer.prompts.builder import (
    BookRisk,
    LiveCycleState,
    format_order_journal,
    held_restricted_symbols,
)
from printer.prompts.system_rules import SystemRulesParams, build_system_rules
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.types import MarketType
from printer.support.utils import format_duration
from printer.tracking.models import OrderLog
from printer.trading.models import MarketClock, OrderSide, Position, StrategyAccount
from tests.helpers import NOTES_BUDGET, cycle_prompt, make_arrival


class TestBuildSystemRules:
    def test_includes_strategy_mandate(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips in large-cap tech stocks",
                risk_limits=RiskLimits(),
            )
        )
        assert "Buy dips in large-cap tech stocks" in rules
        assert "Your Strategy Mandate" in rules

    @pytest.mark.parametrize("confined", [True, False])
    def test_states_the_private_tmpdir_only_when_confined(self, confined: bool) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(),
                unrestricted=True,
                confined=confined,
            )
        )
        line = TMP_GUIDANCE
        assert (line in rules) is confined
        # The line joins the workspace bullet; the scripting bullet keeps its own line.
        assert "\n- **Scripting**" in rules

    def test_includes_risk_limits(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(
                    allowed_symbols=["AAPL", "MSFT"],
                    blocked_symbols=["GME"],
                ),
            )
        )
        assert "AAPL" in rules
        assert "MSFT" in rules
        assert "GME" in rules
        assert "Allowed symbols" in rules
        assert "Blocked symbols" in rules

    def test_default_risk_limits_show_none_and_any(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="test", risk_limits=RiskLimits()
            )
        )
        assert "Blocked symbols: none" in rules
        assert "Allowed symbols: any" in rules
        # No restricted list passed → no restricted line.
        assert "Restricted symbols" not in rules

    def test_restricted_symbols_line(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(),
                restricted_symbols=["ACME"],
            )
        )
        assert "Restricted symbols (never tradable" in rules
        assert "ACME" in rules

    def test_shorting_policy_stated_both_ways_for_stocks(self) -> None:
        # The negative case is stated too, so a sell-to-open rejection reads
        # as strategy policy rather than a platform limitation.
        disabled = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="test", risk_limits=RiskLimits()
            )
        )
        assert "Short selling: not enabled" in disabled
        enabled = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(allow_short=True),
            )
        )
        assert "Short selling enabled" in enabled
        assert "not enabled" not in enabled

    def test_no_shorting_line_off_stock_markets(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.PREDICTION}),
            )
        )
        assert "Short selling" not in rules

    def test_event_cap_and_dte_render_only_when_set(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(max_event_exposure=Decimal("1677.78")),
                pct_sources={"max_event_exposure": Decimal("25")},
            )
        )
        assert (
            "- Max exposure per event (all its markets combined): $1,677 (25% of equity)\n"
        ) in rules
        unset = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="test", risk_limits=RiskLimits()
            )
        )
        assert "per event" not in unset
        assert "DTE" not in unset

    def test_dollar_limits_round_down(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(
                    max_order_value=Decimal("87.50"),
                    max_position_value=Decimal("8.51"),
                    max_exposure=Decimal("1677.78"),
                    max_event_exposure=Decimal("2522.99"),
                    max_loss=Decimal("99.999"),
                ),
            )
        )
        for line in (
            "- Max order value: $87",
            "- Max position value: $8",
            "- Max total exposure: $1,677",
            "- Max exposure per event (all its markets combined): $2,522",
            "- Max session loss: $99",
        ):
            assert f"\n{line}\n" in rules

    @pytest.mark.parametrize(
        ("min_dte", "max_dte", "line"),
        [
            (7, 60, "- Option DTE range: 7 to 60 days"),
            (0, 1, "- Option DTE range: 0 to 1 day"),
            (None, 1, "- Option DTE: at most 1 day"),
            (None, 45, "- Option DTE: at most 45 days"),
            (7, None, "- Option DTE: at least 7 days"),
            (1, None, "- Option DTE: at least 1 day"),
        ],
    )
    def test_dte_window_reads_in_plain_english(
        self, min_dte: int | None, max_dte: int | None, line: str
    ) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="test",
                risk_limits=RiskLimits(min_dte_days=min_dte, max_dte_days=max_dte),
            )
        )
        assert f"\n{line}\n" in rules


class TestHeldRestrictedWarning:
    def _position(self, symbol: str) -> Position:
        return Position(
            symbol=symbol,
            qty=Decimal("6"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("270"),
            cost_basis=Decimal("1620"),
            realized_pnl=Decimal("0"),
        )

    def test_helper_matches_plain_and_option_positions(self) -> None:
        positions = [self._position("ACME260117C00300000"), self._position("TSLA")]
        assert held_restricted_symbols(positions, ["ACME"]) == ["ACME"]
        assert held_restricted_symbols(positions, []) == []

    def test_held_restricted_symbols_lists_the_entry_as_written(self) -> None:
        positions = [self._position("BTC/USD")]
        assert held_restricted_symbols(positions, ["BTCUSD"]) == ["BTCUSD"]
        assert held_restricted_symbols(positions, ["BTC/USD"]) == ["BTC/USD"]
        option = [self._position("BRKB270115C00500000")]
        assert held_restricted_symbols(option, ["BRK-B"]) == ["BRK-B"]

    def test_warning_rendered_when_holding_restricted(self) -> None:
        result = cycle_prompt(
            live=LiveCycleState(
                market_clock=_make_clock(),
                account=_make_account(),
                positions=[self._position("ACME")],
            ),
            risk=BookRisk(risk_limits=RiskLimits(), held_restricted=["ACME"]),
        )
        assert "You hold restricted symbol(s) ACME" in result

    def test_no_warning_when_not_holding(self) -> None:
        result = cycle_prompt(
            live=LiveCycleState(
                market_clock=_make_clock(),
                account=_make_account(),
                positions=[self._position("TSLA")],
            ),
            risk=BookRisk(risk_limits=RiskLimits(), held_restricted=[]),
        )
        assert "restricted symbol(s)" not in result

    def test_includes_workflow_rules(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="test", risk_limits=RiskLimits()
            )
        )
        assert "structured output" in rules
        assert "accepted anytime" in rules
        assert "wait_seconds" in rules


class TestFormatOrderJournal:
    def _make_order(
        self,
        symbol: str = "AAPL",
        side: str = "buy",
        qty: str = "10",
        order_type: str = "limit",
        limit_price: str | None = "150.00",
        stop_price: str | None = None,
        trail_percent: str | None = None,
        filled_qty: str | None = None,
        filled_avg_price: str | None = None,
        status: str = "new",
        minutes_ago: int = 5,
    ) -> OrderLog:
        return OrderLog(
            order_id=f"t-{symbol}-{side}",
            cycle_id="c1",
            created_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
            symbol=symbol,
            side=side,
            qty=Decimal(qty),
            order_type=order_type,
            limit_price=Decimal(limit_price) if limit_price else None,
            stop_price=Decimal(stop_price) if stop_price else None,
            trail_percent=Decimal(trail_percent) if trail_percent else None,
            filled_qty=Decimal(filled_qty or "0"),
            filled_avg_price=Decimal(filled_avg_price) if filled_avg_price else None,
            status=status,
        )

    def test_empty_orders(self) -> None:
        assert format_order_journal([]) == "No orders this session."

    def test_single_order(self) -> None:
        result = format_order_journal([self._make_order()])
        assert "BUY" in result
        assert "AAPL" in result
        assert "limit @$150.00" in result

    def test_most_recent_first(self) -> None:
        orders = [
            self._make_order(symbol="OLD", minutes_ago=60),
            self._make_order(symbol="NEW", minutes_ago=1),
        ]
        result = format_order_journal(orders)
        lines = result.strip().split("\n")
        assert "NEW" in lines[0]
        assert "OLD" in lines[1]

    def test_limit_respected(self) -> None:
        orders = [self._make_order(symbol=f"S{i}", minutes_ago=i) for i in range(10)]
        result = format_order_journal(orders, limit=3)
        lines = result.strip().split("\n")
        # 3 order lines + 1 overflow indicator
        assert len(lines) == 4
        assert "showing 3 most recent of 10" in lines[-1]

    def test_fill_price_shown(self) -> None:
        order = self._make_order(filled_avg_price="151.00")
        result = format_order_journal([order])
        assert "fill@$151.00" in result

    def test_stop_price_shown(self) -> None:
        order = self._make_order(
            order_type="stop", limit_price=None, stop_price="145.00", status="submitted"
        )
        result = format_order_journal([order])
        assert "stop=$145.00" in result

    def test_trail_percent_shown(self) -> None:
        order = self._make_order(order_type="trailing_stop", limit_price=None, trail_percent="2.5")
        result = format_order_journal([order])
        assert "trail=2.5%" in result

    def test_partial_fill_progress_shown(self) -> None:
        order = self._make_order(qty="10", filled_qty="4", status="partially_filled")
        result = format_order_journal([order])
        assert "filled 4/10" in result


class TestFormatDuration:
    def test_seconds(self) -> None:
        assert format_duration(45, suffix=" ago") == "45s ago"

    def test_minutes(self) -> None:
        assert format_duration(900, suffix=" ago") == "15m ago"

    def test_hours_and_minutes(self) -> None:
        assert format_duration(5400, suffix=" ago") == "1h 30m ago"

    def test_boundary_under_two_minutes(self) -> None:
        assert format_duration(119, suffix=" ago") == "119s ago"

    def test_boundary_at_two_minutes(self) -> None:
        assert format_duration(120, suffix=" ago") == "2m ago"

    def test_boundary_at_one_hour(self) -> None:
        assert format_duration(3600, suffix=" ago") == "1h 0m ago"

    def test_no_suffix(self) -> None:
        assert format_duration(300) == "5m"

    def test_custom_suffix(self) -> None:
        assert format_duration(3600, suffix=" remaining") == "1h 0m remaining"

    def test_days(self) -> None:
        assert format_duration(86400 * 5, suffix=" ago") == "5d 0h ago"

    def test_weeks_and_days(self) -> None:
        assert format_duration(86400 * 33, suffix=" ago") == "4w 5d ago"

    def test_exact_weeks(self) -> None:
        assert format_duration(86400 * 14, suffix=" ago") == "2w ago"

    def test_one_week(self) -> None:
        assert format_duration(86400 * 7, suffix=" ago") == "1w ago"


def _make_clock() -> MarketClock:
    return MarketClock(
        timestamp=datetime.now(UTC),
        is_open=True,
        next_open=datetime.now(UTC),
        next_close=datetime.now(UTC),
    )


def _make_account() -> StrategyAccount:
    return StrategyAccount(
        strategy_name="test",
        buying_power=Decimal("100000"),
        invested=Decimal("50000"),
        realized_pnl=Decimal("0"),
        unrealized_pnl=Decimal("0"),
        total_pnl=Decimal("0"),
        position_count=0,
    )


class TestBuildCyclePromptResume:
    def test_resume_section_rendered(self) -> None:
        result = cycle_prompt(
            live=LiveCycleState(market_clock=_make_clock(), account=_make_account()),
            arrival=make_arrival(resume_pause_seconds=3600),
        )
        assert "Session Resumed" in result
        assert "1h 0m" in result
        assert "Re-assess positions" in result

    def test_no_resume_section_when_not_resuming(self) -> None:
        result = cycle_prompt(
            live=LiveCycleState(market_clock=_make_clock(), account=_make_account())
        )
        assert "Session Resumed" not in result

    def test_resume_section_appears_first(self) -> None:
        result = cycle_prompt(
            live=LiveCycleState(market_clock=_make_clock(), account=_make_account()),
            arrival=make_arrival(
                resume_pause_seconds=600,
                cycle_number=5,
                session_started_at=datetime.now(UTC),
            ),
        )
        resume_pos = result.index("Session Resumed")
        clock_pos = result.index("Market Clock")
        assert resume_pos < clock_pos
