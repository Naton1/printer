"""Tests for dashboard route helper functions (_formatting.py and _data.py)."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import pytest

from printer.config import RiskLimits
from printer.core.risk import RiskUtilization
from printer.dashboard.formatters import fmt_duration_ms, status_class
from printer.dashboard.routes._data import _parse_pct_sources, _parse_risk_limits
from printer.dashboard.routes._formatting import (
    _utilization_row,
    build_risk_limits_table,
    build_risk_utilization,
    closed_position_to_row,
    enrich_for_catalog,
    format_fill_rows,
    format_open_order_rows,
    format_order_rows,
    format_round_trip_rows,
    format_settlement_rows,
    format_subagent_usage_rows,
    format_tool_call_rows,
    format_tool_catalog_rows,
    format_watcher_checks,
    position_to_row,
    watcher_check_result,
)
from printer.dashboard.routes._ops import (
    build_ops_finding_rows,
    finding_summary,
    next_ops_run_label,
    ops_finding_severity_class,
)
from printer.dashboard.routes._watchers import (
    prepare_session_watcher_data,
    watcher_duration,
)
from printer.support.types import AgentRole
from printer.tracking.metrics import RoundTrip
from printer.tracking.models import (
    AgentRunStatus,
    CycleStatus,
    DreamScreenStatus,
    FillEvent,
    OperatorOutcome,
    OpsFindingRow,
    OpsRunRow,
    OrderLog,
    PositionRow,
    SessionStatus,
    SettlementRecord,
    ToolCallRecord,
    WatcherCheckRow,
    WatcherCheckStatus,
    WatcherRowFull,
    WatcherStatus,
)
from printer.trading.models import OrderSide, OrderStatus, Position, enrich_position
from printer.trading.prediction import ContractOrderStatus


def _make_position(
    symbol: str = "AAPL",
    qty: Decimal = Decimal("10"),
    avg_entry: Decimal = Decimal("150"),
    cost_basis: Decimal | None = None,
) -> Position:
    """Helper to build a Position with sensible defaults."""
    side = OrderSide.BUY if qty >= 0 else OrderSide.SELL
    cb = cost_basis if cost_basis is not None else abs(qty) * avg_entry
    return Position(
        symbol=symbol,
        qty=qty,
        side=side,
        avg_entry_price=avg_entry,
        cost_basis=cb,
        realized_pnl=Decimal("0"),
    )


def _make_watcher_row(**overrides: Any) -> WatcherRowFull:
    """Helper to build a WatcherRowFull with sensible defaults."""
    row: WatcherRowFull = {
        "id": "w1",
        "session_id": "s1",
        "cycle_id": "c1",
        "prompt": "watch",
        "symbols": ["SPY"],
        "poll_seconds": 60,
        "status": WatcherStatus.ACTIVE,
        "created_at": "2026-01-01T00:00:00+00:00",
        "baseline": "{}",
        "triggered_at": None,
        "trigger_details": None,
        "expired_at": None,
        "triggers_json": "[]",
        "optimizer_run_id": None,
    }
    return row | overrides  # type: ignore[return-value,operator]


def _make_round_trip(
    symbol: str = "AAPL",
    qty: Decimal = Decimal("10"),
    entry_price: Decimal = Decimal("100"),
    exit_price: Decimal = Decimal("110"),
    pnl: Decimal | None = None,
    closed_at: datetime | None = None,
    direction: str = "long",
) -> RoundTrip:
    """Helper to build a RoundTrip with sensible defaults."""
    return RoundTrip(
        symbol=symbol,
        qty=qty,
        entry_price=entry_price,
        exit_price=exit_price,
        pnl=pnl if pnl is not None else (exit_price - entry_price) * qty,
        closed_at=closed_at or datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
        entry_order_id="entry",
        exit_order_id="exit",
        direction=direction,
    )


# ── Position.exposure ───────────────────────────────────────────────────────


class TestPositionExposure:
    def test_priced_long_uses_market_value(self):
        pos = _make_position(qty=Decimal("10"), avg_entry=Decimal("150"))
        pos = pos.model_copy(update={"market_value": Decimal("1700")})
        assert pos.exposure == Decimal("1700")

    def test_priced_short_uses_absolute_market_value(self):
        pos = _make_position(qty=Decimal("-5"), avg_entry=Decimal("150"))
        pos = pos.model_copy(update={"market_value": Decimal("-800")})
        assert pos.exposure == Decimal("800")

    def test_unpriced_falls_back_to_cost_basis(self):
        pos = _make_position(qty=Decimal("10"), avg_entry=Decimal("150"))
        assert pos.market_value is None
        assert pos.exposure == Decimal("1500")


class TestPositionToRow:
    @pytest.mark.parametrize(
        ("qty", "price", "shown"), [("10", "110", "+10.00%"), ("-10", "110", "-10.00%")]
    )
    def test_unrealized_percent_shown_once_scaled(self, qty: str, price: str, shown: str):
        """unrealized_pnl_pct is already a percent; the row shows it, not 100x it."""
        pos = enrich_position(
            _make_position(qty=Decimal(qty), avg_entry=Decimal("100")), Decimal(price)
        )
        assert position_to_row(pos)["pnl_pct"]["value"] == shown


@pytest.mark.parametrize(
    ("symbol", "price", "shown"),
    [
        ("PEPE/USD", "0.00000397694", "$0.000003977"),
        ("DOGE/USD", "0.0509304", "$0.05093"),
        ("BTC/USD", "64250.5", "$64,250.50"),
        ("KXEXAMPLE-26-A:yes", "0.001", "$0.001"),
        ("KXEXAMPLE-26-A:no", "0.999", "$0.999"),
        ("KXEXAMPLE-26-A:yes", "0.4", "$0.40"),
        ("SNDL", "0.4523", "$0.45"),
    ],
)
def test_a_low_price_keeps_its_digits_in_every_row(symbol: str, price: str, shown: str) -> None:
    paid = Decimal(price)
    order = OrderLog(
        order_id="o", symbol=symbol, side=OrderSide.BUY, qty=Decimal("10"), order_type="limit",
        filled_qty=Decimal("5"), filled_avg_price=paid, limit_price=paid, stop_price=paid,
    )  # fmt: skip
    fill = FillEvent(
        id="f", session_id="s", order_id="o", symbol=symbol, side=OrderSide.BUY,
        fill_qty=Decimal("5"), fill_price=paid, total_filled_qty=Decimal("5"),
        total_qty=Decimal("10"), order_type="limit", limit_price=paid,
    )  # fmt: skip
    closed: PositionRow = {
        "session_id": "s", "symbol": symbol, "qty": Decimal("0"), "avg_entry_price": paid,
        "realized_pnl": Decimal("0"), "updated_at": "", "opened_at": None,
    }  # fmt: skip
    settlement = SettlementRecord(
        id="x", session_id="s", symbol=symbol, qty=Decimal("5"), avg_entry_price=paid,
        settlement_price=paid, pnl=Decimal("0"), settled_at=datetime(2026, 1, 15, tzinfo=UTC),
    )  # fmt: skip
    held = enrich_position(_make_position(symbol, avg_entry=paid), paid)
    [in_cycle] = format_order_rows([order], include_limit=True)
    [working] = format_open_order_rows([order])
    [filled] = format_fill_rows([fill])
    [trade] = format_round_trip_rows([_make_round_trip(symbol, entry_price=paid, exit_price=paid)])
    [settled] = format_settlement_rows([settlement])

    prices = [position_to_row(held)[k] for k in ("current_price", "avg_entry")]
    prices.append(closed_position_to_row(closed)["avg_entry"])
    prices += [in_cycle[k] for k in ("fill", "limit", "stop")]
    prices += [working[k] for k in ("fill_price", "limit", "stop")]
    prices += [filled[k] for k in ("fill_price", "limit")]
    prices += [trade[k] for k in ("entry", "exit")]
    prices += [settled[k] for k in ("avg_entry", "settlement_price")]
    assert set(prices) == {shown}


# ── _utilization_row ────────────────────────────────────────────────────────


class TestUtilizationRow:
    def test_with_limit_low_utilization(self):
        row = _utilization_row(
            "Test", str, utilization=RiskUtilization("test", "money", Decimal("30"), Decimal("100"))
        )
        assert row["has_limit"] is True
        assert row["color_class"] == "positive"
        assert row["pct"] == 30.0

    def test_with_limit_warning_utilization(self):
        row = _utilization_row(
            "Test", str, utilization=RiskUtilization("test", "money", Decimal("75"), Decimal("100"))
        )
        assert row["color_class"] == "warning"

    def test_with_limit_high_utilization(self):
        row = _utilization_row(
            "Test", str, utilization=RiskUtilization("test", "money", Decimal("95"), Decimal("100"))
        )
        assert row["color_class"] == "negative"

    def test_pct_capped_at_100(self):
        row = _utilization_row(
            "Test",
            str,
            utilization=RiskUtilization("test", "money", Decimal("150"), Decimal("100")),
        )
        assert row["pct"] == 100.0

    def test_zero_limit(self):
        row = _utilization_row(
            "Test", str, utilization=RiskUtilization("test", "money", Decimal("50"), Decimal("0"))
        )
        assert row["has_limit"] is True
        assert row["pct"] == 0.0

    def test_no_limit(self):
        row = _utilization_row(
            "Test", str, utilization=RiskUtilization("test", "money", Decimal("50"), None)
        )
        assert row["has_limit"] is False
        assert row["limit"] == "No limit"
        assert row["color_class"] == "dim"

    def test_int_limit(self):
        row = _utilization_row(
            "Count", str, utilization=RiskUtilization("test", "money", Decimal("3"), Decimal("5"))
        )
        assert row["has_limit"] is True
        assert row["pct"] == 60.0


# ── build_risk_utilization ──────────────────────────────────────────────────


class TestBuildRiskUtilization:
    def test_with_positions_and_limits(self):
        limits = RiskLimits(
            max_loss=Decimal("1000"),
            max_exposure=Decimal("50000"),
            max_positions=5,
            max_position_value=Decimal("20000"),
            max_drawdown=Decimal("0.20"),
        )
        positions = [
            _make_position("AAPL", Decimal("10"), Decimal("150")),  # cost_basis=1500
            _make_position("GOOG", Decimal("5"), Decimal("200")),  # cost_basis=1000
        ]
        rows = build_risk_utilization(limits, positions, Decimal("-300"))
        assert len(rows) == 5

        # Realized Loss row: abs(-300)=300 vs 1000
        loss_row = rows[0]
        assert loss_row["label"] == "Realized Loss"
        assert loss_row["has_limit"] is True

        # Exposure at cost: 1500+1000=2500 vs 50000
        exposure_row = rows[1]
        assert exposure_row["label"] == "Exposure at Cost"

        # Position Count row: 2 vs 5
        count_row = rows[2]
        assert count_row["label"] == "Position Count"

        # Largest Position row: max(1500, 1000)=1500 vs 20000
        largest_row = rows[3]
        assert largest_row["label"] == "Largest Position"

        # Drawdown row
        drawdown_row = rows[4]
        assert drawdown_row["label"] == "Current Drawdown"

    def test_no_positions(self):
        limits = RiskLimits(max_exposure=Decimal("10000"), max_positions=5)
        rows = build_risk_utilization(limits, [], Decimal("0"))
        assert len(rows) == 5

        # Exposure should be 0
        exposure_row = rows[1]
        assert "$0.00" in exposure_row["current"]

        # Position count should be 0
        count_row = rows[2]
        assert count_row["current"] == "0"

    def test_none_limits(self):
        limits = RiskLimits()  # All limits None
        positions = [_make_position()]
        rows = build_risk_utilization(limits, positions, Decimal("0"))
        # max_loss, max_exposure, max_positions, max_position_value all None
        for row in rows[:4]:
            assert row["has_limit"] is False

    def test_positive_pnl_yields_zero_loss(self):
        limits = RiskLimits(max_loss=Decimal("500"))
        rows = build_risk_utilization(limits, [], Decimal("200"))
        loss_row = rows[0]
        assert "$0.00" in loss_row["current"]

    def test_drawdown_passed_through(self):
        limits = RiskLimits(max_drawdown=Decimal("0.10"))
        rows = build_risk_utilization(limits, [], Decimal("0"), current_drawdown=Decimal("0.08"))
        drawdown_row = rows[4]
        assert drawdown_row["has_limit"] is True
        assert drawdown_row["pct"] == 80.0


# ── build_risk_limits_table ─────────────────────────────────────────────────


class TestBuildRiskLimitsTable:
    def _labels(self, rows: list[dict[str, str]]) -> list[str]:
        return [r["label"] for r in rows]

    def _value(self, rows: list[dict[str, str]], label: str) -> str:
        return next(r["value"] for r in rows if r["label"] == label)

    def test_baseline_stocks_only(self):
        """Stock-only strategy: prediction/option rows omitted."""
        limits = RiskLimits(max_exposure=Decimal("15000"), max_positions=5)
        rows = build_risk_limits_table(limits)
        labels = self._labels(rows)
        # No DTE / event / series rows
        assert "Max Event Exposure" not in labels
        assert "DTE Range" not in labels
        assert "Blocked Series" not in labels
        assert "Allowed Series" not in labels
        # Symbol rows always present
        assert "Blocked Symbols" in labels
        assert "Allowed Symbols" in labels

    def test_restricted_symbols_row(self):
        rows = build_risk_limits_table(RiskLimits(), restricted_symbols=["ACME"])
        assert self._value(rows, "Restricted Symbols").startswith("ACME")

    def test_no_restricted_row_when_unset(self):
        assert "Restricted Symbols" not in self._labels(build_risk_limits_table(RiskLimits()))

    def test_prediction_market_rows(self):
        limits = RiskLimits(
            max_event_exposure=Decimal("500"),
            allowed_series=["KXPRES", "KXSEN"],
            blocked_series=["KXNOPE"],
        )
        rows = build_risk_limits_table(limits)
        labels = self._labels(rows)
        assert "Max Event Exposure" in labels
        assert self._value(rows, "Max Event Exposure") == "$500.00"
        assert "Allowed Series" in labels
        assert self._value(rows, "Allowed Series") == "KXPRES, KXSEN"
        assert "Blocked Series" in labels
        assert self._value(rows, "Blocked Series") == "KXNOPE"

    def test_dte_range_only_min_set(self):
        limits = RiskLimits(min_dte_days=7)
        rows = build_risk_limits_table(limits)
        assert self._value(rows, "DTE Range") == "7 to Any days"

    def test_dte_range_only_max_set(self):
        limits = RiskLimits(max_dte_days=45)
        rows = build_risk_limits_table(limits)
        assert self._value(rows, "DTE Range") == "Any to 45 days"

    def test_dte_range_both_set(self):
        limits = RiskLimits(min_dte_days=7, max_dte_days=45)
        rows = build_risk_limits_table(limits)
        assert self._value(rows, "DTE Range") == "7 to 45 days"

    def test_pct_annotation_appended(self):
        """A limit resolved from a percentage gets a (N% of capital) suffix."""
        limits = RiskLimits(max_exposure=Decimal("15000"), max_position_value=Decimal("3000"))
        pct_sources = {"max_exposure": Decimal("50"), "max_position_value": Decimal("10")}
        rows = build_risk_limits_table(limits, pct_sources)
        assert self._value(rows, "Max Exposure") == "$15,000.00 (50% of capital)"
        assert self._value(rows, "Max Position Value") == "$3,000.00 (10% of capital)"

    def test_pct_annotation_skipped_for_literal_limits(self):
        """Limits not in pct_sources render as plain absolute values."""
        limits = RiskLimits(max_exposure=Decimal("15000"), max_loss=Decimal("500"))
        rows = build_risk_limits_table(limits, {"max_exposure": Decimal("50")})
        assert self._value(rows, "Max Exposure") == "$15,000.00 (50% of capital)"
        assert self._value(rows, "Max Loss") == "$500.00"

    def test_pct_annotation_handles_decimal_pct(self):
        limits = RiskLimits(max_exposure=Decimal("12345"))
        rows = build_risk_limits_table(limits, {"max_exposure": Decimal("12.5")})
        assert self._value(rows, "Max Exposure") == "$12,345.00 (12.5% of capital)"

    def test_event_exposure_pct_annotation(self):
        limits = RiskLimits(max_event_exposure=Decimal("750"))
        rows = build_risk_limits_table(limits, {"max_event_exposure": Decimal("5")})
        assert self._value(rows, "Max Event Exposure") == "$750.00 (5% of capital)"

    def test_empty_pct_sources_is_noop(self):
        limits = RiskLimits(max_exposure=Decimal("15000"))
        plain = build_risk_limits_table(limits)
        with_empty = build_risk_limits_table(limits, {})
        assert plain == with_empty

    def test_all_limits_none_renders_no_limit(self):
        rows = build_risk_limits_table(RiskLimits())
        for label in ("Max Exposure", "Max Position Value", "Max Order Value", "Max Loss"):
            assert self._value(rows, label) == "No limit"


# ── format_round_trip_rows ──────────────────────────────────────────────────


class TestFormatRoundTripRows:
    def test_normal_round_trip(self):
        rt = _make_round_trip(
            symbol="AAPL",
            qty=Decimal("10"),
            entry_price=Decimal("100"),
            exit_price=Decimal("110"),
        )
        rows = format_round_trip_rows([rt])
        assert len(rows) == 1
        row = rows[0]
        assert row["symbol"] == "AAPL"
        assert row["qty"] == "10"
        assert row["entry"] == "$100.00"
        assert row["exit"] == "$110.00"
        # P&L should be positive: (110-100)*10 = 100
        assert row["pnl"]["css_class"] == "positive"
        assert "+$100.00" in row["pnl"]["value"]

    def test_sorted_newest_first(self):
        rt1 = _make_round_trip(
            symbol="AAPL",
            closed_at=datetime(2026, 1, 10, 12, 0, tzinfo=UTC),
        )
        rt2 = _make_round_trip(
            symbol="GOOG",
            closed_at=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
        )
        rows = format_round_trip_rows([rt1, rt2])
        assert rows[0]["symbol"] == "GOOG"
        assert rows[1]["symbol"] == "AAPL"

    def test_zero_cost_basis(self):
        """When entry_price * qty == 0, pnl_pct should not raise."""
        rt = _make_round_trip(
            qty=Decimal("0.0001"),
            entry_price=Decimal("0"),
            exit_price=Decimal("0"),
            pnl=Decimal("0"),
        )
        rows = format_round_trip_rows([rt])
        assert len(rows) == 1
        # Should show 0% (neutral, no sign) without division error
        assert rows[0]["pnl_pct"]["value"] == "0.00%"

    def test_winning_credit_spread_shows_its_credit_and_a_positive_percent(self):
        rt = _make_round_trip(
            symbol="SPY spread (2 legs)",
            qty=Decimal("1"),
            entry_price=Decimal("-120"),
            exit_price=Decimal("-80"),
            pnl=Decimal("40"),
            direction="spread",
        )
        [row] = format_round_trip_rows([rt])
        assert (row["entry"], row["exit"]) == ("-$120.00", "-$80.00")
        assert row["pnl_pct"]["css_class"] == "positive"
        assert row["pnl_pct"]["value"].startswith("+")

    def test_losing_round_trip(self):
        rt = _make_round_trip(
            entry_price=Decimal("100"),
            exit_price=Decimal("90"),
            pnl=Decimal("-100"),
        )
        rows = format_round_trip_rows([rt])
        assert rows[0]["pnl"]["css_class"] == "negative"

    def test_empty_list(self):
        assert format_round_trip_rows([]) == []

    def test_direction_shown_for_equity_and_options(self):
        """Stocks and options can be held short — the direction badge is meaningful."""
        equity = _make_round_trip(symbol="AAPL", direction="short")
        option = _make_round_trip(symbol="SPY250117C00600000", direction="short")
        rows = format_round_trip_rows([equity, option])
        for row in rows:
            assert row["direction"] == "short"
            assert row["direction_class"] == "dir-short"

    def test_direction_hidden_for_crypto_and_prediction(self):
        """Crypto/prediction can't be held short — no direction badge (avoids a false 'short')."""
        crypto = _make_round_trip(symbol="BTC/USD", direction="short")
        pred = _make_round_trip(symbol="KXTEST:yes", direction="short")
        rows = format_round_trip_rows([crypto, pred])
        for row in rows:
            assert row["direction"] == ""
            assert row["direction_class"] == ""


# ── _parse_risk_limits ──────────────────────────────────────────────────────


class TestParseRiskLimits:
    def test_valid_dict(self):
        config = {
            "risk_limits": {
                "max_loss": "500",
                "max_exposure": "10000",
                "max_positions": 3,
            }
        }
        limits = _parse_risk_limits(config)
        assert limits.max_loss == Decimal("500")
        assert limits.max_exposure == Decimal("10000")
        assert limits.max_positions == 3

    def test_none_risk_limits(self):
        config: dict[str, object] = {"risk_limits": None}
        limits = _parse_risk_limits(config)
        assert limits == RiskLimits()

    def test_missing_key(self):
        limits = _parse_risk_limits({})
        assert limits == RiskLimits()

    def test_backstopped_zero_exposure_round_trips(self):
        """A loss past the allocation clamps the backstop to 0, which the risk tab
        re-reads from the cycle's stored limits."""
        limits = RiskLimits().with_capital_backstop(Decimal("1000"), Decimal("-1200"))
        restored = _parse_risk_limits({"risk_limits": limits.model_dump(mode="json")})
        assert restored.max_exposure == Decimal(0)

    def test_empty_string(self):
        config: dict[str, object] = {"risk_limits": ""}
        limits = _parse_risk_limits(config)
        assert limits == RiskLimits()

    def test_empty_dict(self):
        config: dict[str, object] = {"risk_limits": {}}
        limits = _parse_risk_limits(config)
        assert limits == RiskLimits()

    def test_partial_fields(self):
        config: dict[str, object] = {"risk_limits": {"max_positions": 10}}
        limits = _parse_risk_limits(config)
        assert limits.max_positions == 10
        assert limits.max_loss is None


class TestParsePctSources:
    def test_missing_key_returns_empty(self):
        assert _parse_pct_sources({}) == {}

    def test_non_dict_returns_empty(self):
        assert _parse_pct_sources({"risk_limits_pct_sources": "nope"}) == {}
        assert _parse_pct_sources({"risk_limits_pct_sources": None}) == {}

    def test_parses_string_values(self):
        sources = _parse_pct_sources(
            {"risk_limits_pct_sources": {"max_exposure": "50", "max_loss": "10.5"}}
        )
        assert sources == {"max_exposure": Decimal("50"), "max_loss": Decimal("10.5")}

    def test_skips_invalid_values(self):
        sources = _parse_pct_sources(
            {"risk_limits_pct_sources": {"max_exposure": "50", "junk": "not-a-decimal"}}
        )
        assert sources == {"max_exposure": Decimal("50")}


# ── enrich_for_catalog ──────────────────────────────────────────────────────


class TestEnrichForCatalog:
    async def test_reads_the_shape_list_all_tools_emits(self):
        """``list_all_tools`` dumps mcp wire names (``inputSchema``); the
        catalog reader must agree with it, not with a hand-written fixture."""
        from fastmcp import FastMCP

        from printer.dashboard.routes._data import list_all_tools

        mcp = FastMCP("catalog-shape")

        @mcp.tool(tags={"core"})
        def get_quote(symbol: str) -> str:
            """Get a quote."""
            return symbol

        raw = await list_all_tools(mcp)
        [tool] = enrich_for_catalog(raw)
        assert tool["tags"] == ["core"]
        assert [p["name"] for p in tool["params"]] == ["symbol"]
        assert tool["params"][0]["required"] is True

    def test_basic_enrichment(self):
        raw = [
            {
                "name": "get_quote",
                "description": "Get a quote",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "symbol": {
                            "type": "string",
                            "description": "Ticker symbol",
                        }
                    },
                    "required": ["symbol"],
                },
            }
        ]
        tools = enrich_for_catalog(raw)
        assert len(tools) == 1
        tool = tools[0]
        assert tool["name"] == "get_quote"
        assert len(tool["params"]) == 1
        param = tool["params"][0]
        assert param["name"] == "symbol"
        assert param["type"] == "string"
        assert param["required"] is True
        assert param["description"] == "Ticker symbol"

    def test_ctx_param_excluded(self):
        raw = [
            {
                "name": "tool",
                "inputSchema": {
                    "properties": {
                        "ctx": {"type": "object"},
                        "symbol": {"type": "string"},
                    },
                    "required": ["ctx", "symbol"],
                },
            }
        ]
        tools = enrich_for_catalog(raw)
        params = tools[0]["params"]
        assert len(params) == 1
        assert params[0]["name"] == "symbol"

    def test_anyof_type(self):
        raw = [
            {
                "name": "tool",
                "inputSchema": {
                    "properties": {
                        "value": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "integer"},
                                {"type": "null"},
                            ]
                        }
                    },
                },
            }
        ]
        tools = enrich_for_catalog(raw)
        param = tools[0]["params"][0]
        assert param["type"] == "string | integer | null"

    def test_empty_schema(self):
        raw = [{"name": "noop", "inputSchema": {}}]
        tools = enrich_for_catalog(raw)
        assert tools[0]["params"] == []
        assert tools[0]["schema"] == {}

    def test_missing_input_schema(self):
        raw = [{"name": "noop"}]
        tools = enrich_for_catalog(raw)
        assert tools[0]["params"] == []

    def test_default_value_preserved(self):
        raw = [
            {
                "name": "tool",
                "inputSchema": {
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Max results",
                        }
                    },
                    "required": [],
                },
            }
        ]
        tools = enrich_for_catalog(raw)
        param = tools[0]["params"][0]
        assert param["default"] == 10
        assert param["required"] is False

    def test_empty_list(self):
        assert enrich_for_catalog([]) == []

    def test_original_fields_preserved(self):
        raw = [
            {
                "name": "tool",
                "description": "A tool",
                "tags": ["trade"],
                "inputSchema": {"properties": {}},
            }
        ]
        tools = enrich_for_catalog(raw)
        assert tools[0]["description"] == "A tool"
        assert tools[0]["tags"] == ["trade"]


# ── status_class ──────────────────────────────────────────────────────────


_STATUS_ENUMS = (
    SessionStatus,
    CycleStatus,
    AgentRunStatus,
    OrderStatus,
    ContractOrderStatus,
    WatcherStatus,
    WatcherCheckStatus,
    OperatorOutcome,
    DreamScreenStatus,
)
# Tool-call, dream-screen and local order words that aren't enum members.
_OTHER_STATUS_WORDS = ("refused", "benign", "denied", "submitted")


class TestStatusClass:
    """One map colors every status word: red only when something broke."""

    def test_every_status_takes_its_intended_color(self):
        """Every status word is colored on purpose (a new enum member raises until it
        is), and every class but dim holds exactly the words below."""
        words = [m.value for enum in _STATUS_ENUMS for m in enum] + list(_OTHER_STATUS_WORDS)
        by_class: dict[str, set[str]] = {}
        for word in words:
            by_class.setdefault(status_class(word), set()).add(word)
        # Everything else is an expected ending or a quiet state.
        by_class.pop("dim")
        assert by_class == {
            "negative": {"failed", "error", "rejected"},
            "positive": {"triggered", "approved", "resolved"},
            "": {"completed", "filled", "partially_filled", "executed"},
            "warning": {"rate_limited", "suspended"},
            "status-stopping": {"stopping"},
            "status-degraded": {"degraded"},
            "status-running": {"running", "active"},
            "status-sleeping": {"sleeping"},
            "status-stopped": {"stopped"},
        }

    def test_broker_case_is_ignored(self):
        assert status_class("REJECTED") == "negative"

    def test_unknown_word_raises(self):
        with pytest.raises(ValueError, match="No color for status"):
            status_class("something_else")


# ── dream_duration ────────────────────────────────────────────────────────


class TestDreamDuration:
    def test_none_duration_ms(self):
        assert fmt_duration_ms(None) == "\u2014"

    def test_valid_duration_ms(self):
        assert fmt_duration_ms(45000) == "45s"


# ── ops_run_duration ──────────────────────────────────────────────────────


class TestOpsRunDuration:
    def test_none_duration_ms(self):
        run: OpsRunRow = {
            "id": "r1",
            "status": AgentRunStatus.RUNNING,
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": None,
            "duration_ms": None,
            "assessment": None,
            "error": None,
            "prompt": None,
            "created_at": "2026-01-01T00:00:00Z",
        }
        assert fmt_duration_ms(run.get("duration_ms")) == "\u2014"

    def test_valid_duration_ms(self):
        run: OpsRunRow = {
            "id": "r1",
            "status": AgentRunStatus.COMPLETED,
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": "2026-01-01T00:02:00Z",
            "duration_ms": 120000,
            "assessment": "All good",
            "error": None,
            "prompt": "check",
            "created_at": "2026-01-01T00:00:00Z",
        }
        result = fmt_duration_ms(run.get("duration_ms"))
        assert result != "\u2014"
        assert "2m" in result


# ── ops_finding_severity_class ────────────────────────────────────────────


class TestOpsFindingSeverityClass:
    def test_critical(self):
        assert ops_finding_severity_class("critical") == "negative"

    def test_warning(self):
        assert ops_finding_severity_class("warning") == "status-stopping"

    @pytest.mark.parametrize("severity", ["info", "something"])
    def test_unknown_severity_raises(self, severity: str):
        with pytest.raises(ValueError, match="Unknown ops finding severity"):
            ops_finding_severity_class(severity)


# ── finding_summary ───────────────────────────────────────────────────────


class TestFindingSummary:
    def test_first_sentence_when_it_fits(self):
        text = "Six stopped sessions still hold open positions. Session e447 alone carries 8."
        assert finding_summary(text) == "Six stopped sessions still hold open positions."

    def test_decimal_point_does_not_end_a_sentence(self):
        text = (
            "Equity moved from $5,256.76 to $5,396.76 between 07-24 and 08-03. More follows here."
        )
        assert finding_summary(text) == (
            "Equity moved from $5,256.76 to $5,396.76 between 07-24 and 08-03."
        )

    def test_long_first_sentence_is_cut_with_ellipsis(self):
        text = "word " * 60
        out = finding_summary(text)
        assert len(out) <= 160
        assert out.endswith("\u2026")

    def test_short_text_without_terminator_is_kept_whole(self):
        assert finding_summary("  no  terminator\nhere ") == "no terminator here"


# ── build_ops_finding_rows ────────────────────────────────────────────────


class TestBuildOpsFindingRows:
    def test_single_finding(self):
        finding: OpsFindingRow = {
            "id": "f1",
            "ops_run_id": "r1",
            "severity": "critical",
            "category": "risk",
            "session_id": "s1",
            "strategy_name": "test",
            "finding": "Something is wrong",
            "recommendation": "Fix it",
            "evidence": "Cycle xyz failed",
            "created_at": "2026-01-01T00:00:00Z",
            "outcome": None,
            "outcome_note": None,
            "outcome_at": None,
        }
        rows = build_ops_finding_rows([finding])
        assert len(rows) == 1
        assert rows[0]["severity_class"] == "negative"
        assert rows[0]["summary"] == "Something is wrong"
        # Original fields preserved
        assert rows[0]["severity"] == "critical"
        assert rows[0]["finding"] == "Something is wrong"

    def test_multiple_severities(self):
        findings: list[OpsFindingRow] = [
            {
                "id": "f1",
                "ops_run_id": "r1",
                "severity": "critical",
                "category": "risk",
                "session_id": None,
                "strategy_name": None,
                "finding": "Critical issue",
                "recommendation": None,
                "evidence": None,
                "created_at": "2026-01-01T00:00:00Z",
                "outcome": None,
                "outcome_note": None,
                "outcome_at": None,
            },
            {
                "id": "f2",
                "ops_run_id": "r1",
                "severity": "warning",
                "category": "perf",
                "session_id": None,
                "strategy_name": None,
                "finding": "Slow",
                "recommendation": None,
                "evidence": None,
                "created_at": "2026-01-01T00:00:00Z",
                "outcome": None,
                "outcome_note": None,
                "outcome_at": None,
            },
        ]
        rows = build_ops_finding_rows(findings)
        assert rows[0]["severity_class"] == "negative"
        assert rows[1]["severity_class"] == "status-stopping"

    def test_empty_list(self):
        assert build_ops_finding_rows([]) == []


# ── next_ops_run_label ───────────────────────────────────────────────────


class TestNextOpsRunLabel:
    @staticmethod
    def _attempt(hours_ago: float, status: AgentRunStatus) -> tuple[str, AgentRunStatus]:
        return (datetime.now(UTC) - timedelta(hours=hours_ago)).isoformat(), status

    def test_no_prior_run(self):
        label, degraded = next_ops_run_label([], 8.0, enabled=True, reviewable=True, signed_in=True)
        assert label == "Next run in ~8h"
        assert degraded is False

    def test_upcoming(self):
        label, degraded = next_ops_run_label(
            [self._attempt(1, AgentRunStatus.COMPLETED)],
            8.0,
            enabled=True,
            reviewable=True,
            signed_in=True,
        )
        assert label.startswith("Next run in ")
        assert degraded is False

    def test_just_ran(self):
        label, degraded = next_ops_run_label(
            [self._attempt(0, AgentRunStatus.COMPLETED)],
            8.0,
            enabled=True,
            reviewable=True,
            signed_in=True,
        )
        assert label.startswith("Next run in ")
        assert degraded is False

    def test_stale_completion_shows_the_floor_not_overdue(self):
        """A long outage used to render a permanent red "overdue" — it's a real wait now."""
        label, degraded = next_ops_run_label(
            [self._attempt(10, AgentRunStatus.COMPLETED)],
            8.0,
            enabled=True,
            reviewable=True,
            signed_in=True,
        )
        assert label.startswith("Next run in ")
        assert degraded is False

    def test_review_in_progress_is_not_degraded(self):
        """A live review used to render red "Retry in Xm" the whole time it ran."""
        attempts = [
            self._attempt(0.05, AgentRunStatus.RUNNING),
            self._attempt(8, AgentRunStatus.COMPLETED),
        ]
        label, degraded = next_ops_run_label(
            attempts, 8.0, enabled=True, reviewable=True, signed_in=True
        )
        assert label.startswith("Next run in ")
        assert degraded is False

    def test_aborted_run_shows_the_retry(self):
        attempts = [
            self._attempt(0.1, AgentRunStatus.CANCELLED),
            self._attempt(10, AgentRunStatus.COMPLETED),
        ]
        label, degraded = next_ops_run_label(
            attempts, 8.0, enabled=True, reviewable=True, signed_in=True
        )
        assert label.startswith("Retry in ")
        assert degraded is True

    def test_idle_shows_no_run_even_with_a_retry_due(self):
        """The loop skips while no session is live, so no countdown applies."""
        attempts = [self._attempt(0.1, AgentRunStatus.CANCELLED)]
        assert next_ops_run_label(
            attempts, 8.0, enabled=True, reviewable=False, signed_in=True
        ) == (
            "Idle: no active sessions",
            False,
        )

    def test_no_model_sign_in_runs_nothing(self):
        """With nothing signed in, neither the schedule nor Run Now has a model to run on."""
        attempts = [self._attempt(0.1, AgentRunStatus.CANCELLED)]
        for enabled in (True, False):
            assert next_ops_run_label(
                attempts, 8.0, enabled=enabled, reviewable=True, signed_in=False
            ) == ("Idle: no model sign-in", False)

    def test_disabled_monitor_runs_on_demand_only(self):
        """With scheduled reviews off there's no countdown, even with sessions live."""
        attempts = [self._attempt(10, AgentRunStatus.COMPLETED)]
        assert next_ops_run_label(
            attempts, 8.0, enabled=False, reviewable=True, signed_in=True
        ) == (
            "Scheduled reviews off — run on demand",
            False,
        )


# ── watcher_duration ──────────────────────────────────────────────────────


class TestWatcherDuration:
    def test_triggered_watcher(self):
        w: WatcherRowFull = {
            "id": "w1",
            "session_id": "s1",
            "cycle_id": "c1",
            "prompt": "watch AAPL",
            "symbols": ["AAPL"],
            "poll_seconds": 60,
            "status": WatcherStatus.TRIGGERED,
            "created_at": "2026-01-01T00:00:00+00:00",
            "baseline": "{}",
            "triggered_at": "2026-01-01T00:05:00+00:00",
            "trigger_details": "Price dropped",
            "expired_at": None,
            "triggers_json": "[]",
            "optimizer_run_id": None,
        }
        result = watcher_duration(w)
        assert "5m" in result

    def test_expired_watcher(self):
        w: WatcherRowFull = {
            "id": "w1",
            "session_id": "s1",
            "cycle_id": "c1",
            "prompt": "watch AAPL",
            "symbols": ["AAPL"],
            "poll_seconds": 60,
            "status": WatcherStatus.EXPIRED,
            "created_at": "2026-01-01T00:00:00+00:00",
            "baseline": "{}",
            "triggered_at": None,
            "trigger_details": None,
            "expired_at": "2026-01-01T01:00:00+00:00",
            "triggers_json": "[]",
            "optimizer_run_id": None,
        }
        result = watcher_duration(w)
        assert "1h" in result

    def test_status_without_timestamps_returns_dash(self):
        """Expired watcher with no expired_at returns dash."""
        w: WatcherRowFull = {
            "id": "w1",
            "session_id": "s1",
            "cycle_id": "c1",
            "prompt": "watch",
            "symbols": [],
            "poll_seconds": 60,
            "status": WatcherStatus.EXPIRED,
            "created_at": "2026-01-01T00:00:00+00:00",
            "baseline": "{}",
            "triggered_at": None,
            "trigger_details": None,
            "expired_at": None,
            "triggers_json": "[]",
            "optimizer_run_id": None,
        }
        assert watcher_duration(w) == "\u2014"


# ── prepare_session_watcher_data ──────────────────────────────────────────


class TestPrepareSessionWatcherData:
    async def test_no_active_watcher(self):
        store = AsyncMock()
        result = await prepare_session_watcher_data(store, [])
        assert result == {"latest_watcher": None}

    @pytest.mark.parametrize(
        ("status", "error", "expected_error", "error_count"),
        [
            ("ok", None, "", 0),
            # A failed check must not be passed off as a market observation.
            ("error", "rate_limit", "rate_limit", 1),
            # Abandoned mid-shutdown is a benign interruption, not a failure.
            ("cancelled", "shutting down", "", 0),
        ],
    )
    async def test_latest_check_surfaces_failure_but_not_interruption(
        self, status: str, error: str | None, expected_error: str, error_count: int
    ):
        store = AsyncMock()
        w = _make_watcher_row(status=WatcherStatus.ACTIVE)
        store.get_watcher_check_stats.return_value = {
            "w1": {
                "check_count": 3,
                "trigger_count": 0,
                "error_count": error_count,
                "avg_duration_ms": 500,
            }
        }
        store.get_latest_watcher_check.return_value = {
            "summary": "All stable",
            "error": error,
            "status": status,
        }

        result = await prepare_session_watcher_data(store, [w])
        assert result["latest_watcher"] is w
        assert result["latest_watcher_check_count"] == 3
        assert result["latest_watcher_error_count"] == error_count
        assert result["latest_check"]["summary"] == "All stable"
        assert result["latest_check"]["error"] == expected_error
        assert result["latest_check"]["status"] == status
        assert result["latest_check"]["result_text"] == watcher_check_result(status)

    async def test_active_watcher_no_checks_yet(self):
        """Active watcher with no checks yet."""
        store = AsyncMock()
        w = _make_watcher_row(id="w2", status=WatcherStatus.ACTIVE)
        store.get_watcher_check_stats.return_value = {}
        store.get_latest_watcher_check.return_value = None

        result = await prepare_session_watcher_data(store, [w])
        assert result["latest_watcher"] is w
        assert result["latest_watcher_check_count"] == 0
        assert result["latest_check"] is None


# ── format_tool_catalog_rows ─────────────────────────────────────────────────


def _stats(**overrides: object) -> dict[str, object]:
    """A complete ToolUsageStats dict with overridable fields."""
    base: dict[str, object] = {
        "call_count": 0,
        "error_count": 0,
        "refused_count": 0,
        "avg_duration_ms": 10,
        "last_used": None,
    }
    base.update(overrides)
    return base


class TestFormatToolCatalogRows:
    def test_enriches_with_usage_stats(self):
        tools = [{"name": "get_quote"}, {"name": "place_order"}]
        stats = {
            "get_quote": {
                "call_count": 10,
                "error_count": 1,
                "refused_count": 2,
                "avg_duration_ms": 42,
                "last_used": "2026-04-10T12:00:00",
            },
        }
        rows = format_tool_catalog_rows(tools, stats)
        assert rows[0]["name"] == "get_quote"
        assert rows[0]["call_count"] == 10
        assert rows[0]["error_count"] == 1
        assert rows[0]["error_class"] == "negative"
        assert rows[0]["avg_duration"] == "42ms"
        assert "2026-04-10" in rows[0]["last_used"]

    def test_defaults_for_unused_tool(self):
        tools = [{"name": "unused_tool"}]
        rows = format_tool_catalog_rows(tools, {})
        assert rows[0]["call_count"] == 0
        assert rows[0]["error_count"] == 0
        assert rows[0]["error_class"] == ""
        assert rows[0]["avg_duration"] == "\u2014"
        assert rows[0]["last_used"] == "\u2014"

    def test_sorted_by_call_count_descending(self):
        tools = [{"name": "low"}, {"name": "high"}, {"name": "mid"}]
        stats = {
            "low": _stats(call_count=1),
            "high": _stats(call_count=99),
            "mid": _stats(call_count=50),
        }
        rows = format_tool_catalog_rows(tools, stats)
        assert [r["name"] for r in rows] == ["high", "mid", "low"]


# ── format_subagent_usage_rows ───────────────────────────────────────────────


class TestFormatSubagentUsageRows:
    def test_active_and_unused_subagents(self):
        registered = [
            ("researcher", "Deep research with citations", frozenset({AgentRole.AGENT})),
            ("challenger", "Adversarial thesis stress-test", frozenset({AgentRole.AGENT})),
            ("stock_finder", "Equity discovery", frozenset({AgentRole.AGENT})),
        ]
        stats = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "call_count": 12,
                "cycles_active": 4,
                "error_count": 1,
                "last_used": "2026-04-10T12:00:00",
            },
            {
                "subagent_name": "challenger",
                "role": "agent",
                "call_count": 2,
                "cycles_active": 1,
                "error_count": 0,
                "last_used": "2026-04-09T08:00:00",
            },
        ]
        breakdown = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "strategy_name": "example-stock-trader",
                "cycles_active": 3,
            },
            {
                "subagent_name": "researcher",
                "role": "agent",
                "strategy_name": "example-crypto-trader",
                "cycles_active": 1,
            },
            {
                "subagent_name": "challenger",
                "role": "agent",
                "strategy_name": "example-stock-trader",
                "cycles_active": 1,
            },
        ]
        rows = format_subagent_usage_rows(registered, stats, breakdown)

        assert [r["name"] for r in rows] == ["researcher", "challenger", "stock_finder"]
        researcher = rows[0]
        assert researcher["role"] == "agent"
        assert researcher["cycles_active"] == 4
        assert researcher["call_count"] == 12
        assert researcher["is_active"] is True
        assert researcher["strategies"] == "example-stock-trader (3), example-crypto-trader (1)"
        assert researcher["error_class"] == "negative"
        assert "2026-04-10" in researcher["last_used"]

        stock_finder = rows[2]
        assert stock_finder["role"] == "agent"  # declared role, shown even when never used
        assert stock_finder["cycles_active"] == 0
        assert stock_finder["call_count"] == 0
        assert stock_finder["is_active"] is False
        assert stock_finder["strategies"] == "—"
        assert stock_finder["last_used"] == "—"
        assert stock_finder["error_class"] == ""

    def test_same_subagent_split_across_roles(self):
        """A subagent used by both the main agent and the dreamer splits into one
        row per role, each with its own strategy attribution — not lumped under
        the strategy's main agent."""
        registered = [
            ("researcher", "Deep research", frozenset({AgentRole.AGENT, AgentRole.DREAMER})),
        ]
        stats = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "call_count": 8,
                "cycles_active": 3,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            },
            {
                "subagent_name": "researcher",
                "role": "dreamer",
                "call_count": 5,
                "cycles_active": 2,
                "error_count": 0,
                "last_used": "2026-04-11T12:00:00",
            },
        ]
        breakdown = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "strategy_name": "example-stock-trader",
                "cycles_active": 3,
            },
            {
                "subagent_name": "researcher",
                "role": "dreamer",
                "strategy_name": "example-stock-trader",
                "cycles_active": 2,
            },
        ]
        rows = format_subagent_usage_rows(registered, stats, breakdown)
        assert len(rows) == 2
        by_role = {r["role"]: r for r in rows}
        assert by_role["agent"]["cycles_active"] == 3
        assert by_role["dreamer"]["cycles_active"] == 2
        assert by_role["dreamer"]["strategies"] == "example-stock-trader (2)"

    def test_dreamer_subagent_labelled_with_role_not_main_agent(self):
        """The bug this redesign fixes: a dreamer-only subagent must read as
        'dreamer', not as if the strategy's main agent used it."""
        registered = [
            ("dream_validator", "Validate dream findings", frozenset({AgentRole.DREAMER})),
        ]
        stats = [
            {
                "subagent_name": "dream_validator",
                "role": "dreamer",
                "call_count": 82,
                "cycles_active": 1,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            }
        ]
        breakdown = [
            {
                "subagent_name": "dream_validator",
                "role": "dreamer",
                "strategy_name": "example-options-trader",
                "cycles_active": 1,
            },
        ]
        rows = format_subagent_usage_rows(registered, stats, breakdown)
        assert rows[0]["role"] == "dreamer"
        assert rows[0]["strategies"] == "example-options-trader (1)"

    def test_role_label_underscore_prettified(self):
        registered = [
            ("ops_investigator", "Ops finding verification", frozenset({AgentRole.OPS_MONITOR})),
        ]
        stats = [
            {
                "subagent_name": "ops_investigator",
                "role": "ops_monitor",
                "call_count": 5,
                "cycles_active": 2,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            }
        ]
        rows = format_subagent_usage_rows(registered, stats, [])
        assert rows[0]["role"] == "ops monitor"

    def test_empty_strategy_name_renders_as_dash(self):
        """A breakdown entry with strategy_name="" (cycle with no strategy) should
        appear in the strategies cell as an em-dash bucket."""
        registered = [("researcher", "", frozenset({AgentRole.AGENT}))]
        stats = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "call_count": 4,
                "cycles_active": 3,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            }
        ]
        breakdown = [
            {
                "subagent_name": "researcher",
                "role": "agent",
                "strategy_name": "alpha",
                "cycles_active": 2,
            },
            {
                "subagent_name": "researcher",
                "role": "agent",
                "strategy_name": "",
                "cycles_active": 1,
            },
        ]
        rows = format_subagent_usage_rows(registered, stats, breakdown)
        assert rows[0]["strategies"] == "alpha (2), — (1)"

    def test_subagent_in_stats_but_not_in_breakdown(self):
        """Mirrors the ops_investigator case: tool calls have a cycle_id that
        doesn't match a cycles row, so the subagent has usage stats but no
        strategy breakdown."""
        registered = [
            ("ops_investigator", "Ops finding verification", frozenset({AgentRole.OPS_MONITOR})),
        ]
        stats = [
            {
                "subagent_name": "ops_investigator",
                "role": "ops_monitor",
                "call_count": 5,
                "cycles_active": 2,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            }
        ]
        rows = format_subagent_usage_rows(registered, stats, [])
        assert rows[0]["is_active"] is True
        assert rows[0]["strategies"] == "—"
        assert rows[0]["cycles_active"] == 2

    def test_unused_sort_to_bottom_then_alphabetical(self):
        registered = [
            ("z_unused", "z", frozenset({AgentRole.AGENT})),
            ("a_unused", "a", frozenset({AgentRole.AGENT})),
            ("active", "running", frozenset({AgentRole.AGENT})),
        ]
        stats = [
            {
                "subagent_name": "active",
                "role": "agent",
                "call_count": 1,
                "cycles_active": 1,
                "error_count": 0,
                "last_used": "2026-04-10T12:00:00",
            }
        ]
        rows = format_subagent_usage_rows(registered, stats, [])
        assert [r["name"] for r in rows] == ["active", "a_unused", "z_unused"]


# ── format_tool_call_rows with cycle_map ─────────────────────────────────────


def _make_tool_call(
    tool_name: str = "get_quote",
    cycle_id: str | None = "cyc1",
    duration_ms: int = 42,
    error: str | None = None,
    result_text: str | None = "ok",
    subagent_name: str = "",
) -> ToolCallRecord:
    return ToolCallRecord(
        id="tc1",
        cycle_id=cycle_id,
        timestamp=datetime(2026, 4, 10, 14, 30, 0, tzinfo=UTC),
        tool_name=tool_name,
        duration_ms=duration_ms,
        error=error,
        result_text=result_text,
        subagent_name=subagent_name,
    )


class TestToolCallStatusBadge:
    """The badge must agree with _REAL_ERROR_PREDICATE via is_failure — a
    benign row rendering as an error while the counts exclude it was the
    original divergence."""

    def test_badges_track_the_error_predicate(self):
        cases = [
            (_make_tool_call(), "ok"),
            (_make_tool_call(error="boom", result_text=None), "error"),
            (
                _make_tool_call(error="budget spent", result_text=None).model_copy(
                    update={"refused": True}
                ),
                "refused",
            ),
            (
                _make_tool_call(error="No position in PYPL", result_text=None).model_copy(
                    update={"benign": True}
                ),
                "benign",
            ),
        ]
        for record, expected in cases:
            assert format_tool_call_rows([record])[0]["status"] == expected
        # Only the real failure reads red.
        assert [status_class(status) for _, status in cases] == ["dim", "negative", "dim", "dim"]


class TestFormatToolCallRowsWithCycleMap:
    def test_without_cycle_map_uses_time_only(self):
        rows = format_tool_call_rows([_make_tool_call()])
        assert rows[0]["time"] == "14:30:00"
        assert "strategy" not in rows[0]

    def test_with_cycle_map_uses_full_datetime(self):
        cycle_map = {"cyc1": ("my-strategy", "sess1")}
        rows = format_tool_call_rows([_make_tool_call()], cycle_map=cycle_map)
        assert "2026-04-10" in rows[0]["time"]
        assert rows[0]["strategy"] == "my-strategy"
        assert rows[0]["session_id"] == "sess1"

    def test_missing_cycle_in_map_falls_back(self):
        cycle_map: dict[str, tuple[str, str]] = {}  # cycle_id not in map
        rows = format_tool_call_rows([_make_tool_call()], cycle_map=cycle_map)
        assert rows[0]["strategy"] == "\u2014"
        assert rows[0]["session_id"] == ""

    def test_subagent_name_included(self):
        rows = format_tool_call_rows([_make_tool_call(subagent_name="researcher")])
        assert rows[0]["subagent_name"] == "researcher"

    def test_subagent_name_defaults_to_empty(self):
        rows = format_tool_call_rows([_make_tool_call()])
        assert rows[0]["subagent_name"] == ""


class TestFormatWatcherChecks:
    """Outcome comes from the persisted WatcherCheckStatus, not from re-testing
    ``error`` — a check whose status says it failed must never render as clean."""

    @staticmethod
    def _check(status: str, *, summary: str = "", error: str | None = None) -> WatcherCheckRow:
        return WatcherCheckRow(
            id="c1",
            watcher_id="w1",
            check_number=1,
            triggered=status == "triggered",
            summary=summary,
            duration_ms=500,
            timestamp="2026-07-31T00:00:00+00:00",
            reason="",
            error=error,
            status=status,
            prompt="",
        )

    def test_states_render_distinctly(self):
        rows = format_watcher_checks(
            [
                self._check("ok", summary="all quiet"),
                self._check("triggered", summary="SPY > 505"),
                self._check("error", error="rate_limit mid-stream"),
            ]
        )
        statuses = [r["status"] for r in rows]
        assert [(s, status_class(s), watcher_check_result(s)) for s in statuses] == [
            ("ok", "dim", "No trigger"),
            ("triggered", "positive", "Triggered"),
            ("error", "negative", "Did not complete"),
        ]

    def test_failed_check_shows_the_error_as_detail(self):
        """A failed check has no summary — the detail column explains why."""
        (row,) = format_watcher_checks([self._check("error", error="timeout")])
        assert row["detail"] == "timeout"

    def test_completed_check_prefers_its_summary(self):
        (row,) = format_watcher_checks([self._check("ok", summary="all quiet", error=None)])
        assert row["detail"] == "all quiet"

    def test_cancelled_check_is_not_styled_as_a_failure(self):
        """Abandoned mid-shutdown is a benign interruption, not a fault."""
        (row,) = format_watcher_checks([self._check("cancelled", error="shutting down")])
        assert row["status"] == "cancelled"
        assert status_class(row["status"]) == "dim"


class TestIncludedPart:
    """When an "incl." line under a figure shows: never for a zero part; for a line that
    splits a total (in stopped sessions), not when the part is the whole; for one that
    explains where the figure sits (on open positions), even then."""

    @pytest.mark.parametrize(
        ("part", "of", "shown"),
        [
            ("9.99", "10", "+$9.99"),  # a cent short of the whole
            ("12", "10", "+$12.00"),  # more than the whole: the rest nets against it
            ("5", "0", "+$5.00"),  # a whole of zero
            ("-4", "-4.01", "-$4.00"),
            ("10", "10", None),  # the whole, splitting it
            ("10", None, "+$10.00"),  # the whole, explaining it
            ("0", "10", None),
            ("0", None, None),
            ("0", "0", None),
        ],
    )
    def test_shows_unless_zero_or_the_whole_it_splits(
        self, part: str, of: str | None, shown: str | None
    ) -> None:
        from printer.dashboard.routes._data import _part

        line = _part(Decimal(part), of=Decimal(of) if of is not None else None)
        assert (line["value"] if line else None) == shown
