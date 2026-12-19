"""Tests for dashboard serializer/formatting functions."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from printer.dashboard.formatters import (
    fmt_decimal,
    fmt_duration,
    fmt_pct,
    fmt_pnl,
    fmt_pnl_pct,
    fmt_watcher_duration,
    group_orders_by_cycle,
    memory_diff_lines,
)
from printer.tracking.models import OrderLog
from printer.trading.models import OrderSide


class TestFmtDecimal:
    def test_positive(self):
        assert fmt_decimal(Decimal("1234.56")) == "$1,234.56"

    def test_zero(self):
        assert fmt_decimal(Decimal("0")) == "$0.00"

    def test_negative(self):
        assert fmt_decimal(Decimal("-500.10")) == "-$500.10"

    def test_large(self):
        assert fmt_decimal(Decimal("1000000.99")) == "$1,000,000.99"

    def test_custom_prefix(self):
        assert fmt_decimal(Decimal("100"), prefix="") == "100.00"


class TestFmtPnl:
    def test_positive(self):
        result = fmt_pnl(Decimal("200"))
        assert result["value"] == "+$200.00"
        assert result["css_class"] == "positive"

    def test_negative(self):
        result = fmt_pnl(Decimal("-50.25"))
        assert result["value"] == "-$50.25"
        assert result["css_class"] == "negative"

    def test_zero(self):
        result = fmt_pnl(Decimal("0"))
        assert result["value"] == "$0.00"
        assert result["css_class"] == "dim"

    def test_rounds_to_zero(self):
        # Any value that displays as $0.00 is neutral, not green/red — including the
        # half-cent boundary (0.005 rounds to $0.00) on both signs.
        for v in ("0.004", "0.005", "-0.005", "-0.0049"):
            result = fmt_pnl(Decimal(v))
            assert result["value"] == "$0.00", v
            assert result["css_class"] == "dim", v


class TestFmtPnlPct:
    def test_positive(self):
        result = fmt_pnl_pct(Decimal("0.05"))
        assert result["value"] == "+5.00%"
        assert result["css_class"] == "positive"

    def test_negative(self):
        result = fmt_pnl_pct(Decimal("-0.03"))
        assert result["value"] == "-3.00%"
        assert result["css_class"] == "negative"

    def test_zero(self):
        result = fmt_pnl_pct(Decimal("0"))
        assert result["value"] == "0.00%"
        assert result["css_class"] == "dim"


class TestFmtPct:
    def test_small_ratio(self):
        assert fmt_pct(Decimal("0.05")) == "5.00%"

    def test_zero(self):
        assert fmt_pct(Decimal("0")) == "0.00%"

    def test_large_ratio(self):
        assert fmt_pct(Decimal("0.1234")) == "12.34%"

    def test_tiny(self):
        assert fmt_pct(Decimal("0.001")) == "0.10%"


class TestFmtDuration:
    def test_minutes_only(self):
        start = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
        end = datetime(2024, 1, 1, 12, 45, tzinfo=UTC)
        assert fmt_duration(start, end) == "45m"

    def test_hours_and_minutes(self):
        start = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
        end = datetime(2024, 1, 1, 12, 30, tzinfo=UTC)
        assert fmt_duration(start, end) == "2h 30m"

    def test_zero_seconds(self):
        now = datetime.now(UTC)
        assert fmt_duration(now, now) == "0s"

    def test_many_hours(self):
        start = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        end = start + timedelta(hours=100, minutes=15)
        assert fmt_duration(start, end) == "4d 4h"

    def test_none_ended_at(self):
        start = datetime.now(UTC) - timedelta(minutes=10)
        result = fmt_duration(start, None)
        assert result.endswith("m")


class TestGroupOrdersByCycle:
    def test_groups_correctly(self):
        now = datetime.now(UTC)
        orders = [
            OrderLog(
                order_id="t1",
                cycle_id="c1",
                symbol="AAPL",
                side=OrderSide.BUY,
                qty=Decimal("10"),
                order_type="market",
                status="filled",
                created_at=now,
            ),
            OrderLog(
                order_id="t2",
                cycle_id="c2",
                symbol="GOOG",
                side=OrderSide.SELL,
                qty=Decimal("5"),
                order_type="market",
                status="filled",
                created_at=now,
            ),
            OrderLog(
                order_id="t3",
                cycle_id="c1",
                symbol="MSFT",
                side=OrderSide.BUY,
                qty=Decimal("20"),
                order_type="limit",
                status="filled",
                created_at=now,
            ),
        ]
        grouped = group_orders_by_cycle(orders)
        assert len(grouped["c1"]) == 2
        assert len(grouped["c2"]) == 1

    def test_empty(self):
        assert group_orders_by_cycle([]) == {}


class TestFmtWatcherDuration:
    def test_with_both_timestamps(self):
        result = fmt_watcher_duration("2024-01-01T12:00:00+00:00", "2024-01-01T12:45:00+00:00")
        assert result == "45m"

    def test_none_ended_at(self):
        recent = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
        result = fmt_watcher_duration(recent, None)
        assert result.endswith("m")

    def test_hours(self):
        result = fmt_watcher_duration("2024-01-01T10:00:00+00:00", "2024-01-01T12:30:00+00:00")
        assert result == "2h 30m"


class TestMemoryDiffLines:
    def test_added_line(self):
        lines = memory_diff_lines("alpha\nbeta", "alpha\nbeta\ngamma")
        tags = {(dl.tag, dl.text) for dl in lines}
        assert ("add", "+gamma") in tags
        # context lines keep their leading space and an unchanged tag
        assert ("ctx", " alpha") in tags

    def test_removed_line(self):
        lines = memory_diff_lines("alpha\nbeta\ngamma", "alpha\ngamma")
        assert any(dl.tag == "del" and dl.text == "-beta" for dl in lines)

    def test_identical_returns_empty(self):
        assert memory_diff_lines("same\ntext", "same\ntext") == []

    def test_content_lines_resembling_diff_headers_are_not_dropped(self):
        # A markdown `---` rule that's removed must show as a deletion, not vanish
        # (its diff line is "----", which naively looks like a "---" file header).
        rule_del = memory_diff_lines("intro\n---\nbody", "intro\nbody")
        assert any(dl.tag == "del" and dl.text == "----" for dl in rule_del)
        # A line starting with "++" that's added must show as an addition.
        plus_add = memory_diff_lines("a", "a\n++note")
        assert any(dl.tag == "add" and dl.text == "+++note" for dl in plus_add)

    def test_headers_dropped_and_hunk_becomes_gap(self):
        # A change far enough apart produces a hunk header -> gap marker.
        old = "\n".join(f"line{i}" for i in range(20))
        new = old.replace("line0", "CHANGED0").replace("line19", "CHANGED19")
        lines = memory_diff_lines(old, new)
        # No raw unified-diff file headers leak through.
        assert all(not dl.text.startswith(("+++", "---", "@@")) for dl in lines)
        # The collapsed unchanged region is represented by a centered gap marker.
        assert any(dl.tag == "gap" and dl.text == "⋯" for dl in lines)
        assert any(dl.tag == "add" and dl.text == "+CHANGED0" for dl in lines)
        assert any(dl.tag == "del" and dl.text == "-line19" for dl in lines)
