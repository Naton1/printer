"""Utility function tests."""

import asyncio
import inspect
from datetime import UTC, datetime, timezone
from decimal import Decimal
from functools import partial
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError

from printer.support.utils import (
    ZERO,
    Dec,
    dec_str,
    ensure_utc,
    format_duration,
    format_validation_error,
    gather_bounded,
    gather_or_cancel,
    generate_id,
    make_cached_fetcher,
    opt_decimal,
    percent,
    pnl_fraction,
    pnl_pct,
    safe_decimal,
    symbol_list_key,
    to_decimal,
    validate_regex_patterns,
)


class TestPnlPercent:
    def test_long_trip(self) -> None:
        assert pnl_pct(Decimal("50"), Decimal("10"), Decimal("100")) == Decimal("5.00")

    def test_winning_credit_spread_is_positive(self) -> None:
        """A credit spread's net entry premium is negative; its win still reads positive."""
        assert pnl_fraction(Decimal("40"), Decimal("1"), Decimal("-120")) > 0
        assert pnl_pct(Decimal("40"), Decimal("1"), Decimal("-120")) == Decimal("33.33")

    def test_no_basis_is_zero(self) -> None:
        assert pnl_pct(Decimal("5"), Decimal("1"), Decimal("0")) == ZERO

    def test_percent_rounds_to_two_places(self) -> None:
        assert percent(Decimal("0.123456")) == Decimal("12.35")


class TestSymbolListKey:
    def test_plain_ticker_uppercased(self) -> None:
        assert symbol_list_key("msft") == "MSFT"

    def test_occ_collapses_to_underlying(self) -> None:
        assert symbol_list_key("MSFT260117C00300000") == "MSFT"

    def test_adjusted_occ_root_collapses_to_plain_ticker(self) -> None:
        assert symbol_list_key("MSFT7260117C00300000") == "MSFT"

    def test_pair_matches_with_or_without_its_slash(self) -> None:
        assert symbol_list_key("BTC/USD") == symbol_list_key("btcusd") == "BTCUSD"

    def test_prediction_ticker_unchanged(self) -> None:
        assert symbol_list_key("KXBTC-25DEC31-B100000") == "KXBTC-25DEC31-B100000"

    @pytest.mark.parametrize("symbol", ["BRK.B", "brk-b", "BRKB", "BRKB270115C00500000"])
    def test_share_class_spellings_and_its_options_share_one_key(self, symbol: str) -> None:
        # The OCC root drops the class separator: options on BRK.B trade as BRKB...
        assert symbol_list_key(symbol) == "BRKB"

    @pytest.mark.parametrize("symbol", ["BTC-USD", "KXFOO-26", "KXHIGHNY-25DEC19-B45.5"])
    def test_a_separator_that_isnt_a_share_class_stays(self, symbol: str) -> None:
        assert symbol_list_key(symbol) == symbol


class TestEnsureUtc:
    def test_naive_raises(self) -> None:
        naive = datetime(2025, 1, 1, 12, 0, 0)
        with pytest.raises(ValueError, match="Naive datetime"):
            ensure_utc(naive)

    def test_utc_unchanged(self) -> None:
        utc_dt = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
        result = ensure_utc(utc_dt)
        assert result == utc_dt

    def test_non_utc_converted(self) -> None:
        from datetime import timedelta

        plus5 = timezone(offset=timedelta(hours=5))
        dt = datetime(2025, 1, 1, 17, 0, 0, tzinfo=plus5)
        result = ensure_utc(dt)
        assert result.tzinfo is UTC
        assert result.hour == 12  # 17:00 +05:00 = 12:00 UTC


class TestGenerateId:
    def test_length(self) -> None:
        assert len(generate_id()) == 12

    def test_hex_chars(self) -> None:
        id_ = generate_id()
        assert all(c in "0123456789abcdef" for c in id_)

    def test_unique(self) -> None:
        ids = {generate_id() for _ in range(100)}
        assert len(ids) == 100


class TestEnsureUtcString:
    def test_iso_string_with_tz(self) -> None:
        result = ensure_utc("2025-01-01T12:00:00+00:00")
        assert result.tzinfo is UTC
        assert result.year == 2025
        assert result.hour == 12

    def test_iso_string_non_utc(self) -> None:
        result = ensure_utc("2025-01-01T17:00:00+05:00")
        assert result.tzinfo is UTC
        assert result.hour == 12

    def test_naive_string_raises(self) -> None:
        with pytest.raises(ValueError, match="Naive datetime"):
            ensure_utc("2025-01-01T12:00:00")


class TestOptDecimal:
    def test_none_returns_none(self) -> None:
        assert opt_decimal(None) is None

    def test_string_returns_decimal(self) -> None:
        result = opt_decimal("42.5")
        assert result == Decimal("42.5")

    def test_int_returns_decimal(self) -> None:
        result = opt_decimal(0)
        assert result == Decimal("0")

    def test_float_returns_decimal(self) -> None:
        result = opt_decimal(1.5)
        assert result == Decimal("1.5")


class TestToDecimal:
    def test_from_string(self) -> None:
        assert to_decimal("123.45") == Decimal("123.45")

    def test_from_float(self) -> None:
        result = to_decimal(0.1)
        assert isinstance(result, Decimal)
        assert result == Decimal("0.1")

    def test_from_int(self) -> None:
        assert to_decimal(42) == Decimal("42")


class TestSafeDecimal:
    def test_none_returns_zero(self) -> None:
        assert safe_decimal(None) == ZERO

    def test_empty_returns_zero(self) -> None:
        assert safe_decimal("") == ZERO

    def test_string_returns_decimal(self) -> None:
        assert safe_decimal("42.5") == Decimal("42.5")

    def test_float_returns_decimal(self) -> None:
        assert safe_decimal(0.1) == Decimal("0.1")

    def test_int_returns_decimal(self) -> None:
        assert safe_decimal(0) == ZERO

    def test_decimal_passthrough(self) -> None:
        d = Decimal("99.99")
        assert safe_decimal(d) == d


class TestDecStr:
    def test_trailing_zeros(self) -> None:
        assert dec_str(Decimal("0.6300")) == "0.63"
        assert dec_str(Decimal("12.6000")) == "12.6"

    def test_many_trailing_zeros(self) -> None:
        assert dec_str(Decimal("-0.40000000")) == "-0.4"
        assert dec_str(Decimal("0.05000000")) == "0.05"

    def test_integer(self) -> None:
        assert dec_str(Decimal("100")) == "100"
        assert dec_str(Decimal("42")) == "42"

    def test_zero(self) -> None:
        assert dec_str(Decimal("0")) == "0"
        assert dec_str(Decimal("0.000")) == "0"

    def test_negative_zero(self) -> None:
        assert dec_str(Decimal("-0")) == "0"

    def test_no_scientific_notation(self) -> None:
        assert dec_str(Decimal("1E+2")) == "100"
        assert dec_str(Decimal("1000")) == "1000"
        assert dec_str(Decimal("0.000001")) == "0.000001"

    def test_no_unnecessary_precision_loss(self) -> None:
        assert dec_str(Decimal("0.123456789")) == "0.123456789"

    def test_non_finite_raises(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            dec_str(Decimal("NaN"))
        with pytest.raises(ValueError, match="non-finite"):
            dec_str(Decimal("Inf"))


class TestDecPydanticType:
    def test_json_serialization_strips_zeros(self) -> None:
        from pydantic import BaseModel

        class Sample(BaseModel):
            price: Dec

        m = Sample(price=Decimal("0.6300"))
        assert m.model_dump(mode="json") == {"price": "0.63"}

    def test_python_access_returns_decimal(self) -> None:
        from pydantic import BaseModel

        class Sample(BaseModel):
            price: Dec

        m = Sample(price=Decimal("0.6300"))
        assert isinstance(m.price, Decimal)
        assert m.price == Decimal("0.6300")

    def test_optional_field(self) -> None:
        from pydantic import BaseModel

        class Sample(BaseModel):
            price: Dec | None = None

        m_none = Sample()
        assert m_none.model_dump(mode="json") == {"price": None}

        m_val = Sample(price=Decimal("1.50"))
        assert m_val.model_dump(mode="json") == {"price": "1.5"}

    def test_dict_container(self) -> None:
        from pydantic import BaseModel

        class Sample(BaseModel):
            values: dict[str, Dec]

        m = Sample(values={"a": Decimal("1.500"), "b": Decimal("0.0020")})
        assert m.model_dump(mode="json") == {"values": {"a": "1.5", "b": "0.002"}}


class TestFormatDuration:
    def test_seconds(self) -> None:
        assert format_duration(0) == "0s"
        assert format_duration(59) == "59s"
        assert format_duration(119) == "119s"

    def test_minutes(self) -> None:
        assert format_duration(120) == "2m"
        assert format_duration(3599) == "59m"

    def test_hours_and_minutes(self) -> None:
        assert format_duration(3600) == "1h 0m"
        assert format_duration(9000) == "2h 30m"

    def test_days(self) -> None:
        assert format_duration(86400) == "1d 0h"
        assert format_duration(86400 * 3) == "3d 0h"
        assert format_duration(47 * 3600) == "1d 23h"
        assert format_duration(47 * 3600, compact=True) == "1d"

    def test_weeks(self) -> None:
        assert format_duration(86400 * 7) == "1w"
        assert format_duration(86400 * 10) == "1w 3d"

    def test_suffix(self) -> None:
        assert format_duration(300, suffix=" ago") == "5m ago"

    def test_compact_drops_trailing_unit(self) -> None:
        # Only the two compound shapes change; single-unit shapes are untouched.
        assert format_duration(9000, compact=True) == "2h"  # was "2h 30m"
        assert format_duration(86400 * 10, compact=True) == "1w"  # was "1w 3d"
        assert format_duration(3600, compact=True) == "1h"  # was "1h 0m"
        assert format_duration(119, compact=True) == "119s"
        assert format_duration(3599, compact=True) == "59m"
        assert format_duration(86400 * 3, compact=True) == "3d"
        assert format_duration(86400 * 7, compact=True) == "1w"

    def test_compact_with_suffix(self) -> None:
        assert format_duration(9000, suffix=" ago", compact=True) == "2h ago"


class TestValidateRegexPatterns:
    def test_valid_patterns(self) -> None:
        patterns = [r"foo.*bar", r"^start", r"end$"]
        assert validate_regex_patterns(patterns) == patterns

    def test_empty_list(self) -> None:
        assert validate_regex_patterns([]) == []

    def test_invalid_pattern_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid regex"):
            validate_regex_patterns(["[invalid"])

    def test_mix_stops_at_first_invalid(self) -> None:
        with pytest.raises(ValueError, match="Invalid regex"):
            validate_regex_patterns(["valid", "[bad"])


class TestMakeCachedFetcher:
    @pytest.mark.anyio
    async def test_cache_hit(self) -> None:
        items: list[dict[str, object]] = [{"id": "a", "val": 1}, {"id": "b", "val": 2}]
        fallback = AsyncMock()
        fetch = make_cached_fetcher(items, lambda x: str(x["id"]), fallback)

        result = await fetch("a")
        assert result == {"id": "a", "val": 1}
        fallback.assert_not_awaited()

    @pytest.mark.anyio
    async def test_cache_miss_calls_fallback_once(self) -> None:
        items: list[dict[str, object]] = []
        fallback = AsyncMock(return_value={"id": "c", "val": 3})
        fetch = make_cached_fetcher(items, lambda x: str(x["id"]), fallback)

        assert await fetch("c") == {"id": "c", "val": 3}
        assert await fetch("c") == {"id": "c", "val": 3}
        fallback.assert_awaited_once_with("c")


class TestGatherBounded:
    async def test_preserves_order(self) -> None:
        async def f(i: int) -> int:
            await asyncio.sleep(0)
            return i * 10

        result = await gather_bounded((f(i) for i in range(5)), limit=2)
        assert result == [0, 10, 20, 30, 40]

    async def test_caps_concurrency(self) -> None:
        active = 0
        peak = 0

        async def f() -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

        await gather_bounded((f() for _ in range(10)), limit=3)
        assert peak == 3  # capped at the limit, but still runs in parallel

    async def test_return_exceptions_passthrough(self) -> None:
        async def ok() -> str:
            return "ok"

        async def boom() -> str:
            raise ValueError("nope")

        result = await gather_bounded([ok(), boom(), ok()], limit=2, return_exceptions=True)
        assert result[0] == "ok"
        assert isinstance(result[1], ValueError)
        assert result[2] == "ok"

    async def test_propagates_when_not_returning_exceptions(self) -> None:
        async def boom() -> None:
            raise ValueError("nope")

        with pytest.raises(ValueError, match="nope"):
            await gather_bounded([boom()], limit=2)

    async def test_cancel_closes_the_awaitables_still_queued(self) -> None:
        started = asyncio.Event()
        running = 0

        async def f() -> None:
            nonlocal running
            running += 1
            if running == 2:
                started.set()
            await asyncio.Event().wait()

        coros = [f() for _ in range(3)]
        task = asyncio.create_task(gather_bounded(coros, limit=2))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert {inspect.getcoroutinestate(c) for c in coros} == {inspect.CORO_CLOSED}

    async def test_cancel_before_any_task_starts_closes_every_awaitable(self) -> None:
        async def f() -> None:
            await asyncio.sleep(0)

        coros = [f() for _ in range(3)]
        task = asyncio.create_task(gather_bounded(coros, limit=2))
        # Runs after gather_bounded's first step, before its tasks' first steps.
        asyncio.get_running_loop().call_soon(task.cancel)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert {inspect.getcoroutinestate(c) for c in coros} == {inspect.CORO_CLOSED}


class TestGatherOrCancel:
    async def test_caps_concurrency_and_preserves_order(self) -> None:
        active = peak = 0

        async def f(i: int) -> int:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return i

        result = await gather_or_cancel([partial(f, i) for i in range(6)], limit=2)
        assert (result, peak) == ([0, 1, 2, 3, 4, 5], 2)

    async def test_first_failure_cancels_the_rest_and_skips_the_queued(self) -> None:
        started: list[int] = []
        cancelled = asyncio.Event()

        async def f(i: int) -> None:
            started.append(i)
            if i == 0:
                raise ValueError("nope")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with pytest.raises(ValueError, match="nope"):
            await gather_or_cancel([partial(f, i) for i in range(5)], limit=2)
        assert cancelled.is_set()
        assert not {3, 4} & set(started)  # still queued when the fan-out was canceled


class TestFormatValidationError:
    _PYDANTIC_NOISE = ("validation error for", "[type=", "input_value=", "errors.pydantic.dev")

    def test_custom_validator_message_is_clean(self) -> None:
        from printer.trading.models import (
            MultilegLeg,
            MultilegOrderRequest,
            OrderSide,
            PositionIntent,
        )

        # Trying to CLOSE a spread: legs must be opens.
        with pytest.raises(ValidationError) as exc_info:
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="QQQ260918P00485000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_CLOSE,
                    ),
                    MultilegLeg(
                        symbol="QQQ260918P00480000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_CLOSE,
                    ),
                ],
                qty=1,
                limit_price=Decimal("1.50"),
            )

        msg = format_validation_error(exc_info.value)
        assert msg == "multi-leg legs must be opens — got sell_to_close on QQQ260918P00485000"
        for noise in self._PYDANTIC_NOISE:
            assert noise not in msg

    def test_field_type_error_keeps_loc_prefix(self) -> None:
        class _Model(BaseModel):
            qty: int

        with pytest.raises(ValidationError) as exc_info:
            _Model(qty="not-a-number")  # type: ignore[arg-type]

        msg = format_validation_error(exc_info.value)
        assert msg.startswith("qty: ")
        for noise in self._PYDANTIC_NOISE:
            assert noise not in msg

    def test_plain_value_error_passthrough(self) -> None:
        exc = ValueError("multi-leg spread requires 2-4 legs, got 1")
        assert format_validation_error(exc) == str(exc)

    def test_key_error_passthrough(self) -> None:
        exc = KeyError("buy")
        assert format_validation_error(exc) == str(exc)
