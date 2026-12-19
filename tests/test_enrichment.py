"""Tests for Kalshi position enrichment price fallback chain."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from printer.brokers.kalshi.enrichment import _resolve_price, enrich_contract_positions
from printer.support.utils import ONE, ZERO
from printer.trading.models import OrderSide, Position
from printer.trading.prediction import ContractSide, Market, MarketStatus
from tests.helpers import batch_market_fetcher


def _market(
    *,
    ticker: str = "TEST",
    yes_bid: Decimal = ZERO,
    yes_ask: Decimal = ZERO,
    no_bid: Decimal = ZERO,
    no_ask: Decimal = ZERO,
    last_price: Decimal = ZERO,
    status: MarketStatus = MarketStatus.ACTIVE,
    result: str = "",
    settlement_value: Decimal = ZERO,
    close_time: datetime | None = None,
    expected_expiration_time: datetime | None = None,
    can_close_early: bool = False,
) -> Market:
    return Market(
        ticker=ticker,
        event_ticker="EVT",
        title="Test",
        status=status,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        last_price=last_price,
        result=result,
        settlement_value=settlement_value,
        close_time=close_time,
        expected_expiration_time=expected_expiration_time,
        can_close_early=can_close_early,
    )


# ── _resolve_price unit tests ───────────────────────────────────────────────


class TestResolvePriceYes:
    def test_uses_bid_first(self) -> None:
        m = _market(yes_bid=Decimal("0.55"), yes_ask=Decimal("0.60"))
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.55")

    def test_falls_back_to_mid(self) -> None:
        m = _market(yes_bid=ZERO, yes_ask=Decimal("0.70"))
        # mid = (0 + 0.70) / 2 = 0.35
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.3500")

    def test_falls_back_to_complement_of_no_ask(self) -> None:
        m = _market(yes_bid=ZERO, yes_ask=ZERO, no_ask=Decimal("0.40"))
        # 1 - 0.40 = 0.60
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.60")

    def test_complement_skipped_when_no_ask_zero(self) -> None:
        """When no_ask is 0, complement would be 1.0 — skip it."""
        m = _market(last_price=Decimal("0.50"))
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.50")

    def test_falls_back_to_last_price(self) -> None:
        m = _market(last_price=Decimal("0.45"))
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.45")

    def test_returns_zero_when_all_exhausted(self) -> None:
        m = _market()
        assert _resolve_price(m, ContractSide.YES) == ZERO


class TestResolvePriceNo:
    def test_uses_bid_first(self) -> None:
        m = _market(no_bid=Decimal("0.40"), no_ask=Decimal("0.45"))
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.40")

    def test_falls_back_to_mid(self) -> None:
        m = _market(no_bid=ZERO, no_ask=Decimal("0.60"))
        # mid = (0 + 0.60) / 2 = 0.30
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.3000")

    def test_falls_back_to_complement_of_yes_ask(self) -> None:
        m = _market(yes_ask=Decimal("0.65"))
        # 1 - 0.65 = 0.35
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.35")

    def test_complement_skipped_when_yes_ask_zero(self) -> None:
        """When yes_ask is 0, complement would be 1.0 — skip it."""
        m = _market(last_price=Decimal("0.60"))
        # NO last_price = 1 - 0.60 = 0.40
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.40")

    def test_falls_back_to_last_price_complement(self) -> None:
        m = _market(last_price=Decimal("0.70"))
        # NO = 1 - 0.70 = 0.30
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.30")

    def test_last_price_skipped_when_zero(self) -> None:
        """1 - 0 = 1.0 is not a valid price."""
        m = _market()
        assert _resolve_price(m, ContractSide.NO) == ZERO

    def test_returns_zero_when_all_exhausted(self) -> None:
        m = _market()
        assert _resolve_price(m, ContractSide.NO) == ZERO


# ── Degenerate closed-market book ([0, 1] full spread) ─────────────────────


class TestDegenerateBook:
    def test_no_side_capped_ask_skips_mid_uses_last_price(self) -> None:
        """Closed binary book [bid=0, ask=1] must skip the $0.50 mid and use last_price."""
        m = _market(
            no_bid=ZERO,
            no_ask=ONE,
            yes_bid=ZERO,
            yes_ask=ONE,
            last_price=Decimal("0.03"),
        )
        # mid = (0+1)/2 = 0.50 is from a capped ask → skipped; NO = 1 - 0.03 = 0.97
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.97")

    def test_yes_side_capped_ask_skips_mid_uses_last_price(self) -> None:
        m = _market(
            yes_bid=ZERO,
            yes_ask=ONE,
            no_bid=ZERO,
            no_ask=ONE,
            last_price=Decimal("0.40"),
        )
        # mid = 0.50 skipped (capped ask); YES last_price = 0.40
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.40")


# ── Fallback priority tests ────────────────────────────────────────────────


class TestFallbackPriority:
    def test_bid_preferred_over_mid(self) -> None:
        m = _market(yes_bid=Decimal("0.50"), yes_ask=Decimal("0.60"))
        # mid would be 0.55 but bid 0.50 takes priority
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.50")

    def test_mid_preferred_over_complement(self) -> None:
        m = _market(yes_ask=Decimal("0.70"), no_ask=Decimal("0.40"))
        # mid = 0.35, complement = 0.60 — mid takes priority
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.3500")


# ── enrich_contract_positions integration tests ────────────────────────────


class TestEnrichContractPositionsFallback:
    @pytest.mark.asyncio
    async def test_yes_position_enriched_via_mid_when_bid_zero(self) -> None:
        """Position with yes_bid=0 but yes_ask=0.70 gets enriched via mid."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.30"),
            cost_basis=Decimal("3.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(return_value=_market(yes_bid=ZERO, yes_ask=Decimal("0.70")))

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        # mid = 0.35
        assert enriched.current_price == Decimal("0.3500")
        assert enriched.market_value == Decimal("3.500")
        assert enriched.unrealized_pnl == Decimal("0.500")

    @pytest.mark.asyncio
    async def test_no_position_enriched_via_complement(self) -> None:
        """NO position with no_bid=0, no_ask=0 but yes_ask=0.60 → 1-0.60=0.40."""
        pos = Position(
            symbol="TEST:no",
            qty=Decimal("5"),
            avg_entry_price=Decimal("0.35"),
            cost_basis=Decimal("1.75"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(return_value=_market(yes_ask=Decimal("0.60")))

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        assert enriched.current_price == Decimal("0.40")
        assert enriched.market_value == Decimal("2.00")

    @pytest.mark.asyncio
    async def test_all_zero_still_unenriched(self) -> None:
        """If all price sources are zero, position remains unenriched."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("5.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(return_value=_market())

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price is None

    @pytest.mark.asyncio
    async def test_bid_still_preferred_when_available(self) -> None:
        """Normal case: bid is used when available (no regression)."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.40"),
            cost_basis=Decimal("4.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                yes_bid=Decimal("0.55"),
                yes_ask=Decimal("0.60"),
                no_bid=Decimal("0.40"),
                no_ask=Decimal("0.45"),
                last_price=Decimal("0.57"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price == Decimal("0.55")


# ── Sub-cent mid-price filtering ──────────────────────────────────────────


class TestSubCentMidFiltering:
    def test_yes_sub_cent_mid_skipped_falls_to_last_price(self) -> None:
        """bid=0, ask=0.01 → mid=0.005 is sub-cent, skip to last_price."""
        m = _market(yes_bid=ZERO, yes_ask=Decimal("0.01"), last_price=Decimal("0.01"))
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.01")

    def test_no_sub_cent_mid_skipped_falls_to_last_price(self) -> None:
        """NO side: bid=0, ask=0.01 → mid=0.005 is sub-cent, skip to complement."""
        m = _market(
            no_bid=ZERO,
            no_ask=Decimal("0.01"),
            yes_ask=Decimal("0.60"),
        )
        # mid=0.005 skipped, complement = 1-0.60 = 0.40
        assert _resolve_price(m, ContractSide.NO) == Decimal("0.40")

    def test_valid_mid_still_used(self) -> None:
        """mid=0.35 (≥ 0.01) is still used as fallback."""
        m = _market(yes_bid=ZERO, yes_ask=Decimal("0.70"))
        assert _resolve_price(m, ContractSide.YES) == Decimal("0.3500")

    @pytest.mark.asyncio
    async def test_near_worthless_position_uses_last_price(self) -> None:
        """bid=0, ask=0.01 enriches with last_price, not the sub-cent mid."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("100"),
            avg_entry_price=Decimal("0.09"),
            cost_basis=Decimal("9.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        # The book Kalshi returns for a near-worthless contract
        get_market = AsyncMock(
            return_value=_market(
                yes_bid=ZERO,
                yes_ask=Decimal("0.01"),
                no_bid=Decimal("0.99"),
                no_ask=Decimal("1.00"),
                last_price=Decimal("0.01"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        assert enriched.current_price == Decimal("0.01")
        assert enriched.market_value == Decimal("1.00")  # 100 x $0.01


# ── Settlement value enrichment ───────────────────────────────────────────


class TestSettlementEnrichment:
    @pytest.mark.asyncio
    async def test_finalized_yes_result_enriches_yes_position(self) -> None:
        """YES contract in a YES-result finalized market → price = $1.00."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("5.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.FINALIZED,
                result="yes",
                settlement_value=Decimal("1.00"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        assert enriched.current_price == Decimal("1.00")
        assert enriched.market_value == Decimal("10.00")
        assert enriched.unrealized_pnl == Decimal("5.00")

    @pytest.mark.asyncio
    async def test_finalized_yes_result_enriches_no_position_at_zero(self) -> None:
        """NO contract in a YES-result finalized market → price = $0.00."""
        pos = Position(
            symbol="TEST:no",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("5.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.FINALIZED,
                result="yes",
                settlement_value=Decimal("1.00"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        assert enriched.current_price == Decimal("0.00")
        assert enriched.market_value == Decimal("0.00")

    @pytest.mark.asyncio
    async def test_finalized_no_result_enriches_no_position(self) -> None:
        """NO contract in a NO-result finalized market → price = $1.00."""
        pos = Position(
            symbol="TEST:no",
            qty=Decimal("5"),
            avg_entry_price=Decimal("0.40"),
            cost_basis=Decimal("2.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.FINALIZED,
                result="no",
                settlement_value=ZERO,
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        assert enriched.current_price == Decimal("1.00")
        assert enriched.market_value == Decimal("5.00")

    @pytest.mark.asyncio
    async def test_closed_market_empty_book_skips_stale_last_price(self) -> None:
        """Closed market with empty order book must not use stale last_price."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("2800"),
            avg_entry_price=Decimal("0.01"),
            cost_basis=Decimal("28.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.CLOSED,
                last_price=Decimal("0.50"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price is None
        assert result[0].unrealized_pnl is None

    @pytest.mark.asyncio
    async def test_enrichment_attaches_resolution_timing(self) -> None:
        """Enriched positions carry the market's close/resolution timing."""
        close = datetime.now(UTC) + timedelta(hours=45)
        resolve = datetime.now(UTC) + timedelta(hours=31)
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.30"),
            cost_basis=Decimal("3.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                yes_bid=Decimal("0.40"),
                close_time=close,
                expected_expiration_time=resolve,
                can_close_early=True,
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert result[0].close_time == close
        assert result[0].expected_expiration_time == resolve
        assert result[0].can_close_early is True

    @pytest.mark.asyncio
    async def test_closed_market_with_book_still_enriches(self) -> None:
        """Closed market that still has bids/asks should use normal pricing."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.30"),
            cost_basis=Decimal("3.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.CLOSED,
                yes_bid=Decimal("0.45"),
                yes_ask=Decimal("0.50"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price == Decimal("0.45")

    @pytest.mark.asyncio
    async def test_closed_market_degenerate_book_uses_last_price(self) -> None:
        """Closed market with degenerate [0, 1] book marks at last_price, not $0.50 mid.

        Once a market closes, Kalshi can return bid=0/ask=1 on both sides. Marked at
        that mid, a NO bought at $0.82 would show a phantom loss while the last trade,
        $0.03, puts it at $0.97.
        """
        pos = Position(
            symbol="TEST:no",
            qty=Decimal("100"),
            avg_entry_price=Decimal("0.82"),
            cost_basis=Decimal("82.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.CLOSED,
                yes_bid=ZERO,
                yes_ask=ONE,
                no_bid=ZERO,
                no_ask=ONE,
                last_price=Decimal("0.03"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        enriched = result[0]
        # NO = 1 - last_price = 0.97, not the degenerate (0+1)/2 = 0.50 mid
        assert enriched.current_price == Decimal("0.97")
        assert enriched.market_value == Decimal("97.00")

    @pytest.mark.asyncio
    async def test_determined_market_uses_settlement(self) -> None:
        """DETERMINED status also triggers settlement pricing."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.80"),
            cost_basis=Decimal("8.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.DETERMINED,
                result="yes",
                settlement_value=Decimal("1.00"),
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price == Decimal("1.00")

    @pytest.mark.asyncio
    async def test_void_result_enriches_at_entry_price(self) -> None:
        """Voided market → refund at cost (zero P&L), not a stale market price."""
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.40"),
            cost_basis=Decimal("4.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.DETERMINED,
                result="void",
                last_price=Decimal("0.90"),  # stale mark must not leak in
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert len(result) == 1
        assert result[0].current_price == Decimal("0.40")
        assert result[0].unrealized_pnl == Decimal("0.00")


class TestSettlementValueFallback:
    """Resolved binary markets without a settlement_value must fall back to $1/$0
    by result (binary /markets payloads often omit it) — not invert to $0/$1."""

    @pytest.mark.asyncio
    async def test_yes_result_no_settlement_value_prices_yes_at_one(self) -> None:
        pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("5.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(status=MarketStatus.FINALIZED, result="yes", settlement_value=ZERO)
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        # Winner must mark at $1.00, not $0.00 from an unset settlement_value.
        assert result[0].current_price == Decimal("1.00")

    @pytest.mark.asyncio
    async def test_yes_result_no_settlement_value_prices_no_at_zero(self) -> None:
        pos = Position(
            symbol="TEST:no",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("5.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.DETERMINED, result="yes", settlement_value=ZERO
            )
        )

        result = await enrich_contract_positions(batch_market_fetcher(get_market), [pos])

        assert result[0].current_price == Decimal("0.00")

    @pytest.mark.asyncio
    async def test_fractional_settlement_value_used_for_both_sides(self) -> None:
        """A scalar/partial settlement (e.g. 0.37) marks YES at the value and NO
        at its complement (1 - value) — guards the cents conversion."""
        yes_pos = Position(
            symbol="TEST:yes",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.20"),
            cost_basis=Decimal("2.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        no_pos = Position(
            symbol="TEST:no",
            qty=Decimal("10"),
            avg_entry_price=Decimal("0.20"),
            cost_basis=Decimal("2.00"),
            realized_pnl=ZERO,
            side=OrderSide.BUY,
        )
        get_market = AsyncMock(
            return_value=_market(
                status=MarketStatus.FINALIZED,
                result="yes",
                settlement_value=Decimal("0.37"),
            )
        )

        result = await enrich_contract_positions(
            batch_market_fetcher(get_market), [yes_pos, no_pos]
        )

        by_symbol = {p.symbol: p for p in result}
        assert by_symbol["TEST:yes"].current_price == Decimal("0.37")
        assert by_symbol["TEST:no"].current_price == Decimal("0.63")
