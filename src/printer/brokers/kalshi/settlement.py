"""Settlement payout math for Kalshi prediction markets.

Shared by reconciliation (records realized settlements) and enrichment (marks
resolved positions) so both price a settled market the same way.
"""

from decimal import Decimal

from printer.support.utils import ONE, ZERO
from printer.trading.prediction import ContractSide, MarketResult


def settlement_price(
    market_result: str,
    held_side: ContractSide,
    *,
    avg_entry_price: Decimal,
    settlement_value: Decimal | None = None,
) -> Decimal | None:
    """Compute the per-contract payout for a settled market.

    A void market refunds at cost: the payout is *avg_entry_price*, so P&L is
    zero whatever *settlement_value* says.

    When *settlement_value* is provided (the per-YES-contract payout in dollars,
    e.g. ``Decimal("0.73")``), YES holders receive it and NO holders receive its
    complement ``1 - value``.

    Falls back to $1/$0 for standard binary yes/no results when the settlement
    value is not available.

    Returns None for an unknown result without a settlement value.
    """
    if market_result == MarketResult.VOID:
        return avg_entry_price

    # Use actual settlement value when available
    if settlement_value is not None:
        return settlement_value if held_side == ContractSide.YES else ONE - settlement_value

    # Fallback to binary 0/1 for standard yes/no results
    if market_result == MarketResult.YES:
        return ONE if held_side == ContractSide.YES else ZERO
    if market_result == MarketResult.NO:
        return ONE if held_side == ContractSide.NO else ZERO
    return None  # unknown result — skip
