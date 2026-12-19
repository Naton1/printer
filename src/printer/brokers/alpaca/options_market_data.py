"""Async wrapper around the Alpaca Options Market Data REST API.

Inherits the standard quote / bar / snapshot pipeline from
``BaseMarketDataClient`` (against ``OPTIONS_PATHS``) and swaps in
``parse_option_snapshot`` so returned snapshots carry Greeks/IV and parsed
OCC contract metadata.  Adds ``get_chain(underlying, ...)`` for the
per-underlying chain endpoint.

The multi-symbol latest-quote endpoint at ``/v1beta1/options/quotes/latest?
symbols=...`` matches the base class shape, so ``get_latest_quote(s)`` work
without override.
"""

from decimal import Decimal
from typing import Any

from printer.brokers.alpaca.data_common import (
    OPTIONS_PATHS,
    BaseMarketDataClient,
    parse_option_snapshot,
)
from printer.config import Settings
from printer.support.types import OptionType
from printer.trading.models import OptionSnapshot


class OptionsMarketDataClient(BaseMarketDataClient):
    """Alpaca options market-data client with chain discovery."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            settings,
            paths=OPTIONS_PATHS,
            component="options_market_data",
            snapshot_parser=parse_option_snapshot,
        )

    async def get_chain(
        self,
        underlying: str,
        *,
        expiration_date: str | None = None,
        option_type: OptionType | None = None,
        strike_min: Decimal | None = None,
        strike_max: Decimal | None = None,
        limit: int = 100,
    ) -> list[OptionSnapshot]:
        """Fetch a single page of the option chain for ``underlying``.

        Returns one ``OptionSnapshot`` per contract with Greeks/IV populated.
        Filters narrow the chain server-side; without them, returns the
        front-month chain.

        Single page only — caller should narrow the chain via expiration_date
        / strike_min / strike_max rather than walking pagination.  Alpaca caps
        ``limit`` at 1000 per request; chains exceeding that are an indication
        the caller should filter more aggressively.
        """
        path = f"/v1beta1/options/snapshots/{underlying}"
        params: dict[str, Any] = {"limit": limit}
        if expiration_date is not None:
            params["expiration_date"] = expiration_date
        if option_type is not None:
            params["type"] = option_type
        if strike_min is not None:
            params["strike_price_gte"] = str(strike_min)
        if strike_max is not None:
            params["strike_price_lte"] = str(strike_max)
        data = await self._get(path, params=params)
        snapshots = data.get("snapshots") or {}
        contracts = [parse_option_snapshot(occ, snap) for occ, snap in snapshots.items()]
        # Fail fast on truncation — downstream Greek aggregation / ITM probability
        # math would otherwise treat a partial chain as authoritative. Name
        # raising `limit` first: it is the remedy that always works (limit is a
        # page size), while narrowing may still overflow a small page.
        if data.get("next_page_token"):
            raise ValueError(
                f"option chain for {underlying} truncated at {limit} contracts — "
                "raise limit (max 1000), or narrow with expiration_date / "
                "strike_min / strike_max"
            )
        return contracts
