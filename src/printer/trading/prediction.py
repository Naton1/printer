"""Prediction market domain models — broker-agnostic.

All monetary values are in dollars (Decimal). Kalshi's deprecated integer-cents
fields have been replaced with the ``_dollars`` string fields from the API.

Models that are parsed from Kalshi API responses use ``validation_alias`` on
fields whose API name differs from the model field name.  The converter helpers
``safe_decimal`` and ``kalshi_lower`` are applied as Pydantic ``BeforeValidator``\\s
so that ``Model.model_validate(api_dict)`` works directly. Contract counts are
fixed-point (0.01-contract steps) and stay exact Decimals, fills and positions included.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from pydantic.functional_serializers import PlainSerializer

from printer.support.utils import ONE, ZERO, Dec, dec_str, safe_decimal
from printer.trading.models import UtcDatetimeOpt


def _lowercase_fields(data: Any, keys: Iterable[str]) -> Any:
    """Lowercase specific string fields in a dict (for enum normalization)."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    for key in keys:
        if key in out and isinstance(out[key], str):
            out[key] = out[key].lower()
    return out


if TYPE_CHECKING:
    from printer.trading.models import Position


# ── Kalshi API field converters (used as Pydantic BeforeValidators) ───────


def kalshi_lower(v: object) -> str:
    """Lowercase a string from the Kalshi API (None → empty)."""
    if v is None:
        return ""
    return str(v).lower()


def kalshi_cents(v: object) -> Decimal:
    """Convert an integer-cents value from the Kalshi API to dollars."""
    return safe_decimal(v) / 100


# Annotated types for model fields that accept Kalshi API values.
KalshiDec = Annotated[
    Decimal,
    BeforeValidator(safe_decimal),
    PlainSerializer(dec_str, return_type=str, when_used="json"),
]
KalshiLower = Annotated[str, BeforeValidator(kalshi_lower)]

# Kalshi's contract-count granularity.
_COUNT_STEP = Decimal("0.01")
_CENT = Decimal("0.01")
# Kalshi's wire precision for prices; each market's own grid is coarser or equal.
PRICE_PRECISION = Decimal("0.0001")


def contract_price_str(price: Decimal) -> str:
    """Fixed-point dollars: two places for whole cents ('0.50'), else every digit ('0.845')."""
    return f"{price:.2f}" if price == price.quantize(_CENT) else dec_str(price)


class ContractSide(StrEnum):
    YES = "yes"
    NO = "no"

    @property
    def opposite(self) -> ContractSide:
        match self:
            case ContractSide.YES:
                return ContractSide.NO
            case ContractSide.NO:
                return ContractSide.YES
            case _:
                raise ValueError(f"Unknown contract side: {self}")


def vbook_symbol(ticker: str, side: ContractSide) -> str:
    """Composite key for virtual book: separates YES/NO positions per ticker."""
    return f"{ticker}:{side.value}"


def contract_books(ticker: str) -> list[str]:
    """Both virtual-book symbols of a market ticker (YES and NO)."""
    return [vbook_symbol(ticker, side) for side in ContractSide]


def symbol_covers(filter_symbol: str, symbol: str) -> bool:
    """Whether ``symbol`` falls under an order/fill/settlement filter of ``filter_symbol``.

    A contract book (``TICKER:yes``) matches itself. A bare ticker matches
    itself, both of its contract books, and the markets filed under it as a
    Kalshi series or event prefix (``KXSAMPLEGAS`` covers ``KXSAMPLEGAS-27FEB26-T5.4:no``).
    """
    if is_prediction_vbook_symbol(filter_symbol):
        return symbol == filter_symbol
    return symbol in (filter_symbol, *contract_books(filter_symbol)) or symbol.startswith(
        f"{filter_symbol}-"
    )


def parse_vbook_symbol(vbook_symbol: str) -> tuple[str, ContractSide]:
    """Extract ticker and side from a composite virtual book symbol."""
    ticker, side_str = vbook_symbol.rsplit(":", 1)
    return ticker, ContractSide(side_str)


def market_ticker(symbol: str) -> str:
    """The market ticker of a contract book ('TICKER:yes' -> 'TICKER'); other input unchanged."""
    return parse_vbook_symbol(symbol)[0] if is_prediction_vbook_symbol(symbol) else symbol


def is_prediction_vbook_symbol(symbol: str) -> bool:
    """Local format check: vbook prediction symbols are ``TICKER:yes|no``.

    Validates structure (non-empty ticker + a valid side suffix) so that
    stray ``:``-containing strings don't slip through. ``classify_symbol``
    answers the broader question of which market a symbol belongs to.
    """
    if ":" not in symbol:
        return False
    ticker, _, side = symbol.rpartition(":")
    return bool(ticker) and side in {s.value for s in ContractSide}


def decompose_contract_positions(
    positions: list[Position],
) -> tuple[dict[str, tuple[str, ContractSide]], list[str]]:
    """Parse composite vbook symbols from positions into (symbol_map, unique_tickers).

    Returns:
        symbol_map: Maps composite symbol → (ticker, side).
        unique_tickers: Deduplicated ticker list preserving insertion order.
    """
    symbol_map: dict[str, tuple[str, ContractSide]] = {}
    unique_tickers: dict[str, None] = {}
    for p in positions:
        if not is_prediction_vbook_symbol(p.symbol):
            continue
        ticker, side = parse_vbook_symbol(p.symbol)
        symbol_map[p.symbol] = (ticker, side)
        unique_tickers[ticker] = None
    return symbol_map, list(unique_tickers)


class MarketResult(StrEnum):
    YES = "yes"
    NO = "no"
    SCALAR = "scalar"
    VOID = "void"


class ContractAction(StrEnum):
    BUY = "buy"
    SELL = "sell"


class ContractOrderType(StrEnum):
    LIMIT = "limit"
    MARKET = "market"  # deprecated by Kalshi, but returned on historical orders


class ContractTimeInForce(StrEnum):
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"


class ContractOrderStatus(StrEnum):
    RESTING = "resting"
    CANCELED = "canceled"
    EXECUTED = "executed"


class MarketStatus(StrEnum):
    INITIALIZED = "initialized"
    INACTIVE = "inactive"
    ACTIVE = "active"
    CLOSED = "closed"
    DETERMINED = "determined"
    DISPUTED = "disputed"
    AMENDED = "amended"
    FINALIZED = "finalized"


# The outcome is known: DETERMINED when the result is decided, FINALIZED when
# money moves. DISPUTED/AMENDED are intermediate churn.
RESOLVED_MARKET_STATUSES = frozenset({MarketStatus.DETERMINED, MarketStatus.FINALIZED})


class Event(BaseModel):
    """A prediction market event (e.g. '2024 US Presidential Election').

    Can be parsed directly from Kalshi API dicts via ``Event.model_validate(d)``.
    """

    model_config = ConfigDict(populate_by_name=True)

    event_ticker: str = ""
    series_ticker: str = ""
    title: str = ""
    category: str = ""
    sub_title: str = ""
    mutually_exclusive: bool = False


class Market(BaseModel):
    """A single prediction market within an event.

    Prices are in dollars (e.g. 0.55 = 55 cents).
    Can be parsed directly from Kalshi API dicts via ``Market.model_validate(d)``.
    """

    model_config = ConfigDict(populate_by_name=True)

    ticker: str = ""
    event_ticker: str = ""
    title: str = ""
    yes_sub_title: str = ""
    no_sub_title: str = ""
    rules_primary: str = ""
    status: MarketStatus = MarketStatus.ACTIVE
    market_type: KalshiLower = "binary"  # "binary" or "scalar"
    yes_bid: KalshiDec = Field(default=ZERO, validation_alias="yes_bid_dollars")
    yes_ask: KalshiDec = Field(default=ZERO, validation_alias="yes_ask_dollars")
    no_bid: KalshiDec = Field(default=ZERO, validation_alias="no_bid_dollars")
    no_ask: KalshiDec = Field(default=ZERO, validation_alias="no_ask_dollars")
    last_price: KalshiDec = Field(default=ZERO, validation_alias="last_price_dollars")
    previous_price: KalshiDec = Field(default=ZERO, validation_alias="previous_price_dollars")
    volume: KalshiDec = Field(default=ZERO, validation_alias="volume_fp")
    volume_24h: KalshiDec = Field(default=ZERO, validation_alias="volume_24h_fp")
    open_interest: KalshiDec = Field(default=ZERO, validation_alias="open_interest_fp")
    open_time: UtcDatetimeOpt = None
    close_time: UtcDatetimeOpt = None
    expected_expiration_time: UtcDatetimeOpt = None
    can_close_early: bool = False
    settlement_value: KalshiDec = Field(default=ZERO, validation_alias="settlement_value_dollars")
    result: KalshiLower = ""
    exchange_index: int | None = None
    # Splits settled markets between Kalshi's live and archive endpoints; not shown to agents.
    settlement_ts: UtcDatetimeOpt = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _normalize_enums(cls, data: Any) -> Any:
        return _lowercase_fields(data, ("status",))

    @property
    def yes_mid(self) -> Decimal:
        return ((self.yes_bid + self.yes_ask) / 2).quantize(Decimal("0.0001"))

    @property
    def no_mid(self) -> Decimal:
        return ((self.no_bid + self.no_ask) / 2).quantize(Decimal("0.0001"))

    @property
    def implied_probability(self) -> Decimal:
        """Implied probability from yes mid price (already 0-1 in dollars)."""
        return self.yes_mid.quantize(Decimal("0.01"))


class MarketDetail(Market):
    """A single market with its full settlement terms.

    Kept off the listing rows: secondary rules run to thousands of characters,
    and category needs a second request (Kalshi carries it on the event).
    """

    rules_secondary: str = ""
    category: str = ""


class MarketMatch(BaseModel):
    """An open market a text search matched; ``volume`` counts each contract traded once."""

    ticker: str
    event_ticker: str
    series_ticker: str
    title: str
    category: str
    volume: Decimal
    yes_bid: Decimal
    yes_ask: Decimal
    implied_probability: Decimal
    close_time: UtcDatetimeOpt


class MarketQuote(BaseModel):
    """Lightweight price snapshot — ticker + prices + volume only."""

    model_config = ConfigDict(populate_by_name=True)

    ticker: str = ""
    yes_bid: KalshiDec = Field(default=ZERO, validation_alias="yes_bid_dollars")
    yes_ask: KalshiDec = Field(default=ZERO, validation_alias="yes_ask_dollars")
    no_bid: KalshiDec = Field(default=ZERO, validation_alias="no_bid_dollars")
    no_ask: KalshiDec = Field(default=ZERO, validation_alias="no_ask_dollars")
    last_price: KalshiDec = Field(default=ZERO, validation_alias="last_price_dollars")
    previous_price: KalshiDec = Field(default=ZERO, validation_alias="previous_price_dollars")
    volume: KalshiDec = Field(default=ZERO, validation_alias="volume_fp")
    volume_24h: KalshiDec = Field(default=ZERO, validation_alias="volume_24h_fp")
    open_interest: KalshiDec = Field(default=ZERO, validation_alias="open_interest_fp")


class Orderbook(BaseModel):
    """Buy-side order book depth for a market.

    ``yes_bids`` and ``no_bids`` are lists of (price_dollars, quantity) tuples.
    Quantity is in contracts and can be fractional — Kalshi resting orders go
    down to 0.01 contracts.
    """

    ticker: str
    yes_bids: list[tuple[Dec, Dec]] = []  # (price_dollars, quantity)
    no_bids: list[tuple[Dec, Dec]] = []  # (price_dollars, quantity)


class ContractOrderRequest(BaseModel):
    """Request to place a contract order."""

    ticker: str
    action: ContractAction
    side: ContractSide
    count: Dec
    yes_price: Dec  # dollars, sent as given; the exchange enforces the market's grid
    tif: ContractTimeInForce = ContractTimeInForce.GTC
    client_order_id: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.count <= 0:
            raise ValueError("count must be positive")
        if self.count != self.count.quantize(_COUNT_STEP):
            raise ValueError("count must be in 0.01-contract steps")
        if not ZERO < self.yes_price < ONE:
            raise ValueError("yes_price must be between 0 and 1 dollars, exclusive")
        if self.yes_price != self.yes_price.quantize(PRICE_PRECISION):
            raise ValueError("yes_price can have at most 4 decimal places")
        return self


class PriceBand(BaseModel):
    """One band of a market's price grid (Kalshi ``price_ranges``)."""

    start: KalshiDec
    end: KalshiDec
    step: KalshiDec


def off_grid_neighbors(
    price: Decimal, bands: list[PriceBand]
) -> tuple[Decimal, list[Decimal]] | None:
    """The grid step at an off-grid *price* and its nearest valid prices; None when on the grid."""
    for band in bands:
        if band.start <= price <= band.end:
            below = band.start + (price - band.start) // band.step * band.step
            if below == price:
                return None
            return band.step, [p for p in (below, below + band.step) if ZERO < p < ONE]
    return None


class ContractOrder(BaseModel):
    """An order returned from the broker.

    Can be parsed directly from Kalshi API dicts via
    ``ContractOrder.model_validate(d)``. On reads, ``action``/``side`` describe
    Kalshi's single YES-leg book (a buy NO reads back as a sell YES), so the
    contract an order holds comes from the order's own record, not from here.
    """

    model_config = ConfigDict(populate_by_name=True)

    order_id: str = ""
    ticker: str = ""
    action: ContractAction = ContractAction.BUY
    side: ContractSide = ContractSide.YES
    # The contract the order acquires; fill costs are in its dollars.
    outcome_side: ContractSide | None = Field(default=None, exclude=True)
    type: ContractOrderType = ContractOrderType.LIMIT
    status: ContractOrderStatus = ContractOrderStatus.RESTING
    yes_price: KalshiDec = Field(default=ZERO, validation_alias="yes_price_dollars")
    no_price: KalshiDec = Field(default=ZERO, validation_alias="no_price_dollars")
    count: KalshiDec = Field(default=ZERO, validation_alias="initial_count_fp")
    remaining_count: KalshiDec = Field(default=ZERO, validation_alias="remaining_count_fp")
    filled_count: KalshiDec = Field(default=ZERO, validation_alias="fill_count_fp")
    taker_fill_cost: KalshiDec = Field(default=ZERO, validation_alias="taker_fill_cost_dollars")
    maker_fill_cost: KalshiDec = Field(default=ZERO, validation_alias="maker_fill_cost_dollars")
    taker_fees: KalshiDec = Field(default=ZERO, validation_alias="taker_fees_dollars")
    maker_fees: KalshiDec = Field(default=ZERO, validation_alias="maker_fees_dollars")
    client_order_id: str | None = None
    created_time: UtcDatetimeOpt = None
    expiration_time: UtcDatetimeOpt = None
    last_update_time: UtcDatetimeOpt = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_enums(cls, data: Any) -> Any:
        data = _lowercase_fields(data, ("action", "side", "outcome_side", "type", "status"))
        if isinstance(data, dict) and data.get("outcome_side") == "":
            data["outcome_side"] = None
        return data

    def fill_price_for(self, held_side: ContractSide) -> Decimal | None:
        """Average fill price per contract of ``held_side``, or None if unfilled.

        A buy of ``held_side`` acquires it; a sell of it acquires the opposite
        contract, whose dollars are the complement.
        """
        if self.filled_count <= 0:
            return None
        if self.outcome_side is None:
            msg = f"Kalshi order {self.order_id} has fills but no outcome_side"
            raise ValueError(msg)
        raw = (self.taker_fill_cost + self.maker_fill_cost) / self.filled_count
        return raw if self.outcome_side == held_side else ONE - raw

    @property
    def total_fees(self) -> Decimal:
        """Total fees charged on this order (taker + maker)."""
        return self.taker_fees + self.maker_fees


class ContractPosition(BaseModel):
    """A contract position in a market.

    Derived from the API's MarketPosition where ``position_fp`` is the net count:
    positive = YES contracts held, negative = NO contracts held.
    Can be parsed directly via ``ContractPosition.model_validate(api_dict)``.
    """

    model_config = ConfigDict(populate_by_name=True)

    ticker: str = ""
    yes_count: Dec = ZERO
    no_count: Dec = ZERO
    market_exposure: KalshiDec = Field(default=ZERO, validation_alias="market_exposure_dollars")
    realized_pnl: KalshiDec = Field(default=ZERO, validation_alias="realized_pnl_dollars")
    total_traded: KalshiDec = Field(default=ZERO, validation_alias="total_traded_dollars")
    fees_paid: KalshiDec = Field(default=ZERO, validation_alias="fees_paid_dollars")

    @model_validator(mode="before")
    @classmethod
    def _derive_counts_from_position(cls, data: Any) -> Any:
        """Derive yes_count/no_count from the API's net position_fp field."""
        if isinstance(data, dict) and "position_fp" in data:
            net = safe_decimal(data.get("position_fp"))
            data = {**data, "yes_count": max(ZERO, net), "no_count": max(ZERO, -net)}
        return data


class Fill(BaseModel):
    """A trade execution fill.

    Accepts both fills-endpoint names (``yes_price_dollars``) and
    field names (``yes_price``) via ``populate_by_name``.
    """

    model_config = ConfigDict(populate_by_name=True)

    fill_id: str = ""
    trade_id: str = ""
    ticker: str = ""
    side: ContractSide = ContractSide.YES
    action: ContractAction = ContractAction.BUY
    count: KalshiDec = Field(default=ZERO, validation_alias="count_fp")
    yes_price: KalshiDec = Field(default=ZERO, validation_alias="yes_price_dollars")
    no_price: KalshiDec = Field(default=ZERO, validation_alias="no_price_dollars")
    created_time: UtcDatetimeOpt = None
    order_id: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_enums(cls, data: Any) -> Any:
        return _lowercase_fields(data, ("action", "side"))


class Trade(BaseModel):
    """A public market trade.

    Unlike ``Fill`` (which is account-specific and includes ``order_id``),
    a trade is a market-level event showing any participant's execution.
    Can be parsed directly via ``Trade.model_validate(api_dict)``.
    """

    model_config = ConfigDict(populate_by_name=True)

    trade_id: str = ""
    ticker: str = ""
    # Kalshi is replacing ``taker_side``, read when this is absent; both mean the same.
    taker_side: ContractSide = Field(
        default=ContractSide.YES, validation_alias="taker_outcome_side"
    )
    count: KalshiDec = Field(default=ZERO, validation_alias="count_fp")
    yes_price: KalshiDec = Field(default=ZERO, validation_alias="yes_price_dollars")
    no_price: KalshiDec = Field(default=ZERO, validation_alias="no_price_dollars")
    created_time: UtcDatetimeOpt = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_enums(cls, data: Any) -> Any:
        return _lowercase_fields(data, ("taker_outcome_side", "taker_side"))


class Balance(BaseModel):
    """Account balance."""

    balance: Dec  # dollars (available cash)
    portfolio_value: Dec  # dollars (value of positions held)

    @property
    def total_value(self) -> Decimal:
        """Total account value (cash + positions)."""
        return self.balance + self.portfolio_value


class Candlestick(BaseModel):
    """OHLCV candlestick for a market."""

    ticker: str
    end_period_ts: int  # Unix epoch seconds
    open: Dec
    high: Dec
    low: Dec
    close: Dec
    volume: Dec


class SettlementSource(BaseModel):
    """Source of settlement authority.

    Fields default to empty string, so ``SettlementSource.model_validate(d)``
    handles missing/None values from the API.
    """

    name: str = ""
    url: str = ""


class Series(BaseModel):
    """A recurring market series template.

    Can be parsed directly via ``Series.model_validate(api_dict)``.
    """

    model_config = ConfigDict(populate_by_name=True)

    ticker: str = ""
    frequency: str = ""
    title: str = ""
    category: str = ""
    tags: list[str] = []
    settlement_sources: list[SettlementSource] = []
    contract_url: str = ""
    contract_terms_url: str = ""
    fee_type: str = ""
    fee_multiplier: KalshiDec = Field(default=ONE)
    additional_prohibitions: list[str] = []
    volume: Dec | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_api_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        # Coerce None lists to empty
        for key in ("settlement_sources", "additional_prohibitions", "tags"):
            if out.get(key) is None:
                out[key] = []
        # volume_fp → volume (None stays None)
        if "volume_fp" in out:
            raw = out.pop("volume_fp")
            out.setdefault("volume", safe_decimal(raw) if raw is not None else None)
        return out


class Settlement(BaseModel):
    """A market settlement record.

    Can be parsed directly via ``Settlement.model_validate(api_dict)``.
    Note: ``yes_total_cost``, ``no_total_cost``, and ``revenue`` arrive as
    integer cents from the API and are converted to dollars.
    """

    model_config = ConfigDict(populate_by_name=True)

    ticker: str = ""
    event_ticker: str = ""
    market_result: str = ""  # 'yes', 'no', 'scalar', 'void'
    yes_count: Dec = ZERO
    yes_total_cost: Dec = ZERO  # dollars
    no_count: Dec = ZERO
    no_total_cost: Dec = ZERO  # dollars
    revenue: Dec = ZERO  # dollars
    settled_time: UtcDatetimeOpt = None
    fee_cost: KalshiDec = Field(default=ZERO)  # already dollars in API
    value: int | None = None  # payout per YES contract in cents (API hasn't changed this)

    @model_validator(mode="before")
    @classmethod
    def _normalize_api_fields(cls, data: Any) -> Any:
        """Convert API fields: _fp counts → Decimal, integer cents → dollars."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        # Fixed-point counts
        for api_key, field in (("yes_count_fp", "yes_count"), ("no_count_fp", "no_count")):
            if api_key in out:
                out.setdefault(field, safe_decimal(out.pop(api_key)))
        # Dollar fields (preferred over deprecated cents fields)
        for api_key, field in (
            ("yes_total_cost_dollars", "yes_total_cost"),
            ("no_total_cost_dollars", "no_total_cost"),
        ):
            if api_key in out:
                out[field] = safe_decimal(out.pop(api_key))
        # Integer cents → dollars (deprecated fallback + revenue which has no _dollars variant)
        for key in ("yes_total_cost", "no_total_cost", "revenue"):
            if key in out and not isinstance(out[key], Decimal):
                out[key] = kalshi_cents(out[key])
        return out
