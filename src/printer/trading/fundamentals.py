"""Pydantic domain models for FMP (Financial Modeling Prep) API responses."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from printer.support.utils import ZERO, opt_decimal, safe_decimal

FmpDec = Annotated[Decimal, BeforeValidator(safe_decimal)]
OptFmpDec = Annotated[Decimal | None, BeforeValidator(opt_decimal)]


def _to_int(v: Any) -> int:
    """Coerce to int — FMP sometimes returns fractional float strings for volume."""
    return int(safe_decimal(v))  # via Decimal so string-floats ("1234.0") don't crash


def _to_opt_int(v: Any) -> int | None:
    """Convert to int, handling string representations and None."""
    d = opt_decimal(v)
    return int(d) if d is not None else None


CoercedInt = Annotated[int, BeforeValidator(_to_int)]
OptInt = Annotated[int | None, BeforeValidator(_to_opt_int)]


class _FmpModel(BaseModel):
    """Base for FMP response models.

    FMP returns an explicit null for fields it has no value for; treat that exactly
    like an absent key so each field falls back to its declared default. Non-null
    values still go through normal validation (and can still fail).
    """

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _null_as_absent(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


class CompanyProfile(_FmpModel):
    """Company fundamental snapshot."""

    symbol: str = ""
    company_name: str = Field(default="", validation_alias="companyName")
    price: FmpDec = ZERO
    change: FmpDec = ZERO
    change_percentage: OptFmpDec = Field(default=None, validation_alias="changePercentage")
    market_cap: FmpDec = Field(default=ZERO, validation_alias="marketCap")
    sector: str = ""
    industry: str = ""
    exchange: str = ""
    exchange_full_name: str = Field(default="", validation_alias="exchangeFullName")
    country: str = ""
    description: str = ""
    ceo: str | None = None
    website: str | None = None
    ipo_date: str | None = Field(default=None, validation_alias="ipoDate")
    employees: OptInt = Field(default=None, validation_alias="fullTimeEmployees")
    beta: OptFmpDec = None
    volume: CoercedInt = 0
    average_volume: CoercedInt = Field(default=0, validation_alias="averageVolume")
    last_dividend: FmpDec = Field(default=ZERO, validation_alias="lastDividend")
    range: str = ""
    is_etf: bool = Field(default=False, validation_alias="isEtf")
    is_actively_trading: bool = Field(default=True, validation_alias="isActivelyTrading")


class EarningsEvent(_FmpModel):
    """Earnings calendar entry — upcoming or recent report."""

    date: str = ""
    symbol: str = ""
    eps_actual: OptFmpDec = Field(default=None, validation_alias="epsActual")
    eps_estimated: OptFmpDec = Field(default=None, validation_alias="epsEstimated")
    revenue_actual: OptFmpDec = Field(default=None, validation_alias="revenueActual")
    revenue_estimated: OptFmpDec = Field(default=None, validation_alias="revenueEstimated")
    last_updated: str | None = Field(default=None, validation_alias="lastUpdated")


def parse_calendar_date(date_str: str) -> tuple[datetime, bool] | None:
    """Parse an FMP calendar date as UTC: ``(datetime, has_time)`` or None."""
    for fmt, has_time in (("%Y-%m-%d %H:%M:%S", True), ("%Y-%m-%d", False)):
        try:
            return datetime.strptime(date_str, fmt).replace(tzinfo=UTC), has_time
        except ValueError:
            continue
    return None


def calendar_released(date_str: str, now: datetime) -> bool:
    """Whether a calendar timestamp is already past.

    Date-only rows (earnings) are never called released — without a
    time-of-day, "released" would be wrong for most of the trading day.
    """
    parsed = parse_calendar_date(date_str)
    return parsed is not None and parsed[1] and parsed[0] <= now


class EconomicEvent(_FmpModel):
    """Economic calendar entry — upcoming or recent macro event."""

    date: str = ""
    country: str = ""
    event: str = ""
    previous: OptFmpDec = None
    estimate: OptFmpDec = None
    actual: OptFmpDec = None
    currency: str = ""
    change: OptFmpDec = None
    change_percentage: OptFmpDec = Field(default=None, validation_alias="changePercentage")
    impact: str = ""
    unit: str | None = None

    def as_of(self, now: datetime) -> EconomicEvent:
        """The event as known at ``now``: nothing is released before its time.

        FMP moves a recurring event's row to its next release date and carries
        the earlier print (a prior estimate or a preview release) along."""
        if calendar_released(self.date, now):
            return self
        return self.model_copy(update={"actual": None, "change": None, "change_percentage": None})


class ScreenerResult(_FmpModel):
    """Stock screener hit."""

    symbol: str = ""
    company_name: str = Field(default="", validation_alias="companyName")
    market_cap: FmpDec = Field(default=ZERO, validation_alias="marketCap")
    sector: str = ""
    industry: str = ""
    beta: OptFmpDec = None
    price: FmpDec = ZERO
    last_annual_dividend: OptFmpDec = Field(default=None, validation_alias="lastAnnualDividend")
    volume: CoercedInt = 0
    average_volume: CoercedInt = Field(default=0, validation_alias="avgVolume")
    exchange: str = ""
    exchange_short_name: str = Field(default="", validation_alias="exchangeShortName")
    country: str = ""
    is_etf: bool = Field(default=False, validation_alias="isEtf")


class InsiderTrade(_FmpModel):
    """SEC Form 4 insider transaction."""

    symbol: str = ""
    transaction_date: str = Field(default="", validation_alias="transactionDate")
    reporting_cik: str = Field(default="", validation_alias="reportingCik")
    reporting_name: str = Field(default="", validation_alias="reportingName")
    transaction_type: str = Field(default="", validation_alias="transactionType")
    securities_transacted: CoercedInt = Field(default=0, validation_alias="securitiesTransacted")
    securities_owned: CoercedInt = Field(default=0, validation_alias="securitiesOwned")
    security_name: str = Field(default="", validation_alias="securityName")
    price: OptFmpDec = None
    url: str = ""


class CongressionalTrade(_FmpModel):
    """A US Senator's or Representative's stock trade disclosed under the STOCK Act."""

    chamber: str = ""  # "senate" or "house" — set by the client from the source endpoint
    politician_name: str = ""
    office: str = ""
    district: str = ""
    symbol: str = ""
    asset_description: str = Field(default="", validation_alias="assetDescription")
    asset_type: str = Field(default="", validation_alias="assetType")
    owner: str = ""  # who holds it: Self, Spouse, Joint, Child
    transaction_type: str = Field(default="", validation_alias="type")  # Purchase / Sale / Exchange
    transaction_date: str = Field(default="", validation_alias="transactionDate")
    disclosure_date: str = Field(default="", validation_alias="disclosureDate")
    amount_range: str = Field(default="", validation_alias="amount")  # e.g. "$1,001 - $15,000"
    url: str = Field(default="", validation_alias="link")

    @model_validator(mode="before")
    @classmethod
    def _compose_name(cls, data: Any) -> Any:
        """Build politician_name from FMP's split firstName/lastName fields."""
        if isinstance(data, dict) and not data.get("politician_name"):
            name = f"{data.get('firstName') or ''} {data.get('lastName') or ''}".strip()
            data = {**data, "politician_name": name or data.get("office") or ""}
        return data


class IncomeStatement(_FmpModel):
    """Quarterly or annual income statement."""

    date: str = ""
    symbol: str = ""
    period: str = ""
    fiscal_year: str = Field(default="", validation_alias="fiscalYear")
    reported_currency: str = Field(default="USD", validation_alias="reportedCurrency")
    filing_date: str | None = Field(default=None, validation_alias="filingDate")
    revenue: FmpDec = ZERO
    cost_of_revenue: FmpDec = Field(default=ZERO, validation_alias="costOfRevenue")
    gross_profit: FmpDec = Field(default=ZERO, validation_alias="grossProfit")
    research_and_development_expenses: FmpDec = Field(
        default=ZERO, validation_alias="researchAndDevelopmentExpenses"
    )
    selling_general_and_administrative_expenses: FmpDec = Field(
        default=ZERO, validation_alias="sellingGeneralAndAdministrativeExpenses"
    )
    operating_expenses: FmpDec = Field(default=ZERO, validation_alias="operatingExpenses")
    operating_income: FmpDec = Field(default=ZERO, validation_alias="operatingIncome")
    interest_expense: FmpDec = Field(default=ZERO, validation_alias="interestExpense")
    ebitda: FmpDec = ZERO
    ebit: FmpDec = ZERO
    net_income: FmpDec = Field(default=ZERO, validation_alias="netIncome")
    eps: FmpDec = ZERO
    eps_diluted: FmpDec = Field(default=ZERO, validation_alias="epsDiluted")
    weighted_average_shs_out: FmpDec = Field(default=ZERO, validation_alias="weightedAverageShsOut")
    weighted_average_shs_out_dil: FmpDec = Field(
        default=ZERO, validation_alias="weightedAverageShsOutDil"
    )
