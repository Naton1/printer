"""Structured numeric triggers extracted by the optimizer for the Tier 1 fast path."""

from __future__ import annotations

from decimal import Decimal
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from printer.mcp.tools.research.truth_social import DEFAULT_ACCT as _DEFAULT_TRUTH_SOCIAL_ACCT
from printer.support.text import truncate
from printer.support.types import FeedSource, MarketType
from printer.support.utils import symbols_list

# Keeps a long relevance_query from dominating the agent-facing watch phrase.
_RELEVANCE_DESCRIBE_CLIP = 60


class PriceTrigger(BaseModel):
    """Fires when a stock, crypto or prediction-market quote crosses a price level."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    market: Literal[MarketType.STOCKS, MarketType.CRYPTO, MarketType.PREDICTION] = Field(
        description="Which market the symbol/ticker belongs to."
    )
    symbol: str = Field(
        description="Stock ticker (e.g. 'SPY'), crypto pair (e.g. 'BTC/USD'), "
        "or prediction-market ticker.",
    )
    contract_side: Literal["yes", "no"] | None = Field(
        default=None,
        description="Prediction markets only — which side of the contract. "
        "Required for market='prediction'; must be None for stocks/crypto.",
    )
    price_side: Literal["bid", "ask", "mid"] = Field(
        description="Which side of the quote to compare. 'mid' is the safest "
        "default for prompts that don't specify (least flicker-prone).",
    )
    direction: Literal["above", "below"] = Field(
        description="Comparison direction: 'above' fires when observed > threshold; "
        "'below' fires when observed < threshold."
    )
    threshold: Decimal = Field(
        gt=Decimal("0"),
        description="Price level to compare against. For prediction markets, "
        "must be in (0, 1] (probability/dollar form, 0.30 == 30¢).",
    )
    regular_hours_only: bool = Field(
        default=False,
        description="Stocks only — evaluate this level only during regular market "
        "hours; pre-market, after-hours, and overnight quotes never fire it.",
    )

    @field_validator("contract_side", mode="before")
    @classmethod
    def _lowercase_contract_side(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("price_side", "direction", "market", mode="before")
    @classmethod
    def _lowercase_str(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _check_market_shape(self) -> PriceTrigger:
        if self.market == MarketType.PREDICTION:
            if self.contract_side is None:
                msg = "Prediction markets require contract_side ('yes' or 'no')"
                raise ValueError(msg)
            if not (Decimal("0") < self.threshold <= Decimal("1")):
                msg = f"Prediction markets threshold must be in (0, 1], got {self.threshold}"
                raise ValueError(msg)
        else:
            if self.contract_side is not None:
                msg = f"contract_side is only valid for market='prediction', got {self.market}"
                raise ValueError(msg)
        if self.regular_hours_only and self.market != MarketType.STOCKS:
            msg = f"regular_hours_only is only valid for market='stocks', got {self.market}"
            raise ValueError(msg)
        return self

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        side = f" {self.contract_side.upper()}" if self.contract_side else ""
        hours = " (regular hours)" if self.regular_hours_only else ""
        return f"{self.symbol}{side} {self.price_side} {self.direction} {self.threshold}{hours}"


# Polls the session's fill_events since the watcher started; fires on the first new row.
class OrderFillTrigger(BaseModel):
    """Fires when one of the agent's orders fills, even partially, after the watcher starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str | None = Field(
        default=None,
        description="Optional symbol filter — fire only on fills for this symbol. "
        "Leave None for any of the agent's orders.",
    )

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        return f"{self.symbol} order fills" if self.symbol else "any order fill"


class OrderTerminalTrigger(BaseModel):
    """Fires when one of the agent's orders reaches a final status.

    Final means the order is done — filled, canceled, expired, rejected, or
    otherwise terminal — including transitions that produce no fill event
    (a cancel completing, a day order expiring unfilled). ``symbol``
    optionally narrows the filter.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str | None = Field(
        default=None,
        description="Optional symbol filter — fire only when this symbol's orders "
        "reach a final status. Leave None for any of the agent's orders.",
    )

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        scope = f"{self.symbol} orders" if self.symbol else "any order"
        return f"{scope} reaching a final status (fill/cancel/expiry)"


# Add a new feed source by extending the ``FeedSource`` enum, adding a
# variant class below (choosing its ``advisor_fail_open`` policy), registering
# it in the ``FeedPollTrigger`` union, adding a poller in
# ``feed_pollers.FEED_POLLERS`` and a spawn baseline in ``FEED_BASELINES``,
# and teaching the watcher-optimizer prompt when to emit it.


class _FeedPollTriggerBase(BaseModel):
    """Shared fields for all feed-poll trigger variants.

    Concrete variants extend this with the discriminator (``feed``) plus any
    feed-specific fields. ``relevance_query``, when set, runs each new item
    through the embedding gate and only fires on matches; leave None to fire
    on every new item (sensible for curated sources like a specific Truth
    Social account, dangerous for firehoses).

    Cursor management is fully framework-handled: at watcher spawn the
    coordinator initializes the baseline (Truth Social fetches the latest
    post id; Alpaca news uses the watcher's start timestamp; Kalshi
    resolution snapshots current market statuses) so the first poll captures
    everything that arrives during the spawn → first-poll gap. Agents don't
    track post ids.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Advisor failure policy for candidates from this feed. News-like feeds
    # fail closed: a candidate the advisor can't verify is suppressed (the
    # Tier-2 LLM watcher still covers the condition at its slower cadence) —
    # measured feed fires are overwhelmingly advisor-vetoed junk, so an
    # unverified fire is almost always a wasted wake. Event-fact feeds
    # (resolutions) fail open: they report deterministic events the agent
    # explicitly subscribed to, closer to an order fill than a headline.
    advisor_fail_open: ClassVar[bool] = False

    relevance_query: str | None = Field(
        default=None,
        description="Natural-language description of what's worth waking up for. "
        "When set, each new item is scored against this query and only matches fire — "
        "others are silently skipped while the cursor advances. Leave None to fire on "
        "every new item (e.g. when the source itself is already curated, like a "
        "specific Truth Social account).",
        max_length=500,
    )

    @field_validator("relevance_query", mode="before")
    @classmethod
    def _normalize_relevance_query(cls, v: object) -> object:
        # Downstream gate creation checks ``if trigger.relevance_query`` —
        # a whitespace-only query must read as no-gate, not an empty gate.
        if isinstance(v, str):
            return v.strip() or None
        return v

    def _relevance_suffix(self) -> str:
        if not self.relevance_query:
            return ""
        return f" matching '{truncate(self.relevance_query, _RELEVANCE_DESCRIBE_CLIP)}'"


class TruthSocialFeedTrigger(_FeedPollTriggerBase):
    """Fires when a tracked Truth Social account posts a new item.

    The account is the curation — every post from a watched account is by
    definition "interesting." ``relevance_query`` is optional and only useful
    if the prompt wants to narrow to a topic within the account's stream.
    """

    feed: Literal[FeedSource.TRUTH_SOCIAL] = FeedSource.TRUTH_SOCIAL
    acct: str = Field(
        default=_DEFAULT_TRUTH_SOCIAL_ACCT,
        description="Truth Social account handle to monitor (e.g. 'realDonaldTrump', 'JDVance').",
    )

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        return f"new @{self.acct} posts{self._relevance_suffix()}"


class AlpacaNewsFeedTrigger(_FeedPollTriggerBase):
    """Fires when Alpaca news produces a new article matching the filter.

    ``symbols`` (comma-separated tickers, e.g. ``"AAPL,TSLA"``) scopes to a
    ticker list. Leave None for the unfiltered firehose — but then
    ``relevance_query`` is required (the firehose is too noisy to fire on
    every article).
    """

    feed: Literal[FeedSource.ALPACA_NEWS] = FeedSource.ALPACA_NEWS
    symbols: str | None = Field(
        default=None,
        description="Comma-separated ticker list to scope news to "
        "(e.g. 'AAPL,TSLA,NVDA'). Leave None for the unfiltered firehose; "
        "``relevance_query`` is then required.",
    )

    @model_validator(mode="after")
    def _firehose_requires_gate(self) -> AlpacaNewsFeedTrigger:
        # Without symbols and without a relevance gate, every article
        # (about 1,600 a weekday) hits the advisor — 30s per call, serially — the loop
        # can never keep up. Empty / whitespace-only relevance_query already
        # normalized to None by the base field validator.
        if not symbols_list(self.symbols) and not self.relevance_query:
            msg = (
                "alpaca_news without symbols requires a non-empty relevance_query — "
                "the unscoped firehose is too noisy to fire on every article"
            )
            raise ValueError(msg)
        return self

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        scope = f"news on {self.symbols}" if self.symbols else "market news"
        return f"{scope}{self._relevance_suffix()}"


class KalshiResolutionFeedTrigger(_FeedPollTriggerBase):
    """Fires when a tracked Kalshi market's outcome resolves.

    Fires once per market on the transition into a resolved state (outcome
    determined or finalized), with the result in the wake reason. The ticker
    list is the curation — ``relevance_query`` is rarely needed.
    """

    advisor_fail_open: ClassVar[bool] = True

    feed: Literal[FeedSource.KALSHI_RESOLUTION] = FeedSource.KALSHI_RESOLUTION
    tickers: str = Field(
        description="Comma-separated Kalshi market tickers to watch for resolution "
        "(e.g. 'KXFED-25DEC-T3.75,FEDHIKE-26DEC31'). Use exact market tickers.",
    )

    @model_validator(mode="after")
    def _requires_tickers(self) -> KalshiResolutionFeedTrigger:
        if not symbols_list(self.tickers):
            raise ValueError("kalshi_resolution requires at least one market ticker")
        return self

    def describe(self) -> str:
        """Short agent-facing phrase for the watched condition."""
        return f"resolution of {self.tickers}"


# Bare union — Pydantic validates via smart mode (each variant's
# ``feed: Literal[FeedSource.X]`` field disambiguates). We deliberately omit
# ``Field(discriminator="feed")`` because that generates a JSON Schema with
# the OpenAPI 3.0 ``discriminator`` keyword, which Anthropic's structured-
# output mode silently falls back from (LLM produces text, no enforcement).
type FeedPollTrigger = TruthSocialFeedTrigger | AlpacaNewsFeedTrigger | KalshiResolutionFeedTrigger


# The optimizer's structured output. Additive: the LLM watcher still checks the
# full prompt, so these triggers only make a clean cross fire sooner.
class OptimizedWatcher(BaseModel):
    """Fast-path triggers extracted from the watcher prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    price_triggers: list[PriceTrigger] = Field(
        default_factory=list,
        max_length=20,
        description="Extracted price-level triggers (stocks, crypto, prediction). "
        "Empty when nothing cleanly extractable — the LLM tier handles those.",
    )
    order_fill_triggers: list[OrderFillTrigger] = Field(
        default_factory=list,
        max_length=10,
        description="Extracted order-fill triggers for 'if my orders fill' style "
        "conditions. Fires on any new fill since the watcher started.",
    )
    order_terminal_triggers: list[OrderTerminalTrigger] = Field(
        default_factory=list,
        max_length=10,
        description="Extracted order-status triggers for 'when my order is "
        "canceled / expires / is done' style conditions. Fires when one of the "
        "agent's orders reaches any final status after the watcher starts.",
    )
    feed_poll_triggers: list[FeedPollTrigger] = Field(
        default_factory=list,
        max_length=5,
        description="Extracted triggers for 'wake on new content from X' style "
        "conditions where X is one of the supported content feeds (e.g. new "
        "Truth Social posts).",
    )
    residual_conditions: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Wake conditions from the prompt that the extracted triggers "
        "do NOT capture, as short phrases (e.g. 'VIX spikes above 20', 'major "
        "Middle East escalation headlines'). An empty list asserts the extracted "
        "triggers cover every way this watcher should fire — only return empty "
        "when that is literally true. When unsure whether a condition is "
        "covered, list it here.",
    )

    @property
    def has_any_trigger(self) -> bool:
        """At least one fast-path trigger was extracted."""
        return bool(
            self.price_triggers
            or self.order_fill_triggers
            or self.order_terminal_triggers
            or self.feed_poll_triggers
        )
