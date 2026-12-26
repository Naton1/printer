"""Tier 1 numeric trigger evaluator."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING

import structlog
from structlog.stdlib import BoundLogger

from printer.agents.sleep.feed_streams import (
    AlpacaNewsStream,
    FeedStreamManager,
    TruthSocialStream,
)
from printer.agents.sleep.numeric_triggers import (
    FeedPollTrigger,
    OrderFillTrigger,
    OrderTerminalTrigger,
    PriceTrigger,
    TruthSocialFeedTrigger,
)
from printer.agents.sleep.watcher_spec import FAST_PATH_CHECK_SECONDS
from printer.brokers import broker_for_market, market_data_for
from printer.brokers.base import PredictionBroker, StockBroker
from printer.config import Settings
from printer.support.types import MarketType
from printer.support.utils import error_text, share_price
from printer.tracking.store import TrackingStore
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import MarketClock, MarketSession, Quote, TradingDay
from printer.trading.prediction import Market, MarketStatus, symbol_covers
from printer.trading.sessions import (
    ET,
    calendar_window,
    classify_session,
    uses_overnight_feed,
)

if TYPE_CHECKING:
    from printer.mcp.tools.research.truth_social import TruthSocialClient

logger = structlog.get_logger().bind(component="trigger_eval")


_STOCK_STALENESS_SECONDS = 30.0
_CRYPTO_STALENESS_SECONDS = 60.0
# Extended-session (pre-market, after-hours, overnight) prints are thinner than
# regular hours, so the RTH limit would skip most valid quotes and rarely fire.
# Looser ceiling whenever the extended tape is serving the quote. Not looser than
# this: genuinely illiquid names with 30-minute-old quotes are Tier 2's coverage.
_EXTENDED_STALENESS_SECONDS = 180.0

# How long a failed calendar fetch is negative-cached before re-attempting.
_CALENDAR_FAILURE_RETRY = timedelta(seconds=60)

# A stock/crypto trigger already past its threshold by more than this ratio at setup
# almost always means the optimizer resolved the wrong instrument (e.g. the commodity
# "WTI" → the equity ticker WTI) or mismatched units — drop it before it fires falsely.
_IMPLAUSIBLE_CROSS_RATIO = Decimal("2")

# Prediction-market debounce — thin orderbooks flicker on single prints. Stocks/crypto
# fire on first cross; the conservative quote side (``_effective_price_side``) and
# advisor verification cover thin extended-session prints. Order fills are real
# events, never debounced.
_PREDICTION_MIN_CONFIRMATION_POLLS = 2


@dataclass(frozen=True, slots=True)
class TriggerOutcome:
    """First numeric trigger that fired during a Tier 1 evaluation cycle.

    Feed-poll fires are handled separately in ``_WatcherSession.feed_loop`` and
    build a ``WatcherTriggerContext`` directly.
    """

    trigger: PriceTrigger | OrderFillTrigger | OrderTerminalTrigger
    reason: str
    observed_value: Decimal | None = None
    quote_age_seconds: float | None = None
    # The stock/crypto quote behind a price fire — both sides with size, so the
    # spread picture is available downstream without a second pull.
    quote: Quote | None = None
    # Index into the price-trigger list. None marks a hard-fact fire (order
    # events read from the DB) — the watcher skips advisor pre-wake
    # verification and veto keying for those.
    trigger_index: int | None = None


class _NoFire(StrEnum):
    """Why one price-trigger evaluation produced no fire."""

    # Fresh, usable observation on the non-crossing side of the threshold.
    UNCROSSED = "uncrossed"
    # No usable observation this poll — untradeable session, stale/missing/zero
    # quote, data error, or a crossed price with no real depth behind it.
    UNOBSERVED = "unobserved"


@dataclass(frozen=True, slots=True)
class StockSessionState:
    """Equity-session facts for one pass over the stock firing path."""

    tradeable: bool
    relaxed_quote_rules: bool
    session: MarketSession | None

    @property
    def outside_regular_hours(self) -> bool:
        """Whether a regular-hours-only trigger must sit this pass out.

        Keyed on session identity — not the quote-policy flag — so a retune
        of the relaxed extended-session rules can't move an agent-requested
        scope; the wall-clock flag breaks the tie only when the session is
        unknown (failing open like those rules).
        """
        if self.session is not None:
            return self.session is not MarketSession.REGULAR
        return self.relaxed_quote_rules


class TierOneClients:
    """Lazy market-data + broker clients and cached stock-market clock, scoped to a sleep window."""

    def __init__(self, settings: Settings, feed_streams: FeedStreamManager) -> None:
        self.settings = settings
        self._feed_streams = feed_streams
        self._market_data: dict[MarketType, MarketDataProtocol | None] = {}
        self._prediction_broker_attempted = False
        self._prediction_broker: PredictionBroker | None = None
        self._stocks_attempted = False
        self._stocks: StockBroker | None = None
        # (clock, refresh_at) — refetched when wall clock crosses refresh_at.
        self._clock_state: tuple[MarketClock, datetime] | None = None
        # (calendar, et_date) — refetched once the ET date rolls over.
        self._calendar_state: tuple[list[TradingDay], date] | None = None
        self._calendar_retry_at: datetime | None = None
        # Acquired streams keyed by acct — refcount on the manager, released in close().
        self._truth_social_streams: dict[str, TruthSocialStream] = {}
        # Alpaca news has a single process-wide stream; cache the acquired ref
        # so close() can match the acquire with one release.
        self._alpaca_news_stream: AlpacaNewsStream | None = None
        # Serializes the check-then-await-then-cache pattern across the
        # acquire helpers below — without it, two concurrent feed loops sharing
        # this instance can both call ``acquire_*`` while only one release
        # runs in :meth:`close`, leaking a refcount.
        self._stream_lock = asyncio.Lock()

    async def get_quote_client(self, market: MarketType) -> MarketDataProtocol | None:
        if market not in self._market_data:
            self._market_data[market] = market_data_for(self.settings, market)
        return self._market_data[market]

    async def get_prediction_broker(self) -> PredictionBroker | None:
        if not self._prediction_broker_attempted:
            self._prediction_broker_attempted = True
            spec = broker_for_market(MarketType.PREDICTION)
            if spec.creds_ok(self.settings):
                built = spec.build(self.settings, None)
                if isinstance(built, PredictionBroker):
                    self._prediction_broker = built
        return self._prediction_broker

    async def _get_stock_broker(self) -> StockBroker | None:
        if not self._stocks_attempted:
            self._stocks_attempted = True
            spec = broker_for_market(MarketType.STOCKS)
            if spec.creds_ok(self.settings):
                built = spec.build(self.settings, None)
                if isinstance(built, StockBroker):
                    self._stocks = built
        return self._stocks

    async def get_truth_social_client(self) -> TruthSocialClient:
        """Shared Truth Social client for resolving handles, no stream attached."""
        return await self._feed_streams.get_truth_social_client()

    async def is_stock_market_open(self) -> bool:
        """Cached stock-market clock. Re-fetches when next transition has passed.

        Fails open to ``True`` when the broker is unavailable, construction
        raises, or the clock call errors — a missing clock should not silently
        slow the watcher down.
        """
        now = datetime.now(UTC)
        if self._clock_state is None or now >= self._clock_state[1]:
            try:
                broker = await self._get_stock_broker()
            except Exception as e:
                logger.warning("market_clock_fetch_failed", error=error_text(e))
                return True
            if broker is None:
                return True
            try:
                clock = await broker.get_clock()
            except Exception as e:
                logger.warning("market_clock_fetch_failed", error=error_text(e))
                return True
            refresh_at = clock.next_close if clock.is_open else clock.next_open
            self._clock_state = (clock, refresh_at)
        return self._clock_state[0].is_open

    async def current_session(self) -> MarketSession | None:
        """Calendar-anchored equity session for now; ``None`` if it can't be determined.

        The calendar is cached for the ET trading day (it only changes daily).
        """
        now = datetime.now(UTC)
        et_date = now.astimezone(ET).date()
        if self._calendar_state is None or self._calendar_state[1] != et_date:
            if self._calendar_retry_at is not None and now < self._calendar_retry_at:
                return None
            try:
                broker = await self._get_stock_broker()
                if broker is None:
                    return None
                start, end = calendar_window(now)
                calendar = await broker.get_calendar(start=start, end=end)
            except Exception as e:
                # Negative-cache the failure: without this an outage re-blocks
                # every ~30s Tier-1 pass on the fetch's full retry ladder.
                logger.warning("watcher_calendar_fetch_failed", error=error_text(e))
                self._calendar_retry_at = now + _CALENDAR_FAILURE_RETRY
                return None
            self._calendar_state = (calendar, et_date)
            self._calendar_retry_at = None
        try:
            return classify_session(now, self._calendar_state[0])
        except Exception as e:
            logger.warning("watcher_session_classify_failed", error=error_text(e))
            return None

    async def stock_tradeable_state(self) -> StockSessionState:
        """Equity-session facts for the stock firing path.

        Stocks are tradeable during regular hours and every extended session
        (pre-market, after-hours, overnight): a move on a held position should wake
        the agent whenever it can act on it, and extended_hours orders fill in all of
        them — after-hours earnings and pre-market gaps especially.

        ``relaxed_quote_rules`` switches on the relaxed staleness ceiling and
        the conservative quote side (see ``_effective_price_side``) in every
        extended session. On the clock-open and unclassifiable paths it takes
        the ``uses_overnight_feed`` wall-clock form instead — even when the
        session classifies (the calendar is consulted there for identity, not
        for quote policy).
        """
        session = await self.current_session()
        if await self.is_stock_market_open() or session is None:
            # Fail open on both: the clock fails open on errors so "open" can't
            # assert REGULAR by itself, and an unavailable calendar shouldn't go
            # dark (stale closed-market quotes are dropped by the staleness guard).
            return StockSessionState(True, uses_overnight_feed(datetime.now(UTC)), session)
        tradeable = session in (
            MarketSession.PRE_MARKET,
            MarketSession.AFTER_HOURS,
            MarketSession.OVERNIGHT,
        )
        # Every tradeable extended session runs the relaxed rules; CLOSED
        # (tradeable=False) never evaluates a price trigger at all.
        return StockSessionState(tradeable, tradeable, session)

    async def get_truth_social_stream(self, acct: str) -> TruthSocialStream:
        """Acquire (and cache) the shared poll stream for ``acct``.

        First call per ``acct`` per sleep window refs the manager's stream;
        the matching release happens in :meth:`close`. Subsequent calls return
        the same cached reference — no extra refcount churn within the window.
        """
        # Match the manager's key so cache + close() release hit the same entry.
        normalized = acct.removeprefix("@")
        async with self._stream_lock:
            if normalized not in self._truth_social_streams:
                self._truth_social_streams[
                    normalized
                ] = await self._feed_streams.acquire_truth_social(normalized)
            return self._truth_social_streams[normalized]

    async def get_alpaca_news_stream(self) -> AlpacaNewsStream | None:
        """Acquire (and cache) the shared Alpaca news poll stream.

        First call refs the manager's stream; the matching release happens in
        :meth:`close`. Subsequent calls return the cached reference — no extra
        refcount churn within the sleep window. Returns ``None`` if the
        manager can't build a market-data client (no Settings or no creds).
        """
        async with self._stream_lock:
            if self._alpaca_news_stream is None:
                self._alpaca_news_stream = await self._feed_streams.acquire_alpaca_news()
            return self._alpaca_news_stream

    async def close(self) -> None:
        for md in self._market_data.values():
            if md is not None:
                with contextlib.suppress(Exception):
                    await md.close()
        if self._prediction_broker is not None:
            with contextlib.suppress(Exception):
                await self._prediction_broker.close()
        if self._stocks is not None:
            with contextlib.suppress(Exception):
                await self._stocks.close()
        for acct in list(self._truth_social_streams):
            with contextlib.suppress(Exception):
                await self._feed_streams.release_truth_social(acct)
        self._truth_social_streams.clear()
        if self._alpaca_news_stream is not None:
            with contextlib.suppress(Exception):
                await self._feed_streams.release_alpaca_news()
            self._alpaca_news_stream = None


@contextlib.asynccontextmanager
async def tier_one_clients(
    settings: Settings, feed_streams: FeedStreamManager
) -> AsyncIterator[TierOneClients]:
    """Lifecycle scope for Tier 1's lazily-built clients."""
    clients = TierOneClients(settings, feed_streams)
    try:
        yield clients
    finally:
        await clients.close()


def _stock_or_crypto_quote_value(quote: Quote, price_side: str) -> Decimal:
    match price_side:
        case "bid":
            return quote.bid_price
        case "ask":
            return quote.ask_price
        case "mid":
            return quote.mid_price
        case _:
            raise ValueError(f"unknown price_side: {price_side}")


def _effective_price_side(trigger: PriceTrigger, relaxed_quote_rules: bool) -> str:
    """Quote side to compare for a stock/crypto price trigger.

    On the extended-session tape (pre-market, after-hours, overnight) quotes are thin and a single
    stale side can drag the midpoint across a level with no real trade behind it. So an ambiguous
    ('mid') stock trigger keys off the *conservative* side — the ask for a 'below' cross, the bid
    for an 'above' cross — firing only once the whole spread has cleared the level, which a single
    stale side can't fake. Explicit bid/ask, regular hours, and crypto keep the requested side.
    """
    if trigger.market == MarketType.STOCKS and relaxed_quote_rules and trigger.price_side == "mid":
        return "ask" if trigger.direction == "below" else "bid"
    return trigger.price_side


def describe_as_evaluated(trigger: PriceTrigger, relaxed_seen: AbstractSet[bool]) -> str:
    """*trigger*'s agent-facing phrase, naming the quote side its passes compared.

    *relaxed_seen* holds ``relaxed_quote_rules`` from each tradeable pass of the window.
    """
    extended = _effective_price_side(trigger, relaxed_quote_rules=True)
    if trigger.regular_hours_only or extended == trigger.price_side or True not in relaxed_seen:
        return trigger.describe()
    if relaxed_seen == {True}:
        return trigger.model_copy(update={"price_side": extended}).describe()
    return f"{trigger.describe()} ({extended} outside regular hours)"


def _prediction_market_value(market: Market, contract_side: str, price_side: str) -> Decimal:
    if contract_side == "yes":
        match price_side:
            case "bid":
                return market.yes_bid
            case "ask":
                return market.yes_ask
            case "mid":
                return market.yes_mid
            case _:
                raise ValueError(f"unknown price_side: {price_side}")
    if contract_side == "no":
        match price_side:
            case "bid":
                return market.no_bid
            case "ask":
                return market.no_ask
            case "mid":
                return market.no_mid
            case _:
                raise ValueError(f"unknown price_side: {price_side}")
    raise ValueError(f"unknown contract_side: {contract_side}")


def _crosses(direction: str, observed: Decimal, threshold: Decimal) -> bool:
    match direction:
        case "above":
            return observed > threshold
        case "below":
            return observed < threshold
        case _:
            raise ValueError(f"unknown direction: {direction}")


def _grossly_crossed(direction: str, observed: Decimal, threshold: Decimal) -> bool:
    """True when *observed* is past *threshold* by more than the implausible ratio."""
    match direction:
        case "above":
            return observed > threshold * _IMPLAUSIBLE_CROSS_RATIO
        case "below":
            return observed * _IMPLAUSIBLE_CROSS_RATIO < threshold
        case _:
            raise ValueError(f"unknown direction: {direction}")


@dataclass(frozen=True, slots=True)
class _Observation:
    """One usable stock/crypto quote read for a price trigger."""

    value: Decimal
    side: str
    age_seconds: float
    quote: Quote


async def _observe_stock_or_crypto(
    trigger: PriceTrigger,
    clients: TierOneClients,
    *,
    stock_state: StockSessionState,
    log: BoundLogger,
) -> _Observation | None:
    """Current observed price for a stock/crypto trigger, or None if unusable.

    Applies the closed-market, missing-timestamp, staleness, and zero-quote
    guards.
    """
    market = trigger.market
    if market == MarketType.STOCKS and not stock_state.tradeable:
        return None  # no tradeable session at all — no useful price movement
    if trigger.regular_hours_only and stock_state.outside_regular_hours:
        return None
    if market != MarketType.STOCKS:
        stale_limit = _CRYPTO_STALENESS_SECONDS
    elif stock_state.relaxed_quote_rules:
        stale_limit = _EXTENDED_STALENESS_SECONDS
    else:
        stale_limit = _STOCK_STALENESS_SECONDS
    try:
        md = await clients.get_quote_client(market)
    except Exception as e:
        log.warning("tier1_quote_client_error", market=market.value, error=error_text(e))
        return None
    if md is None:
        return None
    try:
        quote = await md.get_latest_quote(trigger.symbol)
    except Exception as e:
        log.warning("tier1_quote_error", symbol=trigger.symbol, error=error_text(e))
        return None
    if quote.timestamp is None:
        log.info("tier1_no_timestamp_skip", symbol=trigger.symbol)
        return None
    age = (datetime.now(UTC) - quote.timestamp).total_seconds()
    if age > stale_limit:
        log.info("tier1_stale_skip", symbol=trigger.symbol, age_seconds=age, limit=stale_limit)
        return None
    side = _effective_price_side(trigger, stock_state.relaxed_quote_rules)
    observed = _stock_or_crypto_quote_value(quote, side)
    if observed <= Decimal(0):
        # Halted / pre-market / never-traded symbols return 0 quotes.
        return None
    return _Observation(observed, side, age, quote)


async def _prediction_ticker_missing(
    trigger: PriceTrigger, clients: TierOneClients, *, log: BoundLogger
) -> bool:
    """True only when the broker reports the ticker as not-found (404) or already finalized.

    A finalized market's prices never move again. Transient/non-404 errors fail
    open (keep the trigger) — a setup-time blip must not drop a valid watch.
    """
    broker = await clients.get_prediction_broker()
    if broker is None:
        return False
    try:
        market = await broker.get_market(trigger.symbol)
    except Exception as e:
        if broker.error_status_code(e) == 404:
            log.warning(
                "watcher_prediction_ticker_not_found",
                ticker=trigger.symbol,
                error=error_text(e),
            )
            return True
        log.info("watcher_prediction_validate_skipped", ticker=trigger.symbol, error=error_text(e))
        return False
    if market.status == MarketStatus.FINALIZED:
        log.warning("watcher_prediction_market_finalized", ticker=trigger.symbol)
        return True
    return False


async def prune_implausible_price_triggers(
    price_triggers: list[PriceTrigger],
    clients: TierOneClients,
    *,
    stock_state: StockSessionState,
    log: BoundLogger,
) -> list[PriceTrigger]:
    """Drop triggers that can't usefully fire as set up.

    Two distinct failure modes:
    - Stock/crypto already crossed by a gross margin — the optimizer resolved the
      wrong instrument (e.g. the commodity "WTI" → the equity ticker WTI) or
      mismatched units; it would fire immediately and falsely.
    - Prediction-market ticker the broker doesn't recognize (404) or that has
      already finalized — a truncated or wrong-prefix ticker that would 404 on every
      poll, or a settled market whose prices never move, leaving Tier 1 silently blind.

    Dropped triggers fall through to the Tier 2 LLM watcher, which still polls the
    original prompt, so no watch is lost. Stock/crypto triggers that can't be quoted
    are kept (Tier 1 simply never fires them); prediction triggers are kept on any
    non-404 (transient) error so a setup-time blip doesn't drop a valid watch.

    Also emits ``watcher_trigger_armed_crossed`` for a kept, quotable stock/crypto
    trigger already past its level here — observation only, nothing is dropped or
    surfaced. Prediction triggers are out of scope: their fire path additionally
    requires book depth and a confirmation streak, so crossed-at-arm wouldn't
    predict a fire the way it does for stocks/crypto.
    """
    kept: list[PriceTrigger] = []
    for trigger in price_triggers:
        if trigger.market == MarketType.PREDICTION:
            if await _prediction_ticker_missing(trigger, clients, log=log):
                continue
            kept.append(trigger)
            continue
        obs = await _observe_stock_or_crypto(
            trigger,
            clients,
            stock_state=stock_state,
            log=log,
        )
        if obs is not None and _grossly_crossed(trigger.direction, obs.value, trigger.threshold):
            log.warning(
                "watcher_trigger_implausible_dropped",
                market=trigger.market.value,
                symbol=trigger.symbol,
                price_side=trigger.price_side,
                direction=trigger.direction,
                observed=str(obs.value),
                threshold=str(trigger.threshold),
            )
            continue
        if obs is not None and _crosses(trigger.direction, obs.value, trigger.threshold):
            # Fires on the first poll, but these wakes convert at the scheduled-cycle
            # rate — measure how often it happens rather than suppress it.
            log.info(
                "watcher_trigger_armed_crossed",
                market=trigger.market.value,
                symbol=trigger.symbol,
                price_side=trigger.price_side,
                direction=trigger.direction,
                observed=str(obs.value),
                threshold=str(trigger.threshold),
            )
        kept.append(trigger)
    return kept


async def _truth_social_acct_missing(
    trigger: TruthSocialFeedTrigger, clients: TierOneClients, *, log: BoundLogger
) -> bool:
    """True only when Truth Social reports the account as not-found (404).

    Transient/non-404 errors fail open (keep the trigger) — a setup-time blip
    must not drop a valid watch.
    """
    from printer.mcp.tools.research.truth_social import TruthSocialAccountNotFoundError

    client = await clients.get_truth_social_client()
    try:
        await client.get_account_id(trigger.acct)
    except TruthSocialAccountNotFoundError as e:
        log.warning("watcher_truth_social_acct_not_found", acct=trigger.acct, error=error_text(e))
        return True
    except Exception as e:
        log.info("watcher_truth_social_validate_skipped", acct=trigger.acct, error=error_text(e))
        return False
    return False


async def prune_unavailable_feed_triggers(
    feed_poll_triggers: list[FeedPollTrigger],
    clients: TierOneClients,
    *,
    log: BoundLogger,
) -> list[FeedPollTrigger]:
    """Drop feed-poll triggers whose handle can't be resolved.

    A Truth Social account the lookup reports as not-found (404) would 404 on
    every poll, leaving Tier 1 silently blind. Mirrors
    :func:`prune_implausible_price_triggers` for the feed path — only the
    not-found case drops; any transient error keeps the trigger so a setup-time
    blip doesn't drop a valid watch. Dropped triggers fall through to the Tier 2
    LLM watcher. Feeds without a resolvable handle (Alpaca news) pass through.
    """
    kept: list[FeedPollTrigger] = []
    for trigger in feed_poll_triggers:
        if isinstance(trigger, TruthSocialFeedTrigger) and await _truth_social_acct_missing(
            trigger, clients, log=log
        ):
            continue
        kept.append(trigger)
    return kept


async def _eval_stock_or_crypto(
    trigger: PriceTrigger,
    clients: TierOneClients,
    *,
    stock_state: StockSessionState,
    log: BoundLogger,
) -> TriggerOutcome | _NoFire:
    obs = await _observe_stock_or_crypto(
        trigger,
        clients,
        stock_state=stock_state,
        log=log,
    )
    if obs is None:
        return _NoFire.UNOBSERVED
    if not _crosses(trigger.direction, obs.value, trigger.threshold):
        return _NoFire.UNCROSSED
    # No quote age here — the agent reads this after wake latency, where a
    # check-time age reads as current staleness; quote_age_seconds keeps it.
    return TriggerOutcome(
        trigger=trigger,
        observed_value=obs.value,
        quote_age_seconds=obs.age_seconds,
        quote=obs.quote,
        reason=(
            f"{trigger.market.value}:{trigger.symbol} {obs.side} {obs.value} "
            f"{trigger.direction} {trigger.threshold}"
        ),
    )


# Contracts required at the top of the book behind a crossed price — filters the
# 0/1-lot stale maker quotes that produce phantom crossings on thin markets.
_MIN_PREDICTION_DEPTH = 2


async def _prediction_depth_ok(
    trigger: PriceTrigger,
    broker: PredictionBroker,
    *,
    log: BoundLogger,
) -> bool:
    """Verify real top-of-book depth behind a crossed prediction price.

    Kalshi's ask sides derive from the opposite book: yes_ask = 1 - best no_bid,
    so (yes, bid)/(no, ask) check yes_bids and (yes, ask)/(no, bid) check no_bids.
    Read failures pass — a broken depth read must not suppress a real fire.
    """
    try:
        book = await broker.get_orderbook(trigger.symbol)
    except Exception as e:
        log.warning("tier1_prediction_orderbook_error", ticker=trigger.symbol, error=error_text(e))
        return True
    yes_top = book.yes_bids[0][1] if book.yes_bids else Decimal(0)
    no_top = book.no_bids[0][1] if book.no_bids else Decimal(0)
    match (trigger.contract_side, trigger.price_side):
        case ("yes", "bid") | ("no", "ask"):
            depths = [yes_top]
        case ("yes", "ask") | ("no", "bid"):
            depths = [no_top]
        case (_, "mid"):
            depths = [yes_top, no_top]
        case _:
            raise ValueError(f"unknown side combo: {trigger.contract_side}/{trigger.price_side}")
    ok = all(d >= _MIN_PREDICTION_DEPTH for d in depths)
    if not ok:
        log.info(
            "tier1_prediction_phantom_depth",
            ticker=trigger.symbol,
            yes_top=yes_top,
            no_top=no_top,
        )
    return ok


async def _eval_prediction_market(
    trigger: PriceTrigger,
    clients: TierOneClients,
    *,
    log: BoundLogger,
) -> TriggerOutcome | _NoFire:
    if trigger.contract_side is None:
        raise ValueError(f"Prediction trigger on {trigger.symbol} has no contract_side")
    broker = await clients.get_prediction_broker()
    if broker is None:
        return _NoFire.UNOBSERVED
    try:
        market = await broker.get_market(trigger.symbol)
    except Exception as e:
        log.warning("tier1_prediction_error", ticker=trigger.symbol, error=error_text(e))
        return _NoFire.UNOBSERVED
    observed = _prediction_market_value(market, trigger.contract_side, trigger.price_side)
    if observed <= Decimal(0):
        # Paused / not-yet-active markets default to 0 on both sides.
        return _NoFire.UNOBSERVED
    if not _crosses(trigger.direction, observed, trigger.threshold):
        return _NoFire.UNCROSSED
    if not await _prediction_depth_ok(trigger, broker, log=log):
        # Price is still across the level — a phantom book is not an un-cross.
        return _NoFire.UNOBSERVED
    return TriggerOutcome(
        trigger=trigger,
        observed_value=observed,
        reason=(
            f"{trigger.market.value}:{trigger.symbol} {trigger.contract_side}_{trigger.price_side} "
            f"{observed} {trigger.direction} {trigger.threshold}"
        ),
    )


# After an advisor veto, a still-crossed trigger stays quiet until it un-crosses
# or this much time passes (fresh conditions earn a re-consult) — without this a
# level sitting across its threshold would re-propose on every ~30s tick.
_VETO_RECONSULT_COOLDOWN = timedelta(minutes=30)


async def evaluate_triggers(
    triggers: list[PriceTrigger],
    clients: TierOneClients,
    *,
    stock_state: StockSessionState,
    log: BoundLogger,
    streak_state: dict[int, int],
    vetoed_state: dict[int, datetime] | None = None,
) -> TriggerOutcome | None:
    """Evaluate price triggers; prediction markets require consecutive crosses to defeat flicker.

    ``streak_state`` is the caller-owned per-trigger consecutive-cross counter (keyed
    by trigger index). All triggers are evaluated every call so streak state stays
    accurate across mixed-market lists. ``vetoed_state`` (trigger index → veto time)
    suppresses re-fires of an advisor-vetoed crossing until the trigger is observed
    un-crossed on a usable quote or the cooldown passes. A poll that can't observe
    the price (stale, errored, closed session) leaves the veto in place — thin
    extended-session tapes go stale constantly, and each such gap would otherwise
    hand the still-crossed level a fresh re-consult inside the cooldown.
    """
    first_fire: TriggerOutcome | None = None
    for i, trigger in enumerate(triggers):
        if trigger.market == MarketType.PREDICTION:
            result = await _eval_prediction_market(trigger, clients, log=log)
        else:
            result = await _eval_stock_or_crypto(
                trigger,
                clients,
                stock_state=stock_state,
                log=log,
            )
        if isinstance(result, _NoFire):
            streak_state[i] = 0
            if vetoed_state is not None and result is _NoFire.UNCROSSED:
                vetoed_state.pop(i, None)
            continue
        if trigger.market == MarketType.PREDICTION:
            streak_state[i] = streak_state.get(i, 0) + 1
            if streak_state[i] < _PREDICTION_MIN_CONFIRMATION_POLLS:
                continue
        if vetoed_state is not None and (vetoed_at := vetoed_state.get(i)) is not None:
            if datetime.now(UTC) - vetoed_at < _VETO_RECONSULT_COOLDOWN:
                continue
            vetoed_state.pop(i, None)
        if first_fire is None:
            first_fire = replace(result, trigger_index=i)
    return first_fire


async def evaluate_order_fills(
    triggers: list[OrderFillTrigger],
    *,
    store: TrackingStore,
    session_id: str,
    watcher_start: datetime,
    log: BoundLogger,
) -> TriggerOutcome | None:
    """Fire on the first trigger (by list order) with matching fills since the watcher started.

    Triggers without ``symbol`` match any fill; with ``symbol`` they match only
    that symbol's fills (see ``symbol_covers``).
    The wake reason cites the *most recent* matching fill (``get_fill_events_since``
    returns DESC by timestamp).
    """
    if not triggers:
        return None
    try:
        fills = await store.get_fill_events_since(session_id, watcher_start)
    except Exception as e:
        log.warning("tier1_fill_query_error", error=error_text(e))
        return None
    if not fills:
        return None
    for trigger in triggers:
        # Most recent fill carries the most context for the wake reason.
        first = next(
            (f for f in fills if not trigger.symbol or symbol_covers(trigger.symbol, f.symbol)),
            None,
        )
        if first is None:
            continue
        scope = trigger.symbol or "any symbol"
        reason = (
            f"Order fill: {first.symbol} {first.side.value} {first.fill_qty} "
            f"@ {share_price(first.symbol, first.fill_price)} (filter: {scope})"
        )
        return TriggerOutcome(trigger=trigger, reason=reason)
    return None


async def evaluate_order_terminal(
    triggers: list[OrderTerminalTrigger],
    *,
    store: TrackingStore,
    session_id: str,
    watcher_start: datetime,
    log: BoundLogger,
) -> TriggerOutcome | None:
    """Fire on the first trigger (by list order) with an order that reached a
    terminal status since the watcher started.

    Catches transitions that produce no fill event — a cancel completing, an
    expiration, a rejection (fills count too). Triggers without ``symbol``
    match any session order; with ``symbol`` only that symbol's orders (see
    ``symbol_covers``). The wake reason cites the
    *most recent* matching transition
    (``get_orders_terminal_since`` returns the newest transition first).
    """
    if not triggers:
        return None
    try:
        orders = await store.get_orders_terminal_since(session_id, watcher_start)
    except Exception as e:
        log.warning("tier1_order_terminal_query_error", error=error_text(e))
        return None
    if not orders:
        return None
    for trigger in triggers:
        # Most recent transition carries the most context for the wake reason.
        first = next(
            (o for o in orders if not trigger.symbol or symbol_covers(trigger.symbol, o.symbol)),
            None,
        )
        if first is None:
            continue
        scope = trigger.symbol or "any symbol"
        reason = (
            f"Order reached final status: {first.symbol} {first.side.value} {first.qty} "
            f"{first.order_type} order {first.order_id} is now {first.status} "
            f"(filter: {scope})"
        )
        return TriggerOutcome(trigger=trigger, reason=reason)
    return None


def price_trigger_interval(triggers: list[PriceTrigger], *, stock_tradeable: bool) -> timedelta:
    """How long to wait between Tier 1 evaluations.

    The fast-path cadence when at least one tradeable market has live data; longer when only
    stock triggers remain and the market is closed (no movement possible).
    """
    if any(t.market.is_always_on for t in triggers):
        return timedelta(seconds=FAST_PATH_CHECK_SECONDS)
    return timedelta(seconds=FAST_PATH_CHECK_SECONDS if stock_tradeable else 300)
