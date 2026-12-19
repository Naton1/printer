"""Tier-1 feed-poller registry. See ``FeedPollTrigger`` for the dev-add-a-feed checklist.

Each poller returns the set of *new candidate items* since the last cursor;
the caller (per-feed task in ``watcher.py``) applies the optional embedding
gate and advisor verification before deciding whether to fire.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from structlog.stdlib import BoundLogger

from printer.agents.sleep.numeric_triggers import (
    AlpacaNewsFeedTrigger,
    KalshiResolutionFeedTrigger,
    TruthSocialFeedTrigger,
)
from printer.support.text import truncate
from printer.support.types import FeedSource
from printer.support.utils import ensure_utc, error_text, symbols_list
from printer.trading.prediction import RESOLVED_MARKET_STATUSES, MarketStatus

if TYPE_CHECKING:
    from printer.agents.sleep.trigger_eval import TierOneClients


# Bound the content snippet copied into the wake reason / summary.
_REASON_SNIPPET_CHARS = 200


@dataclass(frozen=True, slots=True)
class FeedCandidate:
    """One new item observed by a poller; not yet committed to firing.

    ``relevance_text`` is what the embedding gate scores against the trigger's
    ``relevance_query`` — typically headline + summary. ``reason`` and
    ``summary`` are wake-context copy used if this candidate becomes the fire;
    ``summary`` is also what the advisor verifies, so it carries the item's
    body, not just its title.
    """

    id: str
    relevance_text: str
    reason: str
    summary: str


@dataclass(frozen=True, slots=True)
class FeedPollResult:
    """Outcome of one feed-poll tick.

    ``new_cursor`` is what the caller should remember as "last observed" — the
    poller's resume position, or unchanged if the poll returned nothing /
    failed transiently. ``candidates`` are new items past the prior cursor in
    newest-first order; empty on cold-start baselines or no-fire ticks.
    """

    new_cursor: str | None
    candidates: list[FeedCandidate]


# Trigger arg is ``Any`` because each poller takes its specific variant
# (TruthSocialFeedTrigger / AlpacaNewsFeedTrigger), but Callable parameter
# types are contravariant — typing the union here would reject the specific
# pollers at the registry. Runtime dispatch via FEED_POLLERS[trigger.feed]
# guarantees the right variant reaches each poller.
FeedPoller = Callable[
    [Any, str | None, "TierOneClients", BoundLogger],
    Awaitable[FeedPollResult],
]


def _snippet(content: str | None) -> str:
    """Single-line, length-capped snippet suitable for log lines and prompts."""
    if not content:
        return "<media-only>"
    # Slice before flattening to avoid allocating the full upstream string.
    head = content[: _REASON_SNIPPET_CHARS * 2]
    flat = " ".join(head.split())
    return truncate(flat, _REASON_SNIPPET_CHARS)


async def _poll_truth_social(
    trigger: TruthSocialFeedTrigger,
    cursor: str | None,
    clients: TierOneClients,
    log: BoundLogger,
) -> FeedPollResult:
    """Return new Truth Social posts since ``cursor`` for the configured account.

    Backed by a shared ``TruthSocialStream`` (one background poll per account
    across all sessions, owned by ``FeedStreamManager``) — this poller only
    reads from the cache. Cold start (``cursor is None``): take the latest
    cached post as silent baseline. Steady state: return posts strictly newer
    than ``cursor``, newest-first.
    """
    acct = trigger.acct
    stream = await clients.get_truth_social_stream(acct)
    posts = await stream.get_posts_since(cursor)
    if not posts:
        return FeedPollResult(new_cursor=cursor, candidates=[])

    newest = posts[0]
    if cursor is None:
        log.info("tier1_truth_social_baseline", acct=acct, baseline_id=newest.id)
        return FeedPollResult(new_cursor=newest.id, candidates=[])

    # Skip posts with no text to gate on (just a wasted wakeup); cursor still
    # advances below so they don't re-fire. When image OCR is enabled, image-only
    # posts arrive with their transcription already in content_text (see
    # TruthSocialClient), so they flow through here instead of being dropped.
    kept = [post for post in posts if post.content_text.strip()]
    skipped = len(posts) - len(kept)
    if skipped:
        log.debug(
            "tier1_truth_social_skipped_media_only",
            acct=acct,
            skipped=skipped,
            ids=[p.id for p in posts if not p.content_text.strip()],
        )
    candidates = [
        FeedCandidate(
            id=post.id,
            relevance_text=post.content_text,
            reason=(
                f"truth_social:@{acct} new post {post.id} at "
                f'{post.created_at.isoformat()}: "{_snippet(post.content_text)}"'
            ),
            summary=f'@{acct} posted "{_snippet(post.content_text)}"',
        )
        for post in kept
    ]
    return FeedPollResult(new_cursor=newest.id, candidates=candidates)


async def _poll_alpaca_news(
    trigger: AlpacaNewsFeedTrigger,
    cursor: str | None,
    clients: TierOneClients,
    log: BoundLogger,
) -> FeedPollResult:
    """Return Alpaca news articles that arrived after ``cursor``, newest-first.

    Reads from the shared ``AlpacaNewsStream`` (one background poll per
    process across all sessions, owned by ``FeedStreamManager``) — this poller
    only queries the cache. Symbol filtering happens client-side here because
    the shared stream always pulls the unfiltered firehose.

    Cursor is the watcher's start as an ISO timestamp until the stream has
    completed a fetch, then the stream's arrival sequence number. It advances
    past every article read, matching or not.
    """
    stream = await clients.get_alpaca_news_stream()
    if stream is None:
        return FeedPollResult(new_cursor=cursor, candidates=[])

    if cursor is None:
        raise ValueError("alpaca_news cursor starts as the watcher's start time, never None")
    if cursor.isdecimal():
        seq = int(cursor)
    else:
        resolved = stream.cursor_at(ensure_utc(cursor))
        if resolved is None:
            return FeedPollResult(new_cursor=cursor, candidates=[])
        seq = resolved

    batch = stream.get_articles_after(seq)
    articles = batch.articles
    symbols = symbols_list(trigger.symbols)
    if symbols:
        symbol_set = {s.upper() for s in symbols}
        articles = [a for a in articles if any(s.upper() in symbol_set for s in a.symbols)]

    candidates = [
        FeedCandidate(
            id=str(article.id),
            relevance_text=f"{article.headline}. {article.summary}".strip(". "),
            reason=(
                f"alpaca_news:{article.source} "
                f"{article.created_at.isoformat()}: "
                f'"{_snippet(article.headline)}"'
            ),
            summary=(
                f"{article.source} — {_snippet(article.headline)}"
                + (f": {_snippet(article.summary)}" if article.summary.strip() else "")
                + (f" [{','.join(article.symbols)}]" if article.symbols else "")
            ),
        )
        for article in articles
    ]
    return FeedPollResult(new_cursor=str(batch.cursor), candidates=candidates)


def _parse_status_cursor(cursor: str | None, log: BoundLogger) -> dict[str, str] | None:
    """Decode the JSON ticker→status map cursor. None if absent or unparseable."""
    if cursor is None:
        return None
    try:
        parsed = json.loads(cursor)
    except json.JSONDecodeError:
        log.warning("tier1_kalshi_resolution_bad_cursor", cursor=cursor[:200])
        return None
    if not isinstance(parsed, dict):
        log.warning("tier1_kalshi_resolution_bad_cursor", cursor=cursor[:200])
        return None
    return {str(k): str(v) for k, v in parsed.items()}


async def _kalshi_resolution_baseline(
    trigger: KalshiResolutionFeedTrigger,
    clients: TierOneClients,
    watcher_start_iso: str,
    log: BoundLogger,
) -> str | None:
    """Spawn-time status-map cursor for a Kalshi resolution trigger.

    Records each tracked market's current status, mapping already-resolved
    statuses down to ``active`` so the first poll fires for them — a watch
    armed on a market whose outcome is already known should wake immediately,
    not sleep through it. Returns None on any failure or empty fetch; the
    poller's cold-start path takes over.
    """
    tickers = symbols_list(trigger.tickers)
    try:
        broker = await clients.get_prediction_broker()
        if broker is None:
            return None
        markets = await broker.get_markets_by_tickers(tickers)
    except Exception as e:
        log.warning("tier1_kalshi_resolution_baseline_failed", error=error_text(e))
        return None
    if not markets:
        return None
    statuses = {
        ticker: (
            MarketStatus.ACTIVE.value
            if market.status in RESOLVED_MARKET_STATUSES
            else market.status.value
        )
        for ticker, market in markets.items()
    }
    log.info("tier1_kalshi_resolution_baseline", statuses=statuses)
    return json.dumps(statuses, sort_keys=True)


async def _poll_kalshi_resolution(
    trigger: KalshiResolutionFeedTrigger,
    cursor: str | None,
    clients: TierOneClients,
    log: BoundLogger,
) -> FeedPollResult:
    """Return tracked markets that transitioned into a resolved state.

    Cursor is a JSON ticker→status map (opaque to the framework), normally
    seeded at watcher spawn by :func:`_kalshi_resolution_baseline`. Cold start
    (``cursor is None`` — the spawn baseline failed): record current statuses
    as a silent baseline; a market already resolved by then never fires.
    Tickers the API omits on a tick keep their prior status, so a transient
    miss can't manufacture a transition.
    """
    tickers = symbols_list(trigger.tickers)
    broker = await clients.get_prediction_broker()
    if broker is None:
        log.warning("tier1_kalshi_resolution_no_broker")
        return FeedPollResult(new_cursor=cursor, candidates=[])
    markets = await broker.get_markets_by_tickers(tickers)
    if not markets:
        return FeedPollResult(new_cursor=cursor, candidates=[])

    prior = _parse_status_cursor(cursor, log)
    current = dict(prior or {})
    candidates: list[FeedCandidate] = []
    for ticker in tickers:
        market = markets.get(ticker)
        if market is None:
            continue
        status = market.status.value
        previous = current.get(ticker)
        current[ticker] = status
        # previous is None = first sighting (cold start or baseline omission)
        # — baseline it, never fire. MarketStatus is a StrEnum, so the plain
        # cursor string compares against the status set directly.
        if (
            previous is not None
            and market.status in RESOLVED_MARKET_STATUSES
            and previous not in RESOLVED_MARKET_STATUSES
        ):
            result = market.result or "pending"
            candidates.append(
                FeedCandidate(
                    id=f"{ticker}:{status}",
                    relevance_text=f"Kalshi market {ticker} resolved: {result}",
                    reason=f"kalshi_resolution:{ticker} is now {status} (result: {result})",
                    summary=f"Kalshi market {ticker} resolved ({result})",
                )
            )
    if prior is None:
        log.info("tier1_kalshi_resolution_baseline", statuses=current)
    return FeedPollResult(new_cursor=json.dumps(current, sort_keys=True), candidates=candidates)


FEED_POLLERS: dict[FeedSource, FeedPoller] = {
    FeedSource.TRUTH_SOCIAL: _poll_truth_social,
    FeedSource.ALPACA_NEWS: _poll_alpaca_news,
    FeedSource.KALSHI_RESOLUTION: _poll_kalshi_resolution,
}


async def _truth_social_baseline(
    trigger: TruthSocialFeedTrigger,
    clients: TierOneClients,
    watcher_start_iso: str,
    log: BoundLogger,
) -> str | None:
    """Spawn-time cursor: the account's latest post id (no since_timestamp API)."""
    try:
        stream = await clients.get_truth_social_stream(trigger.acct)
        posts = await stream.get_posts_since(None)
    except Exception as e:
        log.warning(
            "feed_baseline_fetch_failed",
            feed=trigger.feed.value,
            acct=trigger.acct,
            error=error_text(e),
        )
        return None
    return posts[0].id if posts else None


async def _alpaca_news_baseline(
    trigger: AlpacaNewsFeedTrigger,
    clients: TierOneClients,
    watcher_start_iso: str,
    log: BoundLogger,
) -> str | None:
    """Spawn-time cursor: the watcher's start timestamp.

    The poller resolves it to an arrival position.
    """
    return watcher_start_iso


# Spawn-time cursor per feed, so the first poll catches items that arrived
# between the watcher's spawn and that poll. Keyed like FEED_POLLERS so each
# feed's two halves stay together. All return None on failure — the poller's
# cold-start path takes over.
FeedBaseline = Callable[
    [Any, "TierOneClients", str, BoundLogger],
    Awaitable[str | None],
]

FEED_BASELINES: dict[FeedSource, FeedBaseline] = {
    FeedSource.TRUTH_SOCIAL: _truth_social_baseline,
    FeedSource.ALPACA_NEWS: _alpaca_news_baseline,
    FeedSource.KALSHI_RESOLUTION: _kalshi_resolution_baseline,
}
