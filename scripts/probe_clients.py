"""Probe the API clients' read-only endpoints against the configured accounts.

Each configured venue's client is called once per endpoint and reported PASS or
FAIL with the error; venues without credentials are skipped. Nothing is written.

Usage:
    uv run s probe_clients
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from printer.brokers.alpaca.client import AlpacaClient
from printer.brokers.alpaca.market_data import MarketDataClient
from printer.brokers.kalshi.client import KalshiClient
from printer.config import Settings
from printer.mcp.tools.research.reddit import RedditClient
from printer.trading.fundamental_client import FmpClient

type Result = tuple[str, bool, str]


class _Probes:
    """Runs probes in order, recording each outcome instead of raising."""

    def __init__(self) -> None:
        self.results: list[Result] = []

    async def run[T](self, name: str, call: Awaitable[T], describe: Callable[[T], str]) -> T | None:
        """Await *call* and record it; the value, or None when it raised."""
        try:
            value = await call
        except Exception as e:
            self.results.append((name, False, f"{type(e).__name__}: {e}"))
            return None
        self.results.append((name, True, describe(value)))
        return value

    def skip(self, name: str, needs: str) -> None:
        self.results.append((name, False, f"skipped — no {needs}"))


async def probe_alpaca_trading(settings: Settings) -> list[Result]:
    p = _Probes()
    client = AlpacaClient(settings)
    try:
        await p.run("get_clock", client.get_clock(), lambda c: f"open={c.is_open}")
        await p.run("get_account", client.get_account(), lambda a: f"equity={a.equity}")
        await p.run("get_positions", client.get_positions(), lambda ps: f"count={len(ps)}")
        week_ago = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        await p.run(
            "get_orders_since",
            client.get_orders_since(week_ago, status="open"),
            lambda os: f"open={len(os)}",
        )
    finally:
        await client.close()
    return p.results


async def probe_alpaca_market_data(settings: Settings) -> list[Result]:
    p = _Probes()
    client = MarketDataClient(settings)
    try:
        await p.run(
            "get_latest_quote", client.get_latest_quote("AAPL"), lambda q: f"AAPL bid={q.bid_price}"
        )
        await p.run(
            "get_latest_quotes",
            client.get_latest_quotes(["AAPL", "MSFT"]),
            lambda qs: f"count={len(qs)}",
        )
        await p.run("get_bars", client.get_bars("AAPL", limit=5), lambda bs: f"bars={len(bs)}")
        await p.run(
            "get_snapshot",
            client.get_snapshot("AAPL"),
            lambda s: f"AAPL price={s.latest_trade_price}",
        )
        await p.run("get_news", client.get_news(limit=3), lambda a: f"articles={len(a)}")
        await p.run(
            "get_news(AAPL)",
            client.get_news(symbols=["AAPL"], limit=3),
            lambda a: f"articles={len(a)}",
        )
        await p.run(
            "get_market_movers",
            client.get_market_movers(top=5),
            lambda m: f"categories={list(m)}",
        )
        await p.run("get_most_actives", client.get_most_actives(top=5), lambda a: f"count={len(a)}")
    finally:
        await client.close()
    return p.results


async def probe_kalshi(settings: Settings) -> list[Result]:
    """Later probes take tickers the earlier listings return."""
    p = _Probes()
    # Paper keys are the demo exchange's; the simulated venue would leave them unused.
    client = KalshiClient(settings.model_copy(update={"kalshi_paper_venue": "demo"}))
    try:
        matches = await p.run(
            "search_markets", client.search_markets("bitcoin"), lambda s: f"count={len(s)}"
        )
        series_ticker: str | None = matches[0].series_ticker if matches else None

        events = await p.run(
            "get_events", client.get_events(limit=5), lambda r: f"count={len(r[0])}"
        )
        event_ticker = events[0][0].event_ticker if events and events[0] else None
        if event_ticker:
            event = await p.run(
                "get_event", client.get_event(event_ticker), lambda e: f"title={e.title[:40]}"
            )
            if event is not None and not series_ticker:
                series_ticker = event.series_ticker
        else:
            p.skip("get_event", "event_ticker")

        markets = await p.run(
            "get_markets",
            client.get_markets(limit=5),
            lambda r: f"count={len(r[0])}, cursor={r[1] is not None}",
        )
        market_ticker = markets[0][0].ticker if markets and markets[0] else None
        if market_ticker:
            await p.run(
                "get_market", client.get_market(market_ticker), lambda m: f"title={m.title[:40]}"
            )
            await p.run(
                "get_orderbook",
                client.get_orderbook(market_ticker),
                lambda b: f"yes_levels={len(b.yes_bids)}, no_levels={len(b.no_bids)}",
            )
            await p.run(
                "get_trades",
                client.get_trades(market_ticker, limit=5),
                lambda r: f"count={len(r[0])}",
            )
        else:
            for name in ("get_market", "get_orderbook", "get_trades"):
                p.skip(name, "market_ticker")
        if series_ticker and market_ticker:
            await p.run(
                "get_candlesticks",
                client.get_candlesticks(series_ticker, market_ticker, limit=5),
                lambda cs: f"count={len(cs)}",
            )
        else:
            p.skip("get_candlesticks", "tickers")

        await p.run("get_balance", client.get_balance(), lambda b: f"balance={b.balance}")
        await p.run("get_positions", client.get_positions(), lambda ps: f"count={len(ps)}")
        await p.run("get_orders", client.get_orders(), lambda os: f"count={len(os)}")
        await p.run("get_fills", client.get_fills(), lambda r: f"count={len(r[0])}")
        await p.run(
            "get_settlements", client.get_settlements(limit=5), lambda r: f"count={len(r[0])}"
        )
    finally:
        await client.close()
    return p.results


async def probe_reddit(settings: Settings) -> list[Result]:
    p = _Probes()
    client = RedditClient(
        client_id=settings.reddit_client_id.get_secret_value(),
        client_secret=settings.reddit_client_secret.get_secret_value(),
    )
    try:
        posts = await p.run("search", client.search("AAPL", limit=3), lambda r: f"posts={len(r)}")
        await p.run(
            "get_subreddit", client.get_subreddit("stocks", limit=3), lambda r: f"posts={len(r)}"
        )
        if posts:
            await p.run(
                "get_post_comments",
                client.get_post_comments(posts[0].id, limit=3),
                lambda r: f"comments={len(r[1])}, title={r[0].title[:40]}",
            )
        else:
            p.skip("get_post_comments", "post_id")
    finally:
        await client.close()
    return p.results


async def probe_fmp(settings: Settings) -> list[Result]:
    p = _Probes()
    client = FmpClient(settings)
    today = datetime.now(UTC).date()
    try:
        await p.run(
            "get_company_profile",
            client.get_company_profile("AAPL"),
            lambda r: f"name={r.company_name}",
        )
        await p.run(
            "get_earnings_calendar",
            client.get_earnings_calendar(today, today + timedelta(days=7)),
            lambda r: f"count={len(r)}",
        )
        await p.run(
            "get_economic_calendar", client.get_economic_calendar(), lambda r: f"count={len(r)}"
        )
        await p.run(
            "get_stock_screener",
            client.get_stock_screener(limit=5, market_cap_min=1_000_000_000),
            lambda r: f"count={len(r)}",
        )
        await p.run(
            "get_income_statement",
            client.get_income_statement("AAPL", limit=2),
            lambda r: f"count={len(r)}",
        )
    finally:
        await client.close()
    return p.results


def _print_results(section: str, results: list[Result]) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {section}")
    print(f"{'=' * 60}")
    for name, passed, detail in results:
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name:25s}  {detail}")


async def _run() -> int:
    settings = Settings()
    venues: list[tuple[str, bool, Callable[[Settings], Awaitable[list[Result]]]]] = [
        ("Alpaca Trading", settings.has_alpaca, probe_alpaca_trading),
        ("Alpaca Market Data", settings.has_alpaca, probe_alpaca_market_data),
        ("Kalshi", settings.has_kalshi, probe_kalshi),
        ("Reddit", settings.has_reddit, probe_reddit),
        ("FMP (Fundamentals)", settings.has_fmp, probe_fmp),
    ]
    all_results: list[Result] = []
    for section, configured, probe in venues:
        if not configured:
            print(f"\n  Skipping {section} — credentials not configured")
            continue
        results = await probe(settings)
        _print_results(section, results)
        all_results.extend(results)

    failed = sum(1 for _, passed, _ in all_results if not passed)
    print(f"\n{'=' * 60}")
    print(
        f"  Summary: {len(all_results) - failed} passed, {failed} failed, {len(all_results)} total"
    )
    print(f"{'=' * 60}\n")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    sys.exit(asyncio.run(_run()))
