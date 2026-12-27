"""The Forecasts tab: scoring the probabilities recorded on prediction buys, reading how
their markets resolved, and what the page says."""

import asyncio
import itertools
import json
import re
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from html import unescape
from typing import Any, cast

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.simulated import SimulatedKalshiBroker
from printer.core.forecasts import score_forecasts
from printer.core.manager import StrategyManager
from printer.core.virtual_book import VirtualBook
from printer.dashboard.routes._formatting import format_forecasts
from printer.mcp.host import build_tool_catalog
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.support.types import AgentHarnessType, MarketType
from printer.tracking.models import Forecast
from printer.tracking.store import TrackingStore
from printer.trading.prediction import ContractSide, Market, MarketStatus
from tests.conftest import dashboard_client
from tests.helpers import (
    KalshiRoutes,
    kalshi_broker_over,
    kalshi_test_pem,
    loopback_socket,
    make_kalshi_settings,
    make_run_context,
    mcp_client_roundtrip,
    mock_mcp_host,
    mock_response,
    running_mcp_server,
    seed_bought,
    seed_cycle,
    seed_forecast,
    store_clock,
)

D = Decimal
SESSION = "s-1"
T0 = datetime(2026, 11, 2, 15, 0, tzinfo=UTC)


def _forecast(n: int, *, won: bool | None = True, **overrides: Any) -> Forecast:
    """A YES buy at 0.70 given 0.90, each *n* on an event of its own; open when *won* is None."""
    fields: dict[str, Any] = {
        "placed_at": T0 + timedelta(hours=n),
        "market": f"KXEXAMPLE-{n}-A",
        "side": ContractSide.YES,
        "event": f"KXEXAMPLE-{n}",
        "result": None if won is None else "yes" if won else "no",
        "stated": D("0.90"),
        "price": D("0.70"),
        "filled": True,
        "model": "model-a",
    }
    return Forecast(**(fields | overrides))


def _record(won: int, lost: int, **overrides: Any) -> list[Forecast]:
    """*won* forecasts that won, then *lost* that lost."""
    return [_forecast(n, won=n < won, **overrides) for n in range(won + lost)]


class TestScore:
    def test_picks_luck_is_three_standard_errors_of_the_prices(self) -> None:
        """Ten at 50 cents and twenty at 80: 21 wins implied, and a variance of
        10 x 0.25 + 20 x 0.16 = 5.7, whatever the results were."""
        prices = [D("0.5")] * 10 + [D("0.8")] * 20
        for won in (30, 12):
            score = score_forecasts(
                [_forecast(n, won=n < won, price=price) for n, price in enumerate(prices)]
            )
            assert (score.won, score.implied) == (won, D(21))
            assert score.margins is not None
            assert round(score.margins.picks_luck, 4) == D("7.1624")

    def test_brier_scores_and_their_luck(self) -> None:
        """27 of 30 won at 0.90 said and 0.70 paid. Said: (27 x 0.01 + 3 x 0.81) / 30.
        Paid: (27 x 0.09 + 3 x 0.49) / 30. Luck: each event's variance is
        4 x 0.2^2 x 0.8 x 0.2 = 0.0256."""
        margins = score_forecasts(_record(27, 3)).margins
        assert margins is not None
        assert (margins.brier, margins.price_brier) == (D("0.09"), D("0.13"))
        assert round(margins.brier_luck, 5) == D("0.08764")

    def test_neither_number_is_closer_when_the_truth_is_halfway(self) -> None:
        margins = score_forecasts(_record(24, 6)).margins
        assert margins is not None
        assert margins.brier == margins.price_brier

    @pytest.mark.parametrize("events", [30, 60, 150])
    def test_a_run_of_won_favourites_stays_inside_the_luck_figure(self, events: int) -> None:
        score = score_forecasts(_record(events, 0, stated=D("0.97"), price=D("0.95")))
        assert score.margins is not None
        assert score.won - score.implied < score.margins.picks_luck

    @pytest.mark.parametrize("resolved", [0, 1, 29, 30])
    def test_margins_wait_for_thirty_resolved_events(self, resolved: int) -> None:
        waiting = [_forecast(n, won=None) for n in range(100, 140)]
        score = score_forecasts(_record(resolved, 0) + waiting)
        assert (len(score.counted), score.open_events) == (resolved, 40)
        assert (score.margins is not None) is (resolved == 30)
        assert bool(score.groups) is bool(score.bands) is (resolved > 0)

    def test_certainty_scores_like_any_other_number(self) -> None:
        certain = [*_record(29, 1, stated=D(1)), _forecast(50, won=False, stated=D(0))]
        margins = score_forecasts(certain).margins
        assert margins is not None
        assert margins.brier == D(1) / 31

    def test_the_first_buy_of_an_event_is_the_forecast(self) -> None:
        score = score_forecasts(
            [
                _forecast(1, event="KXEXAMPLE", won=False),
                _forecast(2, event="KXEXAMPLE"),
                _forecast(3, event="KXEXAMPLE"),
            ]
        )
        assert [f.market for f in score.counted] == ["KXEXAMPLE-1-A"]
        assert (score.won, score.open_events) == (0, 0)

    def test_an_open_first_market_keeps_its_event_open(self) -> None:
        score = score_forecasts(
            [_forecast(1, event="KXEXAMPLE", won=None), _forecast(2, event="KXEXAMPLE")]
        )
        assert (score.counted, score.open_events) == ((), 1)

    @pytest.mark.parametrize("result", ["void", "scalar", ""])
    def test_a_market_without_a_yes_or_no_is_dropped_before_choosing(self, result: str) -> None:
        ended = {"event": "KXEXAMPLE", "market": "KXEXAMPLE-A", "result": result}
        score = score_forecasts(
            [_forecast(1, **ended), _forecast(2, **ended), _forecast(3, event="KXEXAMPLE")]
        )
        assert [f.market for f in score.counted] == ["KXEXAMPLE-3-A"]
        assert (score.unanswered_markets, score.open_events) == (1, 0)

    def test_buys_below_their_price_count_before_anything_resolves(self) -> None:
        low = {"stated": D("0.10"), "price": D("0.70")}
        score = score_forecasts(
            [
                _forecast(1, won=None, **low),
                _forecast(2, won=None),
                _forecast(3, **low),
                _forecast(4, event="KXEXAMPLE-3", **low),  # every buy, not one per event
                _forecast(5, stated=D("0.70")),  # at its price
            ]
        )
        assert [f.market for f in score.below_price] == [f"KXEXAMPLE-{n}-A" for n in (1, 3, 4)]

    def test_groups(self) -> None:
        score = score_forecasts(
            [
                _forecast(1, price=D("0.60")),
                _forecast(2, price=D("0.40"), won=False),
                _forecast(3, price=D("0.80"), stated=D("0.80"), filled=False),
            ]
        )
        assert [(r.label, r.events, r.won, round(r.price, 2)) for r in score.groups] == [
            ("All", 3, 2, D("0.60")),
            ("Filled", 2, 1, D("0.50")),
            ("Never filled", 1, 1, D("0.80")),
        ]
        assert round(score.groups[0].stated, 3) == D("0.867")

    @pytest.mark.parametrize(
        ("stated", "band"),
        [
            ("0", "Under 20%"),
            ("0.19", "Under 20%"),
            ("0.2", "20\u201339%"),
            ("0.4", "40\u201359%"),
            ("0.59", "40\u201359%"),
            ("0.6", "60\u201379%"),
            ("0.8", "80\u201389%"),
            ("0.89", "80\u201389%"),
            ("0.9", "90% and up"),
            ("1", "90% and up"),
        ],
    )
    def test_bands(self, stated: str, band: str) -> None:
        score = score_forecasts([_forecast(1, stated=D(stated))])
        assert [(r.label, r.events) for r in score.bands] == [(band, 1)]

    @pytest.mark.parametrize(
        ("won", "lost", "low", "high"),
        [(8, 2, "0.490", "0.943"), (5, 0, "0.566", "1.000"), (0, 5, "0.000", "0.434")],
    )
    def test_win_rate_range(self, won: int, lost: int, low: str, high: str) -> None:
        [row, *_] = score_forecasts(_record(won, lost)).groups
        assert (round(row.low, 3), round(row.high, 3)) == (D(low), D(high))
        assert 0 <= row.low <= row.high <= 1


async def _resolve(store: TrackingStore, *markets: tuple[str, str, str | None]) -> None:
    """Save (ticker, event, result) markets, still open where the result is None."""
    await store.save_prediction_markets(
        Market(
            ticker=ticker,
            event_ticker=event,
            status=MarketStatus.ACTIVE if result is None else MarketStatus.FINALIZED,
            result=result or "",
        )
        for ticker, event, result in markets
    )


class TestStore:
    async def test_a_no_buy_reads_like_its_yes_mirror(self, tracking_store: TrackingStore) -> None:
        """The probability and the limit are YES's; a fill is already the bought side's."""
        for symbol, p_yes, limit in (
            ("KXEXAMPLE-26-A:yes", 0.92, "0.70"),
            ("KXEXAMPLE-26-B:no", 0.08, "0.30"),
        ):
            await seed_forecast(tracking_store, SESSION, symbol, p_yes, limit=limit)
            await seed_forecast(tracking_store, SESSION, symbol, p_yes, limit=limit, fill="0.68")
        await _resolve(
            tracking_store,
            ("KXEXAMPLE-26-A", "KXEXAMPLE-26", "yes"),
            ("KXEXAMPLE-26-B", "KXEXAMPLE-26", "no"),
        )

        forecasts = await tracking_store.get_forecasts(SESSION)

        assert [(f.side, f.stated, f.price, f.filled, f.won) for f in forecasts] == [
            (side, D("0.92"), price, filled, True)
            for side in (ContractSide.YES, ContractSide.NO)
            for price, filled in ((D("0.70"), False), (D("0.68"), True))
        ]

    async def test_a_forecast_carries_its_event_and_model(
        self, tracking_store: TrackingStore
    ) -> None:
        """Whether the agent entered its number or it was loaded afterwards."""
        await tracking_store.create_session(SESSION, "example", "claude_agent_sdk", "m")
        cycle_id = await seed_cycle(tracking_store, SESSION)
        await seed_forecast(
            tracking_store,
            SESSION,
            "KXEXAMPLE-26-A:yes",
            0.5,
            limit="0.40",
            source="loaded",
            cycle_id=cycle_id,
        )
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-26-B:yes", 0.5, limit="0.40")
        await _resolve(tracking_store, ("KXEXAMPLE-26-A", "KXEXAMPLE-26", None))

        forecasts = await tracking_store.get_forecasts(SESSION)

        assert [(f.market, f.event, f.result, f.model) for f in forecasts] == [
            ("KXEXAMPLE-26-A", "KXEXAMPLE-26", None, "claude-opus-4-8"),
            # Not read yet: open, as an event of its own.
            ("KXEXAMPLE-26-B", "KXEXAMPLE-26-B", None, None),
        ]

    async def test_only_buys_with_a_number_are_forecasts(
        self, tracking_store: TrackingStore
    ) -> None:
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-26-A:yes", None, limit="0.40")
        await seed_forecast(tracking_store, "s-other", "KXEXAMPLE-26-B:yes", 0.5, limit="0.40")
        assert not await tracking_store.has_forecasts(SESSION)
        sell = await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-26-A:yes", 0.5, limit="0.4")
        await tracking_store._update_order(sell, T0.isoformat(), "side = 'sell'", ())
        assert not await tracking_store.has_forecasts(SESSION)
        assert await tracking_store.get_forecasts(SESSION) == []
        assert await tracking_store.get_unresolved_forecast_markets() == ["KXEXAMPLE-26-B"]

    async def test_buys_without_a_number_count_from_the_first_with_one(
        self, tracking_store: TrackingStore
    ) -> None:
        async def buy(hours: int, p_yes: float | None, session_id: str = SESSION) -> str:
            with store_clock(T0 + timedelta(hours=hours)):
                return await seed_forecast(
                    tracking_store, session_id, "KXEXAMPLE-26-A:yes", p_yes, limit="0.40"
                )

        await buy(0, 0.5, "s-other")
        await buy(0, None)
        await buy(1, None)
        assert await tracking_store.count_buys_without_number(SESSION) == 0
        await buy(2, 0.5)
        await buy(3, None)
        await buy(4, 0.6)
        await buy(5, None)
        await buy(6, None, "s-other")
        sell = await buy(7, None)
        await tracking_store._update_order(sell, T0.isoformat(), "side = 'sell'", ())
        assert await tracking_store.count_buys_without_number(SESSION) == 2


def _row(ticker: str, status: str, result: str = "") -> dict[str, object]:
    event = ticker.rpartition("-")[0]
    return {"ticker": ticker, "event_ticker": event, "status": status, "result": result}


def _markets(rows: Iterable[dict[str, object]]) -> httpx.Response:
    return mock_response(json_data={"markets": list(rows), "cursor": ""})


def _manager(
    store: TrackingStore, routes: KalshiRoutes, *, venue: str = "simulated"
) -> StrategyManager:
    """A manager on *venue* whose Kalshi broker's requests go to *routes*."""
    paper = {"kalshi_paper_venue": venue} if venue != "live" else {"trading_mode": "live"}
    settings = make_kalshi_settings(kalshi_private_key=kalshi_test_pem(), **paper)
    broker = (
        SimulatedKalshiBroker(settings, store) if venue == "simulated" else KalshiBroker(settings)
    )
    broker._client._http = httpx.AsyncClient(transport=httpx.MockTransport(routes))
    manager = StrategyManager(settings, store, credentials={}, clear_refs_fd=None, refused_keys={})
    manager.configure_mcp(
        RunContextRegistry(), "http://test-mcp", host=mock_mcp_host(kalshi=cast(Any, broker))
    )
    return manager


async def _results(store: TrackingStore) -> dict[str, str | None]:
    cursor = await store._conn.execute("SELECT ticker, result FROM prediction_markets")
    return {row["ticker"]: row["result"] for row in await cursor.fetchall()}


class TestResultsLoop:
    @pytest.mark.parametrize("venue", ["simulated", "live"])
    async def test_saves_each_market_as_it_is_finalized(
        self, tracking_store: TrackingStore, venue: str
    ) -> None:
        """Whatever became of the order, and from the archive too. One finalized with no
        result is closed, and only the ones still open are read again."""
        tickers = ["FILLED", "OLD", "OPEN", "DECIDED", "BLANK"]
        for ticker in tickers:
            fill = "0.40" if ticker == "FILLED" else None
            await seed_forecast(
                tracking_store, SESSION, f"KXEXAMPLE-{ticker}:yes", 0.6, limit="0.40", fill=fill
            )
        # Bought on both sides, and asked about once.
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-OPEN:no", 0.6, limit="0.40")
        kalshi = KalshiRoutes(
            {
                "/markets": _markets(
                    [
                        _row("KXEXAMPLE-FILLED", "finalized", "yes"),
                        _row("KXEXAMPLE-OPEN", "active"),
                        _row("KXEXAMPLE-DECIDED", "determined", "no"),
                        _row("KXEXAMPLE-BLANK", "finalized"),
                    ]
                ),
                "/historical/markets": _markets([_row("KXEXAMPLE-OLD", "finalized", "no")]),
            }
        )
        manager = _manager(tracking_store, kalshi, venue=venue)

        await manager._refresh_market_results()

        assert await _results(tracking_store) == {
            "KXEXAMPLE-FILLED": "yes",
            "KXEXAMPLE-OLD": "no",
            "KXEXAMPLE-OPEN": None,
            "KXEXAMPLE-DECIDED": None,
            "KXEXAMPLE-BLANK": "",
        }
        kalshi.calls.clear()
        await manager._refresh_market_results()
        assert kalshi.calls[0][1]["tickers"] == "KXEXAMPLE-DECIDED,KXEXAMPLE-OPEN"

    async def test_reads_a_hundred_markets_a_request(self, tracking_store: TrackingStore) -> None:
        tickers = [f"KXEXAMPLE-{n:03}" for n in range(101)]
        for ticker in tickers:
            await seed_forecast(tracking_store, SESSION, f"{ticker}:no", 0.2, limit="0.40")
        kalshi = KalshiRoutes({"/markets": _markets(_row(t, "active") for t in tickers)})

        await _manager(tracking_store, kalshi)._refresh_market_results()

        asked = [(len(params["tickers"].split(",")), params["limit"]) for _, params in kalshi.calls]
        assert asked == [(100, "100"), (1, "1")]

    async def test_a_failed_request_keeps_the_results_read_before_it(
        self, tracking_store: TrackingStore
    ) -> None:
        tickers = [f"KXEXAMPLE-{n:03}" for n in range(101)]
        for ticker in tickers:
            await seed_forecast(tracking_store, SESSION, f"{ticker}:yes", 0.6, limit="0.40")
        first = _markets(_row(t, "finalized", "yes") for t in tickers[:100])
        kalshi = KalshiRoutes({"/markets": [first, mock_response(400, {})]})

        await _manager(tracking_store, kalshi)._refresh_market_results()

        assert len(kalshi.calls) == 2
        assert await _results(tracking_store) == dict.fromkeys(tickers[:100], "yes")

    async def test_reads_nothing_on_the_demo_exchange(self, tracking_store: TrackingStore) -> None:
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-A:yes", 0.6, limit="0.40")
        kalshi = KalshiRoutes({"/markets": _markets([_row("KXEXAMPLE-A", "finalized", "yes")])})

        await _manager(tracking_store, kalshi, venue="demo")._refresh_market_results()

        assert kalshi.calls == []
        assert await _results(tracking_store) == {}

    async def test_reads_nothing_when_nothing_waits(self, tracking_store: TrackingStore) -> None:
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-A:yes", 0.6, limit="0.40")
        await _resolve(tracking_store, ("KXEXAMPLE-A", "KXEXAMPLE", "yes"))
        kalshi = KalshiRoutes({})

        await _manager(tracking_store, kalshi)._refresh_market_results()

        assert kalshi.calls == []

    async def test_a_bad_answer_leaves_the_snapshots_running(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-A:yes", 0.6, limit="0.40")
        kalshi = KalshiRoutes({"/markets": _markets([_row("KXEXAMPLE-A", "no-such-status")])})
        manager = _manager(tracking_store, kalshi)
        snapshots = 0
        third = asyncio.Event()

        async def count(_log: object) -> None:
            nonlocal snapshots
            snapshots += 1
            if snapshots == 3:
                third.set()

        monkeypatch.setattr("printer.core.manager._SNAPSHOT_INTERVAL", 0.01)
        monkeypatch.setattr(manager, "_snapshot_aggregate", count)
        with structlog.testing.capture_logs() as logs:
            manager._start_snapshot_loop()
            try:
                await asyncio.wait_for(third.wait(), timeout=5)
            finally:
                await manager._stop_snapshot_loop()

        failed = [e for e in logs if e["event"] == "market_results_refresh_failed"]
        assert len(failed) >= 2
        assert all(e["log_level"] == "warning" for e in failed)


_format = partial(format_forecasts, buys_without_number=0, current_model=None)


_LOW = "a lower chance than its price: a hedge, or a number entered for the wrong side. Latest:"


class TestText:
    def test_ahead_on_both_lines(self) -> None:
        page = _format(_record(27, 3))
        assert page["picks"] == (
            "Won 27 of 30. Its order prices implied 21.0. "
            "That is 6.0 more. Luck alone would rarely give more than 7.5."
        )
        assert page["numbers"] == (
            "Brier score 0.090, against 0.130 for its order prices. Lower is closer. "
            "That is 0.040 closer. Luck alone would rarely give more than 0.088."
        )

    def test_behind_on_both_lines(self) -> None:
        page = _format(_record(18, 12))
        assert page["picks"] == (
            "Won 18 of 30. Its order prices implied 21.0. "
            "That is 3.0 fewer. Luck alone would rarely give more than 7.5."
        )
        assert page["numbers"] == (
            "Brier score 0.330, against 0.250 for its order prices. Lower is closer. "
            "That is 0.080 further off. Luck alone would rarely give more than 0.088."
        )

    def test_the_brier_gap_is_that_of_the_scores_shown(self) -> None:
        """0.0633 against 0.1167 is 0.0533 apart, but the page shows 0.063 and 0.117."""
        assert _format(_record(28, 2))["numbers"].startswith(
            "Brier score 0.063, against 0.117 for its order prices. Lower is closer. "
            "That is 0.054 closer. "
        )

    @pytest.mark.parametrize(
        ("current_model", "line"),
        [
            ("model-b", "2 of the 3 came from the model it runs now."),
            ("model-c", "None of the 3 came from the model it runs now."),
            (None, None),
        ],
    )
    def test_how_many_came_from_the_current_model(
        self, current_model: str | None, line: str | None
    ) -> None:
        forecasts = [
            _forecast(1),
            _forecast(2, model="model-b"),
            _forecast(3, model="model-b"),
            _forecast(4, model="model-b", won=None),
        ]
        page = _format(forecasts, current_model=current_model)
        assert page["summary"] == ["3 events resolved, 1 open.", *([line] if line else [])]

    def test_lines_that_show_only_when_there_is_something_to_say(self) -> None:
        low = {"stated": D("0.10")}
        one = [
            _forecast(1),
            _forecast(2, won=None, **low),
            _forecast(3, result="void"),
        ]
        two = [
            *one,
            _forecast(4),
            _forecast(5, won=None, **low),
            _forecast(6, result=""),
        ]
        page = _format(one, buys_without_number=1)
        assert page["summary"] == [
            "1 event resolved, 1 open. 1 buy has no number recorded.",
            "1 market ended without a yes or no.",
        ]
        assert page["below_price"] == f"1 buy gives its side {_LOW} KXEXAMPLE-2-A."
        page = _format(two, buys_without_number=2)
        assert page["summary"] == [
            "2 events resolved, 2 open. 2 buys have no number recorded.",
            "2 markets ended without a yes or no.",
        ]
        assert page["below_price"] == f"2 buys give their side {_LOW} KXEXAMPLE-5-A."
        assert _format([_forecast(1)])["below_price"] == ""

    def test_the_event_list_is_what_was_counted_newest_first(self) -> None:
        page = _format(
            [
                _forecast(1, won=False, price=D("0.123456")),
                _forecast(2, side=ContractSide.NO, result="no", stated=D("0.995"), filled=False),
                _forecast(3, won=None),
            ]
        )
        assert page["events_label"] == "The 2 events"
        shown = ("market", "side", "stated", "price", "result", "filled")
        assert [tuple(e[k] for k in shown) for e in page["events"]] == [
            ("KXEXAMPLE-2-A", "NO", "99.5%", "70%", "Won", "Never filled"),
            ("KXEXAMPLE-1-A", "YES", "90%", "12.3%", "Lost", "Filled"),
        ]
        assert page["groups"][0]["won"] == "1 of 2"


def _text(html: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


_TAB = '<label for="tab-forecasts">Forecasts</label>'
_NONE_YET = (
    "Nothing has resolved yet Once an event does, this compares the chance the agent gave "
    "its side with its order's price and the result"
)
_PICKS = "Its picks Did they win more than the prices implied?"
_NUMBERS = "Its numbers Were the chances it gave closer to the results than the prices?"
_FEW = (
    "Too few to judge. The luck figures and the Brier score show from 30 resolved events. "
    "This scores forecasts, not profit."
)
_ENOUGH = (
    "Much of any lead in the numbers is which side it picked, and picks can be good even "
    "when the numbers score worse. This scores forecasts, not profit."
)


class TestPage:
    @pytest.mark.parametrize(
        ("settings", "market", "p_yes", "shown"),
        [
            ({"kalshi_paper_venue": "simulated"}, MarketType.PREDICTION, 0.6, True),
            ({"trading_mode": "live"}, MarketType.PREDICTION, 0.6, True),
            ({"kalshi_paper_venue": "simulated"}, MarketType.PREDICTION, None, False),
            ({"kalshi_paper_venue": "demo"}, MarketType.PREDICTION, 0.6, False),
            ({"kalshi_paper_venue": "simulated"}, MarketType.STOCKS, 0.6, False),
        ],
        ids=["simulated", "live", "no number recorded", "demo", "stocks with settlements"],
    )
    async def test_the_tab_shows_only_where_there_is_something_to_score(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        settings: dict[str, object],
        market: MarketType,
        p_yes: float | None,
        shown: bool,
    ) -> None:
        await tracking_store.create_session(SESSION, "example", "noop", "", market)
        await seed_forecast(tracking_store, SESSION, "KXEXAMPLE-26-A:yes", p_yes, limit="0.40")
        if market is MarketType.STOCKS:
            await seed_bought(tracking_store, SESSION, "KXEXAMPLE-26-B:yes", "5", "0.40")
            await tracking_store.virtual_book.record_settlement(SESSION, "KXEXAMPLE-26-B:yes", D(1))
        async with dashboard_client(make_app(settings=settings)) as client:
            page = (await client.get(f"/sessions/{SESSION}")).text
        assert (_TAB in page) is shown
        assert ('id="tab-forecasts"' in page) is shown
        assert (f'hx-get="/partials/sessions/{SESSION}/forecasts"' in page) is shown

    async def _tab(
        self, store: TrackingStore, make_app: Callable[..., FastAPI], resolved: int
    ) -> str:
        """The tab over *resolved* events, every fourth one lost, and two still open."""
        await store.create_session(SESSION, "example", "noop", "", MarketType.PREDICTION)
        for n in range(resolved + 2):
            market = f"KXEXAMPLE-{n:02}-A"
            await seed_forecast(store, SESSION, f"{market}:yes", 0.8, limit="0.60")
            if n < resolved:
                await _resolve(store, (market, f"KXEXAMPLE-{n:02}", "yes" if n % 4 else "no"))
        async with dashboard_client(make_app()) as client:
            response = await client.get(f"/partials/sessions/{SESSION}/forecasts")
        assert response.status_code == 200
        return response.text

    async def test_nothing_resolved(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        html = await self._tab(tracking_store, make_app, 0)
        assert _text(html) == f"0 events resolved, 2 open. {_NONE_YET}"

    async def test_both_warnings_show_before_anything_resolves(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        """A number entered for the wrong side is wanted known while its market is open."""
        await tracking_store.create_session(SESSION, "example", "noop", "", MarketType.PREDICTION)
        for ticker, p_yes in (("KXEXAMPLE-01-A", 0.1), ("KXEXAMPLE-02-A", 0.9)):
            await seed_forecast(tracking_store, SESSION, f"{ticker}:yes", p_yes, limit="0.60")
        await _resolve(tracking_store, ("KXEXAMPLE-02-A", "KXEXAMPLE-02", "void"))
        async with dashboard_client(make_app()) as client:
            text = _text((await client.get(f"/partials/sessions/{SESSION}/forecasts")).text)
        assert text == (
            "0 events resolved, 1 open. 1 market ended without a yes or no. "
            f"1 buy gives its side {_LOW} KXEXAMPLE-01-A. {_NONE_YET}"
        )

    @pytest.mark.parametrize(
        ("resolved", "picks"),
        [
            (1, "Won 0 of 1. Its order prices implied 0.6."),
            (29, "Won 21 of 29. Its order prices implied 17.4."),
        ],
    )
    async def test_too_few_to_judge(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        resolved: int,
        picks: str,
    ) -> None:
        html = await self._tab(tracking_store, make_app, resolved)
        text = _text(html)
        assert f"{_PICKS} {picks} {_FEW}" in text
        assert "Its numbers" not in text
        assert _ENOUGH not in text
        assert html.count('<td class="rc-title">KXEXAMPLE-') == resolved
        assert f"The {resolved} event{'s' if resolved > 1 else ''}" in text

    async def test_enough_to_score(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        html = await self._tab(tracking_store, make_app, 30)
        text = _text(html)
        assert text.startswith(f"30 events resolved, 2 open. {_PICKS} Won 22 of 30. ")
        assert (
            f"{_NUMBERS} Brier score 0.200, against 0.213 for its order prices. Lower is closer. "
            f"That is 0.013 closer. Luck alone would rarely give more than 0.100. {_ENOUGH}"
        ) in text
        assert _FEW not in text
        assert (
            "Events Avg said Avg price Won Win rate, likely range "
            "All 30 80% 60% 22 of 30 56\u201386% "
            "Never filled 30 80% 60% 22 of 30 56\u201386% "
            "When it said 80\u201389% 30 80% 60% 22 of 30 56\u201386% "
            "Said and price are for the side it bought: a NO buy at a YES price of 30¢ counts "
            "as 70%. One forecast per event: the first buy with a number, filled or not, "
            "against that order's price. The 30 events "
            "Placed Market Side Said Price Result Order "
        ) in text
        assert text.count(" YES 80% 60% Won Never filled") == 22

    async def test_a_phone_card_labels_its_figures(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        """The table's headings are hidden there. The last figure is a range, not the rate."""
        html = await self._tab(tracking_store, make_app, 1)
        card = html[html.index(">All</td>") :]
        card = card[: card.index("</tr>")]
        assert re.findall(r'data-label="([^"]+)">([^<]+)<', card) == [
            ("said", "80%"),
            ("price", "60%"),
            ("won", "0 of 1"),
            ("likely win rate", "0\u201379%"),
        ]

    @pytest.mark.parametrize(
        ("harness", "line"),
        [
            (AgentHarnessType.CLAUDE_AGENT_SDK, "1 of the 1 came from the model it runs now. "),
            (AgentHarnessType.SCRIPTED, ""),
        ],
    )
    async def test_the_current_model_is_the_latest_cycles(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        harness: AgentHarnessType,
        line: str,
    ) -> None:
        await tracking_store.create_session(SESSION, "example", harness, "older")
        cycle_id = await seed_cycle(tracking_store, SESSION, harness=harness)
        await seed_forecast(
            tracking_store, SESSION, "KXEXAMPLE-26-A:yes", 0.6, limit="0.40", cycle_id=cycle_id
        )
        await _resolve(tracking_store, ("KXEXAMPLE-26-A", "KXEXAMPLE-26", "yes"))
        async with dashboard_client(make_app()) as client:
            text = _text((await client.get(f"/partials/sessions/{SESSION}/forecasts")).text)
        assert text.startswith(f"1 event resolved, 0 open. {line}{_PICKS} ")

    async def test_the_orders_popover_shows_the_number_for_the_side_bought(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        await tracking_store.create_session(SESSION, "example", "noop", "", MarketType.PREDICTION)
        shown = {
            await seed_forecast(
                tracking_store, SESSION, "KXEXAMPLE-26-A:no", 0.08, limit="0.30"
            ): "92% NO",
            await seed_forecast(
                tracking_store, SESSION, "KXEXAMPLE-26-A:yes", 0.92, limit="0.70", source="loaded"
            ): "92% YES",
        }
        without = await seed_forecast(
            tracking_store, SESSION, "KXEXAMPLE-26-A:yes", None, limit="0.70"
        )
        async with dashboard_client(make_app()) as client:
            page = (await client.get(f"/partials/sessions/{SESSION}/orders")).text
        for order_id, stated in shown.items():
            popover = page[page.index(f'<div id="reason-{order_id}"') :]
            popover = popover[: popover.index("</td>")]
            assert _text(popover) == f"Stated probability {stated}"
        assert f"reason-{without}" not in page


type _Call = Callable[[str, dict[str, Any]], Any]


@asynccontextmanager
async def _agent_tools(store: TrackingStore) -> AsyncIterator[_Call]:
    """A trading agent's tool calls over HTTP, through the server's own middleware, to a
    Kalshi that rests every order."""
    placed = itertools.count(1)

    def exchange(_request: httpx.Request) -> httpx.Response:
        receipt = {"fill_count": "0.00", "remaining_count": "5.00"}
        return mock_response(json_data={"order_id": f"placed-order-{next(placed)}"} | receipt)

    settings = make_kalshi_settings(kalshi_private_key=kalshi_test_pem())
    registry = RunContextRegistry()
    sock, port = loopback_socket()
    mcp = create_unified_mcp(
        UnifiedResources(
            settings=settings,
            tracker=store,
            virtual_book=VirtualBook(store=store),
            registry=registry,
            mcp_http_url=f"http://127.0.0.1:{port}/mcp",
            brokers={MarketType.PREDICTION: kalshi_broker_over(exchange)},
        )
    )
    registry.set_tool_catalog(await build_tool_catalog(mcp))
    await store.create_session(SESSION, "example", "noop", "", MarketType.PREDICTION)
    context = make_run_context(
        session_id=SESSION,
        cycle_id=await seed_cycle(store, SESSION),
        read_only=False,
        market_types=frozenset({MarketType.PREDICTION}),
    )
    token = registry.register(context, settings)

    async def call(tool: str, args: dict[str, Any]) -> CallToolResult:
        async def run(client: Client[Any]) -> CallToolResult:
            return await client.call_tool(tool, args, raise_on_error=False)

        return await mcp_client_roundtrip(port, token, run)

    async with running_mcp_server(mcp, sock):
        yield call


def _said(result: CallToolResult) -> str:
    return "".join(block.text for block in result.content if block.type == "text")


_ORDER = {
    "ticker": "KXEXAMPLE-26-A",
    "action": "buy",
    "side": "no",
    "count": 5,
    "yes_price": 0.3,
    "thesis": "Synthetic.",
}


class TestEnteredProbability:
    async def test_the_agents_number_is_stored_as_entered(
        self, tracking_store: TrackingStore
    ) -> None:
        async with _agent_tools(tracking_store) as call:
            for value in (0.08, 0, 1, "0.5"):
                result = await call("place_prediction_order", _ORDER | {"yes_probability": value})
                assert not result.is_error, _said(result)
        orders = await tracking_store.get_session_orders(SESSION)
        assert [(o.yes_probability, o.yes_probability_source) for o in reversed(orders)] == [
            (0.08, None),
            (0.0, None),
            (1.0, None),
            (0.5, None),
        ]
        first = (await tracking_store.get_forecasts(SESSION))[0]
        assert (first.stated, first.price) == (D("0.92"), D("0.7"))

    async def test_an_unusable_number_never_stops_the_order(
        self, tracking_store: TrackingStore
    ) -> None:
        """It is placed, says what it would have said without one, and records none. Only
        the log tells, naming the session and the market."""
        unusable = [92, 1.01, -0.1, "92%", "NaN", "Infinity", "", "likely", True, [0.9], {"p": 0.9}]
        unusable += [10**400]
        answers = set()
        with structlog.testing.capture_logs() as logs:
            async with _agent_tools(tracking_store) as call:
                for args in ({}, *({"yes_probability": value} for value in [None, *unusable])):
                    result = await call("place_prediction_order", _ORDER | args)
                    assert not result.is_error, (args, _said(result))
                    answer = json.loads(_said(result))
                    del answer["order_id"], answer["client_order_id"]
                    answers.add(json.dumps(answer))
        assert len(answers) == 1
        orders = await tracking_store.get_session_orders(SESSION)
        assert len(orders) == len(unusable) + 2
        assert {o.yes_probability for o in orders} == {None}
        assert not await tracking_store.has_forecasts(SESSION)
        logged = [e for e in logs if e["event"] == "yes_probability_unusable"]
        assert [(e["log_level"], e["session_id"], e["ticker"]) for e in logged] == [
            ("warning", SESSION, _ORDER["ticker"])
        ] * len(unusable)

    async def test_orders_give_the_agent_back_only_what_it_entered(
        self, tracking_store: TrackingStore
    ) -> None:
        """An order without a number, and one whose number was loaded afterwards, read as
        they would with no such field."""
        async with _agent_tools(tracking_store) as call:
            for args in ({"yes_probability": 0}, {}):
                await call("place_prediction_order", _ORDER | args)
            await seed_forecast(
                tracking_store, SESSION, "KXEXAMPLE-26-B:yes", 0.6, limit="0.40", source="loaded"
            )
            await seed_forecast(tracking_store, SESSION, "AAPL", None, limit="190")
            listed = json.loads(_said(await call("get_orders", {})))["orders"]
            single = [
                json.loads(_said(await call("get_order", {"order_id": row["order_id"]})))
                for row in listed
            ]
        assert single == listed
        stock, loaded, without, entered = listed
        assert entered.pop("yes_probability") == 0
        assert list(entered) == list(without) == list(loaded) == list(stock)
        assert list(stock)[-2:] == ["thesis", "invalidation"]
