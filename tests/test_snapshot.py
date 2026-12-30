"""Tests for snapshot_portfolio error handling and market overview."""

import asyncio
from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
import structlog

from printer.brokers.alpaca.market_data import MarketDataClient
from printer.config import RiskLimits
from printer.core.snapshot import (
    market_data_clients,
    resolved_benchmark,
    snapshot_portfolio,
)
from printer.prompts.prefetch import (
    fetch_market_overview,
    fetch_option_greeks,
    fetch_universe_enrichment,
    fetch_upcoming_catalysts,
)
from printer.support.types import MarketType, OptionType
from printer.tracking.metrics import compute_alpha
from printer.tracking.store import TrackingStore
from printer.trading.enrichment import enrich_positions_by_broker
from printer.trading.fundamentals import EarningsEvent, EconomicEvent
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import (
    ActiveStock,
    MarketMover,
    MarketSnapshot,
    OptionSnapshot,
    OrderSide,
    Position,
)
from tests.helpers import (
    make_fmp_settings,
    make_settings,
    make_snapshot,
    make_strategy,
    mock_response,
)


@pytest.fixture(autouse=True)
def _block_cycle_external_apis() -> None:
    # Override conftest's global patch — this file tests these factories directly.
    return


class TestSnapshotPortfolioErrorPath:
    """snapshot_portfolio wraps its body in try/except — failures must never propagate."""

    async def test_exception_does_not_propagate(self, tracking_store: TrackingStore) -> None:
        """If an internal call raises, snapshot_portfolio swallows it."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        # Mock virtual_book to blow up on get_positions
        mock_vbook = MagicMock()
        mock_vbook.get_positions = AsyncMock(side_effect=RuntimeError("db exploded"))

        with patch.object(
            type(tracking_store), "virtual_book", new_callable=PropertyMock
        ) as mock_prop:
            mock_prop.return_value = mock_vbook
            # Should not raise
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="test-sess",
                cycle_id="test-cycle",
            )

    async def test_exception_is_logged(self, tracking_store: TrackingStore) -> None:
        """When snapshot_portfolio catches an exception, it logs a warning."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = MagicMock()

        mock_vbook = MagicMock()
        mock_vbook.get_positions = AsyncMock(side_effect=ValueError("broken"))

        with patch.object(
            type(tracking_store), "virtual_book", new_callable=PropertyMock
        ) as mock_prop:
            mock_prop.return_value = mock_vbook
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="test-sess",
                cycle_id="cyc-1",
            )

        log.warning.assert_called_once()
        call_args = log.warning.call_args
        assert call_args[0][0] == "portfolio_snapshot_failed"
        assert call_args[1]["cycle_id"] == "cyc-1"


def _make_position(symbol: str) -> Position:
    """Minimal Position for enrichment tests — only symbol is used for routing."""
    return Position(
        symbol=symbol,
        qty=Decimal("1"),
        side=OrderSide.BUY,
        avg_entry_price=Decimal("100"),
        cost_basis=Decimal("100"),
        realized_pnl=Decimal("0"),
    )


async def _noop_enrich(
    _settings, positions, market, _log, *, needs_balance, broker, market_data=None
):
    """Stand-in for enrich_and_fetch_balance that returns no enrichment data."""
    return positions, None, None, None


class TestEnrichPositionsByBrokerFiltering:
    """F-5 — only positions whose symbol belongs to *market* are passed to the data feed.

    Previously the entire positions list was handed off, so an Alpaca stock
    snapshot call would receive crypto pairs (``BTC/USD``) and Kalshi vbook
    symbols (``TICKER:yes``) and either 400 or silently drop them.
    """

    async def test_stocks_path_filters_non_stock_symbols_from_api_call(self) -> None:
        stock_md = AsyncMock()
        stock_md.get_snapshots = AsyncMock(return_value=[])

        positions = [
            _make_position("AAPL"),
            _make_position("BTC/USD"),
            _make_position("PRES-DEM:yes"),
            _make_position("MSFT"),
        ]
        result = await enrich_positions_by_broker(
            MarketType.STOCKS, positions, market_data=stock_md
        )

        # Only stock symbols are passed to the stock-market-data client.
        stock_md.get_snapshots.assert_awaited_once()
        passed_symbols = stock_md.get_snapshots.call_args.args[0]
        assert set(passed_symbols) == {"AAPL", "MSFT"}
        # Full position list is returned, non-stock positions unchanged.
        assert [p.symbol for p in result] == ["AAPL", "BTC/USD", "PRES-DEM:yes", "MSFT"]

    async def test_crypto_path_filters_non_crypto_symbols(self) -> None:
        crypto_md = AsyncMock()
        crypto_md.get_snapshots = AsyncMock(return_value=[])

        positions = [_make_position("AAPL"), _make_position("BTC/USD")]
        await enrich_positions_by_broker(MarketType.CRYPTO, positions, market_data=crypto_md)

        crypto_md.get_snapshots.assert_awaited_once()
        passed_symbols = crypto_md.get_snapshots.call_args.args[0]
        assert passed_symbols == ["BTC/USD"]

    async def test_repeated_symbol_keeps_each_position(self) -> None:
        """A list spanning sessions can hold one symbol twice; each position keeps
        its own quantity once priced."""
        stock_md = AsyncMock()
        stock_md.get_snapshots = AsyncMock(
            return_value=[make_snapshot("AAPL", price=Decimal("110"))]
        )
        small, large = _make_position("AAPL"), _make_position("AAPL")
        large = large.model_copy(update={"qty": Decimal("5"), "cost_basis": Decimal("500")})

        result = await enrich_positions_by_broker(
            MarketType.STOCKS, [small, _make_position("BTC/USD"), large], market_data=stock_md
        )

        assert [p.qty for p in result] == [Decimal("1"), Decimal("1"), Decimal("5")]
        assert [p.current_price for p in result] == [Decimal("110"), None, Decimal("110")]

    async def test_no_matching_symbols_skips_api_call(self) -> None:
        stock_md = AsyncMock()
        stock_md.get_snapshots = AsyncMock(return_value=[])

        positions = [_make_position("BTC/USD"), _make_position("PRES-DEM:yes")]
        result = await enrich_positions_by_broker(
            MarketType.STOCKS, positions, market_data=stock_md
        )

        stock_md.get_snapshots.assert_not_called()
        assert [p.symbol for p in result] == ["BTC/USD", "PRES-DEM:yes"]


class TestSnapshotPortfolioDedup:
    """F-4 — broker balance is fetched once per BrokerName, even when the
    caller-provided ``brokers`` map is empty (each iteration would otherwise
    build a fresh temp adapter and sum its balance, double-counting)."""

    async def test_empty_brokers_map_does_not_double_count(
        self, tracking_store: TrackingStore
    ) -> None:
        # Strategy with no capital_allocation so broker balance is consulted.
        settings = make_settings()
        strategy = make_strategy(
            capital_allocation=None,
            markets=[MarketType.STOCKS, MarketType.CRYPTO],
        )
        log = structlog.get_logger()

        call_count = 0

        async def _fake_enrich(
            _settings, positions, market, _log, *, needs_balance, broker, market_data=None
        ):
            nonlocal call_count
            if needs_balance:
                call_count += 1
                # Each "broker" returns $100 of equity; if dedup is broken and
                # both STOCKS and CRYPTO fetch balance, we'd see $200.
                return positions, Decimal("100"), Decimal("100"), Decimal("100")
            return positions, None, None, None

        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _fake_enrich),
            patch("printer.core.snapshot._fetch_benchmark_price", AsyncMock(return_value=None)),
        ):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS, MarketType.CRYPTO}),
                log,
                session_id="sess-dedup",
                brokers={},  # empty — this is the bug scenario
            )

        # STOCKS + CRYPTO both route to Alpaca — balance should fetch exactly once.
        assert call_count == 1

    async def test_capital_allocation_change_logs_warning(
        self, tracking_store: TrackingStore
    ) -> None:
        """Mid-session allocation changes emit a warning so operator edits are auditable."""
        settings = make_settings()
        log = MagicMock()

        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich),
            patch("printer.core.snapshot._fetch_benchmark_price", AsyncMock(return_value=None)),
        ):
            # First snapshot — no prior, so no warning even though allocation is set.
            await snapshot_portfolio(
                settings,
                tracking_store,
                make_strategy(capital_allocation=Decimal("10000")),
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-alloc-warn",
            )
            # Same allocation — must not warn.
            await snapshot_portfolio(
                settings,
                tracking_store,
                make_strategy(capital_allocation=Decimal("10000")),
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-alloc-warn",
            )
            assert not log.warning.called

            # Allocation bumped — must warn with old/new/delta.
            await snapshot_portfolio(
                settings,
                tracking_store,
                make_strategy(capital_allocation=Decimal("15000")),
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-alloc-warn",
            )

        log.warning.assert_called_once()
        event, kwargs = log.warning.call_args[0][0], log.warning.call_args[1]
        assert event == "capital_allocation_changed"
        assert kwargs["old"] == "10000"
        assert kwargs["new"] == "15000"
        assert kwargs["delta"] == "5000"

    async def test_populated_brokers_map_also_dedups(self, tracking_store: TrackingStore) -> None:
        from printer.brokers import BrokerName

        settings = make_settings()
        strategy = make_strategy(
            capital_allocation=None,
            markets=[MarketType.STOCKS, MarketType.CRYPTO],
        )
        log = structlog.get_logger()

        call_count = 0

        async def _fake_enrich(
            _settings, positions, market, _log, *, needs_balance, broker, market_data=None
        ):
            nonlocal call_count
            if needs_balance:
                call_count += 1
                return positions, Decimal("100"), Decimal("100"), Decimal("100")
            return positions, None, None, None

        # Both slots reference the SAME broker instance — as session_brokers.by_name does.
        shared_alpaca = MagicMock()
        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _fake_enrich),
            patch("printer.core.snapshot._fetch_benchmark_price", AsyncMock(return_value=None)),
        ):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS, MarketType.CRYPTO}),
                log,
                session_id="sess-dedup-populated",
                brokers={BrokerName.ALPACA: shared_alpaca},
            )

        assert call_count == 1


class TestSnapshotPortfolioEnrichmentFailureGuard:
    """When every position fails enrichment (e.g. broker quote API outage),
    build_strategy_account coalesces unrealized_pnl=None to ZERO and would
    persist allocation+realized as if it were true equity. The guard skips
    the write so the chart resumes correctly on the next successful cycle.
    """

    async def test_skips_write_when_all_positions_unenriched(
        self, tracking_store: TrackingStore
    ) -> None:
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = MagicMock()

        # current_price=None by default — simulates total enrichment failure.
        positions = [_make_position("KXSAMPLELAND-29:yes")]
        assert positions[0].current_price is None

        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.PREDICTION}),
                log,
                session_id="sess-enrich-fail",
                positions=positions,
                realized_pnl=Decimal("0"),
            )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-enrich-fail")
        assert snapshots == []

        log.warning.assert_called_once()
        event = log.warning.call_args[0][0]
        kwargs = log.warning.call_args[1]
        assert event == "portfolio_snapshot_skipped_enrichment_failed"
        assert kwargs["session_id"] == "sess-enrich-fail"
        assert kwargs["position_count"] == 1

    async def test_writes_snapshot_when_no_positions(self, tracking_store: TrackingStore) -> None:
        """Empty-position cycles must still snapshot — the guard only fires when
        positions exist but none were enriched."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich),
            patch("printer.core.snapshot._fetch_benchmark_price", AsyncMock(return_value=None)),
        ):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.PREDICTION}),
                log,
                session_id="sess-empty-pos",
                positions=[],
                realized_pnl=Decimal("0"),
            )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-empty-pos")
        assert len(snapshots) == 1
        assert snapshots[0].equity == Decimal("10000")

    async def test_skips_write_when_no_equity_source(self, tracking_store: TrackingStore) -> None:
        """No allocation and no broker balance: an equity-0 row beside a real P&L
        would read as a total loss to the drawdown breaker, so nothing is written."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=None)
        log = MagicMock()

        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-no-equity",
                positions=[],
                realized_pnl=Decimal("-50"),
            )

        assert await tracking_store.get_portfolio_snapshots(session_id="sess-no-equity") == []
        assert log.warning.call_args[0][0] == "portfolio_snapshot_skipped_no_equity_source"


class TestBenchmarkCapture:
    """snapshot_portfolio captures the benchmark price at snapshot time."""

    def test_resolved_benchmark_stocks(self) -> None:
        strategy = make_strategy(markets=[MarketType.STOCKS])
        assert resolved_benchmark(strategy) == "SPY"

    def test_resolved_benchmark_crypto(self) -> None:
        strategy = make_strategy(markets=[MarketType.CRYPTO])
        assert resolved_benchmark(strategy) == "BTC/USD"

    def test_resolved_benchmark_multi_market_prefers_stocks(self) -> None:
        strategy = make_strategy(markets=[MarketType.STOCKS, MarketType.CRYPTO])
        assert resolved_benchmark(strategy) == "SPY"

    def test_resolved_benchmark_prediction_returns_none(self) -> None:
        strategy = make_strategy(markets=[MarketType.PREDICTION])
        assert resolved_benchmark(strategy) is None

    def test_resolved_benchmark_explicit_wins(self) -> None:
        strategy = make_strategy(markets=[MarketType.STOCKS], benchmark="QQQ")
        assert resolved_benchmark(strategy) == "QQQ"

    async def test_snapshot_persists_benchmark_price(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        stock_md = AsyncMock()
        stock_md.get_snapshot = AsyncMock(return_value=make_snapshot(price=Decimal("500.50")))

        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-bench-ok",
                market_data={MarketType.STOCKS: stock_md},
            )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-bench-ok")
        assert len(snapshots) == 1
        assert snapshots[0].benchmark_symbol == "SPY"
        assert snapshots[0].benchmark_price == Decimal("500.50")
        stock_md.get_snapshot.assert_awaited_once_with("SPY")

    async def test_snapshot_succeeds_when_benchmark_fetch_fails(
        self, tracking_store: TrackingStore
    ) -> None:
        """A benchmark fetch failure must never block the snapshot — price stays NULL."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        stock_md = AsyncMock()
        stock_md.get_snapshot = AsyncMock(side_effect=RuntimeError("rate limited"))

        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-bench-fail",
                market_data={MarketType.STOCKS: stock_md},
            )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-bench-fail")
        assert len(snapshots) == 1
        assert snapshots[0].benchmark_symbol == "SPY"
        assert snapshots[0].benchmark_price is None

    async def test_prediction_only_strategy_skips_benchmark(
        self, tracking_store: TrackingStore
    ) -> None:
        settings = make_settings()
        strategy = make_strategy(
            markets=[MarketType.PREDICTION], capital_allocation=Decimal("1000")
        )
        log = structlog.get_logger()

        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.PREDICTION}),
                log,
                session_id="sess-prediction-only",
            )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-prediction-only")
        assert len(snapshots) == 1
        assert snapshots[0].benchmark_symbol is None
        assert snapshots[0].benchmark_price is None

    async def test_snapshot_uses_market_data_for_when_no_client_provided(
        self, tracking_store: TrackingStore
    ) -> None:
        """Production callers omit market_data — exercise the temp-client fallback."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        md_client = AsyncMock()
        md_client.get_snapshot = AsyncMock(return_value=make_snapshot(price=Decimal("500")))
        md_client.close = AsyncMock()

        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich),
            patch("printer.core.snapshot.market_data_for", return_value=md_client) as mock_factory,
        ):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-bench-fallback",
            )

        mock_factory.assert_called_once_with(settings, MarketType.STOCKS)
        md_client.get_snapshot.assert_awaited_once_with("SPY")
        md_client.close.assert_awaited_once()
        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-bench-fallback")
        assert len(snapshots) == 1
        assert snapshots[0].benchmark_price == Decimal("500")

    async def test_market_data_for_client_closed_when_fetch_fails(
        self, tracking_store: TrackingStore
    ) -> None:
        """try/finally must close the temp client even when get_snapshot raises."""
        settings = make_settings()
        strategy = make_strategy(capital_allocation=Decimal("10000"))
        log = structlog.get_logger()

        md_client = AsyncMock()
        md_client.get_snapshot = AsyncMock(side_effect=RuntimeError("rate limited"))
        md_client.close = AsyncMock()

        with (
            patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich),
            patch("printer.core.snapshot.market_data_for", return_value=md_client),
        ):
            await snapshot_portfolio(
                settings,
                tracking_store,
                strategy,
                frozenset({MarketType.STOCKS}),
                log,
                session_id="sess-bench-fallback-fail",
            )

        md_client.close.assert_awaited_once()
        snapshots = await tracking_store.get_portfolio_snapshots(
            session_id="sess-bench-fallback-fail"
        )
        assert len(snapshots) == 1
        assert snapshots[0].benchmark_symbol == "SPY"
        assert snapshots[0].benchmark_price is None


class TestMarketDataClients:
    async def test_closes_what_it_built_past_a_failing_close(self) -> None:
        """A failed close is logged and the rest still close; a provided client stays open."""
        provided, failing, built = AsyncMock(), AsyncMock(), AsyncMock()
        failing.close.side_effect = RuntimeError("socket gone")
        factory = {MarketType.STOCKS: failing, MarketType.CRYPTO: built}

        with (
            patch("printer.core.snapshot.market_data_for", side_effect=lambda _s, mt: factory[mt]),
            structlog.testing.capture_logs() as logs,
        ):
            async with market_data_clients(
                make_settings(),
                [MarketType.STOCKS, MarketType.CRYPTO, MarketType.OPTIONS],
                {MarketType.OPTIONS: provided},
            ) as md:
                assert md == {MarketType.OPTIONS: provided, **factory}

        failing.close.assert_awaited_once()
        built.close.assert_awaited_once()
        provided.close.assert_not_awaited()
        assert [e for e in logs if e["event"] == "md_close_failed"] == [
            {
                "event": "md_close_failed",
                "market": "stocks",
                "error": "socket gone",
                "log_level": "debug",
            }
        ]


# An overnight book frozen at its Friday 4am ET close: the feed serves it all through the
# weekend nights, far above the real market.
_FROZEN_OVERNIGHT_QUOTE = {"bp": 712.0, "ap": 740.0, "bs": 1, "as": 1, "t": "2026-10-16T08:00:00Z"}


class TestBenchmarkPriceSource:
    """The consolidated tape against the overnight feed and odd-lot prints."""

    @staticmethod
    def _client_at(
        now: datetime, *, bid: float, ask: float, last_trade: float = 700.0
    ) -> MarketDataClient:
        async def route(path: str, *, params: dict[str, str]) -> httpx.Response:
            symbol = params["symbols"]
            if path.endswith("/quotes/latest"):
                return mock_response(json_data={"quotes": {symbol: _FROZEN_OVERNIGHT_QUOTE}})
            snapshot = {
                "latestTrade": {"p": last_trade, "s": 10, "t": now.isoformat()},
                "latestQuote": {"bp": bid, "ap": ask, "bs": 40, "as": 80, "t": now.isoformat()},
            }
            return mock_response(json_data={symbol: snapshot})

        with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
            client = MarketDataClient(make_settings(), now_fn=lambda: now)
        client._http.get = AsyncMock(side_effect=route)
        return client

    @staticmethod
    async def _snapshot_with(
        store: TrackingStore, client: MarketDataProtocol, *, session_id: str
    ) -> None:
        with patch("printer.core.snapshot.enrich_and_fetch_balance", _noop_enrich):
            await snapshot_portfolio(
                make_settings(),
                store,
                make_strategy(capital_allocation=Decimal("5000"), benchmark="QQQ"),
                frozenset({MarketType.STOCKS}),
                structlog.get_logger(),
                session_id=session_id,
                market_data={MarketType.STOCKS: client},
            )

    async def test_alpha_window_starting_on_a_no_session_night_uses_the_real_market(
        self, tracking_store: TrackingStore
    ) -> None:
        """Friday 8pm ET to Saturday 4am has no overnight session to refresh the quote."""
        session = "sess-no-session-night"
        saturday = datetime(2026, 10, 17, 0, 47, tzinfo=UTC)
        tuesday = datetime(2026, 11, 3, 22, 22, tzinfo=UTC)
        for client in (
            self._client_at(saturday, bid=707.77, ask=707.98),
            self._client_at(tuesday, bid=688.02, ask=688.08),
        ):
            await self._snapshot_with(tracking_store, client, session_id=session)

        snapshots = await tracking_store.get_portfolio_snapshots(session_id=session)
        assert [s.benchmark_price for s in reversed(snapshots)] == [
            Decimal("707.875"),
            Decimal("688.05"),
        ]
        alpha = compute_alpha(snapshots)
        assert alpha is not None
        assert round(alpha.benchmark_return, 6) == Decimal("-0.028006")

    async def test_price_is_the_quote_mid_not_an_off_market_print(
        self, tracking_store: TrackingStore
    ) -> None:
        """A small odd lot can print 5% off the market after hours."""
        session = "sess-odd-lot"
        await self._snapshot_with(
            tracking_store,
            self._client_at(
                datetime(2026, 10, 23, 21, 5, tzinfo=UTC),
                bid=705.38,
                ask=705.44,
                last_trade=667.3625,
            ),
            session_id=session,
        )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id=session)
        assert snapshots[0].benchmark_price == Decimal("705.41")

    async def test_no_quote_records_no_price(self, tracking_store: TrackingStore) -> None:
        session = "sess-no-quote"
        md = AsyncMock()
        md.get_snapshot = AsyncMock(
            return_value=MarketSnapshot(symbol="QQQ", latest_trade_price=Decimal("700"))
        )
        await self._snapshot_with(tracking_store, md, session_id=session)

        snapshots = await tracking_store.get_portfolio_snapshots(session_id=session)
        assert snapshots[0].benchmark_symbol == "QQQ"
        assert snapshots[0].benchmark_price is None


class TestEnrichAndFetchBalanceReusesMarketData:
    """When a caller-provided market_data client is passed, no temp one is built."""

    async def test_passed_market_data_is_used_without_registry_build(self) -> None:
        from printer.core.snapshot import enrich_and_fetch_balance

        settings = make_settings()
        log = structlog.get_logger()

        positions = [
            Position(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("150"),
                cost_basis=Decimal("1500"),
                realized_pnl=Decimal("0"),
            )
        ]

        provided_md = AsyncMock()
        provided_md.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL")])

        # If the helper builds its own client, this patch would be called.
        with patch("printer.core.snapshot.market_data_for") as registry_builder:
            await enrich_and_fetch_balance(
                settings,
                positions,
                MarketType.STOCKS,
                log,
                needs_balance=False,
                broker=AsyncMock(),
                market_data=provided_md,
            )

        registry_builder.assert_not_called()
        provided_md.get_snapshots.assert_awaited_once()


# ── Market Overview ──────────────────────────────────────────────────


class TestFetchMarketOverview:
    async def test_prediction_only_returns_none(self) -> None:
        settings = make_settings()
        result = await fetch_market_overview(settings, frozenset({MarketType.PREDICTION}))
        assert result is None

    async def test_no_alpaca_returns_none(self) -> None:
        settings = make_settings(alpaca_api_key="", alpaca_secret_key="")
        result = await fetch_market_overview(settings, frozenset({MarketType.STOCKS}))
        assert result is None

    @patch("printer.brokers.MarketDataClient")
    async def test_stocks_returns_overview(self, mock_md_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(
            return_value=[make_snapshot("SPY"), make_snapshot("QQQ")]
        )
        mock_client.get_market_movers = AsyncMock(
            return_value={
                "gainers": [
                    MarketMover(
                        symbol="NVDA",
                        percent_change=Decimal("5.2"),
                        change=Decimal("5"),
                        price=Decimal("900"),
                    )
                ],
                "losers": [
                    MarketMover(
                        symbol="TSLA",
                        percent_change=Decimal("-3.4"),
                        change=Decimal("-8"),
                        price=Decimal("230"),
                    )
                ],
            }
        )
        mock_client.get_most_actives = AsyncMock(
            return_value=[
                ActiveStock(symbol="NVDA", volume=Decimal("45000000"), trade_count=100000)
            ]
        )
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        settings = make_settings()
        result = await fetch_market_overview(settings, frozenset({MarketType.STOCKS}))
        assert result is not None
        assert len(result.index_snapshots) == 2
        assert result.index_snapshots[0].symbol == "SPY"
        assert len(result.gainers) == 1
        assert len(result.losers) == 1
        assert len(result.most_active) == 1

    @patch("printer.brokers.CryptoMarketDataClient")
    async def test_crypto_returns_overview(self, mock_crypto_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(
            return_value=[make_snapshot("BTC/USD"), make_snapshot("ETH/USD")]
        )
        mock_client.close = AsyncMock()
        mock_crypto_cls.return_value = mock_client

        settings = make_settings()
        result = await fetch_market_overview(settings, frozenset({MarketType.CRYPTO}))
        assert result is not None
        assert len(result.index_snapshots) == 2
        assert result.index_snapshots[0].symbol == "BTC/USD"
        assert result.gainers == []
        assert result.losers == []

    @patch("printer.brokers.CryptoMarketDataClient")
    @patch("printer.brokers.MarketDataClient")
    async def test_mixed_markets_merges_snapshots(
        self, mock_md_cls: MagicMock, mock_crypto_cls: MagicMock
    ) -> None:
        mock_stock = MagicMock()
        mock_stock.get_snapshots = AsyncMock(
            return_value=[make_snapshot("SPY"), make_snapshot("QQQ")]
        )
        mock_stock.get_market_movers = AsyncMock(
            return_value={
                "gainers": [
                    MarketMover(
                        symbol="NVDA",
                        percent_change=Decimal("5.2"),
                        change=Decimal("5"),
                        price=Decimal("900"),
                    )
                ],
                "losers": [],
            }
        )
        mock_stock.get_most_actives = AsyncMock(return_value=[])
        mock_stock.close = AsyncMock()
        mock_md_cls.return_value = mock_stock

        mock_crypto = MagicMock()
        mock_crypto.get_snapshots = AsyncMock(
            return_value=[make_snapshot("BTC/USD"), make_snapshot("ETH/USD")]
        )
        mock_crypto.close = AsyncMock()
        mock_crypto_cls.return_value = mock_crypto

        settings = make_settings()
        result = await fetch_market_overview(
            settings, frozenset({MarketType.STOCKS, MarketType.CRYPTO})
        )
        assert result is not None
        assert len(result.index_snapshots) == 4
        symbols = [s.symbol for s in result.index_snapshots]
        assert "SPY" in symbols
        assert "BTC/USD" in symbols
        assert len(result.gainers) == 1
        assert result.gainers[0].symbol == "NVDA"

    @patch("printer.brokers.CryptoMarketDataClient")
    @patch("printer.brokers.MarketDataClient")
    async def test_stock_index_down_keeps_the_crypto_overview(
        self, mock_md_cls: MagicMock, mock_crypto_cls: MagicMock
    ) -> None:
        """One index failing is a partial overview, not a failed fetch."""
        mock_stock = MagicMock()
        mock_stock.get_snapshots = AsyncMock(side_effect=RuntimeError("stocks down"))
        mock_stock.get_market_movers = AsyncMock(side_effect=RuntimeError("stocks down"))
        mock_stock.get_most_actives = AsyncMock(side_effect=RuntimeError("stocks down"))
        mock_stock.close = AsyncMock()
        mock_md_cls.return_value = mock_stock
        mock_crypto = MagicMock()
        mock_crypto.get_snapshots = AsyncMock(return_value=[make_snapshot("BTC/USD")])
        mock_crypto.close = AsyncMock()
        mock_crypto_cls.return_value = mock_crypto

        result = await fetch_market_overview(
            make_settings(), frozenset({MarketType.STOCKS, MarketType.CRYPTO})
        )

        assert result is not None
        assert [s.symbol for s in result.index_snapshots] == ["BTC/USD"]

    @patch("printer.brokers.MarketDataClient")
    async def test_index_up_with_the_rest_down_is_an_overview(self, mock_md_cls: MagicMock) -> None:
        """Movers, actives and cross-asset failing leave the index overview standing."""
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(
            side_effect=[[make_snapshot("SPY")], RuntimeError("cross-asset down")]
        )
        mock_client.get_market_movers = AsyncMock(side_effect=RuntimeError("movers down"))
        mock_client.get_most_actives = AsyncMock(side_effect=RuntimeError("actives down"))
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        result = await fetch_market_overview(make_settings(), frozenset({MarketType.STOCKS}))

        assert result is not None
        assert [s.symbol for s in result.index_snapshots] == ["SPY"]
        assert (result.gainers, result.most_active, result.cross_asset_snapshots) == ([], [], [])

    @patch("printer.brokers.MarketDataClient")
    async def test_failure_raises(self, mock_md_cls: MagicMock) -> None:
        """Every index snapshot failing is a failed fetch, raised so the cycle marks
        the section unavailable instead of dropping it like a quiet market."""
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.get_market_movers = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.get_most_actives = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        settings = make_settings()
        with pytest.raises(RuntimeError, match="API down"):
            await fetch_market_overview(settings, frozenset({MarketType.STOCKS}))


# ── Universe Enrichment ──────────────────────────────────────────────


class TestFetchUniverseEnrichment:
    async def test_empty_allowed_symbols_returns_empty(self) -> None:
        settings = make_settings()
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=[])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is None

    async def test_too_many_symbols_returns_empty(self) -> None:
        settings = make_settings()
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=[f"SYM{i}" for i in range(25)])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is None

    async def test_prediction_only_returns_empty(self) -> None:
        settings = make_settings()
        strategy = make_strategy(markets=["prediction"])
        risk = RiskLimits(allowed_symbols=["KXBTC-123"])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is None

    async def test_no_alpaca_returns_empty(self) -> None:
        settings = make_settings(alpaca_api_key="", alpaca_secret_key="")
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=["AAPL", "MSFT"])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is None

    @patch("printer.brokers.MarketDataClient")
    async def test_stock_symbols_returns_enrichment(self, mock_md_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(
            return_value=[make_snapshot("AAPL"), make_snapshot("MSFT")]
        )
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        settings = make_settings()
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=["AAPL", "MSFT"])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is not None
        assert [s.symbol for s in result.snapshots] == ["AAPL", "MSFT"]
        assert result.news == []

    @patch("printer.brokers.MarketDataClient")
    async def test_partial_failure_still_returns_data(self, mock_md_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL")])
        mock_client.get_news = AsyncMock(side_effect=RuntimeError("News API down"))
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        settings = make_settings()
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=["AAPL"])
        result = await fetch_universe_enrichment(settings, strategy, risk)
        assert result is not None
        assert [s.symbol for s in result.snapshots] == ["AAPL"]

    @patch("printer.brokers.MarketDataClient")
    async def test_total_failure_raises(self, mock_md_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_snapshots = AsyncMock(side_effect=RuntimeError("Snapshots down"))
        mock_client.get_news = AsyncMock(side_effect=RuntimeError("News API down"))
        mock_client.close = AsyncMock()
        mock_md_cls.return_value = mock_client

        settings = make_settings()
        strategy = make_strategy()
        risk = RiskLimits(allowed_symbols=["AAPL"])
        with pytest.raises(RuntimeError, match="Snapshots down"):
            await fetch_universe_enrichment(settings, strategy, risk)


# ── Upcoming Catalysts ──────────────────────────────────────────────


def _earnings(symbol: str, date: str = "2026-04-10") -> EarningsEvent:
    return EarningsEvent(symbol=symbol, date=date)


def _economic(event: str, date: str = "2026-04-10", impact: str = "High") -> EconomicEvent:
    return EconomicEvent(event=event, date=date, country="US", impact=impact)


class TestFetchUpcomingCatalysts:
    async def test_no_fmp_returns_none(self) -> None:
        settings = make_settings(fmp_api_key="")
        result = await fetch_upcoming_catalysts(settings, ["AAPL"], ["AAPL"])
        assert result is None

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_window_anchored_to_et_date(
        self, mock_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """9pm ET is already tomorrow in UTC — the window must not skip today."""
        from datetime import datetime

        from printer.trading.sessions import ET
        from tests.helpers import frozen_datetime

        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(return_value=[_earnings("AAPL")])
        mock_client.get_economic_calendar = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        # 2026-07-08 21:00 ET == 2026-07-09 01:00 UTC.
        monkeypatch.setattr(
            "printer.prompts.prefetch.datetime",
            frozen_datetime(datetime(2026, 7, 8, 21, 0, tzinfo=ET)),
        )

        settings = make_fmp_settings()
        await fetch_upcoming_catalysts(settings, ["AAPL"], None)
        start, end = mock_client.get_earnings_calendar.call_args.args
        assert start == date(2026, 7, 8)
        assert end == date(2026, 7, 10)

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_filters_earnings_to_relevant_symbols(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(
            return_value=[_earnings("AAPL"), _earnings("TSLA"), _earnings("GOOG")]
        )
        mock_client.get_economic_calendar = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        settings = make_fmp_settings()
        result = await fetch_upcoming_catalysts(settings, ["AAPL"], ["GOOG"])
        assert result is not None
        symbols = [e.symbol for e in result.earnings]
        assert "AAPL" in symbols  # held
        assert "GOOG" in symbols  # allowed
        assert "TSLA" not in symbols  # neither

    @pytest.mark.parametrize(("held", "listed"), [("BRK.B", "BRK-B"), ("TPC", "TPC")])
    @patch("printer.prompts.prefetch.FmpClient")
    async def test_a_share_class_finds_its_own_earnings_only(
        self, mock_cls: MagicMock, held: str, listed: str
    ) -> None:
        """FMP writes BRK.B as BRK-B. Matching without the dash would give a holder of TPC
        the date of T-PC, another company's preferred share."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(
            return_value=[_earnings(s) for s in ("BRK-A", "BRK-B", "T-PC", "TPC")]
        )
        mock_client.get_economic_calendar = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        result = await fetch_upcoming_catalysts(make_fmp_settings(), [held], None)
        assert result is not None
        assert [e.symbol for e in result.earnings] == [listed]

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_earnings_filter_is_case_insensitive(self, mock_cls: MagicMock) -> None:
        """Lowercase held/allowed symbols still match FMP's uppercase tickers."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(
            return_value=[_earnings("AAPL"), _earnings("GOOG"), _earnings("TSLA")]
        )
        mock_client.get_economic_calendar = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        settings = make_fmp_settings()
        result = await fetch_upcoming_catalysts(settings, ["goog"], ["aapl"])
        assert result is not None
        assert sorted(e.symbol for e in result.earnings) == ["AAPL", "GOOG"]

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_filters_economic_to_us_high_impact(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(return_value=[])
        mock_client.get_economic_calendar = AsyncMock(
            return_value=[
                _economic("CPI Release", impact="High"),
                EconomicEvent(event="UK GDP", date="2026-04-10", country="UK", impact="High"),
                EconomicEvent(
                    event="Jobless Claims", date="2026-04-10", country="US", impact="Low"
                ),
            ]
        )
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        settings = make_fmp_settings()
        result = await fetch_upcoming_catalysts(settings, [], None)
        assert result is not None
        assert len(result.economic) == 1
        assert result.economic[0].event == "CPI Release"

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_empty_scan_returns_empty_not_none(self, mock_cls: MagicMock) -> None:
        """A successful scan that finds nothing is a finding, not a miss — it must
        stay distinguishable from a failed fetch, which raises."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(return_value=[_earnings("TSLA")])
        mock_client.get_economic_calendar = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        settings = make_fmp_settings()
        # TSLA not in held or allowed → filtered out → both lists empty
        result = await fetch_upcoming_catalysts(settings, ["AAPL"], ["GOOG"])
        assert result is not None
        assert result.earnings == []
        assert result.economic == []
        assert (result.earnings_unavailable, result.economic_unavailable) == (False, False)

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_failed_earnings_calendar_is_flagged(self, mock_cls: MagicMock) -> None:
        """Only both calendars failing is a failed fetch; one failing still reports
        the other, and is flagged so it doesn't read as nothing scheduled."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.get_economic_calendar = AsyncMock(return_value=[_economic("CPI")])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        result = await fetch_upcoming_catalysts(make_fmp_settings(), ["AAPL"], None)

        assert result is not None
        assert result.earnings == []
        assert [e.event for e in result.economic] == ["CPI"]
        assert (result.earnings_unavailable, result.economic_unavailable) == (True, False)

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_failed_economic_calendar_is_flagged(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(return_value=[_earnings("AAPL")])
        mock_client.get_economic_calendar = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        result = await fetch_upcoming_catalysts(make_fmp_settings(), ["AAPL"], None)

        assert result is not None
        assert [e.symbol for e in result.earnings] == ["AAPL"]
        assert result.economic == []
        assert (result.earnings_unavailable, result.economic_unavailable) == (False, True)

    @pytest.mark.parametrize("held", [[], ["BTC/USD"], ["KXSPY-26MAR17:yes"]])
    @patch("printer.prompts.prefetch.FmpClient")
    async def test_failed_earnings_calendar_with_no_stock_symbol_is_not_flagged(
        self, mock_cls: MagicMock, held: list[str]
    ) -> None:
        """Without a stock symbol held or allowed, no earnings would show anyway."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.get_economic_calendar = AsyncMock(return_value=[_economic("CPI")])
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        result = await fetch_upcoming_catalysts(make_fmp_settings(), held, None)

        assert result is not None
        assert (result.earnings_unavailable, result.economic_unavailable) == (False, False)

    @patch("printer.prompts.prefetch.FmpClient")
    async def test_api_failure_raises(self, mock_cls: MagicMock) -> None:
        """Both calendars failing raises, so the cycle marks the section unavailable."""
        mock_client = MagicMock()
        mock_client.get_earnings_calendar = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.get_economic_calendar = AsyncMock(side_effect=RuntimeError("API down"))
        mock_client.close = AsyncMock()
        mock_cls.return_value = mock_client

        settings = make_fmp_settings()
        with pytest.raises(RuntimeError, match="API down"):
            await fetch_upcoming_catalysts(settings, ["AAPL"], None)
        mock_client.close.assert_awaited_once()


def _opt_snap(occ: str) -> OptionSnapshot:
    return OptionSnapshot(
        symbol=occ,
        underlying="SPY",
        expiry=date(2026, 6, 18),
        option_type=OptionType.CALL,
        strike=Decimal("747"),
        implied_volatility=Decimal("0.146"),
        delta=Decimal("0.51"),
        theta=Decimal("-0.27"),
        gamma=Decimal("0.014"),
        vega=Decimal("0.76"),
    )


class TestSnapshotPriceMarking:
    """`_snapshot_price` marks options at NBBO mid; stocks/crypto prefer last trade."""

    def test_stock_prefers_last_trade(self) -> None:
        from printer.trading.enrichment import _snapshot_price

        snap = MarketSnapshot(
            symbol="AAPL",
            latest_trade_price=Decimal("100"),
            bid_price=Decimal("99"),
            ask_price=Decimal("101"),
        )
        assert _snapshot_price(snap) == Decimal("100")

    def test_option_uses_mid_over_stale_last_trade(self) -> None:
        from printer.trading.enrichment import _snapshot_price

        # Last trade 11.42 sits below the 11.80 bid — a stale print; mid 11.85 is real.
        snap = OptionSnapshot(
            symbol="QQQ260918P00480000",
            underlying="QQQ",
            expiry=date(2026, 9, 18),
            option_type=OptionType.PUT,
            strike=Decimal("480"),
            latest_trade_price=Decimal("11.42"),
            bid_price=Decimal("11.80"),
            ask_price=Decimal("11.90"),
        )
        assert _snapshot_price(snap) == Decimal("11.85")

    def test_option_without_quote_falls_back_to_last_trade(self) -> None:
        from printer.trading.enrichment import _snapshot_price

        snap = OptionSnapshot(
            symbol="QQQ260918P00480000",
            underlying="QQQ",
            expiry=date(2026, 9, 18),
            option_type=OptionType.PUT,
            strike=Decimal("480"),
            latest_trade_price=Decimal("2.50"),
        )
        assert _snapshot_price(snap) == Decimal("2.50")

    @pytest.mark.parametrize(("symbol", "mid"), [("PEPE/USD", "0.0000039655"), ("SNDL", "0.0000")])
    def test_without_a_trade_a_coin_under_a_dollar_marks_at_its_whole_mid(
        self, symbol: str, mid: str
    ) -> None:
        from printer.trading.enrichment import _snapshot_price

        snap = MarketSnapshot(
            symbol=symbol, bid_price=Decimal("0.000003964"), ask_price=Decimal("0.000003967")
        )
        assert _snapshot_price(snap) == Decimal(mid)


class TestFetchOptionGreeks:
    async def test_returns_per_contract_snapshots(self) -> None:
        md = AsyncMock()
        md.get_snapshot = AsyncMock(side_effect=lambda occ: _opt_snap(occ))
        out = await fetch_option_greeks(
            make_settings(),
            ["SPY260618C00747000"],
            market_data={MarketType.OPTIONS: md},
        )
        assert out["SPY260618C00747000"].implied_volatility == Decimal("0.146")
        assert out["SPY260618C00747000"].delta == Decimal("0.51")

    async def test_dedupes_and_omits_failures(self) -> None:
        async def _get(occ: str) -> OptionSnapshot:
            if occ == "BAD":
                raise RuntimeError("snapshot unavailable")
            return _opt_snap(occ)

        md = AsyncMock()
        md.get_snapshot = AsyncMock(side_effect=_get)
        out = await fetch_option_greeks(
            make_settings(),
            ["AAA260618C00100000", "AAA260618C00100000", "BAD"],
            market_data={MarketType.OPTIONS: md},
        )
        assert "AAA260618C00100000" in out  # deduped, fetched once
        assert "BAD" not in out  # failure omitted, not raised
        assert md.get_snapshot.await_count == 2  # AAA (deduped) + BAD

    async def test_empty_symbols_returns_empty(self) -> None:
        assert await fetch_option_greeks(make_settings(), []) == {}

    async def test_slow_contract_drops_itself_not_the_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The deadline is per-contract — one hung fetch must not wipe every
        other contract's greeks (the old batch timeout did)."""
        from printer.prompts import prefetch as prefetch_module

        monkeypatch.setattr(prefetch_module, "_OPTION_GREEKS_TIMEOUT_SECONDS", 0.05)

        async def _get(occ: str) -> OptionSnapshot:
            if occ == "SLOW":
                await asyncio.sleep(1.0)
            return _opt_snap(occ)

        md = AsyncMock()
        md.get_snapshot = AsyncMock(side_effect=_get)
        out = await fetch_option_greeks(
            make_settings(),
            ["AAA260618C00100000", "SLOW"],
            market_data={MarketType.OPTIONS: md},
        )
        assert "AAA260618C00100000" in out
        assert "SLOW" not in out
