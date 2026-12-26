"""Portfolio snapshot — captures strategy-level equity and sleep-window context."""

import contextlib
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from decimal import Decimal
from typing import Protocol, cast

import structlog

from printer.brokers import (
    BrokerName,
    broker_for_market,
    classify_symbol,
    market_data_for,
)
from printer.brokers.base import Broker, PredictionBroker
from printer.config import Settings, effective_risk_limits
from printer.core.strategy import Strategy
from printer.support.types import MarketType
from printer.support.utils import ZERO, error_text
from printer.tracking.store import TrackingStore
from printer.trading.enrichment import enrich_positions_by_broker
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import (
    Position,
    build_strategy_account,
)

logger = structlog.get_logger()

# Stocks-first matches fetch_sleep_window's index_symbol precedence.
_BENCHMARK_MARKET_PRECEDENCE = (MarketType.STOCKS, MarketType.CRYPTO, MarketType.PREDICTION)


async def with_recorded_basis(
    store: TrackingStore, strategy: Strategy, session_id: str
) -> Strategy:
    """*strategy* on the capital allocation and benchmark its session last recorded.

    A stopped session keeps its own basis even after the YAML is edited for a
    newer session of the same strategy.
    """
    latest = await store.get_portfolio_snapshots(session_id=session_id, limit=1)
    if not latest:
        return strategy
    recorded: dict[str, object] = {}
    if latest[0].capital_allocation is not None:
        recorded["capital_allocation"] = latest[0].capital_allocation
    if latest[0].benchmark_symbol is not None:
        recorded["benchmark"] = latest[0].benchmark_symbol
    return strategy.model_copy(update=recorded)


def resolved_benchmark(strategy: Strategy) -> str | None:
    """Benchmark for a strategy: its own ``benchmark`` when set, else the broker
    registry's ``default_index_symbol`` for its markets."""
    if strategy.benchmark is not None:
        return strategy.benchmark
    for mt in _BENCHMARK_MARKET_PRECEDENCE:
        if mt in strategy.market_types:
            sym = broker_for_market(mt).default_index_symbol(mt)
            if sym is not None:
                return sym
    return None


async def _fetch_benchmark_price(
    settings: Settings,
    symbol: str,
    *,
    market_data: Mapping[MarketType, MarketDataProtocol],
    log: structlog.stdlib.BoundLogger,
) -> Decimal | None:
    """Best-effort market-data snapshot mid for a benchmark symbol. None on any failure."""
    try:
        market = classify_symbol(symbol)
        if market is None or market == MarketType.PREDICTION:
            return None
        async with market_data_clients(settings, [market], provided=market_data) as md:
            client = md.get(market)
            if client is None:
                return None
            # A snapshot, not get_latest_quote: overnight that reads a thin feed whose mid
            # swings with its book and, on nights with no session, freezes on the book
            # collapsing at the last 4am close.
            return (await client.get_snapshot(symbol)).mid_price
    except Exception as e:
        log.warning("benchmark_price_fetch_failed", symbol=symbol, error=error_text(e))
        return None


class _Closeable(Protocol):
    async def close(self) -> None: ...


@contextlib.asynccontextmanager
async def _use_or_create[T: _Closeable](
    existing: T | None, factory: Callable[[], T]
) -> AsyncIterator[T]:
    """Yield *existing* if provided, otherwise create via *factory* and close on exit."""
    if existing is not None:
        yield existing
    else:
        client = factory()
        try:
            yield client
        finally:
            await client.close()


@contextlib.asynccontextmanager
async def market_data_clients(
    settings: Settings,
    markets: Iterable[MarketType],
    provided: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> AsyncIterator[dict[MarketType, MarketDataProtocol]]:
    """Market-data clients for *markets*, reusing *provided* and closing only what it built.

    Callers pass whatever clients they already hold; anything missing is built
    here and closed on exit. Closes are best-effort — a client that fails to
    close must not mask the caller's result, which is fail-soft context.
    """
    md = dict(provided or {})
    owned: dict[MarketType, MarketDataProtocol] = {}
    try:
        for mt in markets:
            if mt in md:
                continue
            client = market_data_for(settings, mt)
            if client is not None:
                md[mt] = client
                owned[mt] = client
        yield md
    finally:
        for mt, client in owned.items():
            try:
                await client.close()
            except Exception as e:
                # Not actionable, just trace-visible.
                logger.debug("md_close_failed", market=mt.value, error=error_text(e))


async def snapshot_portfolio(
    settings: Settings,
    store: TrackingStore,
    strategy: Strategy,
    markets: frozenset[MarketType],
    log: structlog.stdlib.BoundLogger,
    *,
    cycle_id: str | None = None,
    session_id: str,
    brokers: Mapping[BrokerName, Broker] | None = None,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
    positions: list[Position] | None = None,
    realized_pnl: Decimal | None = None,
    price_benchmark: bool = True,
) -> None:
    """Capture strategy-level virtual equity snapshot.

    Dispatches to the broker adapter for each market to enrich positions
    with live prices and optionally fetch the broker balance.  Callers pass
    a map of already-cached broker adapters via ``brokers``; when absent,
    temporary adapters are built per-market.  ``market_data`` lets callers
    reuse already-built equity market-data clients — otherwise a short-lived
    one is built per market inside ``enrich_and_fetch_balance``.

    Accepts optional pre-fetched *positions* and *realized_pnl* to avoid
    redundant DB queries when the caller already has them. Without
    *price_benchmark* the benchmark symbol is recorded with no price.
    """
    brokers = brokers or {}
    market_data = market_data or {}
    try:
        vbook = store.virtual_book
        if positions is None:
            positions = await vbook.get_positions(session_id)
        risk = effective_risk_limits(settings, strategy)

        # Dedup by broker — Alpaca serves both STOCKS and CRYPTO from one account.
        needs_balance = strategy.capital_allocation is None
        broker_equity: Decimal | None = None
        broker_buying_power: Decimal | None = None
        broker_cash: Decimal | None = None
        fetched_broker_names: set[BrokerName] = set()
        for mt in markets:
            spec_name = broker_for_market(mt).name
            skip_balance = spec_name in fetched_broker_names
            mt_broker = brokers.get(spec_name)
            positions, mt_equity, mt_buying_power, mt_cash = await enrich_and_fetch_balance(
                settings,
                positions,
                mt,
                log,
                needs_balance=needs_balance and not skip_balance,
                broker=mt_broker,
                market_data=market_data.get(mt),
            )
            if mt_equity is not None:
                broker_equity = (broker_equity or ZERO) + mt_equity
                fetched_broker_names.add(spec_name)
            if mt_buying_power is not None:
                broker_buying_power = (broker_buying_power or ZERO) + mt_buying_power
            if mt_cash is not None:
                broker_cash = (broker_cash or ZERO) + mt_cash

        # Total enrichment failure (e.g. broker quote API outage) silently
        # produces unrealized=0 in build_strategy_account, biasing equity low.
        # Skip the write rather than persist a fabricated value.
        if positions and not any(p.current_price is not None for p in positions):
            log.warning(
                "portfolio_snapshot_skipped_enrichment_failed",
                cycle_id=cycle_id,
                session_id=session_id,
                position_count=len(positions),
            )
            return

        if realized_pnl is None:
            realized_pnl = await vbook.get_total_realized_pnl(session_id)
        acct = build_strategy_account(
            strategy.name,
            positions,
            realized_pnl,
            strategy.capital_allocation,
            max_exposure=risk.max_exposure,
        )

        if acct.equity is not None:
            equity = acct.equity
            buying_power = acct.buying_power or ZERO
            # Virtual allocation has no real cash — mirror buying_power.
            cash = buying_power
        elif broker_equity is not None:
            equity = broker_equity
            buying_power = broker_buying_power or ZERO
            cash = broker_cash or ZERO
        else:
            # No allocation and no broker balance: an equity of 0 beside a real
            # P&L would read as a total loss to the drawdown breaker. Skip the write.
            log.warning(
                "portfolio_snapshot_skipped_no_equity_source",
                cycle_id=cycle_id,
                session_id=session_id,
            )
            return

        # Detect operator-driven capital changes (YAML edit, override, etc.).
        prior = await store.get_portfolio_snapshots(session_id=session_id, limit=1)
        if prior and prior[0].capital_allocation != acct.capital_allocation:
            old_alloc = prior[0].capital_allocation
            new_alloc = acct.capital_allocation
            log.warning(
                "capital_allocation_changed",
                cycle_id=cycle_id,
                old=str(old_alloc) if old_alloc is not None else None,
                new=str(new_alloc) if new_alloc is not None else None,
                delta=str((new_alloc or ZERO) - (old_alloc or ZERO)),
            )

        benchmark_symbol = resolved_benchmark(strategy)
        benchmark_price: Decimal | None = None
        if benchmark_symbol is not None and price_benchmark:
            benchmark_price = await _fetch_benchmark_price(
                settings, benchmark_symbol, market_data=market_data, log=log
            )

        await store.log_portfolio_snapshot(
            cycle_id=cycle_id,
            equity=equity,
            buying_power=buying_power,
            cash=cash,
            total_pnl=acct.total_pnl,
            session_id=session_id,
            capital_allocation=acct.capital_allocation,
            benchmark_symbol=benchmark_symbol,
            benchmark_price=benchmark_price,
        )
        log.info("portfolio_snapshot", cycle_id=cycle_id, equity=str(equity))
    except Exception as e:
        log.warning("portfolio_snapshot_failed", cycle_id=cycle_id, exc_info=e)


async def enrich_and_fetch_balance(
    settings: Settings,
    positions: list[Position],
    market: MarketType,
    log: structlog.stdlib.BoundLogger,
    *,
    needs_balance: bool = True,
    broker: Broker | None = None,
    market_data: MarketDataProtocol | None = None,
) -> tuple[list[Position], Decimal | None, Decimal | None, Decimal | None]:
    """Enrich positions with market prices and optionally fetch broker balance.

    Dispatches on the broker protocol — no broker-specific branching in the
    caller.  If ``broker`` is ``None``, a temporary adapter is built from the
    registry spec for this market.  If ``market_data`` is provided (spot
    markets only), it's reused instead of building a short-lived md_client.
    Returns ``(positions, equity, buying_power, cash)`` with ``None`` for any
    value that wasn't fetched.
    """
    spec = broker_for_market(market)
    if not spec.creds_ok(settings):
        return positions, None, None, None

    broker_equity: Decimal | None = None
    broker_buying_power: Decimal | None = None
    broker_cash: Decimal | None = None

    async with _use_or_create(broker, lambda: spec.build(settings, None)) as active_broker:
        if positions:
            try:
                if market == MarketType.PREDICTION:
                    positions = await enrich_positions_by_broker(
                        market,
                        positions,
                        prediction_broker=cast(PredictionBroker, active_broker),
                    )
                elif market_data is not None:
                    positions = await enrich_positions_by_broker(
                        market,
                        positions,
                        market_data=market_data,
                    )
                else:
                    async with market_data_clients(settings, [market]) as md:
                        if (md_client := md.get(market)) is not None:
                            positions = await enrich_positions_by_broker(
                                market,
                                positions,
                                market_data=md_client,
                            )
            except Exception as e:
                log.warning("snapshot_price_enrichment_failed", error=error_text(e))

        if needs_balance:
            try:
                (
                    broker_equity,
                    broker_buying_power,
                    broker_cash,
                ) = await active_broker.get_account_summary()
            except Exception as e:
                log.warning("broker_balance_fetch_failed", error=error_text(e))

    return positions, broker_equity, broker_buying_power, broker_cash
