"""Broker registry — the single source of truth for which brokers exist.

Adding a broker is a three-step change:
1. Create ``brokers/<name>/broker.py`` with an adapter implementing one of the
   protocols (``StockBroker``, ``CryptoBroker``, or ``PredictionBroker``).
   An adapter may satisfy multiple protocols (Alpaca serves stocks + crypto).
2. Register it in ``BROKERS`` below with credentials check + factory.
3. Everything else (instantiation, state dispatch, tools, reconciliation)
   is data-driven via this registry; ``McpHost.session_brokers`` returns the
   per-session typed view.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import structlog

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.crypto_market_data import CryptoMarketDataClient
from printer.brokers.alpaca.market_data import MarketDataClient
from printer.brokers.alpaca.options_market_data import OptionsMarketDataClient
from printer.brokers.alpaca.reconcile import reconcile_alpaca
from printer.brokers.base import Broker, CryptoBroker, PredictionBroker, StockBroker
from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.reconcile import reconcile_kalshi
from printer.brokers.kalshi.simulated import SimulatedKalshiBroker
from printer.brokers.names import BrokerName as BrokerName
from printer.support.types import KalshiVenue, MarketType
from printer.trading.market_data import MarketDataProtocol

if TYPE_CHECKING:
    from printer.config import Settings
    from printer.tracking.store import TrackingStore


@dataclass(frozen=True)
class BrokerSpec:
    """Metadata + factories for a registered broker.

    Captures only what's needed to *create* a broker and route traffic to it.
    Everything a running broker needs (fee math, error types, agent notes)
    lives on the adapter itself.
    """

    name: BrokerName
    markets: frozenset[MarketType]
    creds_ok: Callable[[Settings], bool]
    # The .env variables those credentials come from, for setup instructions.
    env_keys: tuple[str, ...]
    # The store is where a broker that keeps its own account keeps it. Built without
    # one, a broker serves reads of the market only.
    build: Callable[[Settings, TrackingStore | None], Broker]
    classify_market: Callable[[str], MarketType | None]
    agent_notes: Callable[[MarketType], str | None]
    default_index_symbol: Callable[[MarketType], str | None]
    # None for prediction brokers — discovery lives on the broker itself.
    build_market_data: Callable[[Settings, MarketType], MarketDataProtocol] | None
    # None for brokers that never need reconciliation.
    reconcile: Callable[..., Awaitable[None]] | None = None
    # Whether Printer fills its orders itself, which takes no account and no keys.
    simulated: Callable[[Settings], bool] = lambda _settings: False


def _build_alpaca_market_data(
    settings: Settings,
    market: MarketType,
) -> MarketDataProtocol:
    match market:
        case MarketType.CRYPTO:
            return CryptoMarketDataClient(settings)
        case MarketType.STOCKS:
            return MarketDataClient(settings)
        case MarketType.OPTIONS:
            return OptionsMarketDataClient(settings)
        case _:
            msg = f"Alpaca has no market data for {market.value}"
            raise ValueError(msg)


def _kalshi_simulated(settings: Settings) -> bool:
    return settings.kalshi_venue is KalshiVenue.SIMULATED


def _build_kalshi(settings: Settings, store: TrackingStore | None) -> KalshiBroker:
    if _kalshi_simulated(settings) and store is not None:
        return SimulatedKalshiBroker(settings, store)
    return KalshiBroker(settings)


# Metadata (name, markets, classify_market) is sourced from the adapter class
# — one source of truth.
BROKERS: Mapping[BrokerName, BrokerSpec] = MappingProxyType(
    {
        BrokerName.ALPACA: BrokerSpec(
            name=BrokerName.ALPACA,
            markets=AlpacaBroker.markets,
            creds_ok=lambda s: s.has_alpaca,
            env_keys=("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
            build=lambda settings, _store: AlpacaBroker(settings),
            classify_market=AlpacaBroker.classify_market,
            agent_notes=AlpacaBroker.agent_notes,
            default_index_symbol=AlpacaBroker.default_index_symbol,
            build_market_data=_build_alpaca_market_data,
            reconcile=reconcile_alpaca,
        ),
        BrokerName.KALSHI: BrokerSpec(
            name=BrokerName.KALSHI,
            markets=KalshiBroker.markets,
            creds_ok=lambda s: s.has_kalshi or _kalshi_simulated(s),
            env_keys=("KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY"),
            build=_build_kalshi,
            classify_market=KalshiBroker.classify_market,
            agent_notes=KalshiBroker.agent_notes,
            default_index_symbol=KalshiBroker.default_index_symbol,
            build_market_data=None,
            reconcile=reconcile_kalshi,
            simulated=_kalshi_simulated,
        ),
    }
)


def uses_broker(name: BrokerName, markets: frozenset[MarketType]) -> bool:
    """Whether any of the given market types is served by the named broker."""
    return bool(BROKERS[name].markets & markets)


def unconfigured_broker(
    settings: Settings, markets: Iterable[MarketType]
) -> tuple[BrokerSpec, MarketType] | None:
    """A market of *markets* whose broker *settings* holds no credentials for, with
    that broker; None when every one has them."""
    for market in markets:
        spec = broker_for_market(market)
        if not spec.creds_ok(settings):
            return spec, market
    return None


def broker_for_market(market: MarketType) -> BrokerSpec:
    """Return the single broker spec serving a market type, or raise.

    Fail-fast: if zero or multiple specs claim a market, raise ``RuntimeError``.
    """
    matches = [s for s in BROKERS.values() if market in s.markets]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        msg = f"No broker registered for market {market.value}"
        raise RuntimeError(msg)
    names = ", ".join(s.name.value for s in matches)
    msg = f"Multiple brokers claim market {market.value}: {names}"
    raise RuntimeError(msg)


# Deliberate module-level state (exception to the no-globals rule): warn-once
# log dedup only, never behavior.
_MD_MISSING_CREDS_WARNED: set[BrokerName] = set()


def market_data_for(settings: Settings, market: MarketType) -> MarketDataProtocol | None:
    """Build a market-data client for the given market, via the registry.

    Returns ``None`` when the broker has no ``build_market_data`` factory
    (prediction brokers by design) or when credentials are missing.  The
    missing-creds case logs a one-shot warning per broker; strategy-load
    validation catches it up front, so hitting this is a config surprise.
    """
    spec = broker_for_market(market)
    if spec.build_market_data is None:
        return None
    if not spec.creds_ok(settings):
        if spec.name not in _MD_MISSING_CREDS_WARNED:
            structlog.get_logger().warning(
                "market_data_unavailable_missing_credentials",
                broker=spec.name.value,
                market=market.value,
            )
            _MD_MISSING_CREDS_WARNED.add(spec.name)
        return None
    return spec.build_market_data(settings, market)


_PROTOCOL_FOR_MARKET: dict[MarketType, type] = {
    MarketType.STOCKS: StockBroker,
    MarketType.CRYPTO: CryptoBroker,
    # Options share StockBroker (same /v2/orders, account, asset, clock).
    MarketType.OPTIONS: StockBroker,
    MarketType.PREDICTION: PredictionBroker,
}


def validate_broker_protocols(brokers: Mapping[MarketType, Broker]) -> None:
    """Assert each broker satisfies the protocol for the market it serves.

    ``UnifiedResources.resolve_states`` and ``McpHost.session_brokers`` narrow
    each broker to its protocol via ``cast(StockBroker, ...)`` keyed off
    ``MarketType`` alone.  This helper runs at host-start so a registry
    misconfiguration fails loudly here rather than surfacing as an
    ``AttributeError`` deep in a tool call.
    """
    for mt, broker in brokers.items():
        proto = _PROTOCOL_FOR_MARKET.get(mt)
        if proto is None:
            continue
        if not isinstance(broker, proto):
            msg = (
                f"Broker {broker.name.value!r} is registered for market "
                f"{mt.value!r} but does not implement {proto.__name__}"
            )
            raise RuntimeError(msg)


def required_market_data_types(market_types: frozenset[MarketType]) -> frozenset[MarketType]:
    """Expand *market_types* with implicit dependencies (OPTIONS pulls in STOCKS)."""
    needed = set(market_types)
    if MarketType.OPTIONS in needed:
        needed.add(MarketType.STOCKS)
    return frozenset(needed)


def classify_symbol(symbol: str) -> MarketType | None:
    """Infer the market type of a symbol by asking each broker's classifier.

    Pure function — no instances, no HTTP clients built.  Returns the
    market type claimed by exactly one broker, or ``None`` if no broker
    recognizes the symbol.  Raises ``RuntimeError`` if two brokers both
    claim it (ambiguous routing — fail fast).
    """
    claims: list[tuple[BrokerName, MarketType]] = []
    for spec in BROKERS.values():
        claimed = spec.classify_market(symbol)
        if claimed is not None:
            claims.append((spec.name, claimed))
    if len(claims) == 1:
        return claims[0][1]
    if not claims:
        return None
    names = ", ".join(f"{bn.value}={mt.value}" for bn, mt in claims)
    msg = f"Symbol {symbol!r} claimed by multiple brokers: {names}"
    raise RuntimeError(msg)


@dataclass(frozen=True, slots=True)
class SessionBrokers:
    """Brokers serving a session's markets — typed by protocol.

    A session has at most one stock broker, one crypto broker, one options
    broker, and one prediction broker.  The same broker instance may appear
    in multiple slots (Alpaca satisfies stocks, crypto, and options);
    ``__iter__`` dedupes by ``BrokerName`` and raises if two distinct
    instances share a name — that's a registry bug, not something to paper over.

    Options reuses the ``StockBroker`` protocol; the dedicated ``options`` slot
    exists so ``by_market[OPTIONS]`` returns a broker even when the session
    doesn't enable stocks.
    """

    stocks: StockBroker | None = None
    crypto: CryptoBroker | None = None
    options: StockBroker | None = None
    prediction: PredictionBroker | None = None
    _by_name: Mapping[BrokerName, Broker] = dataclasses.field(init=False, repr=False, compare=False)
    _by_market: Mapping[MarketType, Broker] = dataclasses.field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        by_name: dict[BrokerName, Broker] = {}
        for broker in (self.stocks, self.crypto, self.options, self.prediction):
            if broker is None:
                continue
            existing = by_name.get(broker.name)
            if existing is not None and existing is not broker:
                msg = f"Conflicting instances for broker {broker.name.value}"
                raise RuntimeError(msg)
            by_name[broker.name] = broker

        by_market: dict[MarketType, Broker] = {}
        if self.stocks is not None:
            by_market[MarketType.STOCKS] = self.stocks
        if self.crypto is not None:
            by_market[MarketType.CRYPTO] = self.crypto
        if self.options is not None:
            by_market[MarketType.OPTIONS] = self.options
        if self.prediction is not None:
            by_market[MarketType.PREDICTION] = self.prediction

        object.__setattr__(self, "_by_name", by_name)
        object.__setattr__(self, "_by_market", by_market)

    def __iter__(self) -> Iterator[Broker]:
        return iter(self._by_name.values())

    @property
    def by_name(self) -> Mapping[BrokerName, Broker]:
        """Registry-name view — used by reconciliation dispatch."""
        return self._by_name

    def for_markets(self, markets: Collection[MarketType]) -> SessionBrokers:
        """These brokers, narrowed to *markets*, as a session trading them gets them."""
        return SessionBrokers(
            stocks=self.stocks if MarketType.STOCKS in markets else None,
            crypto=self.crypto if MarketType.CRYPTO in markets else None,
            options=self.options if MarketType.OPTIONS in markets else None,
            prediction=self.prediction if MarketType.PREDICTION in markets else None,
        )

    @property
    def by_market(self) -> Mapping[MarketType, Broker]:
        """Market-type view — a broker appears under each market it serves."""
        return self._by_market
