"""MCP server state classes — per-request context and unified resource dispatch."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypedDict, cast

if TYPE_CHECKING:
    from printer.harnesses.base import AgentHarness
    from printer.harnesses.custom.openai_auth import OpenAIAuth
    from printer.mcp.tools.research.playwright_fetch import PlaywrightFetchClient
    from printer.mcp.tools.research.reddit import RedditClient
    from printer.mcp.tools.research.scholar import ScholarClient
    from printer.mcp.tools.research.truth_social import TruthSocialClient
    from printer.mcp.tools.research.web_fetch import WebFetchClient
    from printer.support.credentials import HarnessCredentials
    from printer.trading.fundamental_client import FmpClient

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from fastmcp.server.dependencies import get_http_request

from printer.brokers import broker_for_market
from printer.brokers.base import Broker, CryptoBroker, PredictionBroker, StockBroker
from printer.config import Settings, effective_notes_budget
from printer.core.risk import RiskManager
from printer.core.virtual_book import VirtualBook
from printer.mcp.auth import resolve_run_context_from_request
from printer.mcp.run_context import AgentRunContext, RunContextRegistry
from printer.support.admission import MIN_COMPLETION_SLOTS, CompletionPool
from printer.support.alerts import NOOP_ALERTS, AlertManager
from printer.support.model_config import resolve_role
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.models import OrderLog
from printer.tracking.store import TrackingStore
from printer.trading.enrichment import enrich_positions_by_broker
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import (
    Order,
    Position,
    TimeInForce,
)
from printer.trading.orders import read_order
from printer.trading.prediction import ContractOrder


@dataclass
class BaseServerState(ABC):
    """Per-request tool state, resolved from the bearer's run context: the fields
    every market shares."""

    settings: Settings
    risk: RiskManager
    tracker: TrackingStore
    virtual_book: VirtualBook
    alert_manager: AlertManager
    cycle_id: str | None
    session_id: str | None
    strategy_name: str | None
    read_only: bool
    capital_allocation: Decimal | None
    role: AgentRole | None
    run_id: str | None
    subagent_name: str
    # Mirrors ToolAccess.UNRESTRICTED: whether the run has a workspace and source access.
    # Which tools it sees is the run context's tag predicate (auth.UNRESTRICTED_ONLY_TAG).
    unrestricted: bool
    notes_budget_chars: int

    @abstractmethod
    async def get_broker_order(self, row: OrderLog) -> Order | ContractOrder:
        """Fetch ``row``'s order from the broker."""

    @property
    @abstractmethod
    def broker_errors(self) -> tuple[type[BaseException], ...]:
        """Exception types to catch for broker API calls."""

    @abstractmethod
    def format_broker_error(self, e: BaseException) -> str:
        """Extract a human-readable reason from a broker error."""

    @abstractmethod
    async def enrich_positions(self, positions: list[Position]) -> list[Position]:
        """Enrich positions with current market prices."""


@dataclass
class EquityServerState(BaseServerState):
    """State for the spot markets (stocks, crypto, options).

    Base class — holds a union-typed broker because the shared ``_impl``
    functions in ``mcp/tools/market/execution.py`` work on either.  The three
    subclasses below narrow the broker type for market-specific tools
    so ``state.broker`` is typed correctly at the call site without any
    cast or runtime isinstance.
    """

    broker: StockBroker | CryptoBroker
    market_data: MarketDataProtocol
    market: MarketType  # STOCKS, CRYPTO, or OPTIONS — used for fee routing and tool dispatch
    default_time_in_force: TimeInForce = TimeInForce.DAY

    async def get_broker_order(self, row: OrderLog) -> Order:
        return await read_order(self.broker.get_order, row.order_id, row.spread_group_id)

    @property
    def broker_errors(self) -> tuple[type[BaseException], ...]:
        return self.broker.error_types

    def format_broker_error(self, e: BaseException) -> str:
        return self.broker.format_error(e)

    async def enrich_positions(self, positions: list[Position]) -> list[Position]:
        return await enrich_positions_by_broker(
            self.market, positions, market_data=self.market_data
        )


@dataclass
class StockServerState(EquityServerState):
    """Narrows ``broker`` to ``StockBroker`` for stock-market tools."""

    broker: StockBroker


@dataclass
class CryptoServerState(EquityServerState):
    """Narrows ``broker`` to ``CryptoBroker`` for crypto-market tools."""

    broker: CryptoBroker


@dataclass
class OptionsServerState(EquityServerState):
    """Narrows ``broker`` to ``StockBroker`` for options-market tools.

    Options reuse the StockBroker operation set (same /v2/orders endpoint,
    same account/asset/clock surface). The narrowing exists so tool signatures
    (``state: OptionsServerState``) honestly express which market the state
    serves rather than reading ``state.market`` to disambiguate.

    ``get_option_chain`` reaches the stocks market-data client via
    ``get_state(ctx, market=MarketType.STOCKS)`` — every options strategy is
    required to also enable stocks (validated in ``Strategy._validate_markets``).
    """

    broker: StockBroker


@dataclass
class PredictionServerState(BaseServerState):
    """State for the prediction market."""

    broker: PredictionBroker

    async def get_broker_order(self, row: OrderLog) -> ContractOrder:
        return await self.broker.get_order(row.order_id)

    @property
    def broker_errors(self) -> tuple[type[BaseException], ...]:
        return self.broker.error_types

    def format_broker_error(self, e: BaseException) -> str:
        return self.broker.format_error(e)

    async def enrich_positions(self, positions: list[Position]) -> list[Position]:
        return await self.broker.enrich_positions(positions)


class BaseStateKwargs(TypedDict):
    """Typed kwargs for building any ServerState subclass."""

    settings: Settings
    risk: RiskManager
    tracker: TrackingStore
    virtual_book: VirtualBook
    alert_manager: AlertManager
    cycle_id: str | None
    session_id: str | None
    strategy_name: str | None
    read_only: bool
    capital_allocation: Decimal | None
    role: AgentRole | None
    run_id: str | None
    subagent_name: str
    unrestricted: bool
    notes_budget_chars: int


_STATES_CACHE_ATTR = "_printer_resolved_states"


def get_state(ctx: Any, market: MarketType | None = None) -> Any:
    """Extract server state from context.

    In HTTP mode the lifespan context is a UnifiedResources instance — we
    resolve per-request state from the Authorization header.  The resolved
    states dict is cached on the request for the duration of the request so
    that multiple calls within one request don't re-resolve.

    When *market* is specified, returns the state for that specific market type.
    When *market* is None, returns any available state (for common tools that
    only need BaseServerState fields).

    In test mode the lifespan context is already a concrete ServerState.

    Returns a BaseServerState subclass (StockServerState,
    PredictionServerState, etc.), typed ``Any`` so each caller annotates the
    subclass its market gets.
    """
    if ctx is None:
        raise RuntimeError("MCP context must be provided")
    lifespan_ctx = ctx.lifespan_context

    # HTTP mode: lifespan yields UnifiedResources, resolve per-request
    if isinstance(lifespan_ctx, UnifiedResources):
        request = get_http_request()

        # Return from cached states dict
        cached: dict[MarketType, BaseServerState] | None = getattr(
            request.state, _STATES_CACHE_ATTR, None
        )
        if cached is None:
            session = resolve_run_context_from_request(lifespan_ctx.registry)
            if session is None:
                msg = "Missing/invalid Authorization header or expired session token"
                raise SessionAuthError(msg)
            cached = lifespan_ctx.resolve_states(session)
            setattr(request.state, _STATES_CACHE_ATTR, cached)

        if market is not None:
            if market not in cached:
                msg = f"Market {market.value} not enabled for this session"
                raise ValueError(msg)
            return cached[market]
        # No market specified → return any state (for common tools needing BaseServerState)
        if not cached:
            raise MarketStateUnavailableError("No market state for this session")
        return next(iter(cached.values()))

    # Direct state (tests, or any mode that sets ServerState directly)
    return lifespan_ctx


def get_lifespan_resources(ctx: Context) -> UnifiedResources:
    """The server's shared resources, which the MCP lifespan yields, without
    resolving per-market state. For tools that need no broker."""
    # fastmcp types the lifespan's yield as a dict.
    return cast(UnifiedResources, ctx.lifespan_context)


def get_all_states(ctx: Any) -> dict[MarketType, BaseServerState]:
    """Return all resolved states for the current request, keyed by market.

    HTTP: the cached per-session states. Test mode: a single-entry dict
    keyed by ``state.market``.
    """
    if ctx is None:
        raise RuntimeError("MCP context must be provided")
    lifespan_ctx = ctx.lifespan_context

    if isinstance(lifespan_ctx, UnifiedResources):
        request = get_http_request()
        cached: dict[MarketType, BaseServerState] | None = getattr(
            request.state, _STATES_CACHE_ATTR, None
        )
        if cached is not None:
            return cached
        # Shouldn't happen — get_state() populates this on first access
        raise RuntimeError("States not yet resolved; call get_state() first")

    # Test mode — single state, single entry.
    state: BaseServerState = lifespan_ctx
    key = state.market if isinstance(state, EquityServerState) else MarketType.PREDICTION
    return {key: state}


def check_writable(ctx: Any) -> None:
    """Raise if the server is in read-only mode (e.g. watcher agent)."""
    state: BaseServerState = get_state(ctx)
    if state.read_only:
        msg = "Trading tools are disabled in read-only mode"
        raise ToolError(msg)


def require_session(state: BaseServerState) -> tuple[str, str]:
    """Return ``(strategy_name, session_id)`` for the current request.

    Raises ``ToolError`` when the request carries no session context (e.g. an
    ad-hoc test-session token) — session-scoped tools have nothing to act on.
    Gates on the session alone: read-only supporting contexts (e.g. the
    advisor verifying a watcher fire) carry a real session but no strategy
    name, and must still be able to read that session's positions. The
    strategy-consuming callers are all write paths, which those contexts
    can't reach.
    """
    if not state.session_id:
        raise ToolError("No session context — this tool requires a session")
    return state.strategy_name or "", state.session_id


def state_broker(state: BaseServerState) -> Broker:
    """Return the broker attached to a state (every concrete subclass has one)."""
    if isinstance(state, EquityServerState | PredictionServerState):
        return state.broker
    msg = f"Server state {type(state).__name__!r} has no attached broker"
    raise TypeError(msg)


# ── Unified Resources ───────────────────────────────────────────────────────


def require_resource[T](resource: T | None, label: str) -> T:
    """Return *resource*, or raise a ToolError naming what isn't configured."""
    if resource is None:
        raise ToolError(f"{label} not configured")
    return resource


class MarketStateUnavailableError(RuntimeError):
    """Broker / market-data client not configured for a session's markets."""


class SessionAuthError(ValueError):
    """Missing, invalid, or expired session bearer token. Subclasses ValueError
    so existing handlers keep working."""


@dataclass
class UnifiedResources:
    """Long-lived resources shared across all strategies.

    Created once at startup, yielded from the FastMCP lifespan.  Broker
    adapters are keyed by ``MarketType`` — e.g. AlpacaBroker appears twice
    (under STOCKS and CRYPTO) because one broker instance serves both.
    Only configured brokers are populated.
    """

    settings: Settings
    tracker: TrackingStore
    virtual_book: VirtualBook
    registry: RunContextRegistry
    mcp_http_url: str
    alert_manager: AlertManager = NOOP_ALERTS
    brokers: dict[MarketType, Broker] = field(default_factory=dict)
    market_data: dict[MarketType, MarketDataProtocol] = field(default_factory=dict)
    fmp_client: FmpClient | None = None
    reddit: RedditClient | None = None
    web_fetch: WebFetchClient | None = None
    playwright_fetch: PlaywrightFetchClient | None = None
    scholar: ScholarClient | None = None
    truth_social: TruthSocialClient | None = None
    _harness_cache: dict[tuple[AgentHarnessType, str, str], AgentHarness] = field(
        default_factory=dict, repr=False
    )
    background_tasks: BackgroundTaskRegistry = field(
        default_factory=BackgroundTaskRegistry, repr=False
    )
    # Ceiling on concurrent one-shot completions (page summarize/probe), which
    # each cost a CLI process on a subprocess harness. The host sizes it from the
    # memory limit and injects it; the default keeps test construction off /proc.
    completion_pool: CompletionPool = field(
        default_factory=lambda: CompletionPool(MIN_COMPLETION_SLOTS), repr=False
    )
    # Sign-ins keyed by the harness type that runs on them (empty when no
    # provider is configured). Built once at host startup and injected.
    credentials: HarnessCredentials = field(default_factory=dict)
    # The process's one OpenAI auth, for custom_openai completions; None in tests
    # that build no such harness.
    openai_auth: OpenAIAuth | None = None

    def get_harness(self, harness: AgentHarnessType, model: str, effort: str) -> AgentHarness:
        """Get or create a harness instance for lightweight completions.

        Caches by (harness, model, effort) to avoid creating new instances per call.
        """
        key = (harness, model, effort)
        if key not in self._harness_cache:
            from printer.harnesses.base import create_harness

            self._harness_cache[key] = create_harness(
                harness,
                model,
                effort,
                background_tasks=self.background_tasks,
                credentials=self.credentials,
                native_web_search=self.settings.native_web_search,
                claude_api_key=self.settings.anthropic_api_key,
                openai_auth=self.openai_auth,
            )
        return self._harness_cache[key]

    def role_harness(self, role: AgentRole, run_context: AgentRunContext) -> AgentHarness:
        """The harness *role* resolves to for a side run of *run_context*: its
        strategy's roles, then the global defaults, then *run_context*'s harness."""
        harness_type, model, effort = resolve_role(
            role,
            run_context.harness,
            defaults=self.settings.models,
            strategy_roles=run_context.strategy_roles,
        )
        return self.get_harness(harness_type, model, effort)

    def resolve_states(self, session: AgentRunContext) -> dict[MarketType, BaseServerState]:
        """Build the right ServerState for each enabled market.

        Dispatches on ``MarketType``; ``validate_broker_protocols`` runs at
        host-start so the ``cast`` calls below are safe.
        """
        base = self._base_state_kwargs(session)
        states: dict[MarketType, BaseServerState] = {}
        for mt in session.market_types:
            broker = self.brokers.get(mt)
            if broker is None:
                spec = broker_for_market(mt)
                msg = f"{spec.name.value} credentials not configured"
                raise MarketStateUnavailableError(msg)
            match mt:
                case MarketType.PREDICTION:
                    states[mt] = PredictionServerState(
                        **base, broker=cast(PredictionBroker, broker)
                    )
                case MarketType.STOCKS:
                    md = self.market_data.get(mt)
                    if md is None:
                        raise MarketStateUnavailableError(
                            f"Market data not configured for {mt.value}"
                        )
                    states[mt] = StockServerState(
                        **base,
                        broker=cast(StockBroker, broker),
                        market_data=md,
                        market=mt,
                        default_time_in_force=TimeInForce.DAY,
                    )
                case MarketType.CRYPTO:
                    md = self.market_data.get(mt)
                    if md is None:
                        raise MarketStateUnavailableError(
                            f"Market data not configured for {mt.value}"
                        )
                    states[mt] = CryptoServerState(
                        **base,
                        broker=cast(CryptoBroker, broker),
                        market_data=md,
                        market=mt,
                        default_time_in_force=TimeInForce.GTC,
                    )
                case MarketType.OPTIONS:
                    md = self.market_data.get(mt)
                    if md is None:
                        raise MarketStateUnavailableError(
                            f"Market data not configured for {mt.value}"
                        )
                    states[mt] = OptionsServerState(
                        **base,
                        broker=cast(StockBroker, broker),
                        market_data=md,
                        market=mt,
                        default_time_in_force=TimeInForce.DAY,
                    )
                case _:
                    raise ValueError(f"Unhandled market type: {mt}")

        return states

    def _base_state_kwargs(self, session: AgentRunContext) -> BaseStateKwargs:
        """Common kwargs for building any ServerState subclass."""
        return {
            "settings": self.settings,
            "risk": self._resolve_risk(session),
            "tracker": self.tracker,
            "virtual_book": self.virtual_book,
            "alert_manager": self.alert_manager,
            "cycle_id": session.cycle_id,
            "session_id": session.session_id,
            "strategy_name": session.strategy_name,
            "read_only": session.read_only,
            "capital_allocation": session.capital_allocation,
            "role": session.role,
            "run_id": session.run_id,
            "subagent_name": session.subagent_name,
            "unrestricted": session.unrestricted,
            "notes_budget_chars": effective_notes_budget(self.settings, session.max_notes_chars),
        }

    def _resolve_risk(self, session: AgentRunContext) -> RiskManager:
        limits = self.settings.risk.merge(session.risk_overrides)
        return RiskManager(limits, self.settings.portfolio_risk)
