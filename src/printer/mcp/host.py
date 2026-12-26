"""In-process MCP HTTP app host.

Builds a unified FastMCP instance and exposes its Starlette ``http_app`` for
the dashboard to mount under ``/mcp``.  The orchestrator registers per-cycle
sessions via the shared ``RunContextRegistry`` and passes bearer tokens to agent
harnesses.  A shared auth callback gates each request via an O(1) lookup
against the session's per-token allowlist, precomputed at registration from
the session's market/role/tag predicates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, cast

import structlog
from fastmcp import FastMCP
from starlette.applications import Starlette

from printer.brokers import BROKERS, SessionBrokers, validate_broker_protocols
from printer.brokers.base import Broker, CryptoBroker, PredictionBroker, StockBroker
from printer.brokers.names import BrokerName
from printer.config import Settings
from printer.harnesses.claude_agent_sdk import resolve_cli
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.mcp.auth import READONLY_TAG
from printer.mcp.run_context import RunContextRegistry, ToolMeta
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.research.reddit import RedditClient
from printer.mcp.tools.research.scholar import ScholarClient
from printer.mcp.tools.research.truth_social import TruthSocialClient
from printer.mcp.tools.research.web_fetch import WebFetchClient
from printer.support.admission import default_completion_pool
from printer.support.alerts import NOOP_ALERTS, AlertManager
from printer.support.credentials import HarnessCredentials
from printer.support.documents import DocumentConverter
from printer.support.ocr import OcrEngine
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import MarketType
from printer.support.utils import error_text
from printer.tracking.store import TrackingStore
from printer.trading.fundamental_client import FmpClient
from printer.trading.market_data import MarketDataProtocol

logger = structlog.get_logger()

# Reclaims sessions the Claude CLI never DELETEs (the SDK 503s past 10k open).
# fastmcp 4 defaults this to None — unbounded — where fastmcp 3 inherited the
# SDK's 30 min. An open GET stream or in-flight request suspends the idle
# clock, but a live CLI can lose its GET (it stops reconnecting after 2
# tries), so the real safety margin is that no run goes 4h between MCP calls.
# A reaped session costs one failed tool call; the CLI re-inits on the next.
SESSION_IDLE_TIMEOUT_SECONDS = 4 * 3600.0


async def build_tool_catalog(mcp: FastMCP) -> dict[str, ToolMeta]:
    """Snapshot a FastMCP server's tool catalog into ``ToolMeta`` records.

    Tags come straight from FastMCP (set at registration in ``server.py``,
    including the synthetic ``readonly`` tag); ``read_only_hint`` is
    preserved separately, since role-restricted readonly tools don't carry
    that tag.
    """
    catalog: dict[str, ToolMeta] = {}
    for tool_def in await mcp.list_tools():
        tags = frozenset(tool_def.tags) if tool_def.tags else frozenset()
        mcp_tool = tool_def.to_mcp_tool()
        read_only_hint = bool(mcp_tool.annotations and mcp_tool.annotations.read_only_hint)
        catalog[mcp_tool.name] = ToolMeta(tags=tags, read_only_hint=read_only_hint)
    return catalog


class McpHost:
    """Owns MCP resources and the mounted Starlette app."""

    def __init__(
        self,
        settings: Settings,
        store: TrackingStore,
        alert_manager: AlertManager = NOOP_ALERTS,
        *,
        credentials: HarnessCredentials,
        openai_auth: OpenAIAuth,
        documents: DocumentConverter,
        ocr: OcrEngine | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._alert_manager = alert_manager
        self._credentials = credentials
        self._openai_auth = openai_auth
        self._documents = documents
        self._ocr = ocr
        self._registry = RunContextRegistry()
        self._mcp: FastMCP | None = None
        self._http_app: Starlette | None = None
        self._resources: UnifiedResources | None = None
        self._log = logger.bind(component="mcp_host")

    @property
    def registry(self) -> RunContextRegistry:
        return self._registry

    @property
    def mcp(self) -> FastMCP | None:
        """Return the live FastMCP instance (None before start / after stop)."""
        return self._mcp

    @property
    def http_app(self) -> Starlette:
        """FastMCP-built Starlette app, serving MCP at its root."""
        if self._http_app is None:
            raise RuntimeError("MCP host not started")
        return self._http_app

    @property
    def brokers(self) -> Mapping[MarketType, Broker]:
        if self._resources is None:
            raise RuntimeError("MCP host not started")
        return self._resources.brokers

    @property
    def brokers_by_name(self) -> Mapping[BrokerName, Broker]:
        if self._resources is None:
            raise RuntimeError("MCP host not started")
        return {b.name: b for b in self._resources.brokers.values()}

    @property
    def market_data(self) -> Mapping[MarketType, MarketDataProtocol]:
        if self._resources is None:
            raise RuntimeError("MCP host not started")
        return self._resources.market_data

    @property
    def background_tasks(self) -> BackgroundTaskRegistry:
        if self._resources is None:
            raise RuntimeError("MCP host not started")
        return self._resources.background_tasks

    def session_brokers(self, markets: frozenset[MarketType] | None = None) -> SessionBrokers:
        """Typed ``SessionBrokers`` view over the canonical pool — host owns lifetime."""

        def _pick(mt: MarketType) -> Broker | None:
            if markets is not None and mt not in markets:
                return None
            return self.brokers.get(mt)

        stocks = _pick(MarketType.STOCKS)
        crypto = _pick(MarketType.CRYPTO)
        options = _pick(MarketType.OPTIONS)
        prediction = _pick(MarketType.PREDICTION)
        return SessionBrokers(
            stocks=cast(StockBroker, stocks) if stocks is not None else None,
            crypto=cast(CryptoBroker, crypto) if crypto is not None else None,
            options=cast(StockBroker, options) if options is not None else None,
            prediction=cast(PredictionBroker, prediction) if prediction is not None else None,
        )

    async def start(self, *, mcp_http_url: str) -> None:
        """Build shared resources, the FastMCP instance, and the Starlette app."""
        if self._http_app is not None:
            raise RuntimeError("MCP host already started — call stop() first")

        vbook = self._store.virtual_book

        # Build brokers + market-data maps from the BROKERS registry.  For
        # each configured broker, add it under every MarketType it serves
        # and — for equity brokers — build the market-data feeds.
        brokers: dict[MarketType, Broker] = {}
        market_data: dict[MarketType, MarketDataProtocol] = {}
        for spec in BROKERS.values():
            if not spec.creds_ok(self._settings):
                continue
            broker = spec.build(self._settings, self._store)
            for mt in spec.markets:
                brokers[mt] = broker
                if spec.build_market_data is not None:
                    market_data[mt] = spec.build_market_data(self._settings, mt)

        validate_broker_protocols(brokers)

        fmp = None
        if self._settings.has_fmp:
            fmp = FmpClient(self._settings)

        reddit: RedditClient
        if self._settings.has_reddit:
            reddit = RedditClient(
                client_id=self._settings.reddit_client_id.get_secret_value(),
                client_secret=self._settings.reddit_client_secret.get_secret_value(),
            )
        else:
            reddit = RedditClient()

        web_fetch = WebFetchClient(documents=self._documents)

        scholar = None
        if self._settings.has_semantic_scholar:
            scholar = ScholarClient(self._settings)

        from printer.mcp.tools.research.playwright_fetch import PlaywrightFetchClient

        playwright_fetch = await PlaywrightFetchClient.create()

        truth_social = TruthSocialClient(proxy=self._settings.truth_social_proxy, ocr=self._ocr)

        completion_pool = default_completion_pool()
        self._log.info("completion_pool_sized", limit=completion_pool.limit)

        # Probe the Claude CLI off the loop now, so the first harness build
        # doesn't block on it (a cold exec of the binary can take seconds).
        await asyncio.to_thread(resolve_cli)
        self._log.info("credentials_loaded", providers=len(self._credentials))
        # Cap streaks and refusals outlive the process, so a restart mid-cap continues
        # the escalation ladder and a refused sign-in stays refused. The alerts go
        # first: a restored refusal raises one.
        for credentials in self._credentials.values():
            credentials.alerts = self._alert_manager
            await credentials.bind_state_store(self._store)

        resources = UnifiedResources(
            settings=self._settings,
            tracker=self._store,
            virtual_book=vbook,
            registry=self._registry,
            alert_manager=self._alert_manager,
            brokers=brokers,
            market_data=market_data,
            fmp_client=fmp,
            reddit=reddit,
            web_fetch=web_fetch,
            playwright_fetch=playwright_fetch,
            scholar=scholar,
            truth_social=truth_social,
            mcp_http_url=mcp_http_url,
            credentials=self._credentials,
            openai_auth=self._openai_auth,
            completion_pool=completion_pool,
        )
        self._resources = resources

        self._mcp = create_unified_mcp(resources)
        # Mounted at /mcp by the dashboard; Starlette strips the prefix, so
        # the inner path is "/".
        self._http_app = self._mcp.http_app(
            path="/", session_idle_timeout=SESSION_IDLE_TIMEOUT_SECONDS
        )

        # Called without HTTP context so auth callbacks are permissive,
        # giving us the superset of all registered tools. The catalog mirrors
        # the `requires=`-filtered FastMCP registration so audit
        # (compute_run_context_tools) and runtime (tool_filter_auth) see the same set.
        catalog = await build_tool_catalog(self._mcp)
        self._registry.set_tool_catalog(catalog)

        self._log.info(
            "mcp_host_started",
            total_tools=len(catalog),
            readonly_tools=len(self._registry.resolve_tools((READONLY_TAG,))),
        )

    async def stop(self) -> None:
        """Close broker, market-data, and helper clients."""
        # Best-effort cleanup — one failure must not skip remaining resources
        if self._resources is not None:
            await self._resources.background_tasks.shutdown()

            closeable: list[tuple[str, Any]] = [
                *((broker.name, broker) for broker in set(self._resources.brokers.values())),
                *(
                    (f"market_data[{mt.value}]", md)
                    for mt, md in self._resources.market_data.items()
                ),
                ("fmp", self._resources.fmp_client),
                ("reddit", self._resources.reddit),
                ("web_fetch", self._resources.web_fetch),
                ("playwright_fetch", self._resources.playwright_fetch),
                ("scholar", self._resources.scholar),
                ("truth_social", self._resources.truth_social),
            ]
            for name, client in closeable:
                if client is None:
                    continue
                try:
                    await client.close()
                except Exception as e:
                    self._log.warning("cleanup_failed", client=name, error=error_text(e))

        self._http_app = None
        self._mcp = None
        self._resources = None
        self._log.info("mcp_host_stopped")
