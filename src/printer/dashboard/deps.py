"""The dashboard's app state and the FastAPI dependency functions that read it."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends
from fastapi.templating import Jinja2Templates
from fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.requests import Request

from printer.brokers import SessionBrokers
from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.dashboard.auth import LoginRateLimiter
from printer.mcp.host import McpHost
from printer.support.paths import LOG_PATH
from printer.support.types import MarketType
from printer.tracking.store import TrackingStore
from printer.trading.enrichment import SnapshotSource


@dataclass(frozen=True)
class DashboardServices:
    """What the lifespan opens: the store, the MCP host and the brokers it pools."""

    store: TrackingStore
    mcp_host: McpHost
    brokers: SessionBrokers
    market_data: Mapping[MarketType, SnapshotSource]


@dataclass(frozen=True, slots=True)
class About:
    """What the footer says about this instance: its version, the commit its image
    was built from (empty outside one), the address it serves on, and the package's
    own links (label, URL)."""

    version: str
    build: str
    address: str
    links: tuple[tuple[str, str], ...]


@dataclass
class DashboardState:
    """Everything the dashboard keeps on ``app.state``, as ``app.state.dashboard``."""

    settings: Settings
    manager: StrategyManager
    templates: Jinja2Templates
    login_limiter: LoginRateLimiter
    mcp_url: str
    about: About
    # Set on shutdown, so open SSE streams close at once.
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event)
    # The bearer of the one MCP Inspector test session, while it's open.
    test_token: str | None = None
    services: DashboardServices | None = None
    # The log the Logs page reads.
    log_path: Path = LOG_PATH
    # The database holds the demo's synthetic sessions: every page says so.
    demo: bool = False
    # Tools to list while the MCP host serves none: the demo's, registered from the
    # code and never served, so none can be called.
    tool_catalog: FastMCP | None = None

    @property
    def running(self) -> DashboardServices:
        """The lifespan's services; raises before it has opened them."""
        if self.services is None:
            raise RuntimeError("The dashboard's services open with its lifespan")
        return self.services


def dashboard_state(app: Starlette) -> DashboardState:
    """The dashboard's state on *app*."""
    state = app.state.dashboard
    if not isinstance(state, DashboardState):
        raise TypeError(f"app.state.dashboard is a {type(state).__name__}, not DashboardState")
    return state


def get_settings(request: Request) -> Settings:
    return dashboard_state(request.app).settings


def get_store(request: Request) -> TrackingStore:
    return dashboard_state(request.app).running.store


def get_manager(request: Request) -> StrategyManager:
    return dashboard_state(request.app).manager


def get_mcp_host(request: Request) -> McpHost:
    return dashboard_state(request.app).running.mcp_host


def get_tool_catalog(
    request: Request, mcp_host: Annotated[McpHost, Depends(get_mcp_host)]
) -> FastMCP | None:
    """The server whose tools the Tools tab lists: the MCP host's while it serves."""
    return mcp_host.mcp or dashboard_state(request.app).tool_catalog


def get_services(request: Request) -> DashboardServices:
    """The lifespan's services: routes price positions through its brokers and market
    data (``clients.brokers.stocks``, ``clients.market_data[MarketType.STOCKS]``)."""
    return dashboard_state(request.app).running
