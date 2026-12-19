"""The demo's server: the normal dashboard over a seeded database, with nothing
behind it that can trade.

No broker, MCP server, model sign-in or background loop is started, the database
is opened read-only, and every request that would change something is refused.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI
from fastmcp import FastMCP
from filelock import FileLock
from pydantic import SecretStr
from starlette.datastructures import Headers
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from printer.brokers import SessionBrokers, classify_symbol
from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.core.virtual_book import VirtualBook
from printer.dashboard.deps import DashboardServices, dashboard_state
from printer.dashboard.web import Lifespan, create_app
from printer.demo.seed import render_log, seed
from printer.demo.settings import DemoSettings
from printer.demo.story import build_story
from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
from printer.harnesses.custom.openai_auth import ChatGPTPlanAuth
from printer.harnesses.custom.openai_record import AuthFiles
from printer.mcp.host import McpHost
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.support.paths import PRINTER_DIR
from printer.support.types import MarketType
from printer.tracking._instance import DEMO_INSTANCE
from printer.tracking.store import TrackingStore
from printer.trading.models import MarketSnapshot

_LOCK = "printer-demo.lock"

READ_ONLY = (
    "This is the demo: nothing here trades, so starting, stopping, resuming, "
    "liquidating and messaging are switched off."
)


class DemoRefusedError(Exception):
    """The directory can't hold the demo: it is Printer's own, or holds other data."""


@dataclass(frozen=True)
class DemoFiles:
    """The demo's directory: its database, the log its story left and the prices
    it quotes."""

    root: Path

    @property
    def db(self) -> Path:
        return self.root / "printer.db"

    @property
    def log(self) -> Path:
        return self.root / "printer.log"

    @property
    def marks(self) -> Path:
        return self.root / "marks.json"

    @property
    def _seeding(self) -> Path:
        return self.root / "printer.db.partial"

    def _ours(self) -> set[str]:
        dbs = (self.db.name, self._seeding.name)
        return {
            *(f"{db}{suffix}" for db in dbs for suffix in ("", "-wal", "-shm", "-journal")),
            self.log.name,
            self.marks.name,
            _LOCK,
            "auth",
        }

    def read_marks(self) -> dict[str, Decimal]:
        return {sym: Decimal(price) for sym, price in json.loads(self.marks.read_text()).items()}

    async def prepare(
        self, now: datetime, *, reset: bool = False, seeding: Callable[[], None] = lambda: None
    ) -> bool:
        """Seed the demo ending at *now* unless a seeded one is here; returns whether
        it seeded, calling *seeding* as it starts to. With *reset*, a seeded demo is
        replaced.

        Raises DemoRefusedError for Printer's own state directory, a database the
        demo didn't seed, or a directory holding anything else.
        """
        self._refuse_foreign()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Two first runs at once: the second waits here, then finds the first's demo.
        # Owner-only: for a lock others could write, filelock first drops a probe
        # file in the directory, which the other run would refuse as foreign.
        with FileLock(self.root / _LOCK, mode=0o600):
            self._refuse_foreign()
            if self.db.exists() and not reset:
                # A demo seeded by an older Printer comes forward to this schema.
                async with await TrackingStore.create(self.db):
                    pass
                return False
            seeding()
            self._clear()
            story = build_story(now)
            async with await TrackingStore.create(self._seeding) as store:
                log = await seed(store, story)
            self.log.write_text(render_log(log))
            marks = {
                sym: str(price)
                for sym, price in story.marks().items()
                if classify_symbol(sym) in (MarketType.STOCKS, MarketType.CRYPTO)
            }
            self.marks.write_text(json.dumps(marks, indent=2))
            os.replace(self._seeding, self.db)
        return True

    def _refuse_foreign(self) -> None:
        """Raise DemoRefusedError unless the directory is the demo's or free to be."""
        root = self.root.resolve()
        if root == PRINTER_DIR.resolve() or PRINTER_DIR.resolve() in root.parents:
            raise DemoRefusedError(f"{self.root} is inside Printer's own state directory")
        if self.db.exists():
            if not _carries_demo_mark(self.db):
                raise DemoRefusedError(f"{self.db} holds a database the demo didn't create")
        elif self.root.exists() and (
            others := {p.name for p in self.root.iterdir()} - self._ours()
        ):
            raise DemoRefusedError(
                f"{self.root} holds other files ({', '.join(sorted(others))}); choose an "
                "empty or new directory"
            )

    def _clear(self) -> None:
        for name in self._ours() - {"auth", _LOCK}:
            (self.root / name).unlink(missing_ok=True)


def _carries_demo_mark(db: Path) -> bool:
    """Whether the demo seeded *db*. Read with nothing written to the file or beside
    it, whatever the database is: an unreadable one isn't the demo's."""
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            row = conn.execute("SELECT trading_mode FROM instance_state").fetchone()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False
    return row is not None and row[0] == DEMO_INSTANCE


class DemoQuotes:
    """Every symbol at its price where the story ends."""

    def __init__(self, marks: Mapping[str, Decimal]) -> None:
        self._marks = marks

    async def get_snapshots(self, symbols: list[str]) -> list[MarketSnapshot]:
        return [
            MarketSnapshot(symbol=s, latest_trade_price=p, bid_price=p, ask_price=p)
            for s in symbols
            if (p := self._marks.get(s)) is not None
        ]


# The checkout's strategies, which a real instance could start; the demo lists none.
_STRATEGIES_API = "/api/ctl/strategies"


class _ReadOnly:
    """Refuses every request that would change something, and the strategy list a
    real instance starts from, with one line saying why."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (
            scope["method"] in ("GET", "HEAD") and not scope["path"].startswith(_STRATEGIES_API)
        ):
            await self.app(scope, receive, send)
            return
        response: Response
        if "hx-request" in Headers(scope=scope):
            response = HTMLResponse(f'<div class="toast negative">{READ_ONLY}</div>', 403)
        else:
            response = JSONResponse({"detail": READ_ONLY}, 403)
        await response(scope, receive, send)


# Stand-ins for the optional research keys, so the catalog lists the tools the story's
# agents call; the server they register on is never served.
_CATALOG_KEYS = {"fmp_api_key": SecretStr("demo"), "semantic_scholar_api_key": SecretStr("demo")}


def _tool_catalog(settings: Settings, store: TrackingStore) -> FastMCP:
    """The tools an instance with every optional key registers, from the code. Never
    served, so the Tools tab lists them and nothing can call them."""
    return create_unified_mcp(
        UnifiedResources(
            settings=settings.model_copy(update=_CATALOG_KEYS),
            tracker=store,
            virtual_book=VirtualBook(store=store),
            registry=RunContextRegistry(),
            mcp_http_url="",
        )
    )


def _lifespan(files: DemoFiles) -> Lifespan:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        state = dashboard_state(app)
        store = await TrackingStore.open_read_only(files.db)
        try:
            if not await store.is_demo():
                raise DemoRefusedError(f"{files.db} holds a database the demo didn't create")
            state.demo, state.log_path = True, files.log
            state.tool_catalog = _tool_catalog(state.settings, store)
            quotes = DemoQuotes(files.read_marks())
            state.services = DashboardServices(
                store=store,
                # Never started: no tool server, no brokers, nothing for an agent to call.
                mcp_host=McpHost(
                    state.settings,
                    store,
                    credentials={},
                    openai_auth=state.manager.openai_auth,
                    documents=state.manager.documents,
                ),
                brokers=SessionBrokers(),
                market_data={MarketType.STOCKS: quotes, MarketType.CRYPTO: quotes},
            )
            yield
        finally:
            state.shutdown_event.set()
            await store.close()

    return lifespan


class _NoClaudeCodeLogin(ClaudeCodeLogin):
    """Claude Code's own login, never asked: asking runs its CLI, which writes its
    files to the home directory."""

    async def signed_in(self, *, fresh: bool = False) -> bool:
        return False


def create_demo_app(files: DemoFiles, *, port: int) -> FastAPI:
    """The dashboard over the demo in *files*, served read-only on *port*."""
    settings = DemoSettings()
    # Never started: no loop, session or sign-in. Its ChatGPT auth looks in the
    # demo's own empty directory and Claude Code's login goes unasked, so the
    # accounts panel finds no sign-in.
    manager = StrategyManager(
        settings,
        credentials={},
        clear_refs_fd=None,
        # No broker is ever called, so none refused its keys.
        refused_keys={},
        openai_auth=ChatGPTPlanAuth(
            AuthFiles(files.root / "auth"), web_search=False, user_agent="printer-demo"
        ),
        claude_code=_NoClaudeCodeLogin(),
    )
    app = create_app(manager, settings, bind_port=port, lifespan=_lifespan(files))
    app.add_middleware(_ReadOnly)
    return app
