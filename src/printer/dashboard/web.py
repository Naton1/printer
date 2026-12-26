"""FastAPI application factory for the web dashboard."""

import os
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from datetime import datetime
from http import HTTPStatus
from importlib.metadata import metadata
from pathlib import Path

import jinja2
import structlog
from fastapi import FastAPI
from fastapi.exception_handlers import http_exception_handler
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.staticfiles import PathLike
from starlette.types import Receive, Scope, Send

from printer.config import Settings
from printer.core.manager import StartRefusedError, StrategyManager
from printer.dashboard.auth import UNFRAMEABLE
from printer.dashboard.deps import (
    About,
    DashboardServices,
    DashboardState,
    dashboard_state,
    get_settings,
)
from printer.dashboard.formatters import status_class
from printer.dashboard.routes import router
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import KalshiVenue
from printer.support.utils import format_duration
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

_DASHBOARD_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _DASHBOARD_DIR / "static"
_TEMPLATES_DIR = _DASHBOARD_DIR / "templates"
_MCP_MOUNT = "/mcp"

# The shutdown budget, checked against Docker's stop_grace_period by
# test_shutdown_budget_fits_the_docker_grace_period. Uvicorn drains in-flight
# HTTP for up to HTTP_DRAIN_SECONDS and only then runs this lifespan's shutdown,
# which it does NOT bound — so an overrun is a SIGKILL, not a timeout, and the
# whole close-out below is skipped.
HTTP_DRAIN_SECONDS = 3  # uvicorn timeout_graceful_shutdown, applied in cli.py
# Long enough that a cycle seconds from done finishes and keeps its report,
# rather than being cancelled into a failed row; a mid-cycle deploy can't be
# saved at any length, so the rest of the budget goes to a clean force-stop.
_GRACEFUL_STOP_SECONDS = 15.0


def _format_iso(value: str) -> str:
    """Format ISO 8601 string as 'Mar 05 14:30 UTC'."""
    try:
        dt = datetime.fromisoformat(value)
        return dt.strftime("%b %d %H:%M UTC")
    except ValueError:
        return value


def _format_dt(value: str | datetime) -> str:
    """Format a datetime or ISO 8601 string as 'YYYY-MM-DD HH:MM:SS'."""
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return str(value)


async def _sweep_on_boot(store: TrackingStore, alert_manager: AlertManager) -> list[str]:
    """Stop every session the last process left live; return the ones to resume.

    Alerts when any were mid-run without a shutdown flag: the process died uncleanly.
    """
    # The sweep flags every session it stops mid-run, so the resume set is read
    # after it: the same set a boot that died after the sweep would find.
    reap = await store.reap_stale_sessions()
    active_session_ids = await store.get_active_session_ids()
    if active_session_ids:
        logger.info(
            "sessions_to_resume",
            count=len(active_session_ids),
            session_ids=active_session_ids,
        )
    else:
        logger.info("no_sessions_to_resume")
    if n := reap.unclean_sessions:
        logger.warning("unclean_restart_detected", unclean_sessions=n)
        were = "session was" if n == 1 else "sessions were"
        alert_manager.send_nowait(
            AlertEvent.UNCLEAN_RESTART,
            "Printer restarted without a clean shutdown",
            f"{n} {were} mid-run when the process died (killed, most often for memory, "
            "or crashed). Interrupted cycles are marked failed, and auto-resume runs now.",
            severity="critical",
        )
    return active_session_ids


_RESUME_BY_HAND = "Resume it by hand once fixed: a restart alone won't bring it back."


async def _auto_resume(
    manager: StrategyManager, store: TrackingStore, session_ids: list[str]
) -> None:
    """Resume each session. One whose resume fails loses its flag, so no boot retries
    it, and pages the operator."""
    strategies = {s.id: s.strategy_name for s in await store.get_sessions_bulk(session_ids)}
    for sid in session_ids:
        try:
            await manager.resume_session(sid, auto_resume=True)
        except StartRefusedError as exc:
            reason = str(exc)
            logger.warning(
                "session_auto_resume_refused", session_id=sid, reason=reason, hint=_RESUME_BY_HAND
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "session_auto_resume_failed", session_id=sid, hint=_RESUME_BY_HAND, exc_info=True
            )
        else:
            logger.info("session_auto_resumed", session_id=sid)
            continue
        manager.alert_manager.send_nowait(
            AlertEvent.SESSION_NOT_RESUMED,
            "Session Not Resumed",
            f"{strategies[sid]} (session {sid}) is stopped, its positions and open orders "
            f"unmanaged. {_RESUME_BY_HAND}\nReason: {reason}",
            severity="critical",
            session_id=sid,
            strategy=strategies[sid],
        )
        await store.clear_restart_requested(sid)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Open tracking store, start MCP host, wire manager on startup; clean up on shutdown,
    or on a startup that fails partway."""
    from printer.mcp.host import McpHost

    state = dashboard_state(app)
    settings = state.settings

    # First line of every boot — makes a restart in the logs attributable to a
    # build (deploy) rather than needing to be inferred after the fact.
    logger.info(
        "printer_starting",
        build_sha=settings.build_sha or "dev",
        trading_mode=settings.trading_mode.value,
        claude_auth_mode="api_key" if settings.has_anthropic_api_key else "subscription",
        restricted_symbols=settings.portfolio_risk.restricted_symbols,
    )

    manager = state.manager
    # Closed in reverse order on shutdown and on a failed startup alike: a store
    # left open would keep a failed boot's process alive on its connection thread.
    async with AsyncExitStack() as opened:
        store = await TrackingStore.create(build_sha=settings.build_sha)
        opened.push_async_callback(store.close)
        active_session_ids = await _sweep_on_boot(store, manager.alert_manager)

        mcp_host = McpHost(
            settings,
            store,
            alert_manager=manager.alert_manager,
            credentials=manager.credentials,
            openai_auth=manager.openai_auth,
            documents=manager.documents,
            ocr=manager.ocr_engine,
        )
        opened.push_async_callback(mcp_host.stop)
        await mcp_host.start(mcp_http_url=state.mcp_url)
        app.mount(_MCP_MOUNT, mcp_host.http_app)

        # Wire the store and MCP registry into the manager
        manager.set_store(store)
        manager.configure_mcp(mcp_host.registry, state.mcp_url, host=mcp_host)

        # Reuse the MCP host's canonical broker pool — no second set of httpx
        # clients, and ``mcp_host.stop()`` is the single owner of cleanup.
        from printer.brokers import BROKERS

        for spec in BROKERS.values():
            if spec.creds_ok(settings):
                logger.info("dashboard_broker_configured", broker=spec.name.value)
            else:
                logger.info("dashboard_broker_not_configured", broker=spec.name.value)
        state.services = DashboardServices(
            store=store,
            mcp_host=mcp_host,
            brokers=mcp_host.session_brokers(),
            market_data=mcp_host.market_data,
        )

        # Drive the mounted MCP app's lifespan from the dashboard's lifespan —
        # Starlette's Mount does not auto-run sub-app lifespans, and FastMCP
        # needs its StreamableHTTPSessionManager running to handle requests.
        await opened.enter_async_context(
            mcp_host.http_app.router.lifespan_context(mcp_host.http_app)
        )
        opened.push_async_callback(manager.shutdown)
        manager.start()

        started = False
        try:
            # Auto-resume sessions that were active before restart (deploy, crash)
            await _auto_resume(manager, store, active_session_ids)
            started = True
            yield
        finally:
            # Mark sessions for auto-resume BEFORE stopping — the flag must be
            # durable in the DB before stop_all() starts changing statuses, so
            # it survives even if the process is SIGKILL'd mid-shutdown.
            restart_ids = [
                e.session_id for e in manager.list_active() if not e.stop_requested.is_set()
            ]
            await store.mark_sessions_for_restart(restart_ids)

            # Signal SSE generators to close immediately
            state.shutdown_event.set()

            if not await manager.stop_all(timeout=_GRACEFUL_STOP_SECONDS):
                await manager.force_stop_all()
            if not started:
                # A session resumed just before the failure reopens during the stop,
                # and reopening clears its flag.
                await store.mark_sessions_for_restart(restart_ids)


def _static_url(path: str) -> str:
    """Return ``/static/<path>?v=<mtime>`` for cache busting."""
    full = _STATIC_DIR / path
    try:
        mtime = int(full.stat().st_mtime)
    except OSError:
        mtime = 0
    return f"/static/{path}?v={mtime}"


class _DashboardGZip(GZipMiddleware):
    """GZip that skips the /mcp mount — that traffic is localhost-only, where
    compression is pure CPU cost (tool results can run hundreds of KB) — and the
    event streams. It never compresses those, but holds their headers until the
    first event, and AuthMiddleware raises on a reader who leaves before one."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith((_MCP_MOUNT, "/sse/")):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


class _ImmutableStaticFiles(StaticFiles):
    """Static files served with immutable caching — safe because every
    reference goes through ``_static_url``'s ``?v=<mtime>`` buster, so a
    changed file always gets a new URL."""

    def file_response(
        self,
        full_path: PathLike,
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


#: The package's Project-URL labels the footer links, in its order.
_FOOTER_LINKS = ("Documentation", "Issues")


def _about(settings: Settings, address: str) -> About:
    """The footer's facts, read once: package metadata doesn't change while running."""
    package = metadata("printer")
    entries = package.get_all("Project-URL") or []
    urls = {label.strip(): url.strip() for label, _, url in (e.partition(",") for e in entries)}
    return About(
        version=package["Version"],
        build=settings.build_sha[:12],
        address=address,
        links=tuple((label, urls[label]) for label in _FOOTER_LINKS if label in urls),
    )


def _header_context(request: Request) -> dict[str, object]:
    """What the shared header and footer show: the trading mode or the demo, Logout
    only with a password, and the instance's version and address; and whether its Kalshi
    fills are simulated."""
    state = dashboard_state(request.app)
    return {
        # What the data belongs to: the trading mode, or the demo's synthetic sessions.
        "mode": "demo" if state.demo else state.settings.trading_mode.value,
        "live": not state.settings.is_paper,
        "kalshi_simulated": state.settings.kalshi_venue is KalshiVenue.SIMULATED,
        "has_password": state.settings.has_password,
        "about": state.about,
    }


def _background_agents_context(request: Request) -> dict[str, object]:
    """Which background agents run, so a page doesn't promise a run that's switched off."""
    settings = get_settings(request)
    return {
        "light_dream_enabled": settings.light_dream_enabled,
        "dreamer_enabled": settings.dreamer_enabled,
        "ops_monitor_enabled": settings.ops_monitor_enabled,
    }


def _wants_page(request: Request) -> bool:
    """A browser navigating to a page: it gets an error page, where an API client
    keeps its JSON and an htmx fragment request its own handling."""
    return (
        "text/html" in request.headers.get("accept", "")
        and "hx-request" not in request.headers
        and not request.url.path.startswith("/api/")
    )


def _error_page(request: Request, status_code: int, title: str, message: str) -> Response:
    return dashboard_state(request.app).templates.TemplateResponse(
        request,
        "error.html",
        {"title": title, "message": message, "status_code": status_code},
        status_code=status_code,
    )


async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
    """A 404 a browser navigated to renders the error page; anything else answers as
    FastAPI would."""
    if exc.status_code != HTTPStatus.NOT_FOUND or not _wants_page(request):
        return await http_exception_handler(request, exc)
    if exc.detail == HTTPStatus.NOT_FOUND.phrase:
        return _error_page(request, 404, "Page not found", f"Nothing lives at {request.url.path}.")
    return _error_page(request, 404, exc.detail, "It may have been deleted, or the link is wrong.")


async def _server_error(request: Request, exc: Exception) -> Response:
    """An unhandled error: the error page for a browser, plain text otherwise. The
    server still logs the traceback. Rendered outside the middleware, so it adds the
    framing guard every other page gets there."""
    if not _wants_page(request):
        return PlainTextResponse("Internal Server Error", status_code=500)
    page = _error_page(
        request,
        500,
        "Something went wrong",
        "The dashboard hit an error building this page. The server log has the details.",
    )
    header, value = UNFRAMEABLE
    page.headers[header] = value
    return page


def build_templates() -> Jinja2Templates:
    """The dashboard's Jinja environment, with its globals and filters. A variable
    the context doesn't supply raises instead of rendering blank."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(_TEMPLATES_DIR),
        autoescape=jinja2.select_autoescape(),
        undefined=jinja2.StrictUndefined,
    )
    templates = Jinja2Templates(
        env=env, context_processors=[_header_context, _background_agents_context]
    )
    templates.env.globals["static_url"] = _static_url
    templates.env.filters["format_iso"] = _format_iso
    templates.env.filters["format_dt"] = _format_dt
    templates.env.filters["duration"] = format_duration
    templates.env.filters["status_class"] = status_class
    return templates


type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


def create_app(
    manager: StrategyManager,
    settings: Settings,
    *,
    bind_host: str = "127.0.0.1",
    bind_port: int = 8080,
    lifespan: Lifespan = _lifespan,
) -> FastAPI:
    """Create and configure the dashboard FastAPI app. *lifespan* opens its services:
    by default the trading instance's store, MCP host and session loops."""
    from printer.dashboard.auth import (
        AuthMiddleware,
        LoginRateLimiter,
        LoopbackGuard,
        Unframeable,
        resolve_password_hash,
    )

    app = FastAPI(title="Printer Dashboard", lifespan=lifespan)
    login_limiter = LoginRateLimiter()
    app.mount("/static", _ImmutableStaticFiles(directory=str(_STATIC_DIR)), name="static")
    app.state.dashboard = DashboardState(
        settings=settings,
        manager=manager,
        templates=build_templates(),
        login_limiter=login_limiter,
        # Trailing slash is the canonical form: the mounted FastMCP app serves at
        # `/` inside the mount. Loopback: agents and the dashboard are always local.
        mcp_url=f"http://127.0.0.1:{bind_port}{_MCP_MOUNT}/",
        about=_about(settings, f"{bind_host}:{bind_port}"),
    )

    # Added first → innermost, so gzip sees the routes' buffered responses.
    # AuthMiddleware (BaseHTTPMiddleware) re-streams whatever it wraps, and
    # GZip treats streamed bodies as always-compress — outside auth, the
    # minimum_size skip would never fire. Level 6 trades ~2% ratio for far
    # less CPU than the default 9.
    app.add_middleware(_DashboardGZip, minimum_size=1024, compresslevel=6)
    app.add_middleware(Unframeable)
    password_hash = resolve_password_hash(settings.printer_password.get_secret_value())
    if password_hash:
        app.add_middleware(
            AuthMiddleware,
            password_hash=password_hash,
            api_token=settings.printer_api_token.get_secret_value(),
            limiter=login_limiter,
        )
    else:
        app.add_middleware(LoopbackGuard)

    app.exception_handler(StarletteHTTPException)(_http_error)
    app.exception_handler(Exception)(_server_error)
    app.include_router(router)
    return app
