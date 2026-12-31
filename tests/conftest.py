"""Shared test fixtures."""

import asyncio
import atexit
import ipaddress
import logging
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog
from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from httpx import ASGITransport, AsyncClient, Response

# Runs before any printer import: paths.py resolves ~/.printer at import. Each
# pytest process (xdist workers too) gets a throwaway HOME; the operator's .env
# is never read. Workers inherit the controller's sandboxed HOME, so the
# operator's is recorded once in the environment.
_OPERATOR_HOME = os.environ.setdefault("PRINTER_TEST_OPERATOR_HOME", os.environ.get("HOME", ""))
_TEST_HOME = tempfile.mkdtemp(prefix="printer-test-home-")
atexit.register(shutil.rmtree, _TEST_HOME, ignore_errors=True)
os.environ["HOME"] = _TEST_HOME

import printer.support.paths as _paths  # noqa: E402

if Path(_TEST_HOME) / ".printer" != _paths.PRINTER_DIR:
    raise RuntimeError("printer was imported before the test HOME sandbox took effect")
_OPERATOR_ENV_FILE = _paths.ENV_FILE
# Parent never exists: reads find nothing and an unpatched write fails loudly.
_paths.ENV_FILE = Path(_TEST_HOME) / "no-env" / ".env"

# Python-socket connects and lookups to non-loopback hosts are refused and
# recorded (curl_cffi and subprocesses bypass this); the autouse
# _no_external_network fails the test, since best-effort code swallows the error.
_EXTERNAL_ATTEMPTS: list[str] = []


def _is_local(host: str | None) -> bool:
    if host in (None, "", "localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _refuse_external_network(event: str, args: tuple[object, ...]) -> None:
    if event == "socket.connect":
        address = args[1]
        if isinstance(address, tuple) and not _is_local(address[0]):
            _EXTERNAL_ATTEMPTS.append(f"connect {address[0]}:{address[1]}")
            raise ConnectionRefusedError(f"tests may not reach {address[0]}")
    elif event == "socket.getaddrinfo":
        host = args[0].decode() if isinstance(args[0], bytes) else args[0]
        if not _is_local(host):
            _EXTERNAL_ATTEMPTS.append(f"lookup {host}")
            raise socket.gaierror(socket.EAI_NONAME, f"tests may not resolve {host}")


sys.addaudithook(_refuse_external_network)

from tests.helpers import guard_journals, harness_mock, ticking_datetime  # noqa: E402

# structlog's default renderer draws Rich tracebacks with every frame's locals —
# seconds per logged exception. Prod renders them plain. Swapped in place: loggers
# bound at import hold this list, and capture_logs edits it in place too.
structlog.get_config()["processors"][-1] = structlog.dev.ConsoleRenderer(
    colors=False, exception_formatter=structlog.dev.plain_traceback
)

from printer.config import PortfolioRiskLimits, RiskLimits, Settings  # noqa: E402

# Strip colour before anything builds a Rich Console (cli.py does so at import).
# FORCE_COLOR makes Rich weave ANSI through the strings the ctl tests assert on:
# "image content" arrives as "\x1b[1;2m<\x1b[0m\x1b[1;2;95mimage content".
os.environ.pop("FORCE_COLOR", None)
os.environ.pop("CLICOLOR_FORCE", None)
os.environ["NO_COLOR"] = "1"
os.environ["TERM"] = "dumb"

# A script a test starts runs ``python3``: this one, however pytest itself was started.
os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"

import printer.dashboard.auth as _auth  # noqa: E402
from printer.agents.sleep.feed_streams import FeedStreamManager  # noqa: E402
from printer.agents.sleep.relevance import EmbeddingGate  # noqa: E402

# Patch PBKDF2 iterations before any test module imports hash_password().
_auth._PBKDF2_ITERATIONS = 1

from printer.brokers import BrokerName  # noqa: E402
from printer.core.manager import StrategyManager  # noqa: E402
from printer.core.risk import RiskManager  # noqa: E402
from printer.dashboard.auth import hash_password  # noqa: E402
from printer.dashboard.deps import (  # noqa: E402
    dashboard_state,
    get_manager,
    get_services,
    get_store,
)
from printer.dashboard.web import create_app  # noqa: E402
from printer.harnesses.claude_agent_sdk import _CLI_PATH_ENV, resolve_cli  # noqa: E402
from printer.tracking.store import TrackingStore  # noqa: E402

if TYPE_CHECKING:
    from typer.testing import Result

    from printer.demo.server import DemoFiles
from printer.trading.models import OrderRequest, OrderSide  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-goldens",
        action="store_true",
        help="Rewrite every golden suite's snapshots (the golden/ beside each test file)",
    )


@pytest.fixture
def drift_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step reconciliation's clock past drift persistence on every read, so a
    test's back-to-back passes are as far apart as real full passes."""
    from printer.core.virtual_book import _DRIFT_PERSISTENCE

    clock = ticking_datetime(datetime.now(UTC), _DRIFT_PERSISTENCE + timedelta(seconds=1))
    for module in ("printer.brokers.alpaca.reconcile", "printer.brokers.kalshi.reconcile"):
        monkeypatch.setattr(f"{module}.datetime", clock)


@pytest.fixture(autouse=True)
def _no_external_network() -> Iterator[None]:
    """Fail a test that tried to reach a non-loopback host."""
    yield
    if _EXTERNAL_ATTEMPTS:
        attempts = ", ".join(_EXTERNAL_ATTEMPTS)
        _EXTERNAL_ATTEMPTS.clear()
        pytest.fail(f"test tried to reach the network: {attempts}")


@pytest.fixture(autouse=True)
def _restore_environ() -> Iterator[None]:
    """Undo environment variables a test leaves behind, set outside monkeypatch
    (e.g. bootstrap_codex_auth's process-wide CODEX_HOME)."""
    before = dict(os.environ)
    yield
    for key in os.environ.keys() - before.keys():
        del os.environ[key]
    for key, value in before.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


_OPERATOR_CLI_PATH = os.environ.get(_CLI_PATH_ENV)


@pytest.fixture(autouse=True)
def _no_operator_cli(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Resolve the SDK's CLI without the operator's CLAUDE_CLI_PATH. Claude Code's own
    login goes unasked: no CLI answers for it (as with none installed)."""
    monkeypatch.delenv(_CLI_PATH_ENV, raising=False)
    monkeypatch.setattr("printer.harnesses.claude_agent_sdk._installed_cli", lambda: None)
    resolve_cli.cache_clear()
    yield
    resolve_cli.cache_clear()


@pytest.fixture
def operator_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lift the sandbox for opt-in suites that drive the real CLI with the
    operator's HOME, .env credentials and CLI. Printer's own state stays in the
    test HOME."""
    monkeypatch.setenv("HOME", _OPERATOR_HOME)
    if _OPERATOR_CLI_PATH is not None:
        monkeypatch.setenv(_CLI_PATH_ENV, _OPERATOR_CLI_PATH)
    monkeypatch.setattr(_paths, "ENV_FILE", _OPERATOR_ENV_FILE)
    monkeypatch.setitem(Settings.model_config, "env_file", _OPERATOR_ENV_FILE)
    resolve_cli.cache_clear()


@pytest.fixture(autouse=True)
def _no_sync_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent synchronous sleeps (e.g. time.sleep in retry loops)."""
    monkeypatch.setattr("time.sleep", lambda _: None)


@pytest.fixture(autouse=True)
def _no_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep sign-in flows from opening real browser tabs on the operator's machine."""
    monkeypatch.setattr("webbrowser.open", lambda *_, **__: False)


@pytest.fixture(autouse=True)
def _restore_root_logging() -> Iterator[None]:
    """Undo any ``configure_logging()`` a test reaches (the CLI entrypoints call it).

    It installs root handlers bound to this test's captured stdout and a tmp log
    file. Left in place, every log record in every later test hits the closed
    stream and stdlib logging prints a traceback per record — ~2 GB of captured
    output across the suite, enough to OOM the CI runner.
    """
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    saved_config = structlog.get_config()
    yield
    for handler in root.handlers:
        if handler not in saved_handlers:
            handler.close()
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)
    structlog.configure(**saved_config)


@pytest.fixture(autouse=True)
def _alpaca_test_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure all tests have valid Alpaca credentials in the environment."""
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")


@pytest.fixture(autouse=True)
def _no_real_codex_auth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point codex at an empty home, so no test reads or copies the operator's login."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


@pytest.fixture(autouse=True)
def _no_alert_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank an exported ALERT_WEBHOOK_URL so real StrategyManagers' AlertManager no-ops."""
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "")


@pytest.fixture(autouse=True)
def _no_anthropic_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset an exported ANTHROPIC_API_KEY, so Settings() stays on subscription auth."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _clear_strategy_cache() -> None:
    from printer.core.strategy import load_strategy

    load_strategy.cache_clear()


@pytest.fixture(autouse=True)
def _block_cycle_external_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    # `run_cycle` calls `market_data_for(...)` and `fetch_upcoming_catalysts(...)`
    # every cycle. Test creds (`test-key`, `test-fmp-key`) pass `_is_real_secret`,
    # so without these patches each cycle fires real Alpaca + FMP HTTP calls and
    # waits on 401s. Tests that exercise these factories directly (test_snapshot.py)
    # override this fixture file-locally with a no-op.
    async def _returns_none(*_args: object, **_kwargs: object) -> None:
        return None

    async def _no_headlines(*_args: object, **_kwargs: object) -> list[object]:
        return []

    monkeypatch.setattr("printer.core.snapshot.market_data_for", lambda *a, **k: None)
    monkeypatch.setattr("printer.core.cycle_inputs.fetch_upcoming_catalysts", _returns_none)
    # Key-gated on FRED_API_KEY, and swallows every failure — an exported key
    # otherwise makes each cycle test query live FRED.
    monkeypatch.setattr("printer.core.cycle_inputs.fetch_macro_snapshot", _returns_none)
    # fetch_world_headlines is not key-gated — without this, any test reaching
    # _fetch_live_state does ~1s of live RSS fetching per xdist worker.
    monkeypatch.setattr("printer.core.cycle_inputs.fetch_world_headlines", _no_headlines)
    # Every sleep after a report cycle starts one, and its real role harness
    # launches a model CLI the network guard can't see.
    monkeypatch.setattr("printer.core.sleep_phase.maybe_light_dream", AsyncMock())


@pytest.fixture
def mock_harness() -> AsyncMock:
    """Generic mock AgentHarness for tests of optimizer/advisor LLM-call wrappers."""
    return harness_mock()


@pytest.fixture
def feed_streams() -> FeedStreamManager:
    """Fresh FeedStreamManager per test — no streams attached until a consumer acquires."""
    return FeedStreamManager()


@pytest.fixture
def embedding_gate() -> Iterator[EmbeddingGate]:
    """Fresh EmbeddingGate per test, closed after it; the model loads only when used."""
    gate = EmbeddingGate()
    yield gate
    gate.close()


@pytest.fixture(autouse=True)
def _skip_real_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never load the real fastembed model in tests. The run-loop watcher warms the
    gate every cycle and loading BGE-base costs ~3.5s (20s+ uncached, e.g. a fresh CI
    runner) — across the many run-loop tests, enough to blow the CI check job's
    timeout. No test needs the real model: relevance/watcher tests stub the embed /
    classify methods, so the scoring logic is still exercised. Patched at the loader
    so the few tests that assert on load behavior can override it in their own body."""
    monkeypatch.setattr("printer.agents.sleep.relevance._load_model", lambda: None)


@pytest.fixture
def risk_limits() -> RiskLimits:
    return RiskLimits(
        blocked_symbols=["GME", "AMC"],
        allowed_symbols=[],
    )


@pytest.fixture
def risk_manager(risk_limits: RiskLimits) -> RiskManager:
    return RiskManager(risk_limits, PortfolioRiskLimits())


@pytest.fixture
def buy_order() -> OrderRequest:
    return OrderRequest(
        symbol="MSFT",
        qty=Decimal("10"),
        side=OrderSide.BUY,
    )


@pytest.fixture
async def tracking_store() -> AsyncGenerator[TrackingStore]:
    """TrackingStore backed by an in-memory SQLite database, its writes checked
    against the order and ledger journals (``unguarded`` to write around them)."""
    store = await TrackingStore.create(db_path=Path(":memory:"))
    guard = await guard_journals(store)
    try:
        yield store
    finally:
        await store.close()
    if guard.violations:
        pytest.fail("Store writes skipped their journals:\n" + "\n".join(guard.violations))


# ── Shared dashboard test helpers ────────────────────────────────────────────


@pytest.fixture(scope="session")
def _jinja_templates() -> Jinja2Templates:
    """Pre-compiled Jinja2 environment — shared across all tests."""
    from printer.dashboard.web import build_templates

    return build_templates()


# ── Shared dashboard app + authenticated client ─────────────────────────────

TEST_PASSWORD = "test-password"
TEST_HASH = hash_password(TEST_PASSWORD)


def fake_alpaca() -> AsyncMock:
    """Default Alpaca mock — raises on clock calls so tests don't depend on market state."""
    mock = AsyncMock()
    mock.name = BrokerName.ALPACA
    mock.get_clock.side_effect = ConnectionError("not connected")
    return mock


@pytest.fixture
def make_app(
    tracking_store: TrackingStore,
    _jinja_templates: Jinja2Templates,
) -> Callable[..., FastAPI]:
    """Factory that creates a dashboard FastAPI app bound to the shared test store.

    Accepts optional ``alpaca_factory`` and ``manager`` overrides for tests that
    need a connected broker or a real StrategyManager, ``settings`` fields to set on
    the app's Settings, and ``confined`` for runs confined as in the container (each
    with a HOME of its own, so Claude Code's own login can't sign one in).
    """
    from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
    from tests.agent_fakes import FakeOpenAIAuth
    from tests.helpers import fake_services, mock_session_brokers

    def _inner(
        alpaca_factory: Callable[[], AsyncMock] | None = None,
        manager: StrategyManager | None = None,
        settings: Mapping[str, object] | None = None,
        confined: bool = False,
    ) -> FastAPI:
        mgr = manager or MagicMock(
            spec=StrategyManager,
            credentials={},
            openai_auth=FakeOpenAIAuth(),
            claude_code=ClaudeCodeLogin(),
            refused_keys={},
        )
        app_settings = Settings(printer_password=TEST_HASH, **(settings or {}))
        if confined:
            app_settings.enable_agent_sandbox()
        app = create_app(manager=mgr, settings=app_settings)
        dashboard_state(app).templates = _jinja_templates
        alpaca_mock = (alpaca_factory or fake_alpaca)()
        app.dependency_overrides[get_store] = lambda: tracking_store
        app.dependency_overrides[get_services] = lambda: fake_services(
            tracking_store, brokers=mock_session_brokers(alpaca=alpaca_mock)
        )
        app.dependency_overrides[get_manager] = lambda: mgr
        return app

    return _inner


#: What a browser sends on navigating to a page.
BROWSER_HEADERS = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}


@asynccontextmanager
async def dashboard_client(
    app: FastAPI,
    *,
    browser: bool = False,
    raise_app_exceptions: bool = True,
    loopback: bool = False,
) -> AsyncGenerator[AsyncClient]:
    """Authenticated httpx AsyncClient for the given dashboard app: an htmx client, or
    with *browser* one that navigates like a browser. With *loopback*, a client of an
    app with no password: on a loopback address, which it requires, and no login."""
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions),
        base_url="http://127.0.0.1:18080" if loopback else "http://test",
        headers=BROWSER_HEADERS if browser else {"HX-Request": "true"},
    ) as client:
        if not loopback:
            await client.post("/login", data={"password": TEST_PASSWORD})
        yield client


async def run_ctl(app: FastAPI, *argv: str, answer: str | None = None) -> Result:
    """Run ``printer ctl`` with its requests answered by *app*, on this loop, and
    *answer* typed at its question. Its logging setup is skipped: it caches every logger
    first used meanwhile, the server's included, for the rest of the run."""
    from typer.testing import CliRunner

    from printer.cli import app as cli_app

    loop = asyncio.get_running_loop()
    async with AsyncClient(transport=ASGITransport(app=app)) as client:

        def request(method: str, url: str, **kwargs: Any) -> Response:
            sent = client.request(method, url, **kwargs)
            return asyncio.run_coroutine_threadsafe(sent, loop).result()

        with (
            patch("printer.cli_ctl.httpx.request", side_effect=request),
            patch("printer.cli.configure_logging", lambda **_: None),
        ):
            return await asyncio.to_thread(
                CliRunner().invoke, cli_app, ["ctl", *argv], input=answer
            )


@pytest.fixture
def cli_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests that invoke the CLI app: setup()'s codex step (which prompts and runs
    the real codex CLI) and its `playwright install chrome` download are skipped,
    configure_logging, which caches loggers for the rest of the run, is a no-op, and
    `start` binds nothing, so a server on this machine's port 8080 can't fail it."""
    monkeypatch.setattr("printer.cli_setup._setup_codex_auth", lambda **_: False)
    monkeypatch.setattr("printer.cli._exit_unless_bindable", lambda *_: None)
    monkeypatch.setattr("printer.cli.configure_logging", lambda **_: None)
    monkeypatch.setattr("printer.cli_setup._setup_playwright", lambda: None)


@dataclass(frozen=True)
class SeededDemo:
    """A seeded demo directory and the moment its story ends."""

    files: DemoFiles
    now: datetime


# Where the shared demo's story ends: noon on a Wednesday in New York, the market open
# and each active watcher past its first check, so every kind of page has a record.
# Fixed, because the story is laid out from it: every run seeds the same rows.
DEMO_NOW = datetime(2026, 12, 16, 17, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def seeded_demo(tmp_path_factory: pytest.TempPathFactory) -> SeededDemo:
    """One demo for the whole run, xdist workers included: seeding writes weeks of
    history. Tests only read it."""
    from filelock import FileLock

    from printer.demo.server import DemoFiles

    # Under xdist each worker's basetemp sits in the run's own directory.
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    files = DemoFiles(shared / "demo")
    with FileLock(shared / "demo.lock"):
        if not files.db.exists():
            asyncio.run(files.prepare(DEMO_NOW))
    return SeededDemo(files, DEMO_NOW)


def read_rows(db: Path, sql: str) -> list[sqlite3.Row]:
    """*sql*'s rows from the database at *db*, opened read-only."""
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


@asynccontextmanager
async def demo_app(files: DemoFiles) -> AsyncGenerator[FastAPI]:
    """The demo's app over *files*, its lifespan open."""
    from printer.demo.server import create_demo_app

    app = create_demo_app(files, port=18080)
    async with app.router.lifespan_context(app):
        yield app
