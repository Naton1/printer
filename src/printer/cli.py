"""CLI entry point — Typer app with trading commands."""

from __future__ import annotations

import asyncio
import errno
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import structlog
import typer
from rich.console import Console

from printer.cli_ctl import ctl_app
from printer.cli_demo import demo
from printer.cli_openai import openai_auth_app
from printer.cli_setup import (
    BrokerCheck,
    account_summary,
    bootstrap_codex_auth,
    check_broker,
    load_settings_or_exit,
    missing_keys_note,
    setup,
)
from printer.config import Settings
from printer.harnesses.base import load_harness_credentials
from printer.support.credentials import HarnessCredentials
from printer.support.hardening import harden_process, seal_secret_env
from printer.support.logging import configure_logging
from printer.support.paths import ENV_FILE, make_state_dir
from printer.support.proc_memory import open_clear_refs
from printer.support.sandbox import prepare_server
from printer.support.types import KalshiVenue, TradingMode

if TYPE_CHECKING:
    from collections.abc import Mapping

    from printer.brokers.names import BrokerName

logger = structlog.get_logger()

app = typer.Typer(
    name="printer",
    help="LLM-powered automated trading system",
    no_args_is_help=True,
)


@app.callback()
def _setup() -> None:
    # stdout is the commands' output (ctl's JSON, sign-in-for's record): logs stay off it.
    configure_logging(stderr=True, file=False)
    # Before any command can create it as a parent at the umask's mode.
    make_state_dir()


console = Console()


def start(
    host: Annotated[
        str,
        typer.Option("--host", help="Dashboard bind address"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Dashboard port number"),
    ] = 8080,
) -> None:
    """Start printer with the web dashboard.

    Starts the dashboard at http://127.0.0.1:8080 where you can
    manage strategies from the web UI or via `printer ctl`.
    """
    from filelock import FileLock, Timeout

    from printer.dashboard.auth import LOOPBACK_HOSTS
    from printer.support.paths import LOCK_PATH

    # Before harden_process: a non-dumpable process can't open it by path.
    clear_refs_fd = open_clear_refs()
    in_container = harden_process()
    settings = load_settings_or_exit(
        "Run [bold]printer setup[/bold] to configure, or check your .env file."
    )
    if in_container:
        settings.enable_agent_sandbox()
    _warn_if_env_readable()
    if settings.unrestricted and not settings.agent_sandbox:
        console.print(
            "[yellow]Warning:[/yellow] UNRESTRICTED is on outside the container: agents get a "
            "shell as you, and nothing confines it. Run Printer in Docker to confine them."
        )

    if host not in LOOPBACK_HOSTS:
        # In the container the server binds every interface for its port to be
        # published at all; the publishing decides who reaches it.
        if not settings.agent_sandbox:
            console.print(
                f"[yellow]Warning:[/yellow] Binding to {host} — "
                "dashboard will be network-accessible without TLS."
            )
        if not settings.has_password:
            console.print(
                "[red]Error:[/red] PRINTER_PASSWORD is required "
                "when binding to a non-localhost address."
            )
            console.print("Run [bold]printer setup[/bold] to configure it.")
            raise typer.Exit(1)

    try:
        with FileLock(LOCK_PATH, timeout=0):
            # The server binds only after its whole boot: brokers, migrations, resumes.
            _exit_unless_bindable(host, port)
            # Every loader that reads a secret from the environment runs before the seal.
            bootstrap_codex_auth()
            credentials = load_harness_credentials(settings)
            seal_secret_env()
            refused_keys = _broker_preflight(settings)
            _run_with_dashboard(
                settings,
                host,
                port,
                credentials=credentials,
                clear_refs_fd=clear_refs_fd,
                refused_keys=refused_keys,
            )
    except Timeout:
        console.print("[red]Error:[/red] Another printer instance is already running.")
        console.print("Stop the other instance before starting a new one.")
        raise typer.Exit(1) from None


def _exit_unless_bindable(host: str, port: int) -> None:
    """Exit with one line unless the server can listen on *host*:*port*. Binds the way
    the server will, with its event loop's ``create_server``, then lets the port go."""
    import uvicorn

    async def bind() -> None:
        server = await asyncio.get_running_loop().create_server(
            asyncio.Protocol, host=host, port=port, start_serving=False
        )
        server.close()
        await server.wait_closed()

    # The loop uvicorn.run will pick; the app plays no part in the choice. No log
    # config: by default building one rewires uvicorn's loggers away from Printer's.
    config = uvicorn.Config("printer", host=host, port=port, log_config=None)
    loop_factory = config.get_loop_factory()
    try:
        asyncio.run(bind(), loop_factory=loop_factory)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            reason = (
                f"Port {port} is in use. Start Printer on another with --port N, "
                "then point ctl at it with --url http://127.0.0.1:N."
            )
        else:
            reason = f"Can't listen on {host}:{port}: {exc.strerror or exc}."
        console.print(f"[red]Error:[/red] {reason}", soft_wrap=True)
        raise typer.Exit(1) from None


def _warn_if_env_readable() -> None:
    """Warn when group or others can read ``.env``, which holds the broker keys and
    the dashboard password hash."""
    if not ENV_FILE.exists():
        return
    mode = stat.S_IMODE(ENV_FILE.stat().st_mode)
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        console.print(
            f"[yellow]Warning:[/yellow] other users can read .env (mode {mode:o}), which "
            "holds your broker keys. Run [bold]chmod 600 .env[/bold]."
        )


# Boot waits on this, and broker calls retry over a 30s connect timeout.
_PREFLIGHT_TIMEOUT_SECONDS = 10.0


def _broker_preflight(settings: Settings) -> dict[BrokerName, str]:
    """Check the keys of every configured broker concurrently and print a status line for
    each; returns the brokers that refused theirs, with what the check printed. A
    simulated one has no keys to check, so nothing is asked of it.

    A failure, or no answer within ``_PREFLIGHT_TIMEOUT_SECONDS``, warns and boot
    continues, so an outage can't strand sessions. Keys no broker can be built from
    exit instead: the server builds every configured broker, so its startup would
    fail on them anyway. Drives off the ``BROKERS`` registry so new brokers are
    picked up automatically.
    """
    from printer.brokers import BROKERS

    configured = [spec for spec in BROKERS.values() if spec.creds_ok(settings)]
    if not configured:
        console.print(
            "[dim]No broker credentials configured — "
            "add credentials to .env, then start strategies from the web UI[/dim]"
        )
        return {}

    keyed = [spec for spec in configured if not spec.simulated(settings)]

    async def _check_all() -> list[BrokerCheck]:
        return await asyncio.gather(
            *(check_broker(spec, settings, timeout=_PREFLIGHT_TIMEOUT_SECONDS) for spec in keyed)
        )

    mode_label = "PAPER" if settings.is_paper else "LIVE"
    unloadable = False
    refused: dict[BrokerName, str] = {}
    for spec, check in zip(keyed, asyncio.run(_check_all()), strict=True):
        label = spec.name.value.capitalize()
        if check.summary is not None:
            console.print(
                f"[bold]{label} connected[/bold] ({mode_label}) — {account_summary(check.summary)}"
            )
        elif not check.keys_load:
            unloadable = True
            console.print(
                f"[red]Error:[/red] {label} keys don't load: {check.error}", soft_wrap=True
            )
        else:
            if check.refused and check.error is not None:
                refused[spec.name] = check.error
            console.print(
                f"[yellow]Warning:[/yellow] {label} connection failed: {check.error}",
                soft_wrap=True,
            )
            console.print(
                f"[dim]Strategies requiring {label} will fail until this is resolved.[/dim]"
            )
    if unloadable:
        console.print("Fix them in .env, or run [bold]printer setup[/bold], which checks them.")
        raise typer.Exit(1)
    if settings.kalshi_venue is KalshiVenue.SIMULATED:
        console.print(
            f"[bold]Kalshi simulated[/bold] ({mode_label}) — live order book, simulated "
            "fills, no account needed",
            soft_wrap=True,
        )
        if settings.has_kalshi:
            console.print(
                "[dim]Your Kalshi keys are unused here. To trade Kalshi's demo exchange "
                "with demo keys instead, set KALSHI_PAPER_VENUE=demo in .env.[/dim]"
            )
    if note := missing_keys_note(settings):
        console.print(f"[dim]{note}[/dim]")
    return refused


def _claim_trading_mode(settings: Settings, db_path: Path) -> None:
    """Exit unless the database belongs to the configured trading mode, and in paper mode
    to the configured Kalshi venue; one that records no mode yet takes it."""
    from printer.tracking.models import (
        DemoDatabaseError,
        KalshiVenueMismatchError,
        TradingModeMismatchError,
    )
    from printer.tracking.store import TrackingStore

    async def claim() -> None:
        async with await TrackingStore.create(db_path) as store:
            await store.claim_trading_mode(settings.trading_mode)
            if settings.is_paper:
                await store.check_kalshi_venue(settings.kalshi_venue)

    try:
        asyncio.run(claim())
    except DemoDatabaseError:
        logger.error("demo_database_refused", db_path=str(db_path))
        console.print(
            f"[red]Error:[/red] The database {db_path} holds the demo's synthetic sessions "
            "(printer demo), so Printer won't trade on it. Move it aside to start on a fresh one.",
            soft_wrap=True,
        )
        raise typer.Exit(1) from None
    except TradingModeMismatchError as exc:
        recorded, requested = exc.recorded, exc.requested
        logger.error(
            "trading_mode_mismatch",
            recorded=recorded.value,
            requested=requested.value,
            db_path=str(db_path),
        )
        leaving_live = (
            " Before leaving live trading, liquidate its sessions: a fresh database leaves "
            "their real positions and orders open at the live broker with nothing managing them."
            if recorded is TradingMode.LIVE
            else ""
        )
        console.print(
            f"[red]Error:[/red] The database {db_path} belongs to the {recorded} broker "
            f"account, and TRADING_MODE is {requested}, so Printer won't start on it. To keep "
            f"using it, set TRADING_MODE={recorded}.{leaving_live} To start {requested} trading "
            "on a fresh database, see docs/operations.md#going-live.",
            soft_wrap=True,
        )
        raise typer.Exit(1) from None
    except KalshiVenueMismatchError as exc:
        logger.error(
            "kalshi_venue_mismatch",
            recorded=exc.recorded.value,
            requested=settings.kalshi_venue.value,
            db_path=str(db_path),
        )
        if exc.recorded is KalshiVenue.DEMO:
            why = (
                "holds orders from Kalshi's demo exchange, and paper trading on Kalshi is now "
                "simulated on its live order book"
            )
            keep = "To go on as before, set KALSHI_PAPER_VENUE=demo in .env."
            switch = "To trade simulated instead"
        else:
            why = "holds simulated Kalshi orders, and KALSHI_PAPER_VENUE is demo"
            keep = "To keep using it, take KALSHI_PAPER_VENUE=demo out of .env."
            switch = "To trade on the demo exchange instead"
        fresh = (
            "docker compose down -v deletes this one, with its sessions, workspaces, backups "
            "and ChatGPT sign-in"
            if settings.agent_sandbox
            else "move this one, and the files beside it that start with its name, to another "
            "folder. Its sessions stay with it"
        )
        console.print(
            f"[red]Error:[/red] The database {db_path} {why}, so Printer won't start on it. "
            f"{keep} {switch}, start on a fresh database: {fresh}.",
            soft_wrap=True,
        )
        raise typer.Exit(1) from None


def _run_with_dashboard(
    settings: Settings,
    host: str,
    port: int,
    *,
    credentials: HarnessCredentials,
    clear_refs_fd: int | None,
    refused_keys: Mapping[BrokerName, str],
) -> None:
    """Run the web dashboard. The caller holds the instance lock."""
    import uvicorn

    from printer.core.manager import StrategyManager
    from printer.dashboard.web import HTTP_DRAIN_SECONDS, create_app

    manager = StrategyManager(
        settings, credentials=credentials, clear_refs_fd=clear_refs_fd, refused_keys=refused_keys
    )
    web_app = create_app(manager=manager, settings=settings, bind_host=host, bind_port=port)

    from printer.support.paths import DB_PATH

    configure_logging()
    # Before the server's boot sweep, resumes and reconciliation act on the state;
    # here rather than in its lifespan, which can only refuse with a traceback.
    _claim_trading_mode(settings, DB_PATH)
    console.print(f"[bold]Starting dashboard at http://{host}:{port}[/bold]")
    console.print("[dim]Use [bold]printer ctl start <strategy>[/bold] to start strategies[/dim]")
    prepare_server(settings)
    uvicorn.run(
        web_app,
        host=host,
        port=port,
        log_level="info",
        log_config=None,
        # Every access line is an internal /mcp/ or /healthz 200 already
        # covered by tool_call/tool_result — 8% of the log for no signal.
        access_log=False,
        timeout_graceful_shutdown=HTTP_DRAIN_SECONDS,
        # Outlive the MCP clients' 5s idle-connection expiry (httpx2
        # default): at equal 5s the server can close a connection just
        # as a client reuses it, surfacing as a raw ReadError.
        timeout_keep_alive=30,
        # uvicorn trusts X-Forwarded-For from 127.0.0.1, where agents connect:
        # they could set the client address the login limiter keys on.
        proxy_headers=False,
    )


def backup_db_cmd(
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help=(
                "Write one uncompressed copy to this exact path. When omitted, write a "
                "gzipped backup to <db_dir>/backups/printer-<UTC>.db.gz."
            ),
        ),
    ] = None,
) -> None:
    """One-shot SQLite backup of ~/.printer/printer.db.

    Useful before risky manual edits or migrations. The same primitive runs
    inside printer's periodic background loop (see ``printer.support.backup``),
    which owns retention: a manual backup prunes nothing.
    """
    from printer.support.backup import backup_db, run_backup
    from printer.support.paths import DB_PATH

    if out is not None:
        backup_db(DB_PATH, out)
        console.print(f"Backup written to {out}")
        return
    dest = run_backup(DB_PATH, keep_last=None)
    console.print(f"Backup written to {dest}")


# Registration order sets the --help listing order.
app.command()(start)
app.command()(setup)
app.command()(demo)
app.command(name="backup-db")(backup_db_cmd)
app.add_typer(ctl_app)
app.add_typer(openai_auth_app)
