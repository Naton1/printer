"""`printer setup` — interactive configuration wizard."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import secrets
import shutil
import string
import subprocess
import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import typer
from pydantic import SecretStr, ValidationError
from pydantic_settings import SettingsError
from rich.console import Console

from printer.config import Settings
from printer.support.codex_auth import last_refresh, refreshed_in_the_future
from printer.support.credentials import LABEL_VAR, TOKEN_PREFIX, TOKEN_VAR
from printer.support.paths import (
    ENV_FILE,
    PRINTER_DIR,
    atomic_write_bytes,
    codex_auth_path,
)
from printer.support.types import AgentHarnessType, TradingMode
from printer.support.utils import format_validation_error

if TYPE_CHECKING:
    from printer.brokers import BrokerSpec
    from printer.brokers.names import BrokerName

_ENV_EXAMPLE = Path(".env.example")
_CODEX_AUTH_ENV = "PRINTER_CODEX_CLI_AUTH"
_CODEX_HOME_ENV = "CODEX_HOME"
# An Anthropic API key shares the subscription token's sk-ant- start.
_API_KEY_PREFIX = "sk-ant-api"

console = Console()


def set_env_key(env_file: Path | str, var: str, value: str, *, quote_mode: str = "never") -> None:
    """``dotenv.set_key``, unquoted unless *quote_mode* says otherwise, leaving the file
    readable by its owner alone: it holds secrets."""
    from dotenv import set_key

    set_key(env_file, var, value, quote_mode=quote_mode)
    # set_key keeps the file's mode: a .env copied by hand is readable by others.
    os.chmod(env_file, 0o600)


def load_settings_or_exit(hint: str) -> Settings:
    """Load ``Settings``, or print why they failed to load (each failing field and
    its reason), then *hint*, and exit 1."""
    try:
        return Settings()
    except (ValidationError, SettingsError) as e:
        # SettingsError wraps a value that doesn't decode, such as a list that isn't JSON.
        cause = f": {e.__cause__}" if e.__cause__ else ""
        console.print(f"[red]Configuration error:[/red] {format_validation_error(e)}{cause}")
        console.print(f"\n{hint}")
        raise typer.Exit(1) from e


class BrokerCheck(NamedTuple):
    """How one read-only account call went."""

    summary: tuple[Decimal, Decimal, Decimal] | None
    """``(equity, buying_power, cash)``, when the call worked."""
    error: str | None
    keys_load: bool = True
    """False when no broker could be built from the keys, such as a private key that
    doesn't parse: a local error no broker answer changes."""
    refused: bool = False
    """True when the broker answered and refused the keys themselves, not an outage."""


class ModeAccount(NamedTuple):
    """A broker's account for one trading mode."""

    name: str
    """What the broker calls it."""
    keys_from: str
    """Where its keys are made."""


def mode_account(broker: BrokerName, mode: TradingMode) -> ModeAccount:
    """*broker*'s account for *mode*."""
    # Here, not at the top: importing the registry loads every adapter, which `printer
    # --help` and ctl don't need.
    from printer.brokers.names import BrokerName

    match broker:
        case BrokerName.ALPACA:
            return ModeAccount(str(mode), f"app.alpaca.markets, under your {mode} account")
        case BrokerName.KALSHI:
            if mode is TradingMode.PAPER:
                return ModeAccount("demo", "demo.kalshi.co, a separate account from kalshi.com")
            return ModeAccount("production", "kalshi.com")
        case _:
            msg = f"No account names for broker {broker}"
            raise ValueError(msg)


def refused_keys_hint(broker: BrokerName, mode: TradingMode) -> str:
    """The usual reason *broker* refuses keys: they belong to the other mode's account."""
    other_mode = TradingMode.LIVE if mode is TradingMode.PAPER else TradingMode.PAPER
    this, other = mode_account(broker, mode).name, mode_account(broker, other_mode).name
    name = broker.value.capitalize()
    return (
        f"{name} refused these keys. TRADING_MODE is {mode}, so they must be your {name} "
        f"{this} account's keys: {other} keys are a different pair, which the {this} "
        "endpoint refuses."
    )


def missing_keys_note(settings: Settings) -> str | None:
    """Which markets wait for which broker's keys. None once a broker that uses keys has
    them."""
    from printer.brokers import BROKERS

    if any(spec.creds_ok(settings) and not spec.simulated(settings) for spec in BROKERS.values()):
        return None
    return " ".join(
        f"No {spec.name.value.capitalize()} keys in .env: strategies on its markets "
        f"({', '.join(sorted(spec.markets))}) need them."
        for spec in BROKERS.values()
        if not spec.creds_ok(settings)
    )


def account_summary(summary: tuple[Decimal, Decimal, Decimal]) -> str:
    """A broker's ``(equity, buying_power, cash)`` as one line."""
    equity, buying_power, cash = summary
    return f"Equity: ${equity:,.2f}, Buying Power: ${buying_power:,.2f}, Cash: ${cash:,.2f}"


async def check_broker(spec: BrokerSpec, settings: Settings, *, timeout: float) -> BrokerCheck:
    """Make one read-only account call to *spec*'s broker with *settings*' keys.

    A failure says why: the keys don't load, no answer within *timeout* seconds, the
    broker's error (with the likely cause when it refused the keys themselves), or a
    malformed answer.
    """
    try:
        broker = spec.build(settings, None)
    except Exception as exc:
        return BrokerCheck(None, str(exc), keys_load=False)
    try:
        async with asyncio.timeout(timeout):
            return BrokerCheck(await broker.get_account_summary(), None)
    except TimeoutError:  # ahead of error_types, which includes TimeoutError
        return BrokerCheck(None, f"no answer within {timeout:g}s")
    except broker.error_types as exc:
        error = broker.format_error(exc).rstrip()
        if broker.refuses_credentials(exc):
            error += f"\n{refused_keys_hint(spec.name, settings.trading_mode)}"
            return BrokerCheck(None, error, refused=True)
        return BrokerCheck(None, error)
    except Exception as exc:  # informational: a malformed answer must not stop boot
        return BrokerCheck(None, f"{type(exc).__name__}: {exc}")
    finally:
        await broker.close()


# Keys whose value is a file's contents, several lines long: setup asks for the file.
_KEY_FILES = {"KALSHI_PRIVATE_KEY": "the private key file Kalshi gave you with the key ID"}
_KEY_CHECK_TIMEOUT_SECONDS = 10.0


def _setup_broker_keys() -> None:
    """Offer each broker's keys for the trading mode .env is in, and check them with
    the boot's read-only account call. Never writes TRADING_MODE."""
    from printer.brokers import BROKERS

    try:
        settings = Settings(_env_file=ENV_FILE)
    except ValidationError, SettingsError:
        return  # the summary names the setting that fails to load

    def status_of(spec: BrokerSpec) -> str:
        if spec.simulated(settings):
            return "simulated"
        return "set" if spec.creds_ok(settings) else "not set"

    status = ", ".join(
        f"{spec.name.value.capitalize()} {status_of(spec)}" for spec in BROKERS.values()
    )
    if typer.confirm(
        f"Set up broker keys for {settings.trading_mode} trading? ({status})", default=False
    ):
        for spec in BROKERS.values():
            console.print()
            _setup_broker(spec, settings)


def _setup_broker(spec: BrokerSpec, settings: Settings) -> None:
    """Keep, check or replace *spec*'s keys when set, else offer to add them; write
    entered keys to .env once they work, or when told to save them anyway. A simulated
    venue takes none."""
    if spec.simulated(settings):
        console.print(
            "Kalshi paper trading is simulated on the live order book and needs no account. "
            "To trade Kalshi's demo exchange with demo keys instead, set "
            "KALSHI_PAPER_VENUE=demo in .env and run setup again."
        )
        return
    name = spec.name.value.capitalize()
    account = mode_account(spec.name, settings.trading_mode)
    keys = f"{name} {account.name} keys"
    real_money = "" if settings.is_paper else " (these trade real money)"
    if spec.creds_ok(settings):
        # The same variables hold either mode's keys: these may be the other mode's.
        lead = (
            f"{name} keys are set; {settings.trading_mode} trading needs your {account.name} "
            f"account's{real_money}. "
        )
        while True:
            match _choose(("Keep", "Check", "Replace"), lead):
                case "Keep":
                    return
                case "Check":
                    _check_keys(spec, settings, keys)
                case "Replace":
                    break
                case choice:
                    raise ValueError(choice)
    elif not typer.confirm(f"Add {keys}{real_money}?", default=False):
        return
    console.print(f"[dim]{keys} are made at {account.keys_from}.[/dim]")
    while True:
        entered = {var: _prompt_key(var) for var in spec.env_keys}
        # Each variable's field is its name in lower case, as Settings reads .env.
        candidate = settings.model_copy(update={v.lower(): key for v, key in entered.items()})
        check = _check_keys(spec, candidate, keys)
        if check.summary is not None:
            break
        # Saved, keys that don't load would stop every boot, so they never are.
        options = ("Re-enter", "Save anyway", "Skip") if check.keys_load else ("Re-enter", "Skip")
        match _choose(options):
            case "Re-enter":
                continue
            case "Save anyway":
                break
            case "Skip":
                return
            case choice:
                raise ValueError(choice)
    for var, key in entered.items():
        set_env_key(ENV_FILE, var, key.get_secret_value(), quote_mode="always")
    console.print(f"[green]✓[/green] {keys} written to .env")


def _choose(options: tuple[str, ...], lead: str = "") -> str:
    """The option picked by its number from *options*, shown after *lead*; the first
    by default."""
    menu = "  ".join(f"[{n}] {option}" for n, option in enumerate(options, 1))
    numbers = [str(n) for n in range(1, len(options) + 1)]
    return options[int(_one_of(f"{lead}{menu}", numbers, default="1")) - 1]


def _one_of(text: str, answers: Sequence[str], *, default: str) -> str:
    """The answer to *text*, asked again, after naming *answers*, until it is one."""
    while True:
        answer: str = typer.prompt(text, default=default)
        if answer in answers:
            return answer
        console.print(f"Enter one of: {', '.join(answers)}.")


def _prompt_key(name: str) -> SecretStr:
    """The value of .env variable *name*, read hidden, or from a file for a key that
    spans several lines. Asks again for one holding ``${``, which .env would expand."""
    what = _KEY_FILES.get(name)
    while True:
        if what is None:
            key = SecretStr(typer.prompt(name, hide_input=True).strip())
        else:
            path = Path(typer.prompt(f"{name}: path to {what}").strip()).expanduser()
            try:
                key = SecretStr(path.read_text(encoding="utf-8").strip())
            except OSError, UnicodeDecodeError:
                console.print(f"[red]Can't read a key from {path}.[/red]")
                continue
        # python-dotenv expands it in any value, quoted or not, and has no escape.
        if "${" not in key.get_secret_value():
            return key
        console.print(
            f"[red]{name} can't be kept in .env: .env reads the ${{ in it as a variable.[/red]"
        )


def _check_keys(spec: BrokerSpec, settings: Settings, keys: str) -> BrokerCheck:
    """Check *settings*' keys for *spec*, say how it went, and return the check."""
    check = asyncio.run(check_broker(spec, settings, timeout=_KEY_CHECK_TIMEOUT_SECONDS))
    if check.summary is not None:
        console.print(f"[green]✓[/green] {keys} work — {account_summary(check.summary)}")
    elif not check.keys_load:
        console.print(f"[red]✗[/red] {keys} don't load: {check.error}", soft_wrap=True)
    else:
        name = spec.name.value.capitalize()
        console.print(f"[yellow]✗[/yellow] {name} connection failed: {check.error}", soft_wrap=True)
    return check


def bootstrap_codex_auth() -> None:
    """Materialize codex CLI auth.json from PRINTER_CODEX_CLI_AUTH env var.

    Mirrors the Claude single-env-var contract: one var in .env is enough
    for the codex harness to authenticate. No-op when the env var is absent.

    Refuses to clobber a newer on-disk auth.json — the env blob is a snapshot
    from `printer setup` time and is often weeks stale; overwriting it
    resurrects consumed refresh_tokens (refresh_token_reused 401s).
    """
    encoded = os.environ.get(_CODEX_AUTH_ENV)
    if not encoded:
        return
    codex_home = PRINTER_DIR / "codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    auth_path = codex_home / "auth.json"
    os.environ[_CODEX_HOME_ENV] = str(codex_home)
    decoded = base64.b64decode(encoded)
    if auth_path.exists() and _env_blob_is_stale(decoded, auth_path):
        return
    atomic_write_bytes(auth_path, decoded)


def _env_blob_is_stale(env_blob: bytes, on_disk_path: Path) -> bool:
    """True if the env-var auth blob is older (or same age) than the on-disk file. A
    file refreshed in the future can't be, so a fresh sign-in always replaces it."""
    try:
        disk_data = json.loads(on_disk_path.read_text())
    except OSError, json.JSONDecodeError:
        return False  # on-disk corrupt → let bootstrap overwrite for recovery
    try:
        env_data = json.loads(env_blob)
    except json.JSONDecodeError:
        return True  # env blob unreadable → don't overwrite valid disk data
    if not isinstance(env_data, dict) or not isinstance(disk_data, dict):
        return True
    env_last, disk_last = last_refresh(env_data), last_refresh(disk_data)
    if disk_last is not None and refreshed_in_the_future(disk_last):
        return False
    if env_last is None or disk_last is None:
        return True
    return env_last <= disk_last


def _setup_codex_auth(*, has_codex_env: bool) -> bool:
    """Run `codex login`, then copy auth.json into .env, or replace or remove a copy
    already there, as the user says.

    Returns True if .env was modified (caller should reload).
    """
    from dotenv import unset_key

    codex_cli = shutil.which("codex")
    if codex_cli is None:
        console.print(
            "[dim]codex CLI not on PATH — install with "
            "[bold]npm install -g @openai/codex[/bold] "
            "if you want to use the codex harness.[/dim]"
        )
        return False

    auth_file = codex_auth_path()
    if auth_file.exists():
        console.print(f"[green]✓[/green] Codex CLI auth found at {auth_file}")
        run_login = typer.confirm("Re-run codex login to refresh?", default=False)
    else:
        run_login = typer.confirm("Run codex login to sign in the codex harness?", default=False)
    if run_login:
        console.print(
            "Opening browser for Codex authentication...\n"
            "[dim]Complete the sign-in flow in your browser.[/dim]"
        )
        try:
            login_result = subprocess.run([codex_cli, "login"], timeout=300, check=False)
            if login_result.returncode != 0:
                console.print("[yellow]Codex login skipped or failed[/yellow]")
        except subprocess.TimeoutExpired:
            console.print("[yellow]Codex login timed out[/yellow]")
        except OSError as e:
            console.print(f"[red]Failed to run codex login:[/red] {e}")

    # Re-resolve: codex login may have just created the file.
    auth_file = codex_auth_path()
    if not auth_file.exists():
        if has_codex_env:
            console.print(f"[dim]No {auth_file} on this host — keeping existing .env value[/dim]")
        elif run_login:
            console.print(f"[dim]No {auth_file} written — skipping .env mirror[/dim]")
        return False

    # Codex rotates the refresh token: of two copies, whichever refreshes second is
    # signed out.
    # From source .env never reaches the process environment, so only a container
    # (whose entrypoint hands .env over) uses the copy.
    if has_codex_env:
        console.print(
            f"[dim].env already holds a copy of a Codex sign-in. Printer in a container, here "
            f"or on a server, uses that copy; run from source, Printer reads {auth_file}. A "
            f"container on this machine beside the Codex CLI makes two copies of one "
            f"sign-in, which can sign each other out.[/dim]"
        )
        choice = _one_of(
            "Keep the copy in .env, replace it with the current sign-in, or remove it?",
            ("keep", "replace", "remove"),
            default="keep",
        )
    else:
        console.print(
            f"[dim]Printer in a container, here or on a server, needs this sign-in copied "
            f"into .env; run from source, Printer reads {auth_file}. A container on this "
            f"machine beside the Codex CLI makes two copies of one sign-in, which can sign "
            f"each other out.[/dim]"
        )
        copy = typer.confirm("Copy this Codex sign-in into .env?", default=False)
        choice = "replace" if copy else "keep"
    match choice:
        case "keep":
            return False
        case "replace":
            encoded = base64.b64encode(auth_file.read_bytes()).decode("ascii")
            set_env_key(ENV_FILE, _CODEX_AUTH_ENV, encoded)
            console.print("[green]✓[/green] Codex CLI auth mirrored to .env")
        case "remove":
            unset_key(ENV_FILE, _CODEX_AUTH_ENV)
            console.print("[green]✓[/green] Removed the Codex copy from .env")
        case _:
            raise ValueError(f"Unknown choice: {choice}")
    return True


def _setup_env_file() -> None:
    """Create .env from .env.example if missing."""
    if not ENV_FILE.exists():
        if not _ENV_EXAMPLE.exists():
            console.print(
                "[red]Error:[/red] .env.example not found. "
                "Are you in the printer project directory?"
            )
            raise typer.Exit(1)
        atomic_write_bytes(ENV_FILE, _ENV_EXAMPLE.read_bytes())
        console.print("[green]✓[/green] Created .env from .env.example")
    else:
        console.print("[dim].env already exists[/dim]")


def _setup_password(env: Mapping[str, str | None]) -> None:
    """Prompt for and persist a hashed dashboard password, and an API token beside it."""
    has_existing_password = bool(env.get("PRINTER_PASSWORD"))
    if has_existing_password:
        set_password = typer.confirm(
            "Password is already configured. Change it?",
            default=False,
        )
    else:
        set_password = typer.confirm(
            "Set a dashboard password? (required off localhost, including in Docker)",
            default=False,
        )

    if set_password:
        from printer.dashboard.auth import hash_password

        hashed = hash_password(_choose_password())
        set_env_key(ENV_FILE, "PRINTER_PASSWORD", hashed)
        console.print("[green]✓[/green] Password written to .env")
    elif has_existing_password:
        console.print("[dim]Keeping existing password[/dim]")

    if env.get("PRINTER_API_TOKEN") or not (set_password or has_existing_password):
        return
    if set_password or typer.confirm(
        "Add an API token for printer ctl and scripts in place of the password hash?",
        default=False,
    ):
        set_env_key(ENV_FILE, "PRINTER_API_TOKEN", secrets.token_urlsafe(32))
        console.print(
            "[green]✓[/green] API token written to .env. Copy its PRINTER_API_TOKEN line into "
            "the env file of any other machine whose printer ctl talks to this server."
        )


# The limiter allows ~2^21 guesses a year; 15 typed characters rate ~28 bits (NIST 800-63-2).
_MIN_PASSWORD_LENGTH = 15
_GENERATED_ALPHABET = string.ascii_letters + string.digits
_GENERATED_LENGTH = 22  # 131 bits


def _choose_password() -> str:
    """A password typed twice, or on Enter a generated one, printed this once."""
    import getpass

    while True:
        password = getpass.getpass("Password (Enter to generate one): ")
        if not password:
            password = "".join(
                secrets.choice(_GENERATED_ALPHABET) for _ in range(_GENERATED_LENGTH)
            )
            console.print(
                f"Your dashboard password:\n\n  [bold]{password}[/bold]\n\n"
                "Save it now: it won't be shown again. printer ctl on this machine reads "
                "its credential from .env and doesn't need it.",
                highlight=False,
            )
            return password
        if len(password) >= _MIN_PASSWORD_LENGTH:
            break
        if not _a_person_types_the_password():
            # Piped input would answer the retry with the same line, for ever.
            console.print(
                f"[red]Too short:[/red] a dashboard password needs at least "
                f"{_MIN_PASSWORD_LENGTH} characters. Pressing Enter at its prompt generates one.",
                soft_wrap=True,
            )
            raise typer.Exit(1)
        console.print(
            f"[red]Too short:[/red] use at least {_MIN_PASSWORD_LENGTH} characters. An agent "
            "in the container can reach the login and try passwords."
        )
    if getpass.getpass("Confirm:  ") != password:
        console.print("[red]Error:[/red] Passwords do not match.")
        raise typer.Exit(1)
    return password


def prompt_claude_token() -> str | None:
    """A Claude subscription token the person makes with Claude Code's ``claude
    setup-token`` and pastes, read unechoed; None when they enter none."""
    console.print(
        "[dim]Run Claude Code's [bold]claude setup-token[/bold] in another terminal and sign "
        "in there. Paste the token it prints here, then press Enter on an empty line. Nothing "
        "shows as you paste or press Enter. Enter alone skips.[/dim]"
    )
    while token := _read_unechoed(TOKEN_VAR):
        if token.count(TOKEN_PREFIX) > 1:
            console.print("[red]That looks like the token pasted twice: paste it once.[/red]")
        elif token.startswith(_API_KEY_PREFIX):
            console.print(
                "[red]That is an Anthropic API key, not a subscription token: set it as "
                "ANTHROPIC_API_KEY in .env.[/red]"
            )
        elif token.startswith(TOKEN_PREFIX):
            return token
        else:
            console.print(
                f"[red]That isn't a Claude subscription token: one starts with {TOKEN_PREFIX}[/red]"
            )
    console.print("[dim]No token entered: skipped[/dim]")
    return None


def _read_unechoed(prompt: str) -> str:
    """The lines entered after *prompt* up to an empty one, read with the terminal's echo
    off, whitespace dropped and joined: a value the terminal broke over lines comes back
    whole."""
    import termios

    at_terminal = sys.stdin.isatty()
    if at_terminal:
        saved = termios.tcgetattr(sys.stdin)
        quiet = termios.tcgetattr(sys.stdin)
        quiet[3] &= ~termios.ECHO  # lflag
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, quiet)
    parts: list[str] = []
    try:
        typer.echo(f"{prompt}: ", nl=False)
        while part := "".join(sys.stdin.readline().split()):
            parts.append(part)
    finally:
        # DRAIN, not getpass's FLUSH, which drops what's typed and not yet read.
        if at_terminal:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)
    typer.echo()
    return "".join(parts)


def prompt_label(current: str) -> str | None:
    """A readable name for a Claude account, asked with *current* as the default; None
    when the answer leaves it as it was."""
    label = typer.prompt(
        "  Label for this account (its email works well; Enter to skip)",
        default=current,
        show_default=bool(current),
    ).strip()
    return label if label and label != current else None


def _setup_claude_auth(env: Mapping[str, str | None]) -> bool:
    """Take a pasted Claude subscription token for the claude_agent_sdk harness, and a
    new token's ``CLAUDE_CODE_OAUTH_LABEL``: a readable name (its email works well)
    that credential log events, alerts and the dashboard show for the account.
    Returns True if .env was updated."""
    existing = env.get(TOKEN_VAR)
    if existing and existing.startswith(TOKEN_PREFIX):
        console.print("[green]✓[/green] Claude subscription token configured")
        replace = typer.confirm("Replace the Claude subscription token?", default=False)
        if not replace:
            console.print("[dim]Keeping the Claude subscription token[/dim]")
    else:
        console.print(
            "[dim]Claude runs (the claude_agent_sdk harness) sign in with an Anthropic API "
            "key, set as ANTHROPIC_API_KEY in .env and billed per use, or with a Claude "
            "subscription token, which counts toward your plan's limits. Run from source "
            "with neither, they use this machine's own Claude Code login.[/dim]"
        )
        # Read as Settings reads it: the environment over .env.
        api_key = os.environ.get("ANTHROPIC_API_KEY", env.get("ANTHROPIC_API_KEY"))
        if (api_key or "").strip():
            console.print(
                "ANTHROPIC_API_KEY is set, so Claude runs use the key until you remove it."
            )
        replace = typer.confirm("Add a Claude subscription token?", default=False)

    if not replace or not (token := prompt_claude_token()):
        return False
    set_env_key(ENV_FILE, TOKEN_VAR, token)
    console.print("[green]✓[/green] Claude subscription token written to .env")
    if label := prompt_label((env.get(LABEL_VAR) or "").strip()):
        set_env_key(ENV_FILE, LABEL_VAR, label)
        console.print(f"[green]✓[/green] Claude account labeled — {label}")
    return True


def _setup_playwright() -> None:
    """Offer to install Google Chrome, the browser web fetching falls back to for pages
    that need one. Its installer runs on this terminal, which may ask for sudo."""
    manual = "uv run playwright install chrome"
    if not typer.confirm(
        "Install Google Chrome for web fetching? It installs system-wide and may ask "
        "for your sudo password (Printer in a container brings its own)",
        default=False,
    ):
        console.print(f"[dim]Skipped — run [bold]{manual}[/bold] to install it later[/dim]")
        return
    result = subprocess.run([sys.executable, "-m", "playwright", "install", "chrome"])
    if result.returncode == 0:
        console.print("[green]✓[/green] Google Chrome ready")
    else:
        console.print(
            f"[yellow]Chrome install failed[/yellow] (see above) — run [bold]{manual}[/bold] "
            "to retry"
        )


def _print_setup_summary(env: Mapping[str, str | None], settings: Settings) -> None:
    """Render the post-setup configuration table and next-step panel."""
    from rich.panel import Panel
    from rich.table import Table

    from printer.brokers import BROKERS

    table = Table(title="Configuration", show_header=True, header_style="bold")
    table.add_column("Setting", style="cyan")
    table.add_column("Status")

    has_any_broker = False
    for spec in BROKERS.values():
        label = f"{spec.name.value.capitalize()} API"
        if spec.simulated(settings):
            table.add_row(label, "[green]Simulated[/green] on the live order book, no keys needed")
            has_any_broker = True
        elif spec.creds_ok(settings):
            table.add_row(label, "[green]Configured[/green]")
            has_any_broker = True
        else:
            table.add_row(label, "[dim]Not configured[/dim]")

    if env.get("PRINTER_PASSWORD"):
        table.add_row("Password", "[green]Configured[/green]")
        if env.get("PRINTER_API_TOKEN"):
            table.add_row("API token", "[green]Configured[/green]")
        else:
            table.add_row("API token", "[dim]Not set (ctl sends the password hash)[/dim]")
    else:
        table.add_row("Password", "[dim]Not set (optional on localhost)[/dim]")

    if settings.has_anthropic_api_key:
        table.add_row("Claude auth", "[green]Configured[/green] — API key (billed)")
    elif (env.get(TOKEN_VAR) or "").strip().startswith(TOKEN_PREFIX):
        table.add_row("Claude auth", "[green]Configured[/green] — subscription token in .env")
    else:
        table.add_row("Claude auth", "[dim]No key or token in use[/dim]")

    if env.get(_CODEX_AUTH_ENV):
        table.add_row("Codex CLI auth", "[green]Configured[/green] — auth.json in .env")
    elif not codex_auth_path().is_file():
        table.add_row(
            "Codex CLI auth", "[dim]Not signed in (optional, for the codex harness)[/dim]"
        )
    elif shutil.which("codex") is None:
        table.add_row(
            "Codex CLI auth", "[yellow]Signed in, but the codex CLI isn't on PATH[/yellow]"
        )
    else:
        table.add_row(
            "Codex CLI auth", "[green]Signed in[/green] — the Codex CLI's own sign-in (not in .env)"
        )

    from printer.cli_openai import openai_status

    table.add_row("custom_openai", openai_status(settings))

    if not settings.is_paper:
        table.add_row("Trading mode", "[red]LIVE[/red]")
    else:
        table.add_row("Trading mode", "[green]Paper (default)[/green]")

    console.print(table)
    console.print()

    harnesses = _harnesses_ready(settings)
    if not has_any_broker:
        console.print(
            Panel(
                "Add your broker keys to enable trading: run [bold]uv run printer setup[/bold] "
                "again, or edit [bold].env[/bold].\n\n"
                "You can still launch the dashboard with [bold]uv run printer start[/bold] "
                f"to explore the UI.\n\n{harnesses}",
                title="Next step",
                border_style="yellow",
            )
        )
    else:
        note = missing_keys_note(settings)
        keys = (
            f"{note} Run [bold]uv run printer setup[/bold] again to add them.\n\n" if note else ""
        )
        console.print(
            Panel(
                "Run [bold]uv run printer start[/bold] to launch the dashboard.\n\n"
                f"{keys}{harnesses}",
                title="Ready",
                border_style="green",
            )
        )


def _harnesses_ready(settings: Settings) -> str:
    """Which harnesses have a sign-in, as Printer started from source here sees them:
    Claude Code's own login as its CLI reports it now, and "may be" only when the CLI
    gives no answer. Claude is left out while ``CLAUDE_CLI_PATH`` names no file: no
    Claude run can start then."""
    from rich.markup import escape

    from printer.core.readiness import SIGN_IN_LABELS, model_sign_ins, sign_ins
    from printer.harnesses.base import load_harness_credentials
    from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin, resolve_cli
    from printer.harnesses.custom.openai_auth import load_openai_auth

    # The CLI lookup's info lines aren't setup's output.
    logging.getLogger().setLevel(logging.WARNING)
    credentials, openai_auth = load_harness_credentials(settings), load_openai_auth(settings)
    try:
        resolve_cli()
    except FileNotFoundError as exc:
        found = sign_ins(settings, credentials, openai_auth, claude_code_login=None)
        found.pop(AgentHarnessType.CLAUDE_AGENT_SDK, None)
        cli_note = (
            f"\n[yellow]{escape(str(exc))}[/yellow]: fix or unset it for Claude runs to start."
        )
    else:
        found = asyncio.run(
            model_sign_ins(settings, credentials, openai_auth, ClaudeCodeLogin(), fresh=True)
        )
        cli_note = ""
    if not found:
        return (
            "No harness has a model sign-in yet: run [bold]uv run printer setup[/bold] again "
            f"to add one.{cli_note}"
        )
    ranked = [h for h in SIGN_IN_LABELS if h in found]
    lines = "\n".join(f"  {SIGN_IN_LABELS[h]} ({h.value}): {found[h].detail}" for h in ranked)
    return f"Harnesses ready to run from source on this machine:\n{lines}{cli_note}"


def setup() -> None:
    """Set up printer configuration interactively.

    Creates .env from .env.example, optionally sets a dashboard password,
    offers broker keys for the trading mode and checks them, offers the ChatGPT and
    Codex sign-ins, takes a Claude subscription token, offers to install Chrome for web
    fetching, and shows a summary of what's configured.
    """
    try:
        _run_setup()
    except (typer.Abort, EOFError) as e:
        # At end of input typer's prompts raise Abort over the EOFError, getpass the
        # EOFError itself. Ctrl+C, and anything at a terminal, aborts as before.
        at_end = isinstance(e, EOFError) or isinstance(e.__context__, EOFError)
        if not at_end or _at_a_terminal():
            raise
        console.print(
            "[bold]printer setup[/bold] needs a terminal. Without one, fill in .env as "
            ".env.example describes, then have a person run [bold]uv run printer setup[/bold] "
            "for the model sign-ins.",
            soft_wrap=True,
        )
        raise typer.Exit(1) from None


def _at_a_terminal() -> bool:
    """Whether setup's input comes from a terminal, where a person answers it."""
    return sys.stdin.isatty()


def _a_person_types_the_password() -> bool:
    """Whether getpass reads a terminal: stdin's, or the one it opens itself."""
    if sys.stdin.isatty():
        return True
    try:
        os.close(os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY))
    except OSError:
        return False
    return True


def _run_setup() -> None:
    from dotenv import dotenv_values

    console.print()
    console.print("[bold]printer setup[/bold]")
    console.print()

    _setup_env_file()
    env = dotenv_values(ENV_FILE)

    console.print()
    _setup_password(env)

    console.print()
    _setup_broker_keys()
    env = dotenv_values(ENV_FILE)

    console.print()
    console.print(
        "[dim]Strategies that run a model need one sign-in: ChatGPT or an OpenAI API key "
        "(custom_openai), Claude (claude_agent_sdk) or the Codex CLI (codex). Set up any "
        "of them, or none for now.[/dim]"
    )
    if typer.confirm(
        "Set up the custom_openai harness (Sign in with ChatGPT, or an API key)?",
        default=True,
    ):
        from printer.cli_openai import setup_menu

        setup_menu(str(ENV_FILE))
        env = dotenv_values(ENV_FILE)

    console.print()
    if _setup_claude_auth(env):
        env = dotenv_values(ENV_FILE)

    console.print()
    if _setup_codex_auth(has_codex_env=bool(env.get(_CODEX_AUTH_ENV))):
        env = dotenv_values(ENV_FILE)

    console.print()
    _setup_playwright()

    env = dotenv_values(ENV_FILE)
    console.print()
    settings = load_settings_or_exit(
        "Fix it in [bold].env[/bold], then run [bold]uv run printer start[/bold]."
    )
    _print_setup_summary(env, settings)
