"""Where trials and judge calls run: child processes with a home of their own, no
inherited secrets, and no route off loopback but their model's API."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, ValidationError

from evals.checkouts import Checkout
from evals.sandbox.access import PLAN_TOKEN_ENV
from evals.sandbox.spec import ArmModel, TrialOutput, TrialSpec
from printer.config import OPENAI_API_BASE_URL, CustomOpenAISettings, OpenAIAuthMode, Settings
from printer.harnesses.custom.openai_auth import (
    ChatGPTPlanAuth,
    LoginNeededError,
    TokenUnavailableError,
)
from printer.harnesses.custom.openai_record import AuthFiles, default_auth_files
from printer.support.credentials import LABEL_VAR, credentials_from_env
from printer.support.proc import POSIX, kill_process_tree
from printer.support.types import AgentHarnessType, AgentRole
from printer.support.utils import format_validation_error

SPEC_FILE = "spec.json"
# This checkout, whose ``evals`` a judge call's child imports.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOG_FILE = "trial.log"
_OUTPUT_FILE = "output.json"


def _offline_env(*reachable: str) -> dict[str, str]:
    """Anything leaving loopback, bar *reachable* hosts, goes to a proxy nothing
    listens on, and fails fast."""
    proxy = "http://127.0.0.1:9"
    env = {
        "HTTP_PROXY": proxy,
        "HTTPS_PROXY": proxy,
        "ALL_PROXY": proxy,
        "NO_PROXY": ",".join(("127.0.0.1", "localhost", *reachable)),
    }
    # libcurl reads only the lowercase http_proxy.
    return env | {name.lower(): value for name, value in env.items()}


_INHERITED_ENV = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ")
# Past the role's own timeout plus startup and teardown: only a hung trial meets it.
_TRIAL_DEADLINE_SECONDS = 600.0
# A review's timeout is the rest of its sleep, often hours, far past how long one runs.
_REVIEW_DEADLINE_SECONDS = 7200.0
# Import, MCP start and teardown around a judge call's own timeout.
_STARTUP_ALLOWANCE_SECONDS = 120.0
_LOG_TAIL_CHARS = 2000
# Set, it bills every Claude run in place of the sign-in, as in the product.
_API_KEY_VAR = "ANTHROPIC_API_KEY"
# A child's ChatGPT access token lasts its deadline, refreshed first if need be, up to
# this: no token outlasts a review's, and nearly every review ends within it.
# Under a fresh token's hour, or every child would refresh.
_PLAN_TOKEN_RUNWAY_SECONDS = 2700.0


class ExecutorFailure(BaseModel):
    """A trial that produced no output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # None when the trial was killed or never started.
    returncode: int | None
    detail: str
    # It never started: its access had nothing to give it (a lost sign-in, or a lapsed
    # token the token endpoint won't renew).
    no_access: bool = False


class Executor(Protocol):
    async def run(self, spec: TrialSpec, trial_dir: Path) -> TrialOutput | ExecutorFailure: ...


class ModelAccessError(ValueError):
    """The access a model trial needs is missing; the message says how to get it."""


class ModelAccess(Protocol):
    """How a trial reaches its model."""

    @property
    def label(self) -> str:
        """What a report calls this access."""
        ...

    async def install(self, home: Path, deadline: float) -> tuple[dict[str, str], float]:
        """The env a child with *home* runs with, and how long it may run on it:
        *deadline*, or less when the access lapses first. Raises ``ModelAccessError``
        when there is none to give."""
        ...

    async def aclose(self) -> None:
        """Settle anything in flight once no more trials will start."""
        ...


class NoModel:
    """The no-op harness: nothing to reach."""

    label = "no model"

    async def install(self, home: Path, deadline: float) -> tuple[dict[str, str], float]:
        return {}, deadline

    async def aclose(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class ClaudeAccess:
    """The Claude access of the instance under evaluation, its API key or its sign-in,
    handed over as the variables that configure it, with a route to Anthropic's API and
    nowhere else and a config dir of the trial's own so a local Claude login can't
    stand in."""

    env: tuple[tuple[str, str], ...] = field(repr=False)
    label: str

    async def install(self, home: Path, deadline: float) -> tuple[dict[str, str], float]:
        claude = {"CLAUDE_CONFIG_DIR": str(home / ".claude")}
        return dict(self.env) | _offline_env("api.anthropic.com") | claude, deadline

    async def aclose(self) -> None:
        return None


# Settings a custom_openai child reads beside its auth, as (variable, value) pairs.
type RunSettings = tuple[tuple[str, str], ...]


def _run_settings(cfg: CustomOpenAISettings) -> RunSettings:
    """Those *cfg* sets: the product reads each of them in either auth mode."""
    values = {
        "CUSTOM_OPENAI__CONTEXT_WINDOW": cfg.context_window,
        "CUSTOM_OPENAI__WEB_SEARCH": cfg.web_search,
        "CUSTOM_OPENAI__MODEL": cfg.model,
        "CUSTOM_OPENAI__EFFORT": cfg.effort,
    }
    return tuple((name, str(value)) for name, value in values.items() if value is not None)


def _openai_env(
    key: str, settings: RunSettings, base_url: str = OPENAI_API_BASE_URL
) -> dict[str, str]:
    """The variables a custom_openai child's settings read to sign with *key* and run
    with *settings*, and a route to *base_url*'s host and nowhere else."""
    env = {"CUSTOM_OPENAI__AUTH_MODE": "api_key", "CUSTOM_OPENAI__API_KEY": key}
    env |= dict(settings)
    if base_url != OPENAI_API_BASE_URL:
        env["CUSTOM_OPENAI__BASE_URL"] = base_url
    return env | _offline_env(urlsplit(base_url).hostname or "")


@dataclass(frozen=True, slots=True)
class OpenAIApiKey:
    """An API key, for OpenAI's endpoint or another, handed over as is."""

    key: str = field(repr=False)
    base_url: str = OPENAI_API_BASE_URL
    settings: RunSettings = ()
    label: ClassVar[str] = "OpenAI API key"

    async def install(self, home: Path, deadline: float) -> tuple[dict[str, str], float]:
        return _openai_env(self.key, self.settings, self.base_url), deadline

    async def aclose(self) -> None:
        return None


class OpenAIPlan:
    """This machine's own ChatGPT sign-in, renewed here, in the eval's process. A child
    gets an access token alone, signing as an API key does (the same bearer to the same
    endpoint), refreshed first when it would lapse within the child's deadline, and the
    child ends if it lapses all the same; the refresh token never leaves this process."""

    label = "ChatGPT plan"

    def __init__(self, auth: ChatGPTPlanAuth, settings: RunSettings = ()) -> None:
        self._auth = auth
        self._settings = settings

    @classmethod
    def signed_in(cls, files: AuthFiles, settings: RunSettings = ()) -> OpenAIPlan:
        """The sign-in in *files*, for children run with *settings*; ``ModelAccessError``
        when it isn't usable, without network."""
        # Neither applies: the parent sends no model request.
        auth = ChatGPTPlanAuth(files, web_search=False, user_agent="printer-evals")
        status = auth.status()
        # On an auth nothing has asked for a token yet, unconfigured is never signed in;
        # any other refusal names its own fix.
        if not status.configured:
            msg = "No ChatGPT sign-in. Sign in on this machine: `uv run printer setup` "
            raise ModelAccessError(msg + "(Continue with ChatGPT)")
        if status.state != "available":
            raise ModelAccessError(f"This machine's ChatGPT sign-in can't be used. {status.detail}")
        return cls(auth, settings)

    async def install(self, home: Path, deadline: float) -> tuple[dict[str, str], float]:
        try:
            token, valid_for = await self._auth.token_lasting(
                min(deadline, _PLAN_TOKEN_RUNWAY_SECONDS)
            )
        except LoginNeededError as e:
            raise ModelAccessError(str(e)) from None
        except TokenUnavailableError as e:
            raise ModelAccessError(f"No ChatGPT access token: {e}") from None
        env = _openai_env(token, self._settings) | {PLAN_TOKEN_ENV: "1"}
        return env, min(deadline, valid_for)

    async def aclose(self) -> None:
        await self._auth.aclose()


def _openai_access(repo: Path, files: AuthFiles) -> ModelAccess:
    """As ``CUSTOM_OPENAI__AUTH_MODE`` in the environment or *repo*'s ``.env`` selects,
    as the product does: the ChatGPT sign-in in *files* (the default), or the API key,
    either one with the settings the product reads beside it."""
    try:
        cfg = Settings(_env_file=repo / ".env").custom_openai
    except ValidationError as e:
        raise ModelAccessError(f"{format_validation_error(e)} (environment or .env)") from None
    settings = _run_settings(cfg)
    match cfg.auth_mode:
        case OpenAIAuthMode.API_KEY:
            if cfg.api_key is None:
                raise ValueError("api_key mode without CUSTOM_OPENAI__API_KEY")
            return OpenAIApiKey(cfg.api_key.get_secret_value(), cfg.base_url, settings)
        case OpenAIAuthMode.CHATGPT:
            return OpenAIPlan.signed_in(files, settings)
        case _:
            raise ValueError(f"Unknown auth mode: {cfg.auth_mode!r}")


def model_access(
    harness: AgentHarnessType, repo: Path, files: AuthFiles | None = None
) -> ModelAccess:
    """What a trial on *harness* needs to reach its model, from the operator's own
    configuration: *repo*'s ``.env.prod`` Anthropic API key when it sets one, as the
    product uses it, else its Claude sign-in; or custom_openai's auth as the
    environment or *repo*'s ``.env`` selects it (a sign-in in *files*, by default
    ``~/.printer/auth``)."""
    match harness:
        case AgentHarnessType.NOOP:
            return NoModel()
        case AgentHarnessType.CLAUDE_AGENT_SDK:
            env_prod = dotenv_values(repo / ".env.prod")
            if (key := env_prod.get(_API_KEY_VAR) or "").strip():
                return ClaudeAccess(((_API_KEY_VAR, key),), "Anthropic API key")
            credentials = credentials_from_env(env_prod).get(harness)
            if credentials is None:
                msg = (
                    "No Claude sign-in in .env.prod: set ANTHROPIC_API_KEY or "
                    "CLAUDE_CODE_OAUTH_TOKEN"
                )
                raise ModelAccessError(msg)
            env = credentials.env()
            return ClaudeAccess(tuple(env.items()), env[LABEL_VAR])
        case AgentHarnessType.CUSTOM_OPENAI:
            return _openai_access(repo, files or default_auth_files())
        case _:
            msg = f"No way to reach {harness} models yet"
            raise ModelAccessError(msg)


async def _run_isolated(
    python: Path,
    args: Sequence[str],
    workdir: Path,
    access: ModelAccess,
    deadline: float,
    env: Mapping[str, str],
) -> int | str:
    """Run *python* with *args* in a process group of its own, with a fresh home,
    only the basics of this process's environment plus *env*, and no route off
    loopback but what *access* opens; output goes to *workdir*'s log, and the home
    is kept there once it ends. Returns the exit code, or why it was killed: at
    *deadline*, or when its access lapsed first. Raises ``ModelAccessError`` when
    *access* has nothing to give."""
    # The model is shown paths under its home: while it runs they name nothing
    # of the experiment, the arm or today's date.
    home = Path(tempfile.mkdtemp(prefix="home-"))
    child_env = {k: v for k in _INHERITED_ENV if (v := os.environ.get(k)) is not None}
    child_env |= _offline_env() | {
        "HOME": str(home),
        # Its own environment first, for anything it runs by name.
        "PATH": os.pathsep.join((str(python.parent), child_env.get("PATH", ""))),
    }
    try:
        access_env, runs_for = await access.install(home, deadline)
        child_env |= dict(env) | access_env
        with (workdir / _LOG_FILE).open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                str(python),
                *args,
                cwd=home,
                env=child_env,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=POSIX,
            )
            try:
                return await asyncio.wait_for(process.wait(), runs_for)
            except TimeoutError:
                kill_process_tree(process)
                await process.wait()
                if runs_for < deadline:
                    return f"killed when its {access.label} login lapsed, after {runs_for:.0f}s"
                return "killed at its deadline"
            except BaseException:
                # Its own session keeps it from the operator's Ctrl-C: end it with us.
                kill_process_tree(process)
                await process.wait()
                raise
    finally:
        shutil.move(home, workdir / "home")


class SubprocessExecutor:
    """Runs each trial in the arm's own environment, importing its worktree,
    with a per-trial home, no inherited secrets, and no route off loopback but
    the model API *access* opens."""

    def __init__(self, checkout: Checkout, access: ModelAccess) -> None:
        self._checkout = checkout
        self._access = access

    async def run(self, spec: TrialSpec, trial_dir: Path) -> TrialOutput | ExecutorFailure:
        spec_path, output = trial_dir / SPEC_FILE, trial_dir / _OUTPUT_FILE
        spec_path.write_text(spec.model_dump_json(indent=1))
        root = self._checkout.path
        review = spec.role is AgentRole.DREAMER
        try:
            ended = await _run_isolated(
                self._checkout.python,
                ("-m", "evals.sandbox.trial", str(root), str(spec_path), str(output)),
                trial_dir,
                self._access,
                _REVIEW_DEADLINE_SECONDS if review else _TRIAL_DEADLINE_SECONDS,
                {
                    "PYTHONPATH": os.pathsep.join((str(root), str(root / "src"))),
                    "BUILD_SHA": self._checkout.sha,
                },
            )
        except ModelAccessError as e:
            return ExecutorFailure(returncode=None, detail=str(e), no_access=True)
        if isinstance(ended, str):
            return ExecutorFailure(returncode=None, detail=ended)
        if ended or not output.exists():
            tail = (trial_dir / _LOG_FILE).read_text(errors="replace")[-_LOG_TAIL_CHARS:]
            return ExecutorFailure(returncode=ended, detail=tail)
        # An arm on another commit may write fields this one doesn't know.
        return TrialOutput.model_validate_json(output.read_text(), extra="ignore")


class IsolatedCompleter:
    """One-shot completions from *model* on *access*, each in a child process on this
    checkout's environment, isolated like a trial. ``unanswered`` counts the calls
    that got no reply."""

    def __init__(self, model: ArmModel, access: ModelAccess, timeout: float) -> None:
        self._model = model
        self._access = access
        self._timeout = timeout
        self.unanswered = 0

    async def __call__(self, prompt: str, workdir: Path) -> str | None:
        """The reply to *prompt*, working in *workdir* (created here); None when none
        came. Raises ``ModelAccessError`` when *access* has nothing to give."""
        workdir.mkdir(parents=True)
        request = workdir / "request.json"
        request.write_text(
            json.dumps(
                {
                    "model": self._model.model_dump(mode="json"),
                    "prompt": prompt,
                    "timeout": self._timeout,
                }
            )
        )
        response = workdir / "response.txt"
        ended = await _run_isolated(
            Path(sys.executable),
            ("-m", "evals.sandbox.complete", str(_REPO_ROOT), str(request), str(response)),
            workdir,
            self._access,
            self._timeout + _STARTUP_ALLOWANCE_SECONDS,
            {"PYTHONPATH": str(_REPO_ROOT)},
        )
        if ended == 0 and response.exists() and (reply := response.read_text()):
            return reply
        self.unanswered += 1
        return None
