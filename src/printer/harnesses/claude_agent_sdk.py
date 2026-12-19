"""Claude Agent SDK harness: runs each session through the claude-agent-sdk
library, which drives a ``claude`` CLI subprocess started through ``spawn.cli``
(``resolve_cli`` picks the binary).

One run, in order:
  1. run                acquire a credential, run under the run's own
                        timeout (run_with_timeout), then settle the credential
  2. _sdk_options       the CLI's options: tools, system prompt, subagents, env
  3. _read_or_cut       the read loop; _dispatch handles each message. Two
                        clocks end it: the stall clock (no message for
                        STALL_TIMEOUT, paused behind a background command)
                        and, once submit_output lands, the wrap-up clock
                        (POST_SUBMIT_GRACE). A turn that ends without a
                        report is re-prompted, up to MAX_OUTPUT_CONTINUATIONS.
  4. the result         _completed_result (the read ended on its own),
                        _cut_result (a clock ran out: a delivered report, or a
                        stall) or _aborted_result (the SDK or the API failed)

``error_type`` comes out as "timeout" (run_with_timeout), "missing_output" (no
report after the re-prompts), or the API error the stream reported (_run_error_type).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import re
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import structlog
from pydantic import BaseModel

from printer.support.utils import error_text, opt_decimal
from printer.tracking.models import (
    ErrorEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        HookContext,
        HookInput,
        HookJSONOutput,
        HookMatcher,
        Message,
        ResultMessage,
        UserMessage,
    )
    from claude_agent_sdk.types import (
        HookEvent,
        RateLimitInfo,
        StreamEvent,
        TaskNotificationMessage,
    )
    from pydantic import SecretStr

    from printer.agents.subagents.spec import SubagentSpec
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credential, Credentials
    from printer.support.sandbox import Spawn

from printer.config import blanked_secret_env, merged_env
from printer.harnesses.base import (
    CREDENTIAL_ERROR_TYPES,
    MAX_OUTPUT_CONTINUATIONS,
    STALL_TIMEOUT,
    AgentResult,
    CompletionResult,
    EventSink,
    UsageCapture,
    continuation_prompt,
    emit_summary,
    extract_text_content,
    require_output_slot,
    resolve_workspace,
    run_with_timeout,
    submit_output_system_prompt,
)
from printer.harnesses.claude_common import (
    AGENT_ENV,
    POST_SUBMIT_CUT_NOTE,
    POST_SUBMIT_GRACE,
    SESSION_ISOLATION_SETTINGS,
    VALID_EFFORTS,
    ClaudeEffort,
    ModelTally,
    UsageLedger,
    builtin_tools_for,
    bundled_cli_path,
    disallowed_tools_for,
    normalize_error_type,
    settle_completion,
    settle_credential,
    tally_token_fields,
)
from printer.mcp.run_context import HarnessTask, McpConfig
from printer.support import paths
from printer.support.credentials import UsageLimit
from printer.support.landlock_exec import REFUSAL_PREFIX
from printer.support.model_config import MIN_CLAUDE_CLI_VERSION, resolve_model
from printer.support.proc import POSIX, run_capped
from printer.support.sandbox_denials import refusal_lines
from printer.support.types import AgentErrorType, AgentHarnessType, AgentRole, ToolAccess

logger = structlog.get_logger()


@dataclass
class _StreamState:
    """What one run's message stream has reported so far: stream-delta
    accumulators, the terminal result, errors, task types and the CLI's state."""

    result_msg: ResultMessage | None = None
    abort_error: str | None = None
    last_assistant_error: str | None = None
    # The latest API error from the main thread's own turns, not a subagent's.
    last_main_api_error: str | None = None
    # The latest account cap or refusal from any turn — a subagent shares the account.
    last_credential_error: str | None = None
    # What the CLI last said of a usage limit that rejected a request.
    usage_limit: UsageLimit | None = None
    current_tool_id: str = ""
    current_parent_tool_use_id: str | None = None
    tool_input_chunks: list[str] = field(default_factory=list)
    text_chunks: list[str] = field(default_factory=list)
    thinking_chunks: list[str] = field(default_factory=list)
    # Maps tool_use_id → tool_name across blocks (NOT cleared by reset).
    tool_names: dict[str, str] = field(default_factory=dict)
    # Maps task_id → task_type for the run. Outlives the harness_tasks entry,
    # which a TaskUpdatedMessage can pop before the task's notification lands.
    task_types: dict[str, str] = field(default_factory=dict)
    # Peak context window tokens observed across AssistantMessage turns.
    peak_context_tokens: int = 0
    # Latest CLI session state ("running" / "idle"); None until the CLI reports one.
    cli_state: str | None = None

    def reset(self) -> None:
        """Reset all accumulators for a new content block."""
        self.current_tool_id = ""
        self.current_parent_tool_use_id = None
        self.tool_input_chunks.clear()
        self.text_chunks.clear()
        self.thinking_chunks.clear()


def _run_error_type(stream: _StreamState) -> str:
    """Credential kinds from any turn (a subagent shares the account); a provider
    error only from the main thread — a subagent's 5xx ends just that subagent."""
    if stream.last_credential_error is not None:
        # A cap or refusal outranks any error after it.
        return normalize_error_type(stream.last_credential_error)
    kind = normalize_error_type(stream.last_assistant_error)
    if (
        kind == AgentErrorType.TRANSIENT
        and normalize_error_type(stream.last_main_api_error) != kind
    ):
        return ""
    return kind


def _usage_limit(info: RateLimitInfo) -> UsageLimit | None:
    """Which limit a rejected request hit and when it resets, as the CLI reported
    them; None when it gave neither. A field of an unexpected type is left out: no
    reading of this event may break the run."""
    kind = info.rate_limit_type if isinstance(info.rate_limit_type, str) else None
    resets_at: datetime | None = None
    if isinstance(info.resets_at, int | float):
        with contextlib.suppress(OverflowError, ValueError, OSError):
            resets_at = datetime.fromtimestamp(info.resets_at, UTC)
    if kind is None and resets_at is None:
        return None
    return UsageLimit(kind=kind, resets_at=resets_at)


# Hard ceiling on agent turns per cycle (safety net)
_MAX_TURNS = 500

# After a timeout cut, how long to wait for the interrupted CLI to report its
# terminal result (cost/tokens ride only on it). Interrupts land in well under
# a second when the CLI is healthy; this bounds a wedged one.
_INTERRUPT_DRAIN_SECONDS = 20.0

# Reported-vs-estimated cost ratio wide enough that only a scope mismatch fires.
_COST_DIVERGENCE_BAND = Decimal(5)

_SUBAGENT_TASK_TYPE = "local_agent"

_SDK_SETTINGS = json.dumps(SESSION_ISOLATION_SETTINGS)
# What the CLI keeps readable in its config dir under the read block: when that dir is
# the user's own, their instructions, rules, commands, agents, skills and plugins.
_CLI_CONFIG_EXEMPT = ("CLAUDE.md", "rules", "commands", "agents", "skills", "plugins")
# The first CLI that honors the key; an older one ignores it.
_READ_BLOCK_MIN_CLI = (2, 1, 257)
# What an agent is told when a send would leave its run; names what works.
_SEND_REFUSAL = (
    "SendMessage reaches only a subagent you started in this run: send to the agentId"
    " its Agent result gave."
)

# A fork subagent runs on its parent's MCP bearer: denied here and pinned off in AGENT_ENV.
_FORK_DENY_RULE = "Agent(fork)"

# External Claude Code CLI for the SDK to spawn instead of its bundled binary: a
# newer CLI than the SDK bundles, or none bundled. The Docker image points this at
# its apt-pinned CLI.
_CLI_PATH_ENV = "CLAUDE_CLI_PATH"


@dataclass
class _SdkRun:
    """One SDK run's inputs, its read loop's clocks, and the containers it shares
    with OutputCapture; what the stream reported is in ``stream``.

    A run with a capture slot (``output_capture``) reports through the
    submit_output tool; one without is a raw-text run.
    """

    output: EventSink
    output_capture: OutputCapture | None
    # The run's own deadline, None when it has none; enforced by the caller.
    run_timeout: float | None
    cred: Credential | None
    mcp_servers: dict[str, Any]
    # Last N stderr lines from the SDK subprocess, for diagnostics.
    stderr_lines: deque[str]
    harness_tasks: dict[str, HarnessTask]
    stream: _StreamState = field(default_factory=_StreamState)
    # Armed once submit_output lands: the run moves off the stall clock onto
    # the wrap-up clock.
    post_submit_deadline: float | None = None

    def silence_deadline(self) -> float | None:
        """When a stream silent from now on ends the run; None leaves that
        to the run's own timeout."""
        if self.post_submit_deadline is not None:
            return self.post_submit_deadline
        # A Monitor or a command reports nothing until it ends, so silence
        # behind one is expected. A subagent reports every step and stays
        # on the stall clock, as does a run with no timeout of its own.
        if self.run_timeout is not None and any(
            task.task_type != _SUBAGENT_TASK_TYPE for task in self.harness_tasks.values()
        ):
            return None
        return asyncio.get_running_loop().time() + STALL_TIMEOUT


@dataclass(frozen=True, slots=True)
class ResolvedCli:
    path: Path | None  # None = no bundled binary: the SDK searches PATH
    version: str  # "" when unknown
    source: str


def _parse_version(raw: str) -> tuple[int, ...] | None:
    """Leading dotted-integer prefix of *raw*, or None if there isn't one."""
    m = re.match(r"\d+(?:\.\d+)*", raw)
    return tuple(int(p) for p in m.group().split(".")) if m else None


def _below_floor(version: str) -> bool:
    parsed = _parse_version(version)
    return parsed is not None and parsed < MIN_CLAUDE_CLI_VERSION


def _read_block_settings(config_dir: Path) -> str:
    """``--settings`` for a run whose file tools read only its working directories, with
    the parts of the CLI's config dir *config_dir* it would leave readable denied too."""
    permissions = {
        "blockReadsOutsideWorkingDirectories": True,
        "deny": [f"Read(/{config_dir / name})" for name in _CLI_CONFIG_EXEMPT],
    }
    return json.dumps({**SESSION_ISOLATION_SETTINGS, "permissions": permissions})


def _require_read_block(version: str) -> None:
    """Raise unless the CLI at *version* honors the read block: an older one ignores it,
    and so may one whose version can't be read."""
    parsed = _parse_version(version)
    if parsed is not None and parsed >= _READ_BLOCK_MIN_CLI:
        return
    minimum = ".".join(map(str, _READ_BLOCK_MIN_CLI))
    found = (
        f"Claude CLI {version} can't keep"
        if parsed is not None
        else "Printer can't read the Claude CLI's version, so it can't confirm the CLI keeps"
    )
    raise RuntimeError(
        f"{found} a restricted agent's file reads to its own directories (that needs"
        f" {minimum} or later). Point {_CLI_PATH_ENV} at a Claude Code CLI whose --version"
        f" reports {minimum} or later, or run Printer in Docker."
    )


def _contained_sends() -> dict[HookEvent, list[HookMatcher]]:
    """Hooks that keep a run's SendMessage inside it: to a subagent the run started, by
    its agentId, and from a subagent to ``main``. Anything else is refused before the CLI
    looks it up, so a refusal tells nothing about what's there: a name (the CLI resolves
    it among every Claude session on the machine, not to a subagent of that type) or a
    socket path."""
    from claude_agent_sdk import HookMatcher

    started: set[str] = set()

    async def on_start(data: HookInput, _id: str | None, _ctx: HookContext) -> HookJSONOutput:
        if data["hook_event_name"] == "SubagentStart":
            started.add(data["agent_id"])
        return {}

    async def on_send(data: HookInput, _id: str | None, _ctx: HookContext) -> HookJSONOutput:
        if data["hook_event_name"] == "PreToolUse":
            to = data["tool_input"].get("to")
            if to in started or (to == "main" and "agent_id" in data):
                return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": _SEND_REFUSAL,
            }
        }

    return {
        "SubagentStart": [HookMatcher(hooks=[on_start])],
        "PreToolUse": [HookMatcher(matcher="SendMessage", hooks=[on_send], on_failure="block")],
    }


def _cli_version_of(path: Path) -> str:
    probe = subprocess.run(
        [str(path), "--version"], capture_output=True, text=True, check=True, timeout=30
    )
    return probe.stdout.strip()


def _bundled_cli_version() -> str | None:
    """Version of the SDK's bundled binary: None when there is none, "" when unknown."""
    if not bundled_cli_path().is_file():
        return None
    # Private module: the CLI version isn't re-exported; an SDK reshuffle
    # shouldn't break startup.
    with contextlib.suppress(ImportError, AttributeError):
        from claude_agent_sdk._cli_version import __cli_version__

        return __cli_version__
    return ""


@functools.cache
def resolve_cli() -> ResolvedCli:
    """Which CLI the SDK spawns, decided once per process.

    ``CLAUDE_CLI_PATH`` (environment or ``.env``) wins and must exist. Otherwise
    the SDK's bundled binary, which a test holds at or above
    ``MIN_CLAUDE_CLI_VERSION``; on a platform with no wheel there is none, and the
    SDK finds a ``claude`` itself.
    """
    import claude_agent_sdk

    raw = merged_env().get(_CLI_PATH_ENV, "").strip()
    if raw:
        external = Path(raw)
        if not external.is_file():
            raise FileNotFoundError(f"{_CLI_PATH_ENV}={external} is not a file")
        cli = ResolvedCli(external, _cli_version_of(external), _CLI_PATH_ENV)
    else:
        bundled_version = _bundled_cli_version()
        source = "unbundled" if bundled_version is None else "bundled"
        bundled = bundled_cli_path() if bundled_version is not None else None
        cli = ResolvedCli(bundled, bundled_version or "", source)

    logger.info(
        "claude_cli_version",
        cli_version=cli.version or "unknown",
        cli_source=cli.source,
        cli_path=str(cli.path) if cli.path else None,
        sdk_version=claude_agent_sdk.__version__,
    )
    if _below_floor(cli.version):
        logger.warning(
            "claude_cli_below_minimum",
            cli_version=cli.version,
            minimum=".".join(str(p) for p in MIN_CLAUDE_CLI_VERSION),
            hint=(
                "point CLAUDE_CLI_PATH at a claude at or above the minimum, or unset it "
                "and install the locked claude-agent-sdk (uv sync)"
            ),
        )
    return cli


def _installed_cli() -> Path | None:
    """The CLI an unconfined run starts: ``resolve_cli``'s, else the one on PATH."""
    resolved = resolve_cli().path
    if resolved is not None:
        return resolved
    on_path = shutil.which("claude")
    return Path(on_path) if on_path else None


_LOGIN_TTL = 60.0
_LOGIN_TIMEOUT = 10.0
_LOGIN_OUTPUT_CAP = 64 * 1024


class ClaudeCodeLogin:
    """Whether Claude Code's own login is signed in, as ``claude auth status`` says: what
    an unconfined Claude run with no token or key falls back on. An answer stands for
    *ttl* seconds, and one ask runs at a time. None when the CLI gives no answer (none
    installed, no reply within the timeout, output it can't read)."""

    def __init__(
        self,
        *,
        cli: Path | None = None,
        ttl: float = _LOGIN_TTL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cli = cli
        self._ttl = ttl
        self._clock = clock
        self._lock = asyncio.Lock()
        self._answer: bool | None = None
        self._asked_at: float | None = None

    async def signed_in(self, *, fresh: bool = False) -> bool | None:
        """The CLI's answer, asked again when *fresh* or once the last is *ttl* old."""
        async with self._lock:
            stale = self._asked_at is None or self._clock() - self._asked_at >= self._ttl
            if fresh or stale:
                answer = await self._ask()
                if self._asked_at is None or answer is not self._answer:
                    logger.info("claude_code_login", signed_in=answer)
                self._answer, self._asked_at = answer, self._clock()
            return self._answer

    async def _ask(self) -> bool | None:
        cli = self._cli or _installed_cli()
        if cli is None:
            return None
        try:
            proc = await asyncio.create_subprocess_exec(
                str(cli),
                "auth",
                "status",
                "--json",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, **AGENT_ENV, **blanked_secret_env()},
                start_new_session=POSIX,
            )
        except OSError:
            return None
        out = await run_capped(
            proc,
            timeout=_LOGIN_TIMEOUT,
            stdout_cap=_LOGIN_OUTPUT_CAP,
            stderr_cap=_LOGIN_OUTPUT_CAP,
            reap_stragglers=True,
        )
        if out.timed_out or out.stdout_over:
            return None
        try:
            status = json.loads(out.stdout)
        except ValueError:
            return None
        logged_in = status.get("loggedIn") if isinstance(status, dict) else None
        return logged_in if isinstance(logged_in, bool) else None


def _model_usage_ledger(result_msg: ResultMessage) -> UsageLedger | None:
    """Per-model ledger from a ResultMessage's ``modelUsage`` breakdown (camelCase).

    ``None`` when the CLI reported none — older builds omit the field, and its
    per-turn sibling ``usage`` is not a stand-in (see :func:`_usage_metadata`).
    """
    if not result_msg.model_usage:
        return None
    ledger = UsageLedger()
    for model, per_model in result_msg.model_usage.items():
        ledger.add(
            model,
            ModelTally(
                input_tokens=int(per_model.get("inputTokens") or 0),
                output_tokens=int(per_model.get("outputTokens") or 0),
                cache_read_tokens=int(per_model.get("cacheReadInputTokens") or 0),
                cache_creation_tokens=int(per_model.get("cacheCreationInputTokens") or 0),
            ),
        )
    return ledger


def _usage_metadata(
    result_msg: ResultMessage | None, peak_context_tokens: int = 0, *, billed: bool = False
) -> dict[str, str]:
    """Cost/token metadata for whatever the run produced, in
    ``TokenMetrics.from_metadata`` shape. Empty before the CLI's ResultMessage —
    the SDK reports no cumulative usage until then.

    Tokens come from ``model_usage``: ``usage`` carries only the final turn and no
    subagents, while ``total_cost_usd`` bills the whole run. Without ``model_usage``
    the token keys are omitted, leaving them NULL — a wrong-scope number here reads
    downstream as a real one. *billed* marks the cost as API-key spend rather than
    a list-price estimate.
    """
    metadata: dict[str, str] = {}
    if result_msg is not None:
        if result_msg.total_cost_usd is not None:
            metadata["cost_usd"] = str(result_msg.total_cost_usd)
            if billed:
                metadata["billed"] = "true"
        ledger = _model_usage_ledger(result_msg)
        if ledger is not None:
            metadata.update(tally_token_fields(ledger.totals()))
    if peak_context_tokens:
        metadata["peak_context_tokens"] = str(peak_context_tokens)
    return metadata


def _resolve_agent_label(raw_name: str, args: dict[str, Any] | None) -> str:
    """Resolve a generic ``Agent`` tool name to ``<subagent_type>: <description>``.

    The Task tool's args are ``{subagent_type, description, prompt}``; the labeled
    form is far more useful than the bare name when multiple subagents run in
    parallel. Returns *raw_name* unchanged when it isn't an Agent spawn or the args
    don't carry a subagent_type.
    """
    if raw_name != "Agent" or not isinstance(args, dict):
        return raw_name
    subagent_type = args.get("subagent_type") or ""
    description = args.get("description") or ""
    if not subagent_type:
        return raw_name
    return f"{subagent_type}: {description}" if description else subagent_type


class ClaudeAgentSdkHarness:
    """Runs agent sessions via the claude-agent-sdk Python library."""

    @staticmethod
    def structured_system_prompt(model_cls: type[BaseModel], system_prompt: str) -> str:
        """The system prompt of a run that reports through ``submit_output``."""
        return submit_output_system_prompt(model_cls, system_prompt, yield_waits_for_tasks=True)

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = None,
        credentials: Credentials | None = None,
        *,
        native_web_search: bool = True,
        api_key: SecretStr | None = None,
    ) -> None:
        self.harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
        default_model, default_effort = resolve_model(AgentRole.AGENT, self.harness_type)
        self.model = model or default_model
        self.effort = effort or default_effort
        if self.effort not in VALID_EFFORTS:
            msg = f"Invalid effort {self.effort!r}, must be one of {sorted(VALID_EFFORTS)}"
            raise ValueError(msg)
        if api_key is not None and credentials is not None:
            raise ValueError("A harness billing an API key takes no credentials")
        self._native_web_search = native_web_search
        self._api_key = api_key
        self.credentials = credentials
        self._log = logger.bind(component="claude_agent_sdk_harness")
        resolve_cli()  # a bad CLAUDE_CLI_PATH fails here, not on the first run

    async def run(
        self,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        *,
        spawn: Spawn,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        timeout: float | None = None,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[SubagentSpec] = (),
        workspace: Path | None = None,
        output_capture: OutputCapture | None = None,
        notices: RunNotices | None = None,
        usage_capture: UsageCapture | None = None,
    ) -> AgentResult:
        """Launch an agent session via the claude-agent-sdk."""
        cred = await self.credentials.acquire(session_id) if self.credentials is not None else None
        result = await run_with_timeout(
            self._run_agent(
                prompt,
                mcp_config,
                session_id,
                spawn=spawn,
                run_timeout=timeout,
                cred=cred,
                tool_access=tool_access,
                output=output,
                system_prompt=system_prompt,
                output_model=output_model,
                subagents=subagents,
                workspace=workspace,
                output_capture=output_capture,
            ),
            timeout=timeout,
            log=self._log,
        )
        await settle_credential(
            self.credentials,
            cred,
            result,
            # Account health, not cycle outcome — a run that submitted and then
            # died still says nothing good about the credential.
            succeeded=result.exited_clean,
        )
        return result

    async def _run_agent(
        self,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        *,
        spawn: Spawn,
        run_timeout: float | None,
        cred: Credential | None = None,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[SubagentSpec] = (),
        workspace: Path | None = None,
        output_capture: OutputCapture | None = None,
    ) -> AgentResult:
        """Run one agent session and return its result, ending it on the stall
        and wrap-up clocks. *run_timeout* is the run's own deadline, None when
        it has none; it is not enforced here."""
        from claude_agent_sdk import ClaudeSDKClient, ClaudeSDKError

        # The bearer stays off the CLI's argv: it expands the placeholder from its env.
        mcp_servers: dict[str, Any] = mcp_config.servers_dict(bearer_from_env=True)

        # The output rule is on AgentHarness.run: a capture slot means submit_output,
        # which the read loop re-prompts for until it's called. The leak-prone native
        # output_format channel stays off, so a run without one is raw text.
        require_output_slot(output_model, output_capture)
        sdk_run = _SdkRun(
            output=output,
            output_capture=output_capture,
            run_timeout=run_timeout,
            cred=cred,
            mcp_servers=mcp_servers,
            stderr_lines=deque(maxlen=10),
            harness_tasks=output_capture.harness_tasks if output_capture is not None else {},
        )
        options = self._sdk_options(
            sdk_run,
            mcp_config,
            spawn,
            workspace=resolve_workspace(session_id, workspace),
            tool_access=tool_access,
            output_model=output_model,
            system_prompt=system_prompt,
            subagents=subagents,
        )

        # Log MCP server URLs (not headers — may contain tokens)
        mcp_summary = {name: s.get("url", "") for name, s in mcp_servers.items()}
        self._log.info(
            "launching_agent",
            model=self.model,
            effort=self.effort,
            prompt_length=len(prompt),
            mcp_servers=mcp_summary,
        )

        try:
            async with ClaudeSDKClient(options=options) as client:
                cut = await self._read_or_cut(sdk_run, client, prompt)
                if cut is not None:
                    return cut

            if sdk_run.stream.abort_error is not None:
                raise RuntimeError(sdk_run.stream.abort_error)
            return await self._completed_result(sdk_run)

        except TimeoutError:
            raise  # Not our clock — the outer timeout wrapper owns it
        except Exception as e:
            # Known SDK types (OSError, RuntimeError, ClaudeSDKError) are always
            # handled.  The SDK still raises bare Exception for control-protocol
            # failures — handle those only when the stream already told us what
            # went wrong (last_assistant_error is set).
            if (
                not isinstance(e, (OSError, RuntimeError, ClaudeSDKError))
                and sdk_run.stream.last_assistant_error is None
            ):
                raise
            return self._aborted_result(sdk_run, e)

    def _sdk_options(
        self,
        sdk_run: _SdkRun,
        mcp_config: McpConfig,
        spawn: Spawn,
        *,
        workspace: Path,
        tool_access: ToolAccess,
        output_model: type[BaseModel] | None,
        system_prompt: str,
        subagents: Sequence[SubagentSpec],
    ) -> ClaudeAgentOptions:
        """A run's CLI session options: the base options plus its workspace, tools,
        output channel, subagents and env."""
        from printer.agents.subagents.adapters import build_sdk_subagents

        # READ_ONLY keeps Bash (the ops monitor needs it for DB/log queries) — it
        # leans on the prompt, not a hard sandbox. See ``disallowed_tools_for``.
        disallowed = [
            *disallowed_tools_for(tool_access, native_web_search=self._native_web_search),
            _FORK_DENY_RULE,
        ]
        sys_prompt: str | None
        if output_model is not None:
            sys_prompt = self.structured_system_prompt(output_model, system_prompt)
        else:
            # Plain string replaces the Claude Code default system prompt (SE boilerplate
            # irrelevant for trading agents). Tool schemas carry their own guidance.
            sys_prompt = system_prompt or None

        def _on_stderr(line: str) -> None:
            sdk_run.stderr_lines.append(line.rstrip())
            refused = line.startswith(REFUSAL_PREFIX)
            (self._log.warning if refused else self._log.debug)("sdk_stderr", text=line.rstrip())

        base = self._base_options(sdk_run.cred, spawn)
        # From source no Landlock row bounds a run: a restricted one's file tools read
        # only its workspace, the directories its spawn names and the CLI's own files.
        blocks_reads = tool_access is ToolAccess.RESTRICTED and not spawn.confined
        if blocks_reads:
            _require_read_block(resolve_cli().version)
        return replace(
            base,
            # From source the user's own Claude Code sessions share this machine.
            hooks=_contained_sends() if not spawn.confined else None,
            # Opus 4.7+ returns thinking signature-only unless summaries are
            # requested; without this the transcript has no ThinkingEvents.
            thinking={"type": "adaptive", "display": "summarized"},
            cwd=str(workspace),
            add_dirs=[str(p) for p in spawn.reads if p.is_dir()] if blocks_reads else [],
            settings=(
                _read_block_settings(self._cli_config_dir(sdk_run.cred, spawn))
                if blocks_reads
                else base.settings
            ),
            system_prompt=sys_prompt,
            mcp_servers=sdk_run.mcp_servers,
            tools=builtin_tools_for(tool_access, native_web_search=self._native_web_search),
            disallowed_tools=disallowed,
            include_partial_messages=True,
            max_turns=_MAX_TURNS,
            stderr=_on_stderr,
            env={
                **mcp_config.env_vars(),
                **base.env,
                # The SDK does NOT let options.agents shadow the built-in
                # general-purpose agent (dev-verified: a spawned child rode the
                # parent's MCP bearer). Removing the built-ins makes our
                # definitions — GP included, with its own bearer — the only
                # resolvable subagents (fork is pinned off separately).
                "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
                # Surfaces running/idle as SystemMessages so the read loop knows
                # whether the CLI is starting the next turn itself.
                "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS": "1",
            },
            agents=build_sdk_subagents(subagents, mcp_config),
        )

    def _base_options(self, cred: Credential | None, spawn: Spawn) -> ClaudeAgentOptions:
        """Options every CLI session starts from: the model, isolation from the
        host's Claude config, the CLI started through ``spawn``, and the env with
        secrets blanked and the run's credential."""
        from claude_agent_sdk import ClaudeAgentOptions

        cli_path, spawn_env = spawn.cli(resolve_cli().path)
        config: dict[str, str] = {}
        if (home := self._cli_home(cred, spawn)) is not None:
            (home / ".claude").mkdir(mode=0o700, parents=True, exist_ok=True)
            config["CLAUDE_CONFIG_DIR"] = str(home / ".claude")
        return ClaudeAgentOptions(
            model=self.model,
            effort=cast(ClaudeEffort, self.effort),
            cli_path=cli_path,
            # Prompts inline third-party text; keep its @paths and /commands inert.
            verbatim_prompts=True,
            strict_mcp_config=True,  # ignore ~/.claude.json (prevent tool/auth leak)
            # The workspace and ~/.claude are agent-writable: load no settings,
            # hooks or CLAUDE.md from them, only --settings and managed policy.
            setting_sources=[],
            settings=_SDK_SETTINGS,
            permission_mode="bypassPermissions",
            env={
                **AGENT_ENV,
                **blanked_secret_env(),
                **self._auth_env(cred),
                **config,
                **spawn_env,
            },
        )

    def _cli_home(self, cred: Credential | None, spawn: Spawn) -> Path | None:
        """Where an unconfined run on a login Printer supplies keeps the CLI's config, in
        its ``.claude``: apart from the user's own ``~/.claude``, whose instructions,
        skills and plugins the CLI keeps readable to an agent. None leaves the CLI's
        default: a confined run has a HOME of its own, and the user's own Claude Code
        login lives in theirs."""
        if spawn.confined or (cred is None and self._api_key is None):
            return None
        return paths.AGENT_CLAUDE_HOME

    def _cli_config_dir(self, cred: Credential | None, spawn: Spawn) -> Path:
        """The config dir the CLI runs on: Printer's own when it keeps one, else the
        user's."""
        if (home := self._cli_home(cred, spawn)) is not None:
            return home / ".claude"
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")

    def _auth_env(self, cred: Credential | None) -> dict[str, str]:
        """The API key when set, with the inherited OAuth token blanked so the two
        never mix; otherwise *cred*'s token, or nothing to inject."""
        if self._api_key is not None:
            return {
                "ANTHROPIC_API_KEY": self._api_key.get_secret_value(),
                "CLAUDE_CODE_OAUTH_TOKEN": "",
            }
        return {"CLAUDE_CODE_OAUTH_TOKEN": cred.token} if cred is not None else {}

    async def _read_or_cut(
        self, sdk_run: _SdkRun, client: ClaudeSDKClient, prompt: str
    ) -> AgentResult | None:
        """Send *prompt* and read the CLI's messages until the run is over.

        The CLI gives no run-boundary signal, only per-turn results; the read
        loop decides at each one whether the run is over, waiting on native
        background work, or owed a re-prompt (bounded, so a never-submitting
        model can't loop forever). Returns the cut result when the stall or
        wrap-up clock ran out, None when the read ended on its own.
        """
        from claude_agent_sdk import ResultMessage, SystemMessage

        reprompt = continuation_prompt()
        continuations = 0
        reprompt_owed = False
        loop = asyncio.get_running_loop()
        output_capture = sdk_run.output_capture
        try:
            async with asyncio.timeout(STALL_TIMEOUT) as stall_deadline:
                await client.query(prompt)
                async for message in client.receive_messages():
                    if (
                        sdk_run.post_submit_deadline is None
                        and output_capture is not None
                        and output_capture.value is not None
                    ):
                        sdk_run.post_submit_deadline = loop.time() + POST_SUBMIT_GRACE
                        self._log.info("sdk_output_captured", grace_seconds=POST_SUBMIT_GRACE)
                    # A message is progress: handle it on a fresh deadline.
                    stall_deadline.reschedule(sdk_run.silence_deadline())
                    if await self._dispatch(sdk_run, message):
                        break
                    # And again, since handling is what starts and ends tasks.
                    stall_deadline.reschedule(sdk_run.silence_deadline())
                    if output_capture is None:
                        continue
                    # A turn that ended without a report owes a re-prompt,
                    # paid once the CLI goes idle: a task that lands late in
                    # the turn has the CLI start the next turn itself. A CLI
                    # without state events is re-prompted at the result.
                    if isinstance(message, ResultMessage):
                        reprompt_owed = True
                        if sdk_run.stream.cli_state == "running":
                            continue
                    elif not (
                        reprompt_owed
                        and isinstance(message, SystemMessage)
                        and message.subtype == "session_state_changed"
                        and sdk_run.stream.cli_state == "idle"
                    ):
                        continue
                    # With native background work pending the CLI starts
                    # the next turn itself when a task lands.
                    if sdk_run.harness_tasks:
                        continue
                    if continuations >= MAX_OUTPUT_CONTINUATIONS:
                        break
                    reprompt_owed = False
                    continuations += 1
                    self._log.info("sdk_submit_continuation", attempt=continuations)
                    await client.query(reprompt)
        except TimeoutError:
            if not stall_deadline.expired():
                raise
            return await self._cut_result(sdk_run, client)
        return None

    async def _dispatch(self, sdk_run: _SdkRun, message: Message) -> bool:
        """Dispatch one SDK message; True to stop reading."""
        from claude_agent_sdk import (
            AssistantMessage,
            ResultMessage,
            SystemMessage,
            UserMessage,
        )
        from claude_agent_sdk.types import (
            TERMINAL_TASK_STATUSES,
            RateLimitEvent,
            StreamEvent,
            TaskNotificationMessage,
            TaskProgressMessage,
            TaskStartedMessage,
            TaskUpdatedMessage,
        )

        stream = sdk_run.stream
        if isinstance(message, StreamEvent):
            await self._handle_stream_event(message, sdk_run.output, stream)

        elif isinstance(message, AssistantMessage):
            turn_error = await self._handle_assistant_message(message, sdk_run.output, stream)
            if turn_error is not None:
                stream.last_assistant_error = turn_error
                if not message.parent_tool_use_id:
                    stream.last_main_api_error = turn_error
                if normalize_error_type(turn_error) in CREDENTIAL_ERROR_TYPES:
                    stream.last_credential_error = turn_error

        elif isinstance(message, UserMessage):
            await self._handle_user_message(message, sdk_run.output, stream)

        # The Task* messages subclass SystemMessage, so they must be
        # matched before it — nesting them under a `subtype` check on the
        # base class means an SDK change to that value silently drops them
        # all instead of failing loudly.
        elif isinstance(message, TaskStartedMessage):
            self._log.debug(
                "task_started",
                task_id=message.task_id,
                task_type=message.task_type,
                description=message.description[:200],
            )
            task_type = message.task_type or "task"
            stream.task_types[message.task_id] = task_type
            sdk_run.harness_tasks[message.task_id] = HarnessTask(
                task_type, message.description, time.monotonic()
            )

        elif isinstance(message, TaskNotificationMessage):
            sdk_run.harness_tasks.pop(message.task_id, None)
            await self._handle_task_notification(
                message, sdk_run, stream.task_types.get(message.task_id)
            )

        elif isinstance(message, TaskUpdatedMessage):
            # A task stopped from inside the run reports its end here with
            # the notification sometimes suppressed.
            if message.status in TERMINAL_TASK_STATUSES:
                sdk_run.harness_tasks.pop(message.task_id, None)

        elif isinstance(message, TaskProgressMessage):
            self._log.debug(
                "task_progress",
                task_id=message.task_id,
                usage=message.usage,
            )

        elif isinstance(message, RateLimitEvent):
            info = message.rate_limit_info
            self._log_account_usage(sdk_run.cred, info)
            if info.status == "rejected" and (limit := _usage_limit(info)) is not None:
                stream.usage_limit = limit

        elif isinstance(message, SystemMessage):
            if message.subtype == "init":
                tools: list[str] = message.data.get("tools", [])
                self._log.info("cli_init", tools=tools)
                mcp_tools = [t for t in tools if t.startswith("mcp__")]
                if not mcp_tools and sdk_run.mcp_servers:
                    detail = (
                        "\n".join(sdk_run.stderr_lines)
                        if sdk_run.stderr_lines
                        else "no stderr captured"
                    )
                    msg = (
                        "No MCP tools available — trading server failed to start."
                        f" Server stderr:\n{detail}"
                    )
                    self._log.error(msg)
                    stream.abort_error = msg
                    return True
            elif message.subtype == "session_state_changed":
                stream.cli_state = message.data.get("state")

        elif isinstance(message, ResultMessage):
            stream.result_msg = message
            self._log.info(
                "result_message",
                num_turns=message.num_turns,
                duration_ms=message.duration_ms,
                duration_api_ms=message.duration_api_ms,
                stop_reason=message.stop_reason,
                total_cost_usd=message.total_cost_usd,
                is_error=message.is_error,
                api_error_status=message.api_error_status,
                usage=message.usage,
            )
            if message.is_error:
                stream.abort_error = f"Agent SDK reported error (turns={message.num_turns})"
                # An error result ends the run here rather than owing a
                # re-prompt — nothing more is coming.
                return True
            # The CLI keeps the session open past its terminal result; an
            # unsubmitted one is the read loop's call (wait or re-prompt).
            return sdk_run.output_capture is None or sdk_run.output_capture.value is not None
        return False

    async def _cut_result(self, sdk_run: _SdkRun, client: ClaudeSDKClient) -> AgentResult:
        """Finish a run whose clock ran out: past the wrap-up window after
        the agent delivered (a finished cycle — info, not error, since
        `[error]` is the ops triage filter), or genuinely stalled."""
        stream = sdk_run.stream
        # Interrupting lets the CLI abort the turn and still report its
        # terminal result — the only carrier of the run's cost/tokens.
        await self._interrupt_and_drain(sdk_run, client)
        await self._flush_pending_chunks(sdk_run.output, stream)
        metadata = self._run_metadata(stream.result_msg, stream.peak_context_tokens)
        submitted = (
            sdk_run.output_capture.value
            if sdk_run.post_submit_deadline is not None and sdk_run.output_capture is not None
            else None
        )
        if submitted is not None:
            self._log.info(
                "sdk_post_submit_cut",
                grace_seconds=POST_SUBMIT_GRACE,
                tool_uses=len(stream.tool_names),
            )
            await sdk_run.output.emit(ErrorEvent(content=POST_SUBMIT_CUT_NOTE))
            return AgentResult(
                output="",
                exit_code=0,
                metadata=metadata,
                structured_output=submitted,
                tool_uses=len(stream.tool_names),
            )
        self._log.error("agent_stall_timeout", stall_seconds=STALL_TIMEOUT)
        stall_msg = f"Agent stalled — no events for {int(STALL_TIMEOUT)}s"
        if stream.last_assistant_error:
            stall_msg += f" (last API error: {stream.last_assistant_error})"
        return AgentResult(
            output="",
            exit_code=1,
            error=stall_msg,
            error_type=_run_error_type(stream),
            usage_limit=stream.usage_limit,
            metadata=metadata,
            tool_uses=len(stream.tool_names),
        )

    async def _completed_result(self, sdk_run: _SdkRun) -> AgentResult:
        """The result of a read that ended on its own, with the run's usage summary
        emitted."""
        stream = sdk_run.stream
        result_msg = stream.result_msg
        structured_output = (
            sdk_run.output_capture.value if sdk_run.output_capture is not None else None
        )

        metadata = self._run_metadata(result_msg, stream.peak_context_tokens)
        if result_msg is not None:
            ledger = _model_usage_ledger(result_msg)
            self._warn_on_cost_divergence(result_msg, ledger)

            # Same tally the columns record — a summary off ``usage`` would
            # show one turn's tokens against the whole run's cost.
            tally = ledger.totals() if ledger is not None else ModelTally()
            await emit_summary(
                sdk_run.output.emit,
                duration_ms=result_msg.duration_ms,
                input_tokens=tally.reported_input_tokens,
                output_tokens=tally.output_tokens,
                cache_read_input_tokens=tally.cache_read_tokens,
                cost_usd=opt_decimal(result_msg.total_cost_usd),
                num_turns=result_msg.num_turns,
                peak_context_tokens=stream.peak_context_tokens,
            )

        self._log.info("agent_completed")

        missing_output = sdk_run.output_capture is not None and structured_output is None
        if missing_output:
            self._log.warning("sdk_missing_output", model=self.model)
        return AgentResult(
            output=(result_msg.result or "") if result_msg is not None else "",
            exit_code=1 if missing_output else 0,
            error="Agent did not call submit_output" if missing_output else "",
            error_type=AgentErrorType.MISSING_OUTPUT if missing_output else "",
            metadata=metadata,
            structured_output=structured_output,
            tool_uses=len(stream.tool_names),
        )

    def _aborted_result(self, sdk_run: _SdkRun, error: Exception) -> AgentResult:
        """The failed result of a run the SDK or the API aborted mid-stream."""
        from claude_agent_sdk import ResultError

        stream = sdk_run.stream
        stderr_detail = "\n".join(sdk_run.stderr_lines) if sdk_run.stderr_lines else ""
        if stream.last_assistant_error:
            error_class = "api_error"
            msg = (
                f"Agent run aborted: Anthropic API returned an error "
                f"({stream.last_assistant_error}) mid-stream"
            )
        elif isinstance(error, ResultError):
            # The CLI reported a terminal error result, then exited non-zero.
            error_class = "cli_error_result"
            reason = error.terminal_reason or error.subtype or "unknown"
            msg = f"Agent run aborted ({reason}): {error}"
        else:
            error_class = "sdk_error"
            msg = f"Agent SDK error: {error}"
        # The shim's refusal reaches only stderr; the run's error must carry it.
        msg = "\n".join([msg, *refusal_lines(sdk_run.stderr_lines)])
        self._log.error(
            "agent_sdk_error",
            error=error_text(error),
            error_class=error_class,
            error_type=stream.last_assistant_error,
            stderr=stderr_detail[:2000] if stderr_detail else None,
        )
        return AgentResult(
            output="",
            exit_code=1,
            error=msg,
            error_type=_run_error_type(stream),
            usage_limit=stream.usage_limit,
            metadata=self._run_metadata(stream.result_msg, stream.peak_context_tokens),
            tool_uses=len(stream.tool_names),
        )

    async def aclose(self) -> None:
        """No-op: each run spawns its own SDK subprocess; nothing pooled."""

    async def complete(
        self,
        prompt: str,
        *,
        spawn: Spawn,
        timeout: float = 60,
    ) -> CompletionResult:
        """One-shot completion via Claude Agent SDK — no tools, no MCP."""
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeSDKError,
            ResultMessage,
            query,
        )
        from claude_agent_sdk.types import RateLimitEvent

        # run() settles caps and successes; a completion reports only a refusal
        # (see settle_completion).
        cred = await self.credentials.acquire() if self.credentials is not None else None
        stderr: list[str] = []
        options = replace(
            self._base_options(cred, spawn),
            stderr=stderr.append,
            max_turns=1,
            tools=[],
            disallowed_tools=disallowed_tools_for(
                ToolAccess.RESTRICTED, native_web_search=self._native_web_search
            ),
        )

        # max_turns=1, so the generator ends on its own — nothing to break out
        # of. (``_read_or_cut`` does break early; the SDK supports it, see the
        # run-boundary note there.)
        answer: str | None = None
        metadata: dict[str, str] = {}
        assistant_error: str | None = None
        provider_text = ""
        failure: Exception = RuntimeError("Claude CLI ended without a result")
        try:
            async with asyncio.timeout(timeout):
                async for message in query(prompt=prompt, options=options):
                    if isinstance(message, AssistantMessage) and message.error is not None:
                        assistant_error = message.error
                    elif isinstance(message, RateLimitEvent):
                        self._log_account_usage(cred, message.rate_limit_info)
                    elif isinstance(message, ResultMessage):
                        metadata = _usage_metadata(message, billed=self._api_key is not None)
                        if message.is_error:
                            # The CLI puts the provider's error text in ``result``
                            # — not an answer, and a caller parsing it would read
                            # a refusal as the model's reply.
                            provider_text = message.result or ""
                            self._log.warning(
                                "complete_error_result",
                                error=message.result,
                                api_error_status=message.api_error_status,
                            )
                        else:
                            answer = message.result or ""
        except TimeoutError:
            failure = TimeoutError(f"No answer within {timeout:.1f}s")
        except (OSError, RuntimeError, ClaudeSDKError) as e:
            failure = RuntimeError(str(e))
        # Before raising: a refusal must reach the credentials.
        await settle_completion(
            self.credentials, cred, assistant_error, provider_text or assistant_error or ""
        )
        if answer is not None:
            return CompletionResult(text=answer, metadata=metadata)
        # The provider's own words beat the CLI's exit wrapper around them.
        if provider_text:
            raise RuntimeError(provider_text)
        if refusals := refusal_lines(stderr):
            raise RuntimeError("\n".join([str(failure), *refusals]))
        raise failure

    async def _interrupt_and_drain(self, sdk_run: _SdkRun, client: ClaudeSDKClient) -> None:
        """Abort the CLI's current turn and read through to its ResultMessage.

        Best-effort salvage after a timeout: a CLI that won't answer the
        interrupt costs the drain bound, nothing more.
        """
        try:
            async with asyncio.timeout(_INTERRUPT_DRAIN_SECONDS):
                await client.interrupt()
                async for message in client.receive_response():
                    await self._dispatch(sdk_run, message)
        except Exception as e:
            self._log.warning("sdk_interrupt_drain_failed", error=error_text(e))

    async def _flush_pending_chunks(self, output: EventSink, stream: _StreamState) -> None:
        """Emit stream deltas still buffered when a run is cut, so partial output survives."""
        if stream.thinking_chunks:
            await output.emit(
                ThinkingEvent(
                    content="".join(stream.thinking_chunks),
                    parent_tool_use_id=stream.current_parent_tool_use_id,
                )
            )
        if stream.text_chunks:
            await output.emit(
                TextEvent(
                    content="".join(stream.text_chunks),
                    parent_tool_use_id=stream.current_parent_tool_use_id,
                )
            )

    def _run_metadata(
        self, result_msg: ResultMessage | None, peak_context_tokens: int
    ) -> dict[str, str]:
        """Base metadata for any run, error paths included.

        ``model`` rides along because the peak-context alert sizes its window
        from it, and reads a missing one as the 200k default.
        """
        return {
            "model": self.model,
            **_usage_metadata(result_msg, peak_context_tokens, billed=self._api_key is not None),
        }

    def _log_account_usage(self, cred: Credential | None, info: RateLimitInfo) -> None:
        """Log the subscription usage the CLI reported for a run."""
        self._log.info(
            "account_usage",
            label=cred.label if cred is not None else None,
            status=info.status,
            rate_limit_type=info.rate_limit_type,
            utilization=info.utilization,
            resets_at=info.resets_at,
        )

    def _warn_on_cost_divergence(
        self, result_msg: ResultMessage, ledger: UsageLedger | None
    ) -> None:
        """Warn when the reported cost and the re-priced tokens sit outside the band —
        a sign the two fields have drifted to different scopes again."""
        reported = opt_decimal(result_msg.total_cost_usd)
        if reported is None or reported <= 0 or ledger is None:
            return
        estimated = ledger.cost()
        if estimated is None or estimated <= 0:
            return
        ratio = reported / estimated
        if ratio > _COST_DIVERGENCE_BAND or ratio < 1 / _COST_DIVERGENCE_BAND:
            self._log.warning(
                "cost_token_scope_divergence",
                reported_cost_usd=str(reported),
                estimated_cost_usd=str(estimated),
                ratio=float(ratio),
                model=self.model,
            )

    async def _handle_assistant_message(
        self, message: AssistantMessage, output: EventSink, stream: _StreamState
    ) -> str | None:
        """Emit one assistant turn's content blocks; return its error, if any."""
        # Function-scoped like _dispatch's: importing the SDK at module
        # load pulls in the bundled CLI binary.
        from claude_agent_sdk import TextBlock, ThinkingBlock, ToolUseBlock

        if message.error is not None:
            self._log.error("assistant_error", error_type=message.error)
        for block in message.content:
            if isinstance(block, ToolUseBlock):
                # setdefault: preserve richer labels already
                # resolved in content_block_stop (e.g. Agent).
                stream.tool_names.setdefault(block.id, block.name)
                self._log.debug("tool_call", tool=block.name)
        # A subagent runs in its own window; its turns must not
        # raise the parent's peak.
        if message.usage and not message.parent_tool_use_id:
            turn_context = ModelTally.from_usage(message.usage).reported_input_tokens
            if turn_context > stream.peak_context_tokens:
                stream.peak_context_tokens = turn_context
        # Store content from subagent messages (which arrive as
        # AssistantMessage, not StreamEvent). Top-level messages
        # are already captured by _handle_stream_event.
        if message.parent_tool_use_id:
            ptid = message.parent_tool_use_id
            for block in message.content:
                if isinstance(block, ThinkingBlock) and block.thinking:
                    await output.emit(
                        ThinkingEvent(
                            content=block.thinking,
                            parent_tool_use_id=ptid,
                        )
                    )
                elif isinstance(block, TextBlock) and block.text:
                    await output.emit(
                        TextEvent(
                            content=block.text,
                            parent_tool_use_id=ptid,
                        )
                    )
                elif isinstance(block, ToolUseBlock):
                    tool_name = stream.tool_names.get(block.id, block.name)
                    resolved = _resolve_agent_label(tool_name, block.input)
                    if resolved != tool_name:
                        tool_name = resolved
                        stream.tool_names[block.id] = resolved
                    tool_input = json.dumps(block.input)
                    await output.emit(
                        ToolCallEvent(
                            tool_name=tool_name,
                            tool_call_id=block.id,
                            content=tool_input + "\n",
                            parent_tool_use_id=ptid,
                        )
                    )
        return message.error

    async def _handle_user_message(
        self, message: UserMessage, output: EventSink, stream: _StreamState
    ) -> None:
        """Emit the tool results carried on a user turn."""
        # Function-scoped like _dispatch's: importing the SDK at module
        # load pulls in the bundled CLI binary.
        from claude_agent_sdk import ToolResultBlock

        if isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    if isinstance(block.content, list):
                        full = extract_text_content(block.content)
                    else:
                        full = str(block.content) if block.content else ""
                    tool_name = stream.tool_names.get(block.tool_use_id, "")
                    # Size only: the content is persisted as a cycle event, and a
                    # text preview echoes log greps back into the log they searched.
                    self._log.info(
                        "tool_result",
                        tool_use_id=block.tool_use_id,
                        tool=tool_name,
                        is_error=block.is_error or False,
                        chars=len(full),
                    )
                    if full:
                        result_cls = ToolErrorEvent if block.is_error else ToolResultEvent
                        await output.emit(
                            result_cls(
                                tool_name=tool_name,
                                tool_call_id=block.tool_use_id,
                                content=full,
                                parent_tool_use_id=message.parent_tool_use_id,
                            )
                        )
        else:
            self._log.debug(
                "user_message_string_content",
                preview=str(message.content)[:200],
            )

    async def _handle_task_notification(
        self, message: TaskNotificationMessage, sdk_run: _SdkRun, task_type: str | None
    ) -> None:
        """Log a background task's status and surface its report."""
        # A failed background shell is the agent's own command exiting non-zero,
        # and a stopped task one the run stopped — both already in the agent's stream.
        if message.status == "failed" and task_type != "local_bash":
            log_fn = self._log.warning
        elif message.status in ("failed", "stopped"):
            log_fn = self._log.info
        else:
            log_fn = self._log.debug
        log_fn(
            "task_notification",
            task_id=message.task_id,
            task_type=task_type,
            tool_use_id=message.tool_use_id,
            status=message.status,
            summary=message.summary[:200],
        )
        # The summary is the task's result (a subagent's report), the text the CLI
        # hands the agent; output_file can still hold an interim one. The formatter
        # labels the event from the launching Agent call's tool_use_id.
        if not message.summary:
            return
        parent = message.tool_use_id
        if message.status == "completed":
            await sdk_run.output.emit(TextEvent(content=message.summary, parent_tool_use_id=parent))
        else:
            content = f"({message.status}) {message.summary}"
            await sdk_run.output.emit(ErrorEvent(content=content, parent_tool_use_id=parent))

    async def _handle_stream_event(
        self,
        message: StreamEvent,
        sink: EventSink,
        stream: _StreamState,
    ) -> None:
        """Process a streaming event — forward typed blocks and content to the sink."""
        event: dict[str, Any] = message.event
        sdk_event_type = event.get("type", "")
        parent_id: str | None = message.parent_tool_use_id

        if sdk_event_type == "content_block_start":
            content_block = event.get("content_block", {})
            block_type = content_block.get("type", "")
            stream.reset()

            if block_type == "tool_use":
                tool_name = content_block.get("name", "unknown")
                tool_id = content_block.get("id", "")
                stream.tool_names[tool_id] = tool_name
                stream.current_tool_id = tool_id
                stream.current_parent_tool_use_id = parent_id
                self._log.info("tool_call_starting", tool=tool_name)
            elif block_type in ("thinking", "text"):
                # Accumulate deltas; emit the completed block at content_block_stop.
                stream.current_parent_tool_use_id = parent_id

        elif sdk_event_type == "content_block_delta":
            delta = event.get("delta", {})
            delta_type = delta.get("type", "")

            if delta_type == "text_delta":
                text = delta.get("text", "")
                if text:
                    stream.text_chunks.append(text)
            elif delta_type == "thinking_delta":
                text = delta.get("thinking", "")
                if text:
                    stream.thinking_chunks.append(text)
            elif delta_type == "input_json_delta":
                stream.tool_input_chunks.append(delta.get("partial_json", ""))

        elif sdk_event_type == "content_block_stop":
            if stream.thinking_chunks:
                content = "".join(stream.thinking_chunks)
                self._log.debug("thinking", text=content)
                await sink.emit(
                    ThinkingEvent(
                        content=content,
                        parent_tool_use_id=stream.current_parent_tool_use_id,
                    )
                )
            if stream.text_chunks:
                content = "".join(stream.text_chunks)
                self._log.debug("agent_text", text=content)
                await sink.emit(
                    TextEvent(
                        content=content,
                        parent_tool_use_id=stream.current_parent_tool_use_id,
                    )
                )
            if stream.tool_input_chunks:
                tool_input = "".join(stream.tool_input_chunks)
                self._log.debug("tool_call_input", input=tool_input)
                # Resolve subagent label for Agent tool calls before writing — a
                # labeled "<type>: <description>" beats the bare name when multiple
                # subagents run in parallel.
                tool_name = stream.tool_names.get(stream.current_tool_id, "unknown")
                if tool_name == "Agent":
                    try:
                        args = json.loads(tool_input)
                    except json.JSONDecodeError:
                        args = None
                    resolved = _resolve_agent_label(tool_name, args)
                    if resolved != tool_name:
                        tool_name = resolved
                        stream.tool_names[stream.current_tool_id] = resolved
                await sink.emit(
                    ToolCallEvent(
                        tool_name=tool_name,
                        tool_call_id=stream.current_tool_id,
                        content=tool_input + "\n",
                        parent_tool_use_id=stream.current_parent_tool_use_id,
                    )
                )
            stream.reset()
