"""Abstract agent harness protocol."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from printer.agents.subagents.spec import SubagentSpec
    from printer.config import Settings
    from printer.harnesses.custom.openai_auth import OpenAIAuth
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credentials, HarnessCredentials, UsageLimit

import structlog
from pydantic import BaseModel, SecretStr

from printer.harnesses.models import format_run_summary
from printer.mcp.run_context import McpConfig
from printer.support.model_config import check_effort
from printer.support.paths import ensure_session_workspace
from printer.support.sandbox import Spawn
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentErrorType, AgentHarnessType, ToolAccess
from printer.tracking.models import CycleEvent, RunModel, SummaryEvent

# Hard ceiling: kill agent if no stream events for this many seconds.
STALL_TIMEOUT = 900.0

# Expected transient errors from agent harnesses. run_role_agent catches these (not
# re-raised) and records the run failed, so a harness hiccup doesn't kill its caller.
EXPECTED_AGENT_ERRORS = (OSError, TimeoutError, RuntimeError)


class EventSink(Protocol):
    """Receives typed events from agent harnesses.

    One :class:`CycleEvent` per call; each event is persisted as a single row
    in the ``cycle_events`` table. Harnesses accumulate streaming deltas
    locally and emit the completed event at the block boundary.
    """

    async def emit(self, event: CycleEvent) -> None: ...


def extract_text_content(content: list[dict[str, Any]]) -> str:
    """Extract text from MCP content blocks, falling back to JSON.

    MCP tool results use ``[{"type": "text", "text": "..."}]`` format.
    This pulls out the text values so the dashboard shows readable output
    instead of raw JSON wrapper.
    """
    texts = [
        item.get("text", "")
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    return "\n".join(texts) if texts else json.dumps(content)


# ── Shared harness helpers ────────────────────────────────────────────────────


def resolve_workspace(session_id: str, workspace: Path | None) -> Path:
    """A run's working directory: *workspace* when given, else the session's own."""
    return workspace if workspace is not None else ensure_session_workspace(session_id)


def require_output_slot(
    output_model: type[BaseModel] | None, output_capture: OutputCapture | None
) -> None:
    """Raise unless a ``submit_output`` harness got its output model and capture slot
    together: a model without a slot can't reach the tool, and a slot without a
    model has no shape to ask for."""
    if (output_model is None) != (output_capture is None):
        raise RuntimeError("output_model and output_capture come together, for submit_output")


# ── Structured-output submission ─────────────────────────────────────────────

# Re-prompts to send when the agent ends a turn without calling submit_output,
# before the cycle fails. Matches Claude Code's own MAX_STRUCTURED_OUTPUT_RETRIES.
MAX_OUTPUT_CONTINUATIONS = 5


def continuation_prompt() -> str:
    """Nudge sent when the agent ended its turn without submitting final output."""
    from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME

    return (
        f"You did not call {SUBMIT_FN_NAME}. Call it now with your final structured "
        f"output — the tool's `output` argument schema describes the exact shape — then "
        f"end your turn."
    )


def submit_output_system_prompt(
    model_cls: type[BaseModel],
    operator_prompt: str,
    *,
    tool_name: str | None = None,
    yield_waits_for_tasks: bool = False,
) -> str:
    """Operator prompt + instructions to submit final output via ``submit_output``.

    The tool advertises the per-session schema on its own ``output`` argument, so
    the shape isn't repeated here. ``tool_name`` overrides the agent-facing tool
    name — the SDK sees the ``mcp__…`` prefixed name (the default), while
    the custom harness calls the raw ``submit_output`` over its own MCP client.
    ``yield_waits_for_tasks`` is for harnesses where ending the turn is how the
    agent waits for its native background work (the runtime delivers the result
    in a new turn), so the no-early-stop rule carries that one exception.
    """
    from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME, SUBMIT_TOOL_NAME

    call_name = tool_name or SUBMIT_TOOL_NAME
    wait_note = (
        " — the one exception is a background subagent or command you started that "
        "is still running: end your turn, and its result is delivered to you"
        if yield_waits_for_tasks
        else ""
    )
    submit_instructions = (
        f"\n\n## Submitting your final output\n\n"
        f"When your turn is complete, you MUST call the MCP tool "
        f"`{call_name}` exactly once. Its `output` argument is a "
        f"`{model_cls.__name__}` object — the tool's own input schema describes "
        f"the exact shape. The server validates against it; invalid input is "
        f"returned as a tool error so you can correct it and resubmit within "
        f"the same turn. Do not end your turn until the {SUBMIT_FN_NAME} "
        f'call returns `{{"ok": true}}`{wait_note} — then end your turn. The submitted '
        f"report is the only record your next wake reads: anything you do "
        f"after it still executes and stays in this cycle's event log, but "
        f"is not in that report, so finish your notes and any cleanup first. "
        f"If tasks you spawned are "
        f"still running, the first call returns their list instead — fold "
        f"them in, or call again to finalize without them."
    )
    if operator_prompt:
        return operator_prompt.rstrip() + submit_instructions
    return submit_instructions


@dataclass
class UsageCapture:
    """Live token/cost tally for a run in flight.

    Harnesses that stream usage overwrite ``metadata`` (same string-keyed
    shape as ``AgentResult.metadata``) as responses arrive. Callers read it
    when a run is killed — hard timeout, shutdown cancellation — before a
    final result could report totals; the salvaged figures are floors.
    """

    metadata: dict[str, str] = field(default_factory=dict)


# Error types that say the provider rejected the account rather than the request.
CREDENTIAL_ERROR_TYPES: frozenset[str] = frozenset({AgentErrorType.RATE_LIMIT, AgentErrorType.AUTH})
# Error types for a run that ended on the agent's own account rather than the provider's.
OWN_ERROR_TYPES: frozenset[str] = frozenset({AgentErrorType.TIMEOUT, AgentErrorType.MISSING_OUTPUT})


@dataclass
class AgentResult:
    """What one harness run returned."""

    output: str
    exit_code: int = 0
    error: str = ""
    error_type: str = ""  # an AgentErrorType, or a provider's own kind; empty for none
    # Provider-reported seconds until a rate limit lifts (Retry-After header /
    # usage-cap reset). None when the provider gave no hint.
    retry_after_s: float | None = None
    # What the provider said of the usage limit that refused a request in this run,
    # when it said; for the operator's view of the account.
    usage_limit: UsageLimit | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    # Structured output (BaseModel instance — CycleReport, WatcherCheckResult, etc.)
    structured_output: BaseModel | None = None

    # Tools the run invoked, on every exit path including errors — ``0`` means it
    # caused no side effects. ``None`` when the harness doesn't report it, which
    # callers must read as "unknown", never as zero.
    tool_uses: int | None = None

    @property
    def exited_clean(self) -> bool:
        """The harness process exited normally.

        False for timeout/stall/abort even when the run's work completed first —
        so a caller asking "did this produce usable work" wants
        ``structured_output``, not this.
        """
        return self.exit_code == 0

    @property
    def is_rate_limited(self) -> bool:
        return self.error_type == AgentErrorType.RATE_LIMIT

    @property
    def is_auth_rejected(self) -> bool:
        """The provider refused the credential itself — revoked, org-blocked, or
        unbilled — rather than this request."""
        return self.error_type == AgentErrorType.AUTH

    @property
    def is_transient(self) -> bool:
        """The provider failed server-side and its own retries didn't clear it — a
        later attempt may succeed; nothing about this session or account is wrong."""
        return self.error_type == AgentErrorType.TRANSIENT


@dataclass(frozen=True)
class CompletionResult:
    """Result of a one-shot ``complete()`` call.

    ``metadata`` carries cost/token fields in the same string-keyed shape as
    ``AgentResult.metadata`` (``cost_usd``, ``input_tokens``, ``output_tokens``,
    ``cache_read_input_tokens``, ``cache_creation_input_tokens``) so callers can
    parse it with ``TokenMetrics.from_metadata``. Harnesses that can't report
    cost leave it empty.
    """

    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def require_trading_or_result(mcp_config: McpConfig) -> tuple[str, str] | AgentResult:
    """``(url, bearer)`` from a trading config, or a config-error ``AgentResult``.

    Used by harnesses that must connect to the trading MCP themselves
    (scripted, custom). Centralises the empty-config → ``AgentResult`` translation.
    """
    try:
        return mcp_config.require_trading()
    except ValueError as e:
        return AgentResult(output="", exit_code=1, error=str(e), error_type=AgentErrorType.CONFIG)


async def emit_summary(
    emit: Callable[[CycleEvent], Awaitable[None]],
    *,
    duration_ms: int | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cost_usd: Decimal | None = None,
    num_turns: int | None = None,
    peak_context_tokens: int = 0,
    compactions: int = 0,
    compaction_attempts: int = 0,
) -> None:
    """Emit the post-run :class:`SummaryEvent`, swallowing only transient sink I/O.

    Post-cycle bookkeeping: a sink hiccup must not fail a cycle whose structured
    output is already parsed. A real bug still surfaces, and CancelledError still
    propagates so a cancelled cycle unwinds cleanly.

    The fields mirror :func:`format_run_summary` rather than forwarding
    ``**kwargs`` — passing them through as ``Any`` would make a renamed field a
    runtime TypeError, and TypeError is not one of the suppressed types, so it
    would kill the cycle at the very end.

    Takes the emit callable rather than the sink so harnesses that serialize
    their own emits (the custom runner holds a lock) can pass theirs.
    """
    with contextlib.suppress(OSError, TimeoutError):
        await emit(
            SummaryEvent(
                content=format_run_summary(
                    duration_ms=duration_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_input_tokens=cache_read_input_tokens,
                    cost_usd=cost_usd,
                    num_turns=num_turns,
                    peak_context_tokens=peak_context_tokens,
                    compactions=compactions,
                    compaction_attempts=compaction_attempts,
                )
            )
        )


async def run_with_timeout(
    coro: Coroutine[Any, Any, AgentResult],
    *,
    timeout: float | None,
    log: structlog.stdlib.BoundLogger,
) -> AgentResult:
    """Await *coro*, turning a timeout into a failed :class:`AgentResult`.

    Cancellation propagates untouched — a cancelled run is the caller shutting
    down, not the harness failing, and callers distinguish the two.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except TimeoutError:
        log.error("agent_timeout", timeout=timeout)
        return AgentResult(
            output="",
            exit_code=1,
            error=f"Agent timed out after {timeout}s",
            error_type=AgentErrorType.TIMEOUT,
        )
    except asyncio.CancelledError:
        log.info("agent_cancelled")
        raise


def run_model(harness: AgentHarness) -> RunModel:
    """What *harness* runs, as recorded on each of its runs."""
    return RunModel(harness.harness_type.value, harness.model, harness.effort)


def load_harness_credentials(settings: Settings) -> dict[AgentHarnessType, Credentials]:
    """The sign-ins harnesses draw from. With an API key set there is no Claude
    sign-in: every Claude run bills the key."""
    from printer.support.credentials import credentials_from_env

    credentials = credentials_from_env()
    if settings.has_anthropic_api_key:
        credentials.pop(AgentHarnessType.CLAUDE_AGENT_SDK, None)
    return credentials


def create_harness(
    harness_type: AgentHarnessType,
    model: str,
    effort: str,
    *,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    script_class: type | None = None,
    script_config: dict[str, Any] | None = None,
    native_web_search: bool,
    claude_api_key: SecretStr | None,
    openai_auth: OpenAIAuth | None,
) -> AgentHarness:
    """Instantiate the appropriate agent harness from type + model config.

    ``background_tasks`` is only used by CustomHarness. ``credentials`` maps
    harness type → its shared sign-in; the harness for this type gets its own
    (``None`` if it takes none or none is configured). ``script_class``/
    ``script_config`` are required for SCRIPTED and ignored otherwise.
    ``native_web_search`` (``Settings.native_web_search``) off removes the model
    provider's built-in web search. ``claude_api_key``
    (``Settings.anthropic_api_key``), when set, is what a Claude harness bills
    in place of its sign-in. ``openai_auth`` is the process's one OpenAI auth
    (``load_openai_auth``), which a custom_openai harness requires. Raises
    ``ValueError`` for an effort the harness can't take.
    """
    from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
    from printer.harnesses.codex import CodexHarness
    from printer.harnesses.noop import NoOpHarness

    check_effort(harness_type, effort, where=f"model {model}")
    match harness_type:
        case AgentHarnessType.CLAUDE_AGENT_SDK:
            return ClaudeAgentSdkHarness(
                model=model,
                effort=effort,
                credentials=(credentials or {}).get(harness_type),
                native_web_search=native_web_search,
                api_key=claude_api_key,
            )
        case AgentHarnessType.CODEX:
            return CodexHarness(model=model, effort=effort, native_web_search=native_web_search)
        case AgentHarnessType.NOOP:
            return NoOpHarness(model=model, effort=effort)
        case AgentHarnessType.CUSTOM_OPENAI:
            from printer.harnesses.custom.harness import CustomHarness

            if openai_auth is None:
                raise ValueError("a custom_openai harness needs the process's OpenAI auth")
            return CustomHarness(
                harness_type=harness_type,
                model=model,
                effort=effort,
                openai_auth=openai_auth,
                background_tasks=background_tasks,
                native_web_search=native_web_search,
            )
        case AgentHarnessType.SCRIPTED:
            from printer.harnesses.scripted import ScriptedHarness

            if script_class is None:
                raise ValueError("SCRIPTED harness requires script_class")
            return ScriptedHarness(script_class=script_class, config=script_config or {})
        case _:
            msg = f"Unknown harness: {harness_type}"
            raise ValueError(msg)


class AgentHarness(Protocol):
    """Protocol for pluggable agent harnesses.

    Implementations wrap different agent runtimes (the Claude Agent SDK, the
    Codex CLI, a direct API loop, scripted Python) behind a common interface.
    The MCP server config and tools stay the same — only the agent runtime
    changes.
    """

    harness_type: AgentHarnessType
    model: str
    effort: str
    # The sign-in this harness settles each run's outcome with, or None if it takes
    # none. The orchestrator asks it how long to wait after a cap.
    credentials: Credentials | None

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
        # The run bearer's notice board. A harness that owns its agent loop
        # takes ownership (setting ``native_delivery``) and injects due notices
        # into the conversation itself; the rest ignore this arg and the MCP
        # tool-result carrier delivers instead.
        notices: RunNotices | None = None,
        # Live spend tally, overwritten as usage streams in. Harnesses that
        # can't observe mid-run usage leave it untouched.
        usage_capture: UsageCapture | None = None,
    ) -> AgentResult:
        """Run an agent session with the given prompt and MCP tool config.

        Args:
            prompt: The cycle context prompt (dynamic data).
            mcp_config: Trading MCP server config (or ``McpConfig.empty()``).
            session_id: Session ID for workspace isolation.
            spawn: The run's Landlock policy and env; a harness that starts a
                process runs it through ``spawn.cli``/``spawn.command``.
            tool_access: Controls native tool availability. RESTRICTED (default)
                blocks Bash/Write/Edit. UNRESTRICTED enables all tools.
                READ_ONLY blocks Write/Edit.
            output: Event sink for streaming output. Harnesses build a
                typed :class:`CycleEvent` and call ``output.emit(event)`` —
                one event per block.
            timeout: Maximum seconds for the agent session (None = no limit).
            system_prompt: Static rules appended to the harness's system prompt.
            output_model: Pydantic model class for structured output parsing.
                None runs raw text: the result carries no structured output.
            output_capture: Where the ``submit_output`` MCP tool writes the
                validated report on a harness whose type ``needs_output_model``.
                Callers pass a slot, with an MCP bearer, exactly when they pass
                an ``output_model`` to such a harness. A native-channel harness
                (Codex) ignores it and parses its own schema output into
                ``AgentResult.structured_output``.
            subagents: Subagent specs to register with the agent runtime.
            workspace: Override the cwd/workspace path. Caller owns cleanup.

        Returns:
            AgentResult with the agent's output text and status.
        """
        ...

    async def aclose(self) -> None:
        """Release long-lived resources (e.g. pooled HTTP clients). Called once
        at session teardown; no-op for harnesses without pooled state.
        """
        ...

    async def complete(
        self,
        prompt: str,
        *,
        spawn: Spawn,
        timeout: float = 60,
    ) -> CompletionResult:
        """One-shot text completion — same model and auth, no tools.

        Used for lightweight tasks like summarization where a full agent
        session with MCP tools is unnecessary. The returned
        :class:`CompletionResult` carries the model's answer plus cost/token
        metadata (empty when the harness can't report it).

        Raises when no answer arrives — provider error, refused or capped
        account, timeout, missing CLI — with the reason as its message, so a
        returned text is always the model's own. Callers that can do without
        the answer catch and fail open.
        """
        ...
