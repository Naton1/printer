"""Role agents: every agent run other than the main cycle.

The light and deep dreams, the dream screen, the watcher's checks, the advisor,
the optimizer, the ops monitor and scripted ``run_agent``
sub-agents all run through run_role_agent. It follows the same path as
core/cycle.run_cycle (register a bearer, prepare subagents, run the harness,
salvage a submitted report, record the run), with these differences:

  - the run has only an ``agent_runs`` row (a cycle has both);
  - it runs in a per-run workspace, deleted afterwards;
  - its MCP identity (``RoleTools.run_context``) is built by the caller, with
    mcp/run_context.py's builders: build_watcher_context for the watcher,
    build_sleep_agent_context for the dreams (through DreamDeps.tools_for,
    agents/sleep/dream_deps.py), and build_role_call_context for the advisor,
    optimizer and ops monitor. Scripted ``run_agent`` sub-agents derive
    theirs from the calling run's context. The main cycle's comes from
    core/cycle._build_run_context instead;
  - a failure is recorded on its row and never counts toward the session's
    failure streaks.
"""

from __future__ import annotations

import asyncio
import shutil
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel
from structlog.stdlib import BoundLogger

from printer.agents.subagents.effective import get_effective_subagents
from printer.agents.subagents.spec import SubagentSpec
from printer.harnesses.base import (
    EXPECTED_AGENT_ERRORS,
    AgentHarness,
    AgentResult,
    UsageCapture,
    run_model,
)
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    OutputCapture,
    RunContextRegistry,
    prepared_subagents,
    registered_run_context,
    warn_deadline,
)
from printer.mcp.tools.meta.background_tasks import ensure_run_tools_allowed
from printer.support.admission import CompletionPool, QueueTimeoutError
from printer.support.paths import ensure_session_workspace
from printer.support.sandbox import agent_spawn
from printer.support.types import AgentErrorType, AgentRole, ToolAccess
from printer.support.utils import format_stored_prompt
from printer.tracking._runs import AgentRunHandle, TokenMetrics
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore

if TYPE_CHECKING:
    from printer.config import Settings
    from printer.core.strategy import Strategy
    from printer.mcp.notices import RunNotices


@dataclass(frozen=True, slots=True)
class RoleRunResult[T: BaseModel]:
    """Outcome of a :func:`run_role_agent` call.

    ``parsed`` is ``None`` when the harness raises an expected error, fails to
    produce structured output, returns an instance of a different model, or
    when the caller passed ``output_model=None``. ``output`` is the raw text
    output from the harness (empty for harnesses that route everything through
    structured output). ``success`` means the run produced its deliverable —
    the parsed model for a structured run, a clean exit for a raw-text one — so
    it can be True alongside a non-empty ``error`` when the harness died after
    delivering. ``run_id`` is always set so callers can persist domain rows
    referencing it.
    """

    parsed: T | None
    run_id: str
    success: bool
    output: str = ""
    error: str | None = None
    # The harness's ``AgentResult.error_type`` ("" when uncategorized).
    error_type: str = ""

    @property
    def rate_limited(self) -> bool:
        """The harness reported a provider capacity cap — callers must not retry
        sooner on these; the account's cooldown is the recovery path."""
        return self.error_type == AgentErrorType.RATE_LIMIT


@dataclass(frozen=True, slots=True)
class RoleRunSpec[T: BaseModel]:
    """What a role run does: its role and the harness it runs on, its prompts,
    the model its output must parse into (None for raw text), its time budget,
    and its built-in tool access."""

    role: AgentRole
    harness: AgentHarness
    user_prompt: str
    system_prompt: str
    output_model: type[T] | None
    timeout: float
    tool_access: ToolAccess = ToolAccess.RESTRICTED


@dataclass(frozen=True, slots=True)
class RoleTools:
    """A role run's MCP tools: *run_context*, registered on *registry* and
    served at *mcp_http_url*. A run without one gets no MCP tools."""

    run_context: AgentRunContext
    registry: RunContextRegistry
    mcp_http_url: str


def _failure_status(stop_requested: asyncio.Event | None) -> AgentRunStatus:
    """``CANCELLED`` if the run failed after a stop was requested, else ``FAILED``.

    A sleep agent whose MCP connection fails because the process is mid-deploy
    is a benign interruption — the run is abandoned and re-executed on resume,
    not a real fault — so it should not be recorded as a failure.
    """
    if stop_requested is not None and stop_requested.is_set():
        return AgentRunStatus.CANCELLED
    return AgentRunStatus.FAILED


def _record_failure(
    run: AgentRunHandle,
    log: BoundLogger,
    role: AgentRole,
    *,
    stop_requested: asyncio.Event | None,
    failure_event: str,
    error: str | None,
) -> None:
    """Stamp the run's terminal status and error, logging at the matching level.

    A failure after a stop request logs at info under ``role_agent_cancelled_shutdown``;
    a genuine failure logs at warning under *failure_event*. Stamping both fields
    here keeps the status/error pairing from drifting per call site.
    """
    status = _failure_status(stop_requested)
    run.status = status
    run.error = error
    if status is AgentRunStatus.CANCELLED:
        log.info("role_agent_cancelled_shutdown", role=role.value, error=error)
    else:
        log.warning(failure_event, role=role.value, error=error)


async def run_role_agent[T: BaseModel](
    *,
    spec: RoleRunSpec[T],
    session_id: str,
    cycle_id: str | None,
    settings: Settings,
    store: TrackingStore,
    log: BoundLogger,
    tools: RoleTools | None = None,
    strategy: Strategy | None = None,
    extra_subagent_context: str | None = None,
    subagents: Sequence[SubagentSpec] | None = None,
    run_id: str | None = None,
    parent_run_id: str | None = None,
    stop_requested: asyncio.Event | None = None,
    now: datetime | None = None,
) -> RoleRunResult[T]:
    """Run a role agent inside a tracked ``agent_run`` with optional MCP run context.

    The run is always persisted — failures mark ``status=failed`` and the
    helper never re-raises ``EXPECTED_AGENT_ERRORS``.  With *tools*, the run
    context's ``run_id`` is overwritten with the helper-allocated id so MCP tool
    calls attribute to this run.  Pass ``strategy=None`` for global agents (ops monitor) — used
    only to filter effective subagent specs.  A spec with ``output_model=None``
    returns the harness's raw text output (e.g. scripted ``run_agent`` when no
    schema is requested).  Pass ``now`` when the prompt carries an instant of the
    caller's own, so the subagents are told the same date; they read the real
    clock otherwise.
    """
    if subagents is None:
        subagents = get_effective_subagents(settings, strategy, role=spec.role)

    async with store.agent_run(
        agent_type=spec.role,
        session_id=session_id,
        cycle_id=cycle_id,
        prompt=format_stored_prompt(spec.system_prompt, spec.user_prompt),
        run_id=run_id,
        parent_run_id=parent_run_id,
        run_model=run_model(spec.harness),
    ) as run:
        # Per-run workspace so concurrent role-agent launches don't share a
        # working directory.
        role_workspace = ensure_session_workspace(run.id)
        # Streamed-usage tally the harness fills in as the run burns tokens.
        # A run killed mid-flight (hard timeout, shutdown cancellation) never
        # delivers final metadata — this is what's left to record.
        usage_capture = UsageCapture()
        try:
            async with _run_context_scope(
                tools=tools,
                output_model=spec.output_model,
                timeout=spec.timeout,
                confined_shell=settings.agent_sandbox
                and spec.tool_access is not ToolAccess.RESTRICTED,
                subagents=subagents,
                extra_subagent_context=extra_subagent_context,
                run_id=run.id,
                store=store,
                settings=settings,
                now=now,
            ) as scope:
                result = await spec.harness.run(
                    prompt=spec.user_prompt,
                    mcp_config=scope.mcp_config,
                    session_id=session_id,
                    spawn=agent_spawn(
                        settings, spec.role, session_id=session_id, run_workspace=role_workspace
                    ),
                    tool_access=spec.tool_access,
                    output=run.writer,
                    timeout=spec.timeout,
                    system_prompt=spec.system_prompt,
                    output_model=spec.output_model,
                    subagents=scope.subagents,
                    workspace=role_workspace,
                    output_capture=scope.output_capture,
                    notices=scope.notices,
                    usage_capture=usage_capture,
                )
                # Salvage an already-submitted (validated) result from a failed
                # run (timeout/stall/provider error), matching the cycle path.
                if result.structured_output is None and scope.output_capture is not None:
                    result.structured_output = scope.output_capture.value
        except EXPECTED_AGENT_ERRORS as e:
            _record_failure(
                run,
                log,
                spec.role,
                stop_requested=stop_requested,
                failure_event="role_agent_failed",
                error=str(e),
            )
            return RoleRunResult(parsed=None, run_id=run.id, success=False, error=str(e))
        finally:
            shutil.rmtree(role_workspace, ignore_errors=True)
            # Salvage floor for every exit that never delivers final metadata —
            # hard timeout, harness raise, and shutdown cancellation alike. The
            # store's context manager persists it after this unwinds.
            run.token_metrics = TokenMetrics.from_metadata(usage_capture.metadata)
            # Only the ledger's owning bearer records it — a delegate row
            # would double-count the shared tree.
            if tools is not None and not tools.run_context.delegated:
                run.budget_metrics = tools.run_context.tool_budget.to_metrics()

        return _finish_role_run(run, result, spec, stop_requested=stop_requested, log=log)


def _finish_role_run[T: BaseModel](
    run: AgentRunHandle,
    result: AgentResult,
    spec: RoleRunSpec[T],
    *,
    stop_requested: asyncio.Event | None,
    log: BoundLogger,
) -> RoleRunResult[T]:
    """Record a run that returned and classify it: a raw-text run by its exit,
    a structured run by whether its deliverable parsed."""
    # A completed run's own totals are authoritative when present.
    final_metrics = TokenMetrics.from_metadata(result.metadata)
    if final_metrics is not None:
        run.token_metrics = final_metrics
    output_model = spec.output_model
    parsed: T | None = None
    error = result.error
    if output_model is None:
        success = result.exited_clean
        if not success:
            _record_failure(
                run,
                log,
                spec.role,
                stop_requested=stop_requested,
                failure_event="role_agent_unclean_exit",
                error=error,
            )
    elif isinstance(result.structured_output, output_model):
        # The deliverable landed; a teardown failure after it doesn't unmake it.
        parsed = result.structured_output
        run.result_json = parsed.model_dump_json()
        success = True
    else:
        success = False
        error = error or "No structured output produced"
        _record_failure(
            run,
            log,
            spec.role,
            stop_requested=stop_requested,
            failure_event="role_agent_no_structured_output",
            error=error,
        )
    return RoleRunResult(
        parsed=parsed,
        run_id=run.id,
        output=result.output,
        success=success,
        error=error,
        error_type=result.error_type,
    )


async def run_tracked_completion(
    *,
    store: TrackingStore,
    harness: AgentHarness,
    role: AgentRole,
    run_context: AgentRunContext,
    settings: Settings,
    prompt: str,
    timeout: float,
    stored_prompt: str,
    log: BoundLogger,
    fail_log: str,
    pool: CompletionPool,
) -> str | None:
    """One-shot ``harness.complete()`` recorded as a child agent_run.

    The one-shot analog of :func:`run_role_agent`: links the completion to its
    caller via ``parent_run_id`` so its otherwise-invisible cost is attributed to
    the triggering cycle/run. Returns the completion text, or ``None`` (the row
    marked failed with the reason) so callers can fail open.

    *timeout* bounds the whole call, queueing included: waiting for a pool slot
    eats into the budget the completion then gets, so a caller's deadline means
    the same thing whether or not the pool was busy.

    Recording is best-effort — a tracking-store write failure never propagates;
    it falls back to whatever the completion already produced.
    """
    result: str | None = None
    try:
        async with store.agent_run(
            agent_type=role,
            session_id=run_context.session_id,
            cycle_id=run_context.cycle_id,
            prompt=stored_prompt,
            parent_run_id=run_context.run_id,
            run_model=run_model(harness),
        ) as run:
            try:
                async with _completion_slot(pool, harness, timeout) as remaining:
                    spawn = agent_spawn(settings, role, session_id=run_context.session_id)
                    completion = await harness.complete(prompt, spawn=spawn, timeout=remaining)
            except QueueTimeoutError:
                run.status = AgentRunStatus.FAILED
                run.error = f"No completion slot came free within {timeout:.0f}s"
                log.warning(
                    "completion_queue_timeout", role=role, timeout=timeout, limit=pool.limit
                )
                return None
            except Exception as e:
                run.status = AgentRunStatus.FAILED
                run.error = str(e) or type(e).__name__
                # A provider failure explains itself; anything else is a bug worth its traceback.
                log.warning(
                    fail_log, error=run.error, exc_info=not isinstance(e, EXPECTED_AGENT_ERRORS)
                )
                return None
            run.token_metrics = TokenMetrics.from_metadata(completion.metadata)
            result = completion.text
    except Exception:
        log.warning("tracked_completion_record_failed", exc_info=True)
    return result


@asynccontextmanager
async def _completion_slot(
    pool: CompletionPool, harness: AgentHarness, timeout: float
) -> AsyncIterator[float]:
    """Hold a pool slot for the completion, yielding its remaining time budget.

    Harnesses that don't spawn a process cost nothing to run concurrently, so
    they skip the pool rather than queueing behind CLI spawns.
    """
    if not harness.harness_type.spawns_subprocess:
        yield timeout
        return
    deadline = time.monotonic() + timeout
    async with pool.slot(timeout=timeout):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise QueueTimeoutError
        yield remaining


class _RunScope(NamedTuple):
    """What a role run's harness call gets from its run-context scope."""

    mcp_config: McpConfig
    subagents: Sequence[SubagentSpec]
    output_capture: OutputCapture | None
    notices: RunNotices | None


@asynccontextmanager
async def _run_context_scope(
    *,
    tools: RoleTools | None,
    output_model: type[BaseModel] | None,
    timeout: float,
    confined_shell: bool,
    subagents: Sequence[SubagentSpec],
    extra_subagent_context: str | None,
    run_id: str,
    store: TrackingStore,
    settings: Settings,
    now: datetime | None,
) -> AsyncIterator[_RunScope]:
    """Yield the harness call's MCP config, prepared subagents, capture slot and
    notice board (None on the no-tool path). Harnesses with a native carrier
    consume the notice board.

    A run without tools takes no subagents: each needs a bearer of its own.
    The ``output_capture`` is a fresh slot only when ``output_model`` is set
    (structured output requested) — None on the no-tool path and for raw-text
    runs, where ``submit_output`` is hidden anyway — as ``AgentHarness.run``'s
    output rule requires.
    """
    if tools is None:
        if subagents:
            raise ValueError("A role run without MCP tools can't carry subagents")
        await store.update_agent_run(run_id, exposed_tools=[])
        yield _RunScope(
            mcp_config=McpConfig.empty(), subagents=[], output_capture=None, notices=None
        )
        return
    run_context_registry = tools.registry
    # Allocate a capture slot only when structured output is requested. A slot
    # without an output_model would make submit-routing harnesses force a tool
    # that's hidden (submit_output requires output_model) — a raw-text run must
    # stay raw-text.
    capture = OutputCapture() if output_model is not None else None
    run_context = tools.run_context
    bound_run_context = ensure_run_tools_allowed(
        replace(
            run_context,
            # Every tool-enabled role run gets a warn-mode wrap-up point from
            # its own budget, so a run nearing its hard timeout is nudged to
            # finalize instead of being killed mid-work. Callers that pre-set
            # a deadline (deep dreams, block mode) pass through untouched.
            soft_deadline=(
                warn_deadline(timeout)
                if run_context.soft_deadline is None
                else run_context.soft_deadline
            ),
            run_id=run_id,
            output_model=output_model,
            output_capture=capture,
        ),
        has_subagents=bool(subagents),
    )
    async with (
        registered_run_context(
            run_context_registry, bound_run_context, tools.mcp_http_url, settings=settings
        ) as (
            token,
            managed_mcp,
        ),
        prepared_subagents(
            run_context_registry,
            bound_run_context,
            subagents,
            settings=settings,
            confined_shell=confined_shell,
            extra_context=extra_subagent_context,
            now=now,
        ) as ready_subagents,
    ):
        await store.update_agent_run(
            run_id, exposed_tools=sorted(run_context_registry.allowed_tools(token))
        )
        yield _RunScope(
            mcp_config=managed_mcp,
            subagents=ready_subagents,
            output_capture=capture,
            notices=run_context_registry.notices(token),
        )
