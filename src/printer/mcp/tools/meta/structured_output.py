"""``submit_output`` MCP tool — the structured-output channel for harnesses
that route their final output through a tool call
(``AgentHarnessType.needs_output_model``). Validates against
``session.output_model`` so the agent gets immediate feedback on a bad
payload, then writes the first valid value into the session's
``OutputCapture`` slot for the harness to read. Later calls in the same run
leave it alone. Auto-hidden via ``REQUIRES_OUTPUT_MODEL_TAG``."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field, ValidationError

from printer.mcp.auth import (
    LOCAL_READ,
    REQUIRES_OUTPUT_MODEL_TAG,
    resolve_run_context_from_request,
    tool_spec,
)
from printer.mcp.errors import BenignToolError
from printer.mcp.run_context import MCP_TOOL_PREFIX, HarnessTask
from printer.mcp.state import get_lifespan_resources
from printer.support.utils import format_duration, format_validation_error

if TYPE_CHECKING:
    from printer.mcp.run_context import AgentRunContext
    from printer.support.task_registry import TaskHandle

logger = structlog.get_logger()

_ALREADY_SUBMITTED = (
    "Already submitted. The report you submitted earlier stands; this call was not recorded."
)


def _inflight_refusal(handles: list[TaskHandle], harness_tasks: dict[str, HarnessTask]) -> str:
    """Agent-facing text for the one-time in-flight-tasks refusal."""
    now = time.monotonic()
    lines: list[str] = []
    for h in handles:
        age = format_duration(int(h.elapsed_seconds))
        lines.append(
            f"- {h.task_id}: {h.subagent_name[:80]} (running {age}; check with task_status)"
        )
    for task_id, t in harness_tasks.items():
        age = format_duration(int(now - t.started_at))
        lines.append(
            f"- {task_id}: {t.task_type}: {t.description[:80]} "
            f"(running {age}; end your turn and its result is delivered to you)"
        )
    return (
        "Not submitted — background tasks you started are still running:\n"
        + "\n".join(lines)
        + "\n\nResults arriving after you submit will not be in this report; they stay "
        "in this cycle's event log, which your introspection subagent can read next "
        "wake. Wait for them, fold them in, then submit — or call submit_output "
        "again now to finalize without them."
    )


# LOCAL_READ — pure validation, no broker mutation. Read-only sessions
# (sleep agents, dry-runs) need to call this.
@tool_spec(LOCAL_READ, tags=REQUIRES_OUTPUT_MODEL_TAG)
async def submit_output(
    output: Annotated[
        dict[str, Any],
        Field(
            description=(
                "Your final structured output for this turn, matching this "
                "argument's schema. The system reads the validated value from "
                "this call to finalize the cycle — call it exactly once, as "
                "the last thing you do."
            ),
        ),
    ],
    ctx: Context,
) -> dict[str, Any]:
    """Submit your final structured output.

    Call this exactly once, as the last thing you do. The ``output`` argument's
    schema is the exact shape to send. Invalid input comes back as a tool
    error, so you can correct it and resubmit in the same turn.

    A successful call finalizes your report — the only record your next wake
    reads, and it cannot be amended afterward. Anything you do after
    submitting still executes and stays in this cycle's event log, but is not
    in that report — so act and save notes first, submit last. If background
    tasks you started are still running, the first call returns their list
    instead of submitting — fold their results in first, or call again to
    finalize without them.
    """
    resources = get_lifespan_resources(ctx)
    session = resolve_run_context_from_request(resources.registry)
    # Auth filters gate these at runtime; explicit raises survive a regression.
    if session is None:
        msg = "submit_output called without a valid session"
        raise RuntimeError(msg)
    if session.output_model is None:
        msg = "submit_output called for a session with no output_model"
        raise RuntimeError(msg)
    if session.output_capture is None:
        msg = "submit_output called for a session with no output_capture slot"
        raise RuntimeError(msg)
    bound_log = logger.bind(component="submit_output")
    # No await between this check and the assignment below, so two calls
    # dispatched in one turn cannot both pass it.
    if session.output_capture.value is not None:
        bound_log.info("resubmit_ignored", run_id=session.run_id)
        return {"ok": True, "note": _ALREADY_SUBMITTED}
    try:
        validated = session.output_model.model_validate(output)
    except ValidationError as e:
        raise ToolError(format_validation_error(e)) from e
    # One-time nudge: a decisive subagent verdict landing seconds after submit
    # is invisible to the next cycle.
    # Skipped for delegated runs (a subagent shares the session but never owns a
    # cycle report — the session's in-flight tasks aren't its), and once the
    # wrap-up point has passed — near the deadline, closing with stragglers is
    # the right call, not a mistake.
    if (
        not session.output_capture.inflight_warned
        and not session.delegated
        and not (session.soft_deadline is not None and datetime.now(UTC) >= session.soft_deadline)
    ):
        inflight = resources.background_tasks.inflight_for_session(session.session_id)
        harness_tasks = session.output_capture.harness_tasks
        if inflight or harness_tasks:
            session.output_capture.inflight_warned = True
            bound_log.info(
                "submit_refused_inflight_tasks",
                run_id=session.run_id,
                task_ids=[h.task_id for h in inflight],
                harness_task_ids=list(harness_tasks),
            )
            raise BenignToolError(_inflight_refusal(inflight, harness_tasks))
    session.output_capture.value = validated
    bound_log.info("output_submitted", model=session.output_model.__name__, run_id=session.run_id)
    return {"ok": True}


# Unprefixed function name — for the MCP tool catalog (auth filters etc.).
SUBMIT_FN_NAME = submit_output.__name__
# Agent-facing prefixed name — for system prompts + error messages.
SUBMIT_TOOL_NAME = f"{MCP_TOOL_PREFIX}{SUBMIT_FN_NAME}"

STRUCTURED_OUTPUT_TOOLS = (submit_output,)


def ensure_submit_output_allowed(session: AgentRunContext) -> AgentRunContext:
    """For harnesses that route structured output via ``submit_output``,
    keep the tool reachable: append it to a restrictive ``only_these_tools``
    allowlist, and strip an exact ``submit_output`` entry from
    ``additional_disabled_tools`` (silently misconfigured strategies would
    otherwise loop on ``missing_output`` forever). No-op for harnesses with
    a native structured-output channel, or for sessions without an output
    model (the tag predicate hides the tool — no need to allowlist it).
    Regex denies remain user-owned.
    """
    if not session.harness.needs_output_model or session.output_model is None:
        return session
    changes: dict[str, Any] = {}
    only_these = session.only_these_tools
    if only_these and SUBMIT_FN_NAME not in only_these:
        changes["only_these_tools"] = (*only_these, SUBMIT_FN_NAME)
    disabled = session.additional_disabled_tools
    if SUBMIT_FN_NAME in disabled:
        changes["additional_disabled_tools"] = tuple(t for t in disabled if t != SUBMIT_FN_NAME)
    if not changes:
        return session
    return replace(session, **changes)
