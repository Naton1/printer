"""Tool-call audit — one ``tool_calls`` row and one ``tool_call`` log line per MCP call.

The single writer of tool-call rows. Sitting on ``on_call_tool`` it sees every
outcome, including what never reaches a tool body: argument-validation
failures, unknown tools, and the enforcement gates' refusals. Rows persist
only when the bearer's run context is attributable (cycle- or run-scoped);
anything else (dashboard tool tests, unauthenticated calls) is log-only.

An argument-validation failure is rewritten into a short message naming the
bad arguments and the accepted ones, in place of pydantic's raw dump.

Registration order: inside ``NoticeMiddleware``, so the stored result is the
tool's own (notices are stamped on after), and outside the deadline and budget
gates, so their refusals are recorded as refused rows.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mcp.types as mt
import structlog
from fastmcp.exceptions import FastMCPError, NotFoundError, ToolError, ValidationError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from pydantic import ValidationError as PydanticValidationError
from pydantic_core import ErrorDetails
from structlog.contextvars import bound_contextvars

from printer.mcp.auth import request_from_script, resolve_run_context_from_request
from printer.mcp.errors import BenignToolError, RefusedToolError
from printer.support.text import truncate
from printer.support.utils import format_error_details

if TYPE_CHECKING:
    from fastmcp.tools.base import ToolResult

    from printer.mcp.run_context import AgentRunContext, RunContextRegistry
    from printer.tracking.store import TrackingStore

logger = structlog.get_logger().bind(component="audit_middleware")

_MAX_RESULT_CHARS = 4000

# fastmcp's catch-all wording for an unexpected tool-body exception
# (``FastMCP.call_tool``). Matched by text: a wording change only loses the
# traceback on the log line.
_CATCH_ALL_PREFIX = "Error calling tool {name!r}"
_CATCH_ALL_REWRITES = frozenset(
    {"Rate limited by upstream API, please retry later", "Upstream request timed out, please retry"}
)

_MISSING_TYPES = frozenset(
    {"missing_argument", "missing_keyword_only_argument", "missing_positional_only_argument"}
)
_UNKNOWN_TYPE = "unexpected_keyword_argument"
_MAX_SHOWN = 8
_NAME_CLIP = 40


@dataclass
class _Outcome:
    """How a call ended, as the audit row and log line record it."""

    error: str | None = None  # what the caller saw
    refused: bool = False
    benign: bool = False
    cause: str | None = None
    exc_info: BaseException | None = None

    def classify(self, error: Exception, tool: str) -> None:
        self.error = str(error)
        if isinstance(error, RefusedToolError):
            self.refused = True
        elif isinstance(error, BenignToolError):
            self.benign = True
        elif isinstance(error, ToolError):
            cause = error.__cause__
            # fastmcp re-raises a pydantic error from a tool body under its own wrapper.
            if (
                cause is not None
                and type(cause).__module__.startswith("fastmcp.")
                and isinstance(cause.__cause__, PydanticValidationError)
            ):
                cause = cause.__cause__
            if cause is not None and not isinstance(cause, FastMCPError):
                self.cause = f"{type(cause).__name__}: {cause}".replace("\n", " ")
                if _is_catch_all(self.error, tool):
                    self.exc_info = cause
        elif not isinstance(error, FastMCPError | NotFoundError):
            self.exc_info = error


def _is_catch_all(text: str, tool: str) -> bool:
    return text.startswith(_CATCH_ALL_PREFIX.format(name=tool)) or text in _CATCH_ALL_REWRITES


def _log_fields(run_context: AgentRunContext | None) -> dict[str, Any]:
    if run_context is None:
        return {}
    fields: dict[str, Any] = {
        "strategy": run_context.strategy_name,
        "session_id": run_context.session_id,
        "cycle_id": run_context.cycle_id,
        "role": run_context.role,
    }
    if run_context.subagent_name:
        fields["subagent_name"] = run_context.subagent_name
    return fields


def _render(result: ToolResult) -> str | None:
    """The result's blocks as audit text: text verbatim, other blocks as markers."""
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, mt.TextContent):
            parts.append(block.text)
        elif isinstance(block, mt.ImageContent):
            size = len(block.data) * 3 // 4 - block.data[-2:].count("=")
            parts.append(f"[image {size:,} bytes]")
        else:
            parts.append(f"[{block.type}]")
    text = "\n".join(parts)
    return truncate(text, _MAX_RESULT_CHARS, marker="...[truncated]") if text else None


def _render_guarded(result: ToolResult | None, tool: str) -> str | None:
    """``_render``, never raising — a render bug must not fail a finished call."""
    if result is None:
        return None
    try:
        return _render(result)
    except Exception:
        logger.warning("tool_audit_render_failed", tool=tool, exc_info=True)
        return None


def _names(names: Sequence[str]) -> str:
    shown = ", ".join(json.dumps(n[:_NAME_CLIP], ensure_ascii=False) for n in names[:_MAX_SHOWN])
    return shown + _more(len(names))


def _more(count: int) -> str:
    return f" (+{count - _MAX_SHOWN} more)" if count > _MAX_SHOWN else ""


def invalid_arguments_text(
    tool: str, error: PydanticValidationError, accepted: Sequence[str]
) -> str:
    """The agent-facing message for a call whose arguments failed validation:
    the unknown names (quoted, escaped, clipped) with the accepted ones, then
    each other problem as ``loc: msg`` — no input values."""
    unknown: list[str] = []
    details: list[ErrorDetails] = []
    for err in error.errors(include_url=False, include_input=False):
        if err["type"] == _UNKNOWN_TYPE:
            unknown.append(str(err["loc"][0]))
            continue
        if err["type"] in _MISSING_TYPES:
            err = err.copy()
            err["msg"] = "Missing required argument"
        details.append(err)
    if not accepted and unknown and not details:
        return f"{tool} takes no arguments — got: {_names(unknown)}."
    clauses = []
    if unknown:
        clauses.append(f"unknown {_names(unknown)} (accepted: {', '.join(accepted)})")
    if details:
        clauses.append(format_error_details(details[:_MAX_SHOWN]))
    return f"Invalid arguments for {tool}: " + "; ".join(clauses) + _more(len(details))


class AuditMiddleware(Middleware):
    """Records every tool call's outcome: a log line always, a row when attributable."""

    def __init__(self, registry: RunContextRegistry, tracker: TrackingStore) -> None:
        self._registry = registry
        self._tracker = tracker

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        tool = context.message.name
        run_context = resolve_run_context_from_request(self._registry)
        with bound_contextvars(**_log_fields(run_context)):
            start = time.monotonic()
            outcome = _Outcome()
            result: ToolResult | None = None
            try:
                result = await call_next(context)
                return result
            except asyncio.CancelledError:
                # The bearer's session was torn down mid-call: nobody reads the
                # result, but the row must say so rather than vanish.
                outcome.error = "Cancelled before completion"
                raise
            except ValidationError as e:
                # Set before any await, so a cancel during the lookup still records it.
                outcome.error = str(e)
                if not isinstance(e.__cause__, PydanticValidationError):
                    raise
                message = await self._invalid_arguments_text(context, e.__cause__)
                outcome.error = message
                raise ToolError(message) from e
            except Exception as e:
                outcome.classify(e, tool)
                raise
            except BaseException as e:
                outcome.error = type(e).__name__
                raise
            finally:
                duration_ms = int((time.monotonic() - start) * 1000)
                result_text = _render_guarded(result, tool)
                self._log(tool, outcome, duration_ms)
                if run_context is not None and (run_context.cycle_id or run_context.run_id):
                    await self._persist(
                        run_context, context.message, outcome, duration_ms, result_text
                    )

    async def _invalid_arguments_text(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        error: PydanticValidationError,
    ) -> str:
        name = context.message.name
        fastmcp_context = context.fastmcp_context
        definition = (
            await fastmcp_context.fastmcp.get_tool(name) if fastmcp_context is not None else None
        )
        if definition is None:
            raise RuntimeError(f"Validated tool {name!r} has no definition")
        accepted = list(definition.parameters.get("properties", {}))
        return invalid_arguments_text(name, error, accepted)

    @staticmethod
    def _log(tool: str, outcome: _Outcome, duration_ms: int) -> None:
        # Refusals were already warned by their gate; benign errors are designed outcomes.
        failed = outcome.error is not None and not (outcome.refused or outcome.benign)
        fields: dict[str, Any] = {"tool": tool, "duration_ms": duration_ms, "error": outcome.error}
        if outcome.cause is not None:
            fields["cause"] = outcome.cause
        if outcome.exc_info is not None:
            fields["exc_info"] = outcome.exc_info
        (logger.warning if failed else logger.info)("tool_call", **fields)

    async def _persist(
        self,
        run_context: AgentRunContext,
        message: mt.CallToolRequestParams,
        outcome: _Outcome,
        duration_ms: int,
        result_text: str | None,
    ) -> None:
        try:
            await self._tracker.log_tool_call(
                cycle_id=run_context.cycle_id,
                tool_name=message.name,
                args_json=json.dumps(message.arguments or {}, default=str),
                duration_ms=duration_ms,
                error=outcome.error,
                result_text=result_text,
                role=run_context.role,
                run_id=run_context.run_id or "",
                subagent_name=run_context.subagent_name,
                refused=outcome.refused,
                benign=outcome.benign,
                from_script=request_from_script(),
            )
        except Exception:
            logger.warning("tool_audit_failed", tool=message.name, exc_info=True)
