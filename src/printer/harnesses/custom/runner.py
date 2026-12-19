"""AgentRunner — provider-agnostic loop driving any custom-harness LLM provider."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel

from printer.harnesses.base import (
    MAX_OUTPUT_CONTINUATIONS,
    STALL_TIMEOUT,
    UsageCapture,
    continuation_prompt,
    emit_summary,
)
from printer.harnesses.custom import compaction
from printer.harnesses.custom.mcp_client import MCPClient, raised_text
from printer.harnesses.custom.provider import (
    AuthError,
    Provider,
    ProviderError,
    RequestTemplate,
    new_cache_key,
)
from printer.harnesses.custom.result_storage import ResultStorage
from printer.harnesses.custom.subagent import (
    SubagentConversation,
    SubagentEntry,
    SubagentRegistry,
)
from printer.harnesses.custom.synthetics import (
    MESSAGE_SUBAGENT_TOOL,
    SPAWN_SUBAGENT_TOOL,
    SyntheticTool,
    build_message_subagent,
    build_spawn_subagent,
    conversation_footer,
)
from printer.harnesses.custom.tool_dispatch import DEFAULT_PARALLEL_CAP, partition
from printer.harnesses.custom.types import (
    AssistantMessage,
    ContentBlock,
    Message,
    MessageStopEvent,
    ProviderErrorEvent,
    ProviderEvent,
    ServerToolCallEvent,
    StopReason,
    StreamResetEvent,
    TextBlock,
    TextDeltaEvent,
    TextStartEvent,
    TextStopEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ThinkingStartEvent,
    ThinkingStopEvent,
    ToolCall,
    ToolResultBlock,
    ToolResultChunk,
    ToolSchema,
    ToolUseBlock,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from printer.mcp.notices import wrap_notice
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.task_registry import (
    BackgroundTaskRegistry,
    TaskActivity,
    TaskHandle,
    terminal_status,
)
from printer.support.types import AgentErrorType
from printer.support.utils import error_text, gather_bounded, generate_id
from printer.tracking.models import (
    CompactionEvent,
    CycleEvent,
    ErrorEvent,
    NoticeEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from printer.harnesses.base import EventSink
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture


logger = structlog.get_logger()


# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_MAX_TURNS = 500
DEFAULT_MAX_SUBAGENT_DEPTH = 2
SUBAGENT_NO_OUTPUT = "Subagent finished with no output."
# Finished child conversations retained for within-cycle follow-ups. Each is a
# full (post-compaction) message history; the cap holds them to a few MB.
MAX_RETAINED_CONVERSATIONS = 8

# parent_tool_use_id tags subagent events so the dashboard nests them.
_parent_tool_use_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_parent_tool_use_id", default=None
)


def _child_error_payload(result: RunnerResult) -> str:
    """The JSON error payload a failed child run returns to the model."""
    return json.dumps({"error": result.error, "error_type": result.error_type})


def _child_report_text(output_text: str, conversation_id: str) -> str:
    """A successful child's report text plus its conversation footer."""
    return f"{output_text or SUBAGENT_NO_OUTPUT}{conversation_footer(conversation_id)}"


def _next_stream_expiry(deadline_cap: float | None) -> float:
    """Loop-time expiry for the stream scope: the per-event stall gap, bounded
    by the one-shot soft-deadline cap while one is armed."""
    stall_at = asyncio.get_running_loop().time() + STALL_TIMEOUT
    return stall_at if deadline_cap is None else min(stall_at, deadline_cap)


# The model's inline web-search citations (U+E200 … U+E201) name result ids that
# exist only inside the provider's turn. A span stays on one line. A run of spans
# takes one space with it: the one after when the text opens with it, else the one
# before unless a word character follows, so the words around it never join.
_CITATION = r"\ue200[^\ue200\ue201\n]*\ue201"
_CITATIONS = re.compile(rf"^(?:{_CITATION})++ ?| ?(?:{_CITATION})++(?!\w)|(?:{_CITATION})++")


def strip_citations(value: Any) -> Any:
    """A copy of JSON *value* with the citation spans cut from its strings."""
    if isinstance(value, str):
        return _CITATIONS.sub("", value)
    if isinstance(value, dict):
        return {k: strip_citations(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_citations(v) for v in value]
    return value


# ── Result types ────────────────────────────────────────────────────────────


class SubagentTaskError(Exception):
    """A background subagent run ended with an in-band error.

    Raised out of the task body so the asyncio.Task resolves as failed and
    task_status / <task-completed> report the failure instead of an empty
    completed result.
    """


@dataclass
class RunnerResult:
    """What the runner returns to CustomHarness after run() completes."""

    structured_output: BaseModel | None
    output_text: str
    error: str = ""
    error_type: str = ""
    retry_after_s: float | None = None
    usage: Usage = field(default_factory=Usage)
    cost_usd: Decimal | None = None
    num_turns: int = 0
    peak_context_tokens: int = 0
    compactions: int = 0
    # Attempts include failed/timed-out summarizes; `compactions` is successes-only.
    compaction_attempts: int = 0
    tool_uses: int = 0

    @property
    def success(self) -> bool:
        return not self.error


# ── Runner ──────────────────────────────────────────────────────────────────


class AgentRunner:
    """Drives one agent run end-to-end (single cycle or single subagent)."""

    def __init__(
        self,
        *,
        provider: Provider[Any],
        mcp_client: MCPClient,
        sink: EventSink,
        workspace: Path,
        system_prompt: str,
        user_prompt: str,
        output_capture: OutputCapture | None = None,
        notices: RunNotices | None = None,
        usage_capture: UsageCapture | None = None,
        subagents: SubagentRegistry | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        resume_messages: list[Message] | None = None,
        subagent_depth: int = 0,
        max_subagent_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
        background_tasks: BackgroundTaskRegistry | None = None,
        session_scope: str | None = None,
        activity: tuple[TaskActivity, ...] = (),
        cache_key: str | None = None,
    ) -> None:
        self._provider = provider
        self._mcp = mcp_client
        self._sink = sink
        self._workspace = workspace
        self._system_prompt = system_prompt
        self._user_prompt = user_prompt
        # Submit mode iff a capture slot is present: the agent must call the
        # submit_output MCP tool (validated server-side, written into this slot).
        # No slot → natural stop, where the final assistant message is the output.
        self._output_capture = output_capture
        # Notice board for this runner's bearer — drained into outgoing user
        # messages (the conversation carrier). None → middleware carrier.
        self._notices = notices
        # Caller's live spend snapshot, refreshed as usage accumulates so a
        # killed run's partial spend is still recorded.
        self._usage_capture = usage_capture
        # Backstop for the interrupt's one-shot property: delivery normally
        # spends the shot (draining flips deadline_delivered), but this flag
        # holds even if a drain comes back empty — the interrupt must never
        # fire twice regardless.
        self._deadline_interrupted = False
        self.subagents = subagents or SubagentRegistry([])
        self.subagent_depth = subagent_depth
        self.max_subagent_depth = max_subagent_depth
        self._max_turns = max_turns
        # Cancel/notify scope for the subagents this runner launches: its
        # own, so runs sharing a session never touch each other's tasks.
        self._task_owner = generate_id()
        # Auth scope for background-task handles: the run-context session id,
        # inherited unchanged by child runners. Falls back to the task owner
        # only when constructed without a session (direct constructions).
        self.session_scope = session_scope or self._task_owner
        self._notified_task_ids: set[str] = set()
        # The conversation's prompt-cache affinity; a continuation passes its own.
        self.cache_key = cache_key or new_cache_key()
        self._resume_messages = resume_messages or []
        self._background_tasks = background_tasks
        # Background tasks this run counts toward: its own, when it is one,
        # and every enclosing one.
        self._activity = activity
        # Finished child conversations, addressable via message_subagent.
        # Dies with this runner — conversations never outlive the cycle.
        self._subagent_conversations: dict[str, SubagentConversation] = {}

        self.messages: list[Message] = []
        self._usage = Usage()
        # All-time context high-water mark (reported); never reset.
        self._peak_context = 0
        # Compaction trigger: context high-water since the last compaction reshape.
        self._context_since_compaction = 0
        self._num_turns = 0
        self._tool_uses = 0
        # Re-prompts spent on turns that ended without the run's output —
        # a missing submit_output call, or an empty final message.
        self._output_continuations = 0
        # natural-stop mode: the final assistant text becomes output_text.
        self._final_text = ""
        self._consecutive_max_tokens = 0
        # Provider-reported reset hint from the terminating rate-limit error.
        self._retry_after_s: float | None = None
        self._result_storage = ResultStorage(workspace=self._workspace)
        # Atomicity for (block, write) sink pairs across parallel dispatches.
        self._sink_lock = asyncio.Lock()
        self._log = logger.bind(component="agent_runner", task_owner=self._task_owner)

        window = provider.context_window
        self._compaction_threshold = int(window * compaction.THRESHOLD_FRACTION)
        self._critical_context = int(window * compaction.CRITICAL_FRACTION)
        self._compactions = 0
        # Attempts (incl. failed summarizes) gate the per-run cap — a
        # persistently empty summarizer must not retrigger billed attempts
        # every few turns. _compactions stays successes-only for reporting.
        self._compaction_attempts = 0
        self._last_compaction_turn = -compaction.MIN_TURNS_BETWEEN

    async def _emit(self, event: CycleEvent) -> None:
        """Emit ``event`` under the sink lock — serializes concurrent emitters."""
        self._touch()
        async with self._sink_lock:
            await self._sink.emit(event)

    def _touch(self) -> None:
        for a in self._activity:
            a.touch()

    @property
    def usage(self) -> Usage:
        """Token tally so far, including subagents that have ended."""
        return self._usage

    def _publish_usage(self) -> None:
        """Refresh the caller's live spend snapshot from the running tally."""
        if self._usage_capture is None:
            return
        self._usage_capture.metadata = self._usage.metadata_fields(
            self._provider.cost_estimate(self._usage), peak_context_tokens=self._peak_context
        )

    def _deadline_cap_at(self) -> float | None:
        """Loop-time expiry for the one-shot soft-deadline stream interrupt.

        Armed only for boards that opted in (long cycle runs — a short role
        run's single turn usually IS the deliverable, and interrupting it
        can't be repaid within the remaining budget), and only while the shot
        is unspent and the wrap-up notice hasn't already reached the agent at
        a turn boundary — interrupting an already-informed stream would just
        burn its work.
        """
        if (
            self._deadline_interrupted
            or self._notices is None
            or not self._notices.arm_stream_interrupt
            or self._notices.closed
            or self._notices.soft_deadline is None
            or self._notices.deadline_delivered
        ):
            return None
        delta = (self._notices.soft_deadline - datetime.now(UTC)).total_seconds()
        return asyncio.get_running_loop().time() + max(delta, 0.0)

    async def _interrupt_for_deadline(self) -> None:
        """Spend the one-shot interrupt: put the wrap-up notice in front of
        the agent as its next user turn."""
        self._deadline_interrupted = True
        # The discarded turn wasn't truncated — don't let an interrupt between
        # two MAX_TOKENS turns count as a consecutive truncation.
        self._consecutive_max_tokens = 0
        delivered = await self._append_user_turn()
        self._log.info("deadline_interrupt", turn=self._num_turns, delivered=delivered)

    async def _drain_notices(self) -> str:
        """Due run notices as injectable text, '' when none.

        The conversation carrier: every continuing user message flows through
        :meth:`_append_user_turn`, which calls this — so a notice reaches the
        agent at the next turn even when no tool result could carry it. Each
        delivery is emitted to the sink — injected user text is otherwise
        invisible to the transcript.
        """
        if self._notices is None:
            return ""
        due = self._notices.due(datetime.now(UTC))
        if not due:
            return ""
        text = "\n".join(wrap_notice(tag, content) for tag, content in due)
        await self._emit(NoticeEvent(content=text, parent_tool_use_id=_parent_tool_use_id.get()))
        return text

    async def _append_user_turn(self, *parts: str) -> bool:
        """Append a continuing user message from the non-empty *parts* plus any
        due notices; True when a message was appended. The single choke point
        for messages that keep the run going — run-ending paths never call it,
        so a finished run can't consume (or receive) a notice."""
        texts = [t for t in (*parts, await self._drain_notices()) if t]
        if texts:
            self.messages.append(Message(role="user", content=[TextBlock(text="\n\n".join(texts))]))
        return bool(texts)

    # ── Tool list construction ──────────────────────────────────────────

    def _build_tool_list(self) -> list[ToolSchema]:
        """MCP tools plus whichever synthetic tools the registry exposes."""
        out: list[ToolSchema] = [
            ToolSchema(
                name=desc.name,
                description=desc.description,
                input_schema=desc.input_schema,
            )
            for desc in self._mcp.list_descriptors()
        ]
        for synth in _SYNTHETIC_TOOLS:
            tool = synth.build(self)
            if tool is not None:
                out.append(tool)
        return out

    # ── Main loop ───────────────────────────────────────────────────────

    async def run(self) -> RunnerResult:
        started = time.monotonic()

        self.messages = list(self._resume_messages)
        self.messages.append(Message(role="user", content=[TextBlock(text=self._user_prompt)]))

        tools = self._build_tool_list()
        template = self._provider.prepare(
            system=self._system_prompt, tools=tools, cache_key=self.cache_key
        )

        try:
            try:
                error_msg, error_type = await self._loop(template=template)
            except asyncio.CancelledError:
                # Repair the tail on the way out so a salvaged (killed
                # subagent) history stays resumable.
                if self.messages and self.messages[-1].role == "assistant":
                    self._pair_orphan_tool_uses(self.messages[-1], "the run stopped early")
                raise
            except Exception as e:
                self._log.exception("agent_runner_unhandled")
                error_msg = f"Unhandled runner error: {type(e).__name__}: {e}"
                error_type = AgentErrorType.UNHANDLED
                if self.messages and self.messages[-1].role == "assistant":
                    self._pair_orphan_tool_uses(
                        self.messages[-1], f"unhandled runner error: {type(e).__name__}: {e}"
                    )
        finally:
            # Cleanup runner-scoped background tasks. Suppress so cleanup errors
            # never mask the real run() exception.
            if self._background_tasks is not None:
                with contextlib.suppress(Exception):
                    await self._background_tasks.cancel_owner_tasks(self._task_owner)
        duration_ms = int((time.monotonic() - started) * 1000)
        cost = self._provider.cost_estimate(self._usage)

        if self.subagent_depth == 0:
            await emit_summary(
                self._emit,
                duration_ms=duration_ms,
                input_tokens=self._usage.input_tokens,
                output_tokens=self._usage.output_tokens,
                cache_read_input_tokens=self._usage.cache_read_input_tokens,
                cost_usd=cost,
                num_turns=self._num_turns,
                peak_context_tokens=self._peak_context,
                compactions=self._compactions,
                compaction_attempts=self._compaction_attempts,
            )

        if self._output_capture is not None:
            structured_output = self._output_capture.value
            output_text = (
                structured_output.model_dump_json() if structured_output is not None else ""
            )
        else:
            structured_output = None
            output_text = self._final_text

        return RunnerResult(
            structured_output=structured_output,
            output_text=output_text,
            error=error_msg,
            error_type=error_type,
            retry_after_s=self._retry_after_s,
            usage=self._usage,
            cost_usd=cost,
            num_turns=self._num_turns,
            peak_context_tokens=self._peak_context,
            compactions=self._compactions,
            compaction_attempts=self._compaction_attempts,
            tool_uses=self._tool_uses,
        )

    async def _loop(self, *, template: RequestTemplate) -> tuple[str, str]:
        """Inner loop. Returns ``(error_msg, error_type)`` — both empty on success."""
        for turn_idx in range(self._max_turns):
            self._num_turns = turn_idx + 1
            await self._maybe_compact()
            assistant = AssistantMessage()
            stop_reason = StopReason.OTHER
            err_event: ProviderErrorEvent | None = None
            stalled = False
            deadline_fired = False

            # One-shot soft-deadline cap: while unspent and undelivered, the
            # stream is bounded by the deadline as well as the stall gap, so a
            # thinking/generation streak can't ride past the wrap-up point. If
            # the deadline already passed (compaction can run long), fire
            # without paying for a request that would only be discarded.
            deadline_at = self._deadline_cap_at()
            if deadline_at is not None and asyncio.get_running_loop().time() >= deadline_at:
                await self._interrupt_for_deadline()
                continue

            # Closed on every exit, so the provider settles its request at once
            # rather than when the generator is collected.
            stream = self._provider.stream(template=template, messages=self.messages)
            # Per-event stall deadline — SSE keep-alives reset the socket
            # read timeout without yielding events, so this is the only
            # guard against a silent stream riding to the full agent timeout.
            stall_scope = asyncio.timeout_at(_next_stream_expiry(deadline_at))
            try:
                async with stall_scope, contextlib.aclosing(stream):
                    async for event in stream:
                        stall_scope.reschedule(_next_stream_expiry(deadline_at))
                        self._touch()
                        if isinstance(event, StreamResetEvent):
                            # Provider dropped mid-stream and is re-requesting the turn:
                            # discard the partial assistant accumulated so far. Events
                            # already emitted for completed blocks stay in the sink by
                            # design — retraction is impossible (rows are persisted,
                            # the dashboard streamed them live) — and the retried turn
                            # re-emits them.
                            assistant = AssistantMessage()
                            continue
                        terminal = await self._handle_provider_event(event, assistant)
                        if isinstance(event, MessageStopEvent):
                            stop_reason = event.stop_reason
                        if isinstance(event, ProviderErrorEvent):
                            err_event = event
                            break
                        if terminal:
                            break
            except TimeoutError:
                # Classify by the expiry the scope was armed with, never by
                # re-reading the clock: under uvloop, loop.time() is
                # millisecond-granular and timers fire up to 0.5ms early, so a
                # deadline fire can land while the clock still reads short of
                # the cap. The cancellation may have hit the loop body rather
                # than the generator, so close the stream explicitly either way.
                with contextlib.suppress(Exception):
                    await stream.aclose()
                if (
                    deadline_at is not None
                    and stall_scope.expired()
                    and stall_scope.when() == deadline_at
                ):
                    deadline_fired = True
                else:
                    stalled = True
            except Exception:
                # Persist the in-flight assistant so the outer except can pair tool_uses.
                self.messages.append(self._materialize_assistant(assistant))
                raise

            if deadline_fired:
                if any(isinstance(b, ToolUseBlock) for b in assistant.content):
                    # Mid-delivery, not a runaway: the turn already streamed
                    # complete tool calls (possibly submit_output itself).
                    # Keep it — fall through and dispatch; the wrap-up notice
                    # rides the tool results via the boundary drain.
                    self._deadline_interrupted = True
                    self._log.info("deadline_interrupt_dispatch", turn=self._num_turns)
                else:
                    # A thinking/text streak with nothing dispatchable: discard
                    # the partial turn (StreamResetEvent-style — completed
                    # reasoning without its following item is not replayable)
                    # and put the wrap-up notice in front of the agent with
                    # the full remaining lead.
                    await self._interrupt_for_deadline()
                    continue

            # The Responses API rejects a replayed function_call without its
            # output — every exit path below pairs orphan tool_uses.
            assistant_msg = self._materialize_assistant(assistant)
            self.messages.append(assistant_msg)

            if stalled:
                self._pair_orphan_tool_uses(assistant_msg, "the response stream stalled")
                return (
                    f"No provider events for {STALL_TIMEOUT:.0f}s — stream stalled",
                    AgentErrorType.STALL,
                )

            if err_event is not None:
                self._pair_orphan_tool_uses(
                    assistant_msg, f"provider error ({err_event.kind}): {err_event.message}"
                )
                self._retry_after_s = err_event.retry_after_s
                return err_event.message, err_event.kind

            match stop_reason:
                case StopReason.REFUSAL:
                    self._pair_orphan_tool_uses(assistant_msg, "the model refused")
                    return assistant.text_only() or "Model refused", AgentErrorType.REFUSAL
                case StopReason.MAX_TOKENS:
                    self._consecutive_max_tokens += 1
                    if self._consecutive_max_tokens > 1:
                        self._pair_orphan_tool_uses(assistant_msg, "the output was truncated twice")
                        return "Output truncated twice in a row", AgentErrorType.OUTPUT_TRUNCATED
                    # If a complete tool_use survived truncation, fall through to dispatch.
                    if not any(isinstance(b, ToolUseBlock) for b in assistant_msg.content):
                        if self._output_capture is not None:
                            finish_hint = f"call {SUBMIT_FN_NAME} if you're done"
                        else:
                            finish_hint = "end your turn if you're done"
                        await self._append_user_turn(
                            "Your response was cut off by max_tokens. "
                            f"Continue from where you left off, or {finish_hint}."
                        )
                        continue
                case _:
                    self._consecutive_max_tokens = 0

            tool_calls = [
                ToolCall(id=b.id, name=b.name, input=b.input) for b in assistant.tool_calls()
            ]

            if not tool_calls:
                if self._output_capture is None:
                    final_text = assistant.text_only()
                    if final_text.strip() or self._output_continuations >= 1:
                        # Natural stop: the final assistant message is the agent's output.
                        self._final_text = final_text
                        return "", ""
                    # A reasoning-only or empty final message (seen after
                    # server-side web_search turns) would end the run with no
                    # report — ask once for the findings.
                    self._output_continuations += 1
                    await self._append_user_turn(
                        "You ended your turn without a final message. Reply with your findings now."
                    )
                    continue
                # Submit mode but the agent ended its turn without calling submit_output
                # (a landed value would have returned via the post-dispatch check above).
                # Re-prompt, bounded.
                if self._output_continuations >= MAX_OUTPUT_CONTINUATIONS:
                    return "Agent did not call submit_output", AgentErrorType.MISSING_OUTPUT
                self._output_continuations += 1
                await self._append_user_turn(continuation_prompt())
                continue

            self._result_storage.reset_turn()
            tool_result_blocks = await self._dispatch_calls(tool_calls)
            if tool_result_blocks:
                self.messages.append(Message(role="user", content=list(tool_result_blocks)))

            capture = self._output_capture
            if capture is not None and capture.value is not None:
                # submit_output landed this turn — done; skip another round trip.
                return "", ""

            await self._append_user_turn(self._collect_completed_task_notifications())

        return f"Exceeded max turns ({self._max_turns})", AgentErrorType.MAX_TURNS

    # ── Compaction ──────────────────────────────────────────────────────

    def _compaction_eligible(self) -> bool:
        """Trigger guards other than the attempts cap."""
        if self._num_turns - self._last_compaction_turn < compaction.MIN_TURNS_BETWEEN:
            return False
        if self._context_since_compaction < self._compaction_threshold:
            return False
        if len(self.messages) < 4:
            return False
        if self._output_capture is not None and self._output_capture.value is not None:
            return False
        # Skip mid MAX_TOKENS recovery: continuation prompt depends on prior turn.
        return self._consecutive_max_tokens == 0

    def _past_critical(self) -> bool:
        """Overflow imminent — context above CRITICAL_FRACTION of the window."""
        return self._context_since_compaction > self._critical_context

    async def _drop_span(self, cut_idx: int, *, reason: str) -> None:
        """Degraded compaction: drop the compactable span with no summarizer call."""
        pre_count = len(self.messages)
        self.messages = compaction.drop_compactable_span(self.messages, cut_idx)
        self._context_since_compaction = 0
        self._last_compaction_turn = self._num_turns
        post_count = len(self.messages)
        self._log.warning(
            "compaction_degraded_drop",
            reason=reason,
            pre_count=pre_count,
            post_count=post_count,
        )
        await self._emit(
            CompactionEvent(
                content=f"degraded drop ({reason}): {pre_count} → {post_count} msgs, no summary"
            )
        )

    async def _maybe_compact(self) -> None:
        """Run compaction before the next provider.stream() if guards pass."""
        if not self._compaction_eligible():
            return
        # The attempts cap gates *summarizer calls* only (billing protection). A
        # run that burned every attempt on failures keeps the emergency drop as
        # its overflow safety net — otherwise it loses both compaction AND the net.
        cap_exhausted = self._compaction_attempts >= compaction.MAX_COMPACTIONS_PER_RUN
        if cap_exhausted and not self._past_critical():
            return

        cut_idx = compaction.find_cut_point(
            self.messages, compaction.KEEP_RECENT_TOKENS, pin_index=0
        )
        if cut_idx is None:
            # No valid boundary; advance timer to throttle retries.
            self._last_compaction_turn = self._num_turns
            return

        pre_count = len(self.messages)
        pre_peak = self._context_since_compaction
        prior = compaction.extract_prior_summary(self.messages)
        # Skip messages[1:3] (prior summary + state-refresh) — summarizer gets prior once.
        start_idx = 3 if prior is not None else 1
        if cut_idx <= start_idx:
            # No new turns past the prior summary — avoid a billed no-op call.
            self._last_compaction_turn = self._num_turns
            return

        if cap_exhausted:
            await self._drop_span(cut_idx, reason="cap_exhausted")
            return

        compactable = self.messages[start_idx:cut_idx]
        serialized = compaction.serialize_messages_for_summary(compactable)
        user_text = compaction.build_compaction_user_prompt(serialized, prior)

        started = time.monotonic()
        self._compaction_attempts += 1
        summary, summarizer_usage = await self._run_summarization(user_text)
        duration_ms = int((time.monotonic() - started) * 1000)

        self._usage.add(summarizer_usage)
        self._publish_usage()
        cost = self._provider.cost_estimate(summarizer_usage)

        if not summary:
            if self._past_critical():
                await self._drop_span(cut_idx, reason="summarize_failed")
            else:
                # Failure below critical: advance timer to throttle retries.
                self._last_compaction_turn = self._num_turns
            return

        self.messages = compaction.build_post_compaction_messages(
            pinned=self.messages[0],
            summary_md=summary,
            suffix=self.messages[cut_idx:],
        )
        self._context_since_compaction = 0
        self._compactions += 1
        self._last_compaction_turn = self._num_turns

        post_count = len(self.messages)
        status = (
            f"peak_context={pre_peak} → reshape: {pre_count} → {post_count} msgs "
            f"| {duration_ms} ms" + (f" | ${cost:.4f}" if cost is not None else "")
        )
        payload = f"{status}\n\n{summary}"
        await self._emit(CompactionEvent(content=payload))
        self._log.info(
            "compaction_succeeded",
            pre_count=pre_count,
            post_count=post_count,
            pre_peak=pre_peak,
            duration_ms=duration_ms,
            cost_usd=None if cost is None else str(cost),
            summary_chars=len(summary),
        )

    async def _run_summarization(self, user_text: str) -> tuple[str, Usage]:
        """Best-effort summarizer call: known failure modes return ``('', Usage())``
        so the cycle survives; programming bugs propagate."""
        try:
            text, usage = await asyncio.wait_for(
                self._provider.summarize(
                    system=compaction.COMPACTION_SYSTEM_PROMPT,
                    user_text=user_text,
                ),
                timeout=compaction.TIMEOUT_SECONDS,
            )
        except TimeoutError:
            self._log.warning("compaction_timeout", timeout_s=compaction.TIMEOUT_SECONDS)
            return "", Usage()
        except (ProviderError, AuthError) as e:
            self._log.warning("compaction_error", error=f"{type(e).__name__}: {e}")
            return "", Usage()

        if not text.strip():
            self._log.warning("compaction_empty_summary")
            return "", usage
        return text, usage

    def _collect_completed_task_notifications(self) -> str:
        """Format <task-completed/> blocks for newly-finished background tasks."""
        if self._background_tasks is None:
            return ""
        new = self._background_tasks.completed_for_owner(
            self._task_owner, exclude=self._notified_task_ids
        )
        if not new:
            return ""
        lines: list[str] = []
        for h in new:
            self._notified_task_ids.add(h.task_id)
            status = terminal_status(h.task)
            # kind is always "subagent"; kept because agents already read it.
            lines.append(
                f'<task-completed task_id="{h.task_id}" kind="subagent" status="{status}" />'
            )
        return "\n".join(lines)

    # ── Provider event → EventSink ──────────────────────────────────────

    async def _handle_provider_event(
        self, event: ProviderEvent, assistant: AssistantMessage
    ) -> bool:
        """Forward one event to the sink. Returns True on terminal events."""
        parent_id = _parent_tool_use_id.get()
        closed = assistant.apply(event)
        match event:
            case (
                TextStartEvent()
                | TextDeltaEvent()
                | ThinkingStartEvent()
                | ThinkingDeltaEvent()
                | ToolUseStartEvent()  # emitted at its stop, so a subagent rename sees full args
                | ToolUseDeltaEvent()
            ):
                pass
            case TextStopEvent():
                if isinstance(closed, TextBlock) and closed.text:
                    await self._emit(TextEvent(content=closed.text, parent_tool_use_id=parent_id))
            case ThinkingStopEvent():
                if isinstance(closed, ThinkingBlock) and closed.thinking:
                    await self._emit(
                        ThinkingEvent(content=closed.thinking, parent_tool_use_id=parent_id)
                    )
            case ToolUseStopEvent() if isinstance(closed, ToolUseBlock):
                resolved_name = self._resolve_tool_name(closed)
                for a in self._activity:
                    a.tool_calls += 1
                await self._emit(
                    ToolCallEvent(
                        tool_name=resolved_name,
                        tool_call_id=closed.id,
                        content=json.dumps(closed.input) + "\n",
                        parent_tool_use_id=parent_id,
                    )
                )
            case ServerToolCallEvent(
                tool_id=tid,
                tool_name=tname,
                input_summary=inp,
                result_summary=res,
            ):
                # Provider-executed, so only traced: apply() kept it for replay.
                await self._emit(
                    ToolCallEvent(
                        tool_name=tname,
                        tool_call_id=tid,
                        content=inp + "\n",
                        parent_tool_use_id=parent_id,
                    )
                )
                await self._emit(
                    ToolResultEvent(
                        tool_name=tname,
                        tool_call_id=tid,
                        content=res,
                        parent_tool_use_id=parent_id,
                    )
                )
            case UsageEvent(usage=usage):
                self._usage.add(usage)
                self._peak_context = max(self._peak_context, usage.input_tokens)
                self._context_since_compaction = max(
                    self._context_since_compaction, usage.input_tokens
                )
                self._publish_usage()
            case MessageStopEvent():
                return True
            case ProviderErrorEvent(message=msg):
                await self._emit(ErrorEvent(content=msg, parent_tool_use_id=parent_id))
                return True
            case _:
                raise ValueError(f"Unhandled ProviderEvent: {type(event).__name__}")
        return False

    def _resolve_tool_name(self, block: ToolUseBlock) -> str:
        """spawn/message_subagent → '<subagent_name>' for display in the trace."""
        if block.name == SPAWN_SUBAGENT_TOOL:
            sub = str(block.input.get("subagent_type", ""))
            if sub:
                return sub
        if block.name == MESSAGE_SUBAGENT_TOOL:
            conv = self._subagent_conversations.get(str(block.input.get("conversation_id", "")))
            if conv is not None:
                return conv.entry.name
        return block.name

    @staticmethod
    def _materialize_assistant(assistant: AssistantMessage) -> Message:
        return Message(role="assistant", content=list(assistant.content))

    def _pair_orphan_tool_uses(self, assistant_msg: Message, reason: str) -> None:
        """Append a cancelled tool_result for each tool_use in *assistant_msg*."""
        cancelled: list[ContentBlock] = [
            ToolResultBlock(
                tool_use_id=b.id, content=f"Tool call cancelled — {reason}", is_error=True
            )
            for b in assistant_msg.content
            if isinstance(b, ToolUseBlock)
        ]
        if cancelled:
            self.messages.append(Message(role="user", content=cancelled))

    async def _dispatch_calls(self, calls: list[ToolCall]) -> list[ToolResultBlock]:
        """Partition into batches and dispatch; results are returned in input order.

        Every input ``ToolCall`` gets a matching ``ToolResultBlock`` even on
        failure — the Responses API rejects the next turn if any replayed
        ``function_call`` lacks its output, so we synthesize error results
        for any dispatch that raises.
        """

        def safe(name: str) -> bool:
            synth = _SYNTHETIC_BY_NAME.get(name)
            if synth is not None:
                return synth.concurrency_safe
            return self._mcp.is_concurrency_safe(name)

        self._tool_uses += len(calls)
        parent_id = _parent_tool_use_id.get()
        results_by_id: dict[str, ToolResultBlock] = {}
        for batch in partition(calls, safe):
            if batch.parallel:
                outcomes = await gather_bounded(
                    (self._dispatch_one(c) for c in batch.calls),
                    limit=DEFAULT_PARALLEL_CAP,
                    return_exceptions=True,
                )
                for c, outcome in zip(batch.calls, outcomes, strict=True):
                    if isinstance(outcome, BaseException):
                        results_by_id[c.id] = await self._error_result(c, outcome, parent_id)
                    else:
                        results_by_id[c.id] = outcome
            else:
                for c in batch.calls:
                    try:
                        results_by_id[c.id] = await self._dispatch_one(c)
                    except Exception as e:
                        results_by_id[c.id] = await self._error_result(c, e, parent_id)

        # Preserve input order in the output messages.
        return [results_by_id[c.id] for c in calls]

    async def _error_result(
        self, call: ToolCall, exc: BaseException, parent_id: str | None
    ) -> ToolResultBlock:
        """Synthesize a TOOL_ERROR sink event + ToolResultBlock for a raised dispatch."""
        self._log.warning(
            "tool_dispatch_exception", tool=call.name, tool_call_id=call.id, error=error_text(exc)
        )
        return await self._tool_error_result(call, parent_id, raised_text(exc))

    async def _tool_error_result(
        self, call: ToolCall, parent_id: str | None, err: str
    ) -> ToolResultBlock:
        """Emit a TOOL_ERROR event and return the matching error block."""
        await self._emit(
            ToolErrorEvent(
                tool_name=call.name,
                tool_call_id=call.id,
                content=err,
                parent_tool_use_id=parent_id,
            )
        )
        return ToolResultBlock(tool_use_id=call.id, content=err, is_error=True)

    async def _dispatch_one(self, call: ToolCall) -> ToolResultBlock:
        """Dispatch one tool call — synthetic tools handled inline, others via MCP."""
        parent_id = _parent_tool_use_id.get()

        if call.name in _SYNTHETIC_BY_NAME:
            return await self._dispatch_synthetic(call, parent_id)

        # The report outlives the run; the conversation keeps its citations as sent.
        args = strip_citations(call.input) if call.name == SUBMIT_FN_NAME else call.input
        result = await self._mcp.call_tool(call.name, args)
        # Sink + DB get full_text; model sees the (possibly truncated) placeholder.
        full_text = result.text
        event_cls = ToolErrorEvent if result.is_error else ToolResultEvent
        await self._emit(
            event_cls(
                tool_name=call.name,
                tool_call_id=call.id,
                content=full_text,
                parent_tool_use_id=parent_id,
            )
        )
        if result.chunks:
            content: str | list[ToolResultChunk] = result.chunks
        else:
            content = await self._result_storage.maybe_persist(
                tool_use_id=call.id, tool_name=call.name, full_text=full_text
            )
        return ToolResultBlock(tool_use_id=call.id, content=content, is_error=result.is_error)

    async def _dispatch_synthetic(self, call: ToolCall, parent_id: str | None) -> ToolResultBlock:
        synth = _SYNTHETIC_BY_NAME[call.name]
        return await synth.handle(self, call, parent_id)

    async def _handle_spawn_subagent(
        self, call: ToolCall, parent_id: str | None
    ) -> ToolResultBlock:
        """Recurse into a child AgentRunner for the named subagent.

        When ``run_in_background=True``, returns a task_id immediately and runs
        the child as a fire-and-forget asyncio.Task registered with the unified
        background-task registry. Cleanup at this runner's run() end cancels
        any still-pending background subagents.
        """
        sub_name = str(call.input.get("subagent_type", ""))
        sub_prompt = str(call.input.get("prompt", ""))
        background = bool(call.input.get("run_in_background", False))
        entry = self.subagents.get(sub_name)
        if entry is None:
            return await self._tool_error_result(call, parent_id, f"Unknown subagent: {sub_name}")

        if background:
            return await self._launch_subagent_task(
                entry=entry,
                sub_name=sub_name,
                prompt=sub_prompt,
                call=call,
                parent_id=parent_id,
            )

        conversation_id = f"conv_{generate_id()}"
        child_result, messages = await self._run_child(
            entry=entry, user_prompt=sub_prompt, parent_id=call.id, cache_key=conversation_id
        )
        if child_result.error:
            return await self._tool_error_result(
                call, parent_id, _child_error_payload(child_result)
            )

        self._retain_conversation(conversation_id, entry, messages, call.id)
        return await self._child_report_result(
            call, parent_id, conversation_id, child_result.output_text
        )

    async def _handle_message_subagent(
        self, call: ToolCall, parent_id: str | None
    ) -> ToolResultBlock:
        """Continue a retained child conversation with a follow-up message.

        The continuation is a fresh child runner seeded with the retained
        (post-compaction) history, on the same bearer — allowlist, audit
        attribution, and the shared tool budget all reconnect unchanged.
        """
        conversation_id = str(call.input.get("conversation_id", ""))
        message = str(call.input.get("message", ""))
        background = bool(call.input.get("run_in_background", False))

        conv = self._subagent_conversations.get(conversation_id)
        if conv is None:
            return await self._tool_error_result(
                call, parent_id, self._unknown_conversation_error(conversation_id)
            )
        if conv.in_use:
            return await self._tool_error_result(
                call,
                parent_id,
                f"Conversation {conversation_id} is busy with a previous message — "
                "wait for its reply first.",
            )
        # Set synchronously before any await: parallel dispatch batches can't
        # interleave here, so two same-target follow-ups in one turn serialize
        # into one success + one busy error. Touching last_used here also keeps
        # an actively-continued conversation off the eviction shortlist.
        conv.in_use = True
        conv.last_used = time.monotonic()

        if background:
            return await self._launch_subagent_task(
                entry=conv.entry,
                sub_name=conv.entry.name,
                prompt=message,
                call=call,
                parent_id=parent_id,
                conversation=conv,
            )

        try:
            child_result, messages = await self._run_child(
                entry=conv.entry,
                user_prompt=message,
                parent_id=conv.parent_tool_use_id,
                cache_key=conversation_id,
                resume_messages=list(conv.messages),
            )
            if child_result.error:
                # History unchanged — the follow-up is retryable.
                return await self._tool_error_result(
                    call, parent_id, _child_error_payload(child_result)
                )

            self._retain_conversation(
                conversation_id, conv.entry, messages, conv.parent_tool_use_id
            )
            return await self._child_report_result(
                call, parent_id, conversation_id, child_result.output_text
            )
        finally:
            conv.in_use = False

    def _unknown_conversation_error(self, conversation_id: str) -> str:
        """Explain an unresolvable conversation id as precisely as possible."""
        handle = (
            self._background_tasks.get(conversation_id)
            if self._background_tasks is not None
            else None
        )
        if handle is not None and handle.session_id == self.session_scope:
            if not handle.task.done():
                return (
                    f"Task {conversation_id} is still running — wait for it with "
                    "task_status(wait_seconds=N), then send your follow-up."
                )
            if terminal_status(handle.task) != "completed":
                return (
                    f"Task {conversation_id} did not complete successfully — "
                    "its conversation is not continuable; spawn a fresh subagent."
                )
        return (
            f"Unknown conversation: {conversation_id}. Conversations last only "
            "within your own run, and only the most recent ones are kept."
        )

    async def _child_report_result(
        self, call: ToolCall, parent_id: str | None, conversation_id: str, output_text: str
    ) -> ToolResultBlock:
        """Emit and return a child's report with its conversation footer."""
        result_text = _child_report_text(output_text, conversation_id)
        await self._emit(
            ToolResultEvent(
                tool_name=call.name,
                tool_call_id=call.id,
                content=result_text,
                parent_tool_use_id=parent_id,
            )
        )
        return ToolResultBlock(tool_use_id=call.id, content=result_text, is_error=False)

    def _retain_conversation(
        self,
        conversation_id: str,
        entry: SubagentEntry,
        messages: list[Message],
        parent_tool_use_id: str,
    ) -> None:
        """Retain (or refresh) a finished child conversation, LRU-bounded.

        Overflow past the cap is tolerated only while every entry is
        mid-follow-up (bounded by the parallel dispatch cap).
        """
        conv = self._subagent_conversations.get(conversation_id)
        if conv is None:
            conv = SubagentConversation(
                conversation_id=conversation_id,
                entry=entry,
                parent_tool_use_id=parent_tool_use_id,
            )
            self._subagent_conversations[conversation_id] = conv
        conv.messages = messages
        conv.last_used = time.monotonic()
        excess = len(self._subagent_conversations) - MAX_RETAINED_CONVERSATIONS
        if excess > 0:
            evictable = sorted(
                (c for c in self._subagent_conversations.values() if not c.in_use),
                key=lambda c: c.last_used,
            )
            for stale in evictable[:excess]:
                del self._subagent_conversations[stale.conversation_id]

    async def _launch_subagent_task(
        self,
        *,
        entry: SubagentEntry,
        sub_name: str,
        prompt: str,
        call: ToolCall,
        parent_id: str | None,
        conversation: SubagentConversation | None = None,
    ) -> ToolResultBlock:
        """Register a background child run (spawn or follow-up) and return its task_id."""
        if self._background_tasks is None:
            if conversation is not None:
                conversation.in_use = False
            err = "Background subagents require a BackgroundTaskRegistry — not configured."
            return ToolResultBlock(tool_use_id=call.id, content=err, is_error=True)

        task_id = f"bg_{generate_id()}"
        if conversation is None:
            # New spawn: nests under its own call; task_id doubles as the
            # conversation id once the task completes.
            child_parent_id, conversation_id = call.id, task_id
        else:
            # Follow-up: keeps nesting under, and reuses the id of, the
            # original spawn.
            child_parent_id = conversation.parent_tool_use_id
            conversation_id = conversation.conversation_id
        activity = TaskActivity()
        coro = self._run_subagent_task(
            entry=entry,
            prompt=prompt,
            parent_id=child_parent_id,
            conversation_id=conversation_id,
            activity=activity,
            conversation=conversation,
        )
        task = asyncio.create_task(coro, name=f"bg_subagent:{sub_name}:{task_id}")
        if conversation is not None:
            # Belt over the task body's finally: a kill_task landing before the
            # coroutine's first step cancels a never-started coroutine, whose
            # finally never runs — the done callback releases the guard on
            # every terminal path (idempotent with the finally).
            conv = conversation

            def _release(_task: asyncio.Task[str]) -> None:
                conv.in_use = False

            task.add_done_callback(_release)
        handle = TaskHandle(
            task_id=task_id,
            owner_id=self._task_owner,
            session_id=self.session_scope,
            task=task,
            spawned_at=time.monotonic(),
            subagent_name=sub_name,
            activity=activity,
        )
        self._background_tasks.register(handle)
        payload = json.dumps({"task_id": task_id})
        await self._emit(
            ToolResultEvent(
                tool_name=call.name,
                tool_call_id=call.id,
                content=payload,
                parent_tool_use_id=parent_id,
            )
        )
        return ToolResultBlock(tool_use_id=call.id, content=payload, is_error=False)

    def _make_child_runner(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        child_mcp: MCPClient,
        activity: tuple[TaskActivity, ...],
        cache_key: str,
        resume_messages: list[Message] | None = None,
    ) -> AgentRunner:
        # Children run on their own bearers (every spec gets a registered
        # token), so the middleware drains their boards — no board is passed.
        return AgentRunner(
            provider=self._provider,
            mcp_client=child_mcp,
            sink=self._sink,
            workspace=self._workspace,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            resume_messages=resume_messages,
            max_turns=self._max_turns,
            subagents=self.subagents,
            subagent_depth=self.subagent_depth + 1,
            max_subagent_depth=self.max_subagent_depth,
            background_tasks=self._background_tasks,
            session_scope=self.session_scope,
            activity=activity,
            cache_key=cache_key,
        )

    async def _run_child(
        self,
        *,
        entry: SubagentEntry,
        user_prompt: str,
        parent_id: str,
        cache_key: str,
        resume_messages: list[Message] | None = None,
        salvage_as: str | None = None,
        task_activity: TaskActivity | None = None,
    ) -> tuple[RunnerResult, list[Message]]:
        """Run one child conversation turn set; returns (result, final history).

        Per-subagent bearer → server-side allowlist + audit attribution. The
        returned history is what retention stores; this helper's own frame dies
        on return, so callers control whether it stays alive. When the run is
        cancelled mid-flight and *salvage_as* is set, the history so far is
        retained under that conversation id (``run()`` repairs the tail, so
        the transcript stays resumable).
        """
        ctx_token = _parent_tool_use_id.set(parent_id)
        try:
            async with MCPClient(url=self._mcp.url, bearer_token=entry.mcp_token) as child_mcp:
                child = self._make_child_runner(
                    system_prompt=entry.system_prompt,
                    user_prompt=user_prompt,
                    child_mcp=child_mcp,
                    activity=(
                        self._activity
                        if task_activity is None
                        else (*self._activity, task_activity)
                    ),
                    cache_key=cache_key,
                    resume_messages=resume_messages,
                )
                try:
                    result = await child.run()
                except asyncio.CancelledError:
                    if salvage_as is not None:
                        self._retain_conversation(salvage_as, entry, child.messages, parent_id)
                    raise
                finally:
                    # Folded here, not after teardown: a killed child's completed
                    # turns count too, and a teardown error can't drop them.
                    self._usage.add(child.usage)
                    self._publish_usage()
                messages = child.messages
                # Drop the runner reference: an exception from MCPClient
                # teardown below would otherwise pin it (and its grandchild
                # conversations) in the traceback.
                del child
        finally:
            _parent_tool_use_id.reset(ctx_token)
        return result, messages

    async def _run_subagent_task(
        self,
        *,
        entry: SubagentEntry,
        prompt: str,
        parent_id: str,
        conversation_id: str,
        activity: TaskActivity,
        conversation: SubagentConversation | None = None,
    ) -> str:
        """Background task body (spawn or follow-up); MCPClient cleanup runs
        even on cancel. Retains/refreshes the conversation on success — a
        failed child is better re-spawned — and on kill, so the agent can
        message a stopped subagent for what it found so far."""
        try:
            resume = list(conversation.messages) if conversation is not None else None
            result, messages = await self._run_child(
                entry=entry,
                user_prompt=prompt,
                parent_id=parent_id,
                # A conversation's id is its cache key, so a follow-up hits its cache.
                cache_key=conversation_id,
                resume_messages=resume,
                salvage_as=conversation_id,
                task_activity=activity,
            )
            if result.error:
                # The raise's traceback pins this frame until the cycle ends —
                # drop the history reference first so it can't ride along.
                del messages
                raise SubagentTaskError(f"{result.error_type}: {result.error}")
            self._retain_conversation(conversation_id, entry, messages, parent_id)
            # The footer rides the report the agent later reads via task_status
            # — the affordance is visible at the point of use, like foreground.
            return _child_report_text(result.output_text, conversation_id)
        finally:
            if conversation is not None:
                conversation.in_use = False


# ── Synthetic tool registry (populated after ``AgentRunner`` is defined) ────


_SYNTHETIC_TOOLS = [
    SyntheticTool(
        name=SPAWN_SUBAGENT_TOOL,
        # Each subagent has its own MCPClient + bearer; parent mutations are atomic.
        concurrency_safe=True,
        build=build_spawn_subagent,
        handle=AgentRunner._handle_spawn_subagent,
    ),
    SyntheticTool(
        name=MESSAGE_SUBAGENT_TOOL,
        # Independent conversations may run in parallel; same-conversation
        # follow-ups serialize via the per-conversation in_use guard.
        concurrency_safe=True,
        build=build_message_subagent,
        handle=AgentRunner._handle_message_subagent,
    ),
]
_SYNTHETIC_BY_NAME: dict[str, SyntheticTool] = {s.name: s for s in _SYNTHETIC_TOOLS}
