"""Runner-local pseudo-tools dispatched in-process by ``AgentRunner``."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from printer.harnesses.custom.types import ToolSchema

if TYPE_CHECKING:
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.subagent import SubagentRegistry
    from printer.harnesses.custom.types import ToolCall, ToolResultBlock


# ── Tool name constants (also used by the runner for dispatch) ──────────────

SPAWN_SUBAGENT_TOOL = "spawn_subagent"
MESSAGE_SUBAGENT_TOOL = "message_subagent"


# ── Descriptions ────────────────────────────────────────────────────────────

_SPAWN_SUBAGENT_DESCRIPTION_BASE = (
    "Delegate a sub-task to a specialized subagent. The subagent runs in a "
    "fresh context window with its own tool allowlist and returns a final "
    "report — that report becomes this tool's result, with a conversation id "
    "you can use to send follow-ups via message_subagent.\n\n"
    "## When to use\n"
    "- Open-ended research where intermediate tool output (web pages, file "
    "dumps, query results) would clutter your context but the conclusion "
    "won't.\n"
    '- Well-scoped lookups you can hand off entirely ("find every place '
    'that imports X", "summarize today\'s news on Y").\n'
    "- Parallel investigations: launch multiple ``spawn_subagent`` calls in "
    "one turn when the questions are independent.\n\n"
    "Skip it for: things you can answer with a single tool call, decisions "
    "you need full context for, or anything where you'd want to inspect "
    "intermediate state.\n\n"
    "## Writing the prompt\n"
    "Brief the subagent like a colleague who just walked into the room — "
    "they don't see your conversation, don't know what you've tried, don't "
    "know why this matters. Include:\n"
    "- The goal in one or two sentences.\n"
    "- What you've already learned or ruled out.\n"
    '- Any constraints ("under 200 words", "no web fetches", "only files '
    'under src/").\n'
    '- A specific question — "based on your findings, decide X" pushes '
    "synthesis onto the subagent; usually you want it to report and let "
    "you decide.\n\n"
    "Terse one-line prompts produce shallow generic work — brief properly."
)


# ── Schemas (static; the dynamic part is the description) ───────────────────

_SPAWN_SUBAGENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subagent_type": {
            "type": "string",
            "description": "Subagent name from the list in this tool's description.",
        },
        "description": {
            "type": "string",
            "description": "Short label (3-5 words) shown in the trace.",
        },
        "prompt": {
            "type": "string",
            "description": "Full task prompt for the subagent.",
        },
        "run_in_background": {
            "type": "boolean",
            "default": False,
            "description": (
                "When false (default), blocks until the subagent finishes and returns "
                "its report. When true, returns a task_id immediately so you can keep "
                "working in this turn — poll with task_status, block with "
                "task_status(wait_seconds=N), or cancel with kill_task. Once the task "
                "completes, its task_id doubles as the conversation id for "
                "message_subagent. Background tasks die when your run ends."
            ),
        },
    },
    "required": ["subagent_type", "description", "prompt"],
    "additionalProperties": False,
}

_MESSAGE_SUBAGENT_DESCRIPTION = (
    "Send a follow-up message to a subagent that already finished — it keeps "
    "full memory of its prior run and replies with a new report. Use it to "
    "drill into something a report mentioned, request detail it gathered but "
    "didn't include, or hand off the next step of the same investigation. "
    "A subagent you stopped with kill_task keeps its progress too — message "
    "its task_id to get what it found so far. Prefer this over briefing a "
    "fresh subagent whenever the question depends on context the earlier run "
    "already built. Conversations last until your run ends."
)

_MESSAGE_SUBAGENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "conversation_id": {
            "type": "string",
            "description": (
                "The conversation_id from an earlier report's "
                "<subagent-conversation ...> footer (a completed or killed "
                "background task's task_id works too)."
            ),
        },
        "message": {
            "type": "string",
            "description": (
                "Your follow-up. The subagent remembers everything from its "
                "prior run — state what you need next, don't re-brief."
            ),
        },
        "run_in_background": {
            "type": "boolean",
            "default": False,
            "description": (
                "When false (default), blocks until the reply is ready. When "
                "true, returns a task_id immediately (poll with task_status); "
                "the conversation id stays the same for later follow-ups."
            ),
        },
    },
    "required": ["conversation_id", "message"],
    "additionalProperties": False,
}


def conversation_footer(conversation_id: str) -> str:
    """The report footer that makes a finished child conversation addressable.

    Appended to every child report — foreground results and background reports
    read via task_status — so the affordance is visible at the point of use.
    """
    return (
        f'\n\n<subagent-conversation conversation_id="{conversation_id}"'
        ' follow-up="message_subagent" />'
    )


# ── Registry row ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SyntheticTool:
    """One row in the synthetic-tool registry.

    Holds everything needed to expose the tool, dispatch its calls, and
    answer the partition algorithm's concurrency-safety question. The
    registry list lives in ``runner.py`` because ``handle`` is an unbound
    ``AgentRunner`` method (defined after the class).
    """

    name: str
    concurrency_safe: bool
    build: Callable[[AgentRunner], ToolSchema | None]
    handle: Callable[[AgentRunner, ToolCall, str | None], Awaitable[ToolResultBlock]]


# ── Builders (called per-runner; return None to hide the tool) ──────────────


def spawn_subagent_tool(subagents: SubagentRegistry) -> ToolSchema:
    """The spawn tool as offered with *subagents* available."""
    entries = [subagents.get(n) for n in subagents.names]
    sub_lines = "\n".join(f"- {e.name}: {e.description}" for e in entries if e is not None)
    return ToolSchema(
        name=SPAWN_SUBAGENT_TOOL,
        description=f"{_SPAWN_SUBAGENT_DESCRIPTION_BASE}\n\nAvailable subagents:\n{sub_lines}",
        input_schema=_SPAWN_SUBAGENT_SCHEMA,
    )


def message_subagent_tool() -> ToolSchema:
    return ToolSchema(
        name=MESSAGE_SUBAGENT_TOOL,
        description=_MESSAGE_SUBAGENT_DESCRIPTION,
        input_schema=_MESSAGE_SUBAGENT_SCHEMA,
    )


def build_spawn_subagent(r: AgentRunner) -> ToolSchema | None:
    # Hidden when no subagents are registered or the recursion depth is spent.
    if not r.subagents or r.subagent_depth >= r.max_subagent_depth:
        return None
    return spawn_subagent_tool(r.subagents)


def build_message_subagent(r: AgentRunner) -> ToolSchema | None:
    # Same gate as spawn: the tool list is frozen at run start, so this is
    # declared upfront and the handler validates the conversation id.
    if not r.subagents or r.subagent_depth >= r.max_subagent_depth:
        return None
    return message_subagent_tool()
