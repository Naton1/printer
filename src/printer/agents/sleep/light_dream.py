"""Light dream — persistent running memory maintained across cycles.

After each cycle, the light dream agent captures what the main agent
learned, discovered, and researched into a running knowledge base.  Unlike
agent notes (which the agent controls), running memory is externally
maintained and cannot be edited or deleted by the agent.

The light dream:
- Runs after every report cycle, one run at a time per session; an early
  wake doesn't cut it
- Captures every report cycle since the last one in memory, oldest first, so
  a run that wasn't started, timed out, or was cancelled by a stop defers its
  cycle to a later run
- Has read-only MCP tools to inspect cycle events and agent notes
- Rewrites the full memory blob each time (prioritizes what's current)
- Persists to running_memory_history table (latest entry = current memory)

Public API:
    LightDreamResult      — structured output from a light dream run
    maybe_light_dream()   — sleep-phase entry: precondition check → run
"""

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from printer.agents.role_run import RoleRunResult, RoleRunSpec, run_role_agent
from printer.agents.sleep.dream_deps import DreamDeps
from printer.agents.sleep.dreamer import get_standing_dream_journal
from printer.config import Settings
from printer.harnesses.base import AgentHarness
from printer.prompts.builder import format_notes, format_operator_messages
from printer.prompts.system_rules import market_mechanics_text
from printer.prompts.template import render
from printer.support.types import AgentHarnessType, AgentRole
from printer.support.utils import DATETIME_FORMAT_FULL, pluralize
from printer.tracking.models import (
    EventBlock,
    EventType,
    OperatorMessage,
    PendingMemoryCycle,
    ToolCallRecord,
)
from printer.tracking.store import TrackingStore

if TYPE_CHECKING:
    from printer.agents.sleep.health import SleepAgentHealth
    from printer.core.strategy import Strategy


# ── Constants ────────────────────────────────────────────────────────────────

# A run's own cap: a run outlives the sleep that started it.
_LIGHT_DREAM_TIMEOUT = 300.0
# Soft size target, stated to the model. Output is saved in full at any size: a
# cut would delete the durable rules models park at the end of the memory.
_MAX_MEMORY_CHARS = 10000
# The agent's reasoning for a cycle is pushed into the prompt (pull-by-tool was
# skipped or came back empty in most runs). The agent's own words are a few
# thousand chars; the subagent streams it read are the bulk, and their durable
# content sits at the end of long blocks, so whole blocks beat heads of many.
_REASONING_MAX_CHARS = 60_000
# Uncaptured cycles one run takes on, oldest first; the rest wait for later runs.
_MAX_BACKLOG_CYCLES = 6
_PARTIAL_MIN_CHARS = 2_000
_REASONING_TYPES = frozenset({EventType.THINKING, EventType.TEXT})

# ── System prompt ────────────────────────────────────────────────────────────

_LIGHT_DREAM_SYSTEM_PROMPT = render("light_dream_system.jinja", max_memory_chars=_MAX_MEMORY_CHARS)

# ── Models ───────────────────────────────────────────────────────────────────


class LightDreamResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: str = Field(
        description="Updated running memory. Rewrite the full memory, "
        "carrying durable learnings forward. "
        f"Stay under {_MAX_MEMORY_CHARS} characters.",
    )


class CycleMaterial(NamedTuple):
    """A pending cycle's stored record, as the light dream reads it."""

    cycle: PendingMemoryCycle
    blocks: Sequence[EventBlock]
    deletions: Sequence[ToolCallRecord]
    messages: list[OperatorMessage]


class CycleCapture(NamedTuple):
    """One cycle's material for the light dream prompt."""

    number: int
    summary: str
    plan: str
    reasoning: str | None = None
    note_deletions: str | None = None
    operator_messages: str | None = None

    @property
    def has_output(self) -> bool:
        return bool(self.summary.strip() or self.plan.strip())


# ── Core ─────────────────────────────────────────────────────────────────────


class _Part(NamedTuple):
    seq: int
    kind: str
    parent: str  # subagent stream id; "" for the agent's own block
    content: str

    @property
    def header(self) -> str:
        tags = [
            tag
            for tag in (
                "subagent" if self.parent else "",
                "thinking" if self.kind == EventType.THINKING else "",
            )
            if tag
        ]
        label = f" · {' '.join(tags)}" if tags else ""
        return f"[seq {self.seq}{label}]\n"

    @property
    def cost(self) -> int:
        """Its size shown whole, with the blank line before the next part."""
        return len(self.header) + 2 + len(self.content)


def format_reasoning(
    blocks: Sequence[EventBlock], *, cycle_number: int, max_chars: int = _REASONING_MAX_CHARS
) -> str | None:
    """The agent's reasoning for one cycle, in sequence and within *max_chars*:
    its own narration and thinking whole (from the end of the cycle when even
    those overflow), then the subagent streams it read — whole while they fit,
    each subagent's largest block first, one tail partial, and a count of the
    rest. Every cut block names the get_cycle_events call that returns it in
    full. Exact duplicates render once, the agent's copy winning. None when
    the cycle has no reasoning.
    """
    parts = _reasoning_parts(blocks)
    if not parts:
        return None
    # Room for the omitted-blocks line at its widest: every part omitted, both
    # ends at the last seq.
    last = parts[-1].seq
    budget = max_chars - len(_omitted_line(cycle_number, len(parts), last, last)) - 2
    shown = _shown_chars(_admission_order(parts, budget), budget, cycle_number)
    return _render(parts, shown, cycle_number)


def _reasoning_parts(blocks: Sequence[EventBlock]) -> list[_Part]:
    """The cycle's reasoning blocks in sequence, each text once: a subagent's
    copy of the agent's own text gives way to it."""
    own_text = {
        b["content"].strip()
        for b in blocks
        if not b["parent_tool_use_id"] and b["event_type"] in _REASONING_TYPES
    }
    seen: set[str] = set()
    parts: list[_Part] = []
    for b in blocks:
        content = b["content"].strip()
        if b["event_type"] not in _REASONING_TYPES or not content or content in seen:
            continue
        if b["parent_tool_use_id"] and content in own_text:
            continue
        seen.add(content)
        parts.append(_Part(b["seq"], b["event_type"], b["parent_tool_use_id"] or "", content))
    return parts


def _admission_order(parts: list[_Part], budget: int) -> list[_Part]:
    """The order parts claim the budget: the agent's own first, then each
    subagent's largest block, then the rest of the subagents', largest first."""
    own = [p for p in parts if not p.parent]
    # The agent's own words fit whole in the normal case; when they alone
    # overflow (a harness that attributes everything to the agent), keep the
    # end of the cycle, where the decisions are.
    if sum(p.cost for p in own) > budget:
        own.reverse()
    subagent = [p for p in parts if p.parent]
    largest: dict[str, _Part] = {}
    for p in subagent:
        if p.parent not in largest or len(p.content) > len(largest[p.parent].content):
            largest[p.parent] = p
    subagent.sort(key=lambda p: (largest[p.parent] is not p, -len(p.content)))
    return own + subagent


def _shown_chars(order: list[_Part], budget: int, cycle_number: int) -> dict[int, int]:
    """How many chars of each part to show, by seq; a part left out is omitted.
    Each part in *order* is shown whole while it fits. The first that doesn't
    shows its tail instead if at least _PARTIAL_MIN_CHARS of it fit, and that
    fills the budget."""
    shown: dict[int, int] = {}
    remaining = budget
    for p in order:
        if p.cost <= remaining:
            shown[p.seq] = len(p.content)
            remaining -= p.cost
            continue
        # The marker at its widest, and the newline after it.
        tail = remaining - len(p.header) - 2 - len(_cut_marker(p, 0, cycle_number)) - 1
        if tail >= _PARTIAL_MIN_CHARS:
            shown[p.seq] = tail
            break
    return shown


def _render(parts: list[_Part], shown: dict[int, int], cycle_number: int) -> str:
    rendered: list[str] = []
    omitted: list[_Part] = []
    for p in parts:
        chars = shown.get(p.seq, 0)
        if chars >= len(p.content):
            rendered.append(p.header + p.content)
        elif chars == 0:
            omitted.append(p)
        else:
            cut = _cut_marker(p, chars, cycle_number)
            rendered.append(p.header + cut + "\n" + p.content[-chars:].lstrip())
    if omitted:
        rendered.append(_omitted_line(cycle_number, len(omitted), omitted[0].seq, omitted[-1].seq))
    return "\n\n".join(rendered)


def _cut_marker(p: _Part, shown: int, cycle_number: int) -> str:
    return (
        f"… (+{len(p.content) - shown:,} chars — get_cycle_events(cycle_number="
        f"{cycle_number}, seq={p.seq}, max_content_chars=0) returns it in full)"
    )


def _omitted_line(cycle_number: int, count: int, first: int, last: int) -> str:
    where = f"(seq {first})" if count == 1 else f"between seq {first} and {last}"
    pronoun = "it" if count == 1 else "them"
    return (
        f"_({pluralize(count, 'block')} omitted {where} — "
        f"get_cycle_events(cycle_number={cycle_number}) lists {pronoun}.)_"
    )


def format_backlog_reasoning(
    cycles: Sequence[tuple[int, Sequence[EventBlock]]], *, max_chars: int
) -> list[str | None]:
    """Reasoning for each ``(cycle_number, blocks)`` in order, sharing *max_chars*:
    smallest cycle first, each takes up to an even share of what's left, so a
    light cycle's unused share goes to the heavier ones.
    """
    rendered: list[str | None] = [None] * len(cycles)
    remaining = max_chars
    order = sorted(range(len(cycles)), key=lambda i: sum(len(b["content"]) for b in cycles[i][1]))
    for taken, i in enumerate(order):
        number, blocks = cycles[i]
        text = format_reasoning(
            blocks, cycle_number=number, max_chars=remaining // (len(cycles) - taken)
        )
        rendered[i] = text
        remaining -= len(text or "")
    return rendered


def capture_cycles(materials: Sequence[CycleMaterial], *, now: datetime) -> list[CycleCapture]:
    """Prompt material for each pending cycle, oldest first, sharing one
    reasoning budget. Older cycles' summaries are charged to that budget, so a
    backlog's summaries and reasoning together fit where one cycle's reasoning
    would — down to half the budget, so reasoning always keeps a share.
    """
    older_summaries = sum(len(m.cycle["summary"]) for m in materials[:-1])
    reasoning = format_backlog_reasoning(
        [(m.cycle["cycle_number"], m.blocks) for m in materials],
        max_chars=max(_REASONING_MAX_CHARS - older_summaries, _REASONING_MAX_CHARS // 2),
    )
    return [
        CycleCapture(
            number=m.cycle["cycle_number"],
            summary=m.cycle["summary"],
            plan=m.cycle["next_cycle_plan"],
            reasoning=text,
            note_deletions=format_deleted_notes(m.deletions),
            operator_messages=format_operator_messages(m.messages, now=now) if m.messages else None,
        )
        for m, text in zip(materials, reasoning, strict=True)
    ]


async def _capture_pending(
    store: TrackingStore, session_id: str, pending: Sequence[PendingMemoryCycle], *, now: datetime
) -> list[CycleCapture]:
    """Load each pending cycle's record and render it; only the capped
    renders outlive this call, not the raw event blocks."""

    async def load(cycle: PendingMemoryCycle) -> CycleMaterial:
        (blocks, _total), deletions, messages = await asyncio.gather(
            store.get_event_blocks(cycle["cycle_id"], event_types=_REASONING_TYPES),
            store.get_tool_calls(
                cycle["cycle_id"], role=AgentRole.AGENT, tool_names=("delete_note",)
            ),
            store.get_messages_for_cycle(session_id, cycle["cycle_id"]),
        )
        return CycleMaterial(cycle, blocks, deletions, messages)

    return capture_cycles(await asyncio.gather(*(load(c) for c in pending)), now=now)


def format_deleted_notes(calls: Sequence[ToolCallRecord]) -> str | None:
    """Keys of the notes the agent deleted this cycle — the one change the notes
    render can't show. None when nothing was deleted."""
    keys: list[str] = []
    for call in calls:
        if call.subagent_name or call.error or call.tool_name != "delete_note":
            continue
        key = json.loads(call.args_json or "{}").get("key")
        if isinstance(key, str) and key not in keys:
            keys.append(key)
    return "\n".join(f"- {key}" for key in keys) or None


def _build_user_prompt(
    *,
    cycles: Sequence[CycleCapture],
    strategy_text: str,
    current_memory: str | None,
    deep_review: str | None = None,
    notes: str | None = None,
    platform_mechanics: str | None = None,
    now: datetime,
    latest_cycle: int,
) -> str:
    """Build the user prompt for a light dream run over *cycles*, oldest first.

    *latest_cycle* is the session's newest report cycle: past *cycles* when
    the run is catching up on a backlog.
    """
    if not cycles:
        raise ValueError("a light dream needs at least one cycle")
    return render(
        "light_dream_user.jinja",
        now=now.strftime(DATETIME_FORMAT_FULL),
        cycles=cycles,
        latest_cycle=latest_cycle,
        strategy_text=strategy_text,
        current_memory=current_memory,
        current_memory_chars=len(current_memory or ""),
        max_memory_chars=_MAX_MEMORY_CHARS,
        deep_review=deep_review,
        notes=notes,
        platform_mechanics=platform_mechanics,
    )


class LightDreamInput(NamedTuple):
    """A light dream's prompt and the cycles it covers, oldest first."""

    user_prompt: str
    pending: list[PendingMemoryCycle]
    # The session's newest report cycle: past ``newest`` while catching up.
    latest_cycle: int

    @property
    def newest(self) -> PendingMemoryCycle:
        """The cycle the run is attributed to."""
        return self.pending[-1]


async def gather_light_dream(
    store: TrackingStore, session_id: str, strategy: Strategy, settings: Settings, *, now: datetime
) -> LightDreamInput | None:
    """The light dream's input at *now*: the report cycles since the newest
    one already in running memory (the oldest ``_MAX_BACKLOG_CYCLES``), with
    the agent's notes and, while reviews run, the one standing in its prompt.
    None when nothing is pending."""
    pending, latest = await store.get_cycles_pending_memory(session_id, limit=_MAX_BACKLOG_CYCLES)
    if not pending:
        return None
    current_memory, agent_notes, cycles, dream_journal = await asyncio.gather(
        store.get_running_memory(session_id),
        store.get_notes(session_id),
        _capture_pending(store, session_id, pending, now=now),
        get_standing_dream_journal(store, session_id, settings, now=now),
    )
    user_prompt = _build_user_prompt(
        cycles=cycles,
        strategy_text=strategy.strategy,
        current_memory=current_memory,
        deep_review=dream_journal,
        # Full bodies, not a listing: it can only avoid restating what it can see.
        notes=format_notes(agent_notes, now=now) if agent_notes else None,
        platform_mechanics=market_mechanics_text(strategy.market_types) or None,
        now=now,
        latest_cycle=latest,
    )
    return LightDreamInput(user_prompt, pending, latest)


async def run_light_dream(
    gathered: LightDreamInput, deps: DreamDeps, *, harness: AgentHarness
) -> RoleRunResult[LightDreamResult]:
    """One light dream run on *gathered*, saving the memory it writes.

    The run is attributed to the newest cycle it captured, which becomes the
    next run's starting point.
    """
    cycle_id = gathered.newest["cycle_id"]
    result = await run_role_agent(
        spec=RoleRunSpec(
            role=AgentRole.LIGHT_DREAMER,
            harness=harness,
            user_prompt=gathered.user_prompt,
            system_prompt=_LIGHT_DREAM_SYSTEM_PROMPT,
            output_model=LightDreamResult,
            timeout=_LIGHT_DREAM_TIMEOUT,
        ),
        session_id=deps.session_id,
        cycle_id=cycle_id,
        settings=deps.settings,
        store=deps.store,
        log=deps.log,
        tools=deps.tools_for(AgentRole.LIGHT_DREAMER, harness, cycle_id=cycle_id),
        strategy=deps.strategy,
        stop_requested=deps.stop_requested,
    )
    if result.parsed is not None:
        content = result.parsed.memory
        await deps.store.save_running_memory_content(
            run_id=result.run_id,
            cycle_number=gathered.newest["cycle_number"],
            content=content,
        )
        deps.log.info(
            "light_dream_completed", memory_chars=len(content), backlog=len(gathered.pending)
        )
    else:
        deps.log.info("light_dream_no_result", error=result.error, backlog=len(gathered.pending))
    return result


# ── Sleep-phase entry points ─────────────────────────────────────────────────


async def light_dream_step(
    deps: DreamDeps, *, harness: AgentHarness, now: datetime
) -> RoleRunResult[LightDreamResult] | None:
    """Fold the pending cycles into the running memory: None when nothing is
    pending, else the run."""
    gathered = await gather_light_dream(
        deps.store, deps.session_id, deps.strategy, deps.settings, now=now
    )
    if gathered is None:
        deps.log.debug("light_dream_skipped_nothing_pending")
        return None
    if gathered.latest_cycle > gathered.newest["cycle_number"]:
        deps.log.warning(
            "light_dream_catching_up",
            oldest=gathered.pending[0]["cycle_number"],
            newest=gathered.newest["cycle_number"],
            latest=gathered.latest_cycle,
        )
    return await run_light_dream(gathered, deps, harness=harness)


async def maybe_light_dream(
    deps: DreamDeps, *, harness: AgentHarness, health: SleepAgentHealth
) -> None:
    """Run a light dream if conditions are met.

    Non-EXPECTED errors propagate to the sleep phase's ``_run_sleep_agent``
    wrapper, which logs them with traceback so a broken light dream never
    blocks the main loop. A run that completes records its outcome on
    *health* (EXPECTED errors surface as ``parsed=None``, which would
    otherwise degrade silently); precondition skips record nothing.
    """
    if harness.harness_type == AgentHarnessType.NOOP:
        # No LLM = no memory update. SCRIPTED parents get NOOP here via
        # _substitute_scripted (support/model_config.py).
        return
    result = await light_dream_step(deps, harness=harness, now=datetime.now(UTC))
    if result is not None:
        health.record("light_dream", ok=result.parsed is not None, error=result.error or "")
