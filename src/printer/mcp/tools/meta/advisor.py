"""Stronger-model second opinion: ``consult_advisor`` (MCP tool for watchers) and
``verify_proposed_fire`` (auto-invoke from the watcher loop to verify fires)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, ConfigDict, Field
from structlog.stdlib import BoundLogger

from printer.agents.role_run import RoleRunSpec, RoleTools, run_role_agent
from printer.harnesses.base import AgentHarness
from printer.mcp.auth import LOCAL_READ, resolve_run_context_from_request, tool_spec
from printer.mcp.run_context import RunContextRegistry, build_role_call_context
from printer.mcp.state import get_lifespan_resources
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.prompts.template import render
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.support.utils import DATETIME_FORMAT_FULL
from printer.tracking.store import TrackingStore

if TYPE_CHECKING:
    from printer.agents.sleep.watcher_spec import WatcherSpec
    from printer.config import Settings

_ADVISOR_SYSTEM_PROMPT = render("advisor_system.jinja")

# Advisor may use WebSearch to verify freshness/news claims; covers multi-search
# + thinking + harness post-submit wrap-up with margin for API latency variance.
_ADVISOR_TIMEOUT_SECONDS = 300.0

_VERIFY_FIRE_DEFAULT_QUESTION = (
    "The watcher proposes triggered=true. Verify against the watcher's stated "
    "criteria (honoring any exclusions) and the baseline (reject if the condition "
    "is already in the baseline). Reject if the item doesn't actually meet what "
    "was asked for."
)


class AdvisorVerdict(BaseModel):
    """Structured response from the advisor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agree: bool = Field(
        description="Whether the caller's proposed decision is sound. "
        "When verifying a proposed `triggered=true`, prefer `false` unless evidence "
        "is clean, fresh, and unambiguous."
    )
    reason: str = Field(
        description="Short justification — 1-3 sentences citing specific evidence "
        "(prices, timestamps, headlines)."
    )
    suggested_action: str = Field(
        default="",
        description="What the caller should do instead if you disagree. Empty when agreeing.",
    )


@dataclass(frozen=True, slots=True)
class PriorVerdict:
    """An earlier advisor rejection of the same proposal source, shown on re-consult."""

    at: datetime
    proposed: str
    rejected: str


@dataclass(frozen=True, slots=True)
class AdvisorOverride:
    """Why a proposed fire doesn't go through: the advisor's rejection, or —
    ``checked=False`` — a fail-closed caller dropping it because the advisor
    couldn't run."""

    reason: str
    checked: bool = True


def _format_user_prompt(
    *,
    question: str,
    evidence: str,
    proposed_decision: str,
    watch: WatcherSpec | None,
    prior_vetoes: Sequence[PriorVerdict] = (),
) -> str:
    now = datetime.now(UTC).strftime(DATETIME_FORMAT_FULL)
    sections = [f"## Now\n{now}", f"## Question / Uncertainty\n{question}"]
    if watch is not None:
        header = "## Watcher's stated criteria (what the agent asked to be woken for)"
        sections.append(f"{header}\n{watch.prompt}")
        if watch.baseline:
            header = "## Baseline (what the agent already knew when it set the watcher)"
            sections.append(f"{header}\n{watch.baseline}")
    if prior_vetoes:
        listed = "\n".join(
            f"- {v.at.strftime(DATETIME_FORMAT_FULL)} — proposed: {v.proposed} "
            f"— rejected: {v.rejected}"
            for v in prior_vetoes
        )
        sections.append(
            "## Earlier verdicts on this same trigger (this sleep window)\n"
            f"{listed}\n"
            "Each was a rejection. Approve now only if the evidence has materially "
            "changed from what those rejections examined — the same quote picture "
            "gets the same verdict."
        )
    sections.append(f"## Evidence gathered so far\n{evidence}")
    sections.append(f"## Caller's proposed decision\n{proposed_decision}")
    return "\n\n".join(sections)


_advisor_log = structlog.get_logger().bind(component="advisor")


async def invoke_advisor(
    *,
    advisor_harness: AgentHarness,
    store: TrackingStore,
    settings: Settings,
    session_id: str,
    cycle_id: str | None,
    question: str,
    evidence: str,
    proposed_decision: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    watch: WatcherSpec | None,
    market_types: frozenset[MarketType] = frozenset(),
    prior_vetoes: Sequence[PriorVerdict] = (),
    parent_run_id: str | None = None,
    timeout: float = _ADVISOR_TIMEOUT_SECONDS,
) -> AdvisorVerdict | None:
    """Run the advisor LLM and return a verdict. ``None`` on parse/harness
    failure. The verdict is judged against ``watch``'s criteria and baseline —
    required, so no path can drop them. The advisor gets read-only market-data
    tools for ``market_types`` so it can verify a price against the live broker
    feed; harnesses that route output via ``submit_output`` also keep that tool
    reachable."""
    if advisor_harness.harness_type == AgentHarnessType.NOOP:
        return None
    user_prompt = _format_user_prompt(
        question=question,
        evidence=evidence,
        proposed_decision=proposed_decision,
        watch=watch,
        prior_vetoes=prior_vetoes,
    )
    # Register an MCP session when there's something to expose: read-only
    # market-data tools for the watched markets, and/or submit_output for
    # harnesses that route structured output through it. With neither, a
    # native-channel harness would register an empty allowlist and abort.
    needs_mcp = advisor_harness.harness_type.needs_output_model or bool(market_types)
    tools = (
        RoleTools(
            run_context=build_role_call_context(
                cycle_id=cycle_id,
                session_id=session_id,
                role=AgentRole.ADVISOR,
                harness_inst=advisor_harness,
                only_these_tools=(SUBMIT_FN_NAME, *(m.value for m in market_types)),
                market_types=market_types,
            ),
            registry=run_context_registry,
            mcp_http_url=mcp_http_url,
        )
        if needs_mcp
        else None
    )
    result = await run_role_agent(
        spec=RoleRunSpec(
            role=AgentRole.ADVISOR,
            harness=advisor_harness,
            user_prompt=user_prompt,
            system_prompt=_ADVISOR_SYSTEM_PROMPT,
            output_model=AdvisorVerdict,
            timeout=timeout,
        ),
        session_id=session_id,
        cycle_id=cycle_id,
        settings=settings,
        store=store,
        log=_advisor_log,
        tools=tools,
        subagents=(),
        parent_run_id=parent_run_id,
    )
    return result.parsed


@tool_spec(LOCAL_READ, role=AgentRole.WATCHER)
async def consult_advisor(
    question: Annotated[
        str,
        Field(
            description="What you're uncertain about. Be specific — name the condition, "
            "the data point in question, why you're not sure.",
            max_length=2000,
        ),
    ],
    evidence: Annotated[
        str,
        Field(
            description="What you've found via tool calls: prices, timestamps, headlines. "
            "Cite specifics — the advisor reasons over your evidence and may spot-check "
            "freshness.",
            max_length=8000,
        ),
    ],
    proposed_decision: Annotated[
        str,
        Field(
            description="The decision you're inclined to make and why. "
            "E.g. 'trigger because SPY just printed 719.95 below the 720 threshold' "
            "or 'do not trigger because the headline is from yesterday'.",
            max_length=2000,
        ),
    ],
    ctx: Context,
) -> AdvisorVerdict:
    """Consult a stronger model when uncertain about a borderline call.

    Use sparingly — only when genuinely uncertain (threshold barely crossed,
    stale-quote suspicion, ambiguous or unverified headline, conflicting signals).
    The advisor sees your watch conditions and baseline, reasons over the evidence
    you provide, and can pull a fresh quote from the live market-data tools to
    confirm a price. Returns `agree` (whether your proposed decision is sound),
    `reason`, and (when disagreeing) `suggested_action`.
    """
    lifespan = get_lifespan_resources(ctx)
    parent = resolve_run_context_from_request(lifespan.registry)
    if parent is None:
        raise ToolError("missing or invalid session context")
    advisor_harness = lifespan.role_harness(AgentRole.ADVISOR, parent)
    try:
        verdict = await invoke_advisor(
            advisor_harness=advisor_harness,
            store=lifespan.tracker,
            settings=lifespan.settings,
            session_id=parent.session_id,
            cycle_id=parent.cycle_id,
            question=question,
            evidence=evidence,
            proposed_decision=proposed_decision,
            run_context_registry=lifespan.registry,
            mcp_http_url=lifespan.mcp_http_url,
            watch=parent.watch,
            market_types=parent.market_types,
            parent_run_id=parent.run_id,
        )
    except Exception as exc:
        raise ToolError("advisor failed to produce a verdict") from exc
    if verdict is None:
        raise ToolError("advisor failed to produce a verdict")
    return verdict


async def verify_proposed_fire(
    *,
    proposed_reason: str,
    proposed_summary: str,
    check_id: str,
    parent_run_id: str | None,
    cycle_id: str,
    session_id: str,
    store: TrackingStore,
    settings: Settings,
    advisor_harness: AgentHarness,
    log: BoundLogger,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    watch: WatcherSpec | None,
    market_types: frozenset[MarketType] = frozenset(),
    prior_vetoes: Sequence[PriorVerdict] = (),
    question: str = _VERIFY_FIRE_DEFAULT_QUESTION,
    timeout: float = _ADVISOR_TIMEOUT_SECONDS,
    fail_open: bool = True,
) -> AdvisorOverride | None:
    """Auto-invoke the advisor on a proposed ``triggered=true`` fire.

    Skips if the watcher already got a verdict from the advisor this check (one
    verdict max) — the consult saw the same criteria and baseline.
    ``parent_run_id`` is the proposing agent run for the audit trail — ``None``
    when the proposal has no agent run (feed-poll candidates). ``prior_vetoes``
    are this window's earlier rejections of the same trigger, so a re-consult
    reasons against them instead of starting fresh.
    Returns the advisor's override if it disagrees, ``None`` if the fire
    stands (agreed, already-consulted skip, or fail-open on advisor failure).
    Never raises — advisor failures resolve through ``fail_open``.

    ``fail_open=False`` drops the fire on an advisor failure instead of letting
    it through unverified, returning an unchecked override. An absent advisor
    (NOOP harness) always lets the fire stand — "no advisor configured" is not
    "advisor errored".
    """
    if advisor_harness.harness_type == AgentHarnessType.NOOP:
        return None
    try:
        if await store.tool_call_succeeded(check_id, consult_advisor.__name__):
            log.info("advisor_skipped_already_consulted", check_id=check_id)
            return None
        verdict = await invoke_advisor(
            advisor_harness=advisor_harness,
            store=store,
            settings=settings,
            session_id=session_id,
            cycle_id=cycle_id,
            question=question,
            evidence=proposed_summary,
            proposed_decision=proposed_reason,
            run_context_registry=run_context_registry,
            mcp_http_url=mcp_http_url,
            watch=watch,
            market_types=market_types,
            prior_vetoes=prior_vetoes,
            parent_run_id=parent_run_id,
            timeout=timeout,
        )
    except Exception:
        # Whatever run_role_agent didn't absorb (DB errors, validation, bugs).
        log.error("advisor_verify_error", check_id=check_id, exc_info=True)
        verdict = None
    if verdict is None:
        if fail_open:
            log.warning("advisor_failed_proceeding_with_fire", check_id=check_id)
            return None
        log.warning("advisor_failed_suppressing_fire", check_id=check_id)
        return AdvisorOverride("Advisor unavailable — dropped without a check.", checked=False)
    if verdict.agree:
        log.info("advisor_agreed_fire", check_id=check_id, reason=verdict.reason)
        return None
    log.info(
        "advisor_overrode_fire",
        check_id=check_id,
        original_reason=proposed_reason,
        advisor_reason=verdict.reason,
    )
    return AdvisorOverride(verdict.reason)


ADVISOR_TOOLS: tuple[Callable[..., Any], ...] = (consult_advisor,)
