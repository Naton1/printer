"""The roles a trial can run: each is the product's own step, so a trial gates,
times and prepares the role exactly as prod does."""

import json
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any

from fastmcp.exceptions import ToolError
from structlog.stdlib import BoundLogger

from evals.sandbox.spec import (
    DOCUMENT_FILE,
    FETCH_FILE,
    FetchRequest,
    Skip,
    TrialOutput,
    TrialSpec,
)
from printer.agents.role_run import RoleRunResult
from printer.agents.sleep.dream_deps import DreamDeps
from printer.agents.sleep.dreamer import (
    PRE_WAKE_BUFFER_SECONDS,
    DreamScreen,
    ScreenOutcome,
    gather_review,
    review_step,
    screen_step,
)
from printer.agents.sleep.light_dream import light_dream_step
from printer.agents.sleep.optimizer import gather_optimizer, optimizer_step
from printer.config import RiskLimits, Settings
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentHarness, run_model
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.tools.research.web_fetch import (
    SUMMARIZE_TIMEOUT_S,
    WebFetchClient,
    summarize_prompt,
    summary_answer,
)
from printer.support.documents import DocumentConverter
from printer.support.sandbox import Spawn
from printer.support.types import AgentRole
from printer.support.utils import ensure_utc, format_stored_prompt
from printer.tracking._runs import AgentRunHandle, TokenMetrics
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore


@dataclass(frozen=True, slots=True)
class TrialContext:
    """Everything a role reads in a trial."""

    spec: TrialSpec
    settings: Settings
    strategy: Strategy
    risk_overrides: RiskLimits
    store: TrackingStore
    harness: AgentHarness
    registry: RunContextRegistry
    mcp_http_url: str
    log: BoundLogger


def _dream_deps(c: TrialContext) -> DreamDeps:
    return DreamDeps(
        session_id=c.spec.session_id,
        strategy=c.strategy,
        risk_overrides=c.risk_overrides,
        settings=c.settings,
        store=c.store,
        run_context_registry=c.registry,
        mcp_http_url=c.mcp_http_url,
        log=c.log,
    )


def _ran(result: RoleRunResult[Any], timeout: float | None = None) -> TrialOutput:
    return TrialOutput(run_id=result.run_id, error_type=result.error_type, timeout_seconds=timeout)


async def _sleep_seconds(c: TrialContext) -> float:
    """The sleep prod gave the role, from the instant to the wake the session's
    newest cycle set: prod set the wake just before the role started, so this
    runs up to a couple of seconds short, rounded up to prod's usual whole
    seconds."""
    cycles = await c.store.list_cycles(limit=1, session_id=c.spec.session_id)
    if not cycles or cycles[0].next_wake_at is None:
        msg = f"Session {c.spec.session_id} has no cycle wake to replay its sleep from"
        raise ValueError(msg)
    return math.ceil((cycles[0].next_wake_at - c.spec.now).total_seconds())


async def _optimizer(c: TrialContext) -> TrialOutput:
    watcher = await gather_optimizer(c.store, c.spec.session_id)
    if watcher is None:
        return TrialOutput(skipped=Skip.NOT_DUE)
    return _ran(
        await optimizer_step(
            watcher,
            harness=c.harness,
            store=c.store,
            settings=c.settings,
            session_id=c.spec.session_id,
            cycle_id=c.spec.cycle_id,
            run_context_registry=c.registry,
            mcp_http_url=c.mcp_http_url,
        )
    )


async def _screen(c: TrialContext) -> TrialOutput:
    outcome = await screen_step(
        _dream_deps(c),
        cycle_id=c.spec.cycle_id,
        screen_harness=c.harness,
        sleep_seconds=await _sleep_seconds(c),
        now=c.spec.now,
    )
    if outcome is None:
        return TrialOutput(skipped=Skip.NOT_DUE)
    if outcome.run is None:
        return TrialOutput(skipped=Skip.FORCED_REVIEW)
    return _ran(outcome.run)


async def _review(c: TrialContext) -> TrialOutput:
    """The review of this sleep, on the decision prod recorded for it: the
    screen that approved it, gathered again at that screen's start, or the gate's
    own forcing at the review's start when no screen ran."""
    session_id, cycle_id = c.spec.session_id, c.spec.cycle_id
    screen = next(
        (
            s
            for s in await c.store.get_session_dream_screens(session_id)
            if s["cycle_id"] == cycle_id and s["approved"]
        ),
        None,
    )
    gathered_at = ensure_utc(screen["created_at"]) if screen else c.spec.now
    review = await gather_review(c.store, session_id, cycle_id, now=gathered_at)
    if review is None:
        return TrialOutput(skipped=Skip.NOT_DUE)
    reason = screen["reason"] if screen else review.gate.force_reason
    if reason is None:
        return TrialOutput(skipped=Skip.NOT_DUE)
    timeout = await _sleep_seconds(c) - PRE_WAKE_BUFFER_SECONDS
    result = await review_step(
        ScreenOutcome(
            review, DreamScreen(should_dream=True, reason=reason), run=None, review_timeout=timeout
        ),
        _dream_deps(c),
        cycle_id=cycle_id,
        harness=c.harness,
        now=c.spec.now,
    )
    return TrialOutput(skipped=Skip.NOT_DUE) if result is None else _ran(result, timeout)


async def _light_dream(c: TrialContext) -> TrialOutput:
    result = await light_dream_step(_dream_deps(c), harness=c.harness, now=c.spec.now)
    return TrialOutput(skipped=Skip.NOT_DUE) if result is None else _ran(result)


# What the agent gets when the summary is empty or calls the page blocked or empty.
_NO_SUMMARY = "[No summary: the agent gets the page's full text instead.]"


def _summary_run(c: TrialContext, prompt: str) -> AbstractAsyncContextManager[AgentRunHandle]:
    return c.store.agent_run(
        agent_type=AgentRole.SUMMARIZE,
        session_id=c.spec.session_id,
        cycle_id=c.spec.cycle_id,
        prompt=format_stored_prompt("", prompt),
        run_model=run_model(c.harness),
    )


async def _summarize(c: TrialContext) -> TrialOutput:
    """The answer the scenario's query gets from its PDF, read and summarized by
    the arm's fetch_webpage code. The run's result holds the text the summarizer
    read and the answer the agent got."""
    inputs = c.spec.inputs
    request = FetchRequest.model_validate_json((inputs / FETCH_FILE).read_text())
    try:
        async with WebFetchClient(documents=DocumentConverter(c.settings)) as client:
            document, pages = await client.read_pdf((inputs / DOCUMENT_FILE).read_bytes())
    except ToolError as e:
        async with _summary_run(c, "") as run:
            answer = f"[fetch_webpage failed instead of answering: {e}]"
            run.result_json = json.dumps({"document": "", "answer": answer})
        return TrialOutput(run_id=run.id)
    prompt, coverage = summarize_prompt(document, request.query, pages=pages, cut=None)
    async with _summary_run(c, prompt) as run:
        try:
            # Evals never run in the container, so nothing here is confined.
            completion = await c.harness.complete(
                prompt, spawn=Spawn(confined=False), timeout=SUMMARIZE_TIMEOUT_S
            )
        except Exception as e:
            run.status = AgentRunStatus.FAILED
            run.error = str(e) or type(e).__name__
            return TrialOutput(run_id=run.id)
        run.token_metrics = TokenMetrics.from_metadata(completion.metadata)
        summary = summary_answer(completion.text, coverage)[1]
        run.result_json = json.dumps({"document": document, "answer": summary or _NO_SUMMARY})
    return TrialOutput(run_id=run.id)


ROLES: dict[AgentRole, Callable[[TrialContext], Awaitable[TrialOutput]]] = {
    AgentRole.OPTIMIZER: _optimizer,
    AgentRole.DREAMER_SCREEN: _screen,
    AgentRole.DREAMER: _review,
    AgentRole.LIGHT_DREAMER: _light_dream,
    AgentRole.SUMMARIZE: _summarize,
}
