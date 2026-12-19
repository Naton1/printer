"""Extracts structured numeric triggers from a freeform WatcherSpec.

Additive — the LLM tier always runs the full original prompt. Failures are
soft: empty triggers on any error means no fast path, never a missed condition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from printer.agents.role_run import RoleRunResult, RoleRunSpec, RoleTools, run_role_agent
from printer.agents.sleep.numeric_triggers import OptimizedWatcher
from printer.harnesses.base import AgentHarness
from printer.harnesses.models import load_last_report
from printer.mcp.run_context import RunContextRegistry, build_role_call_context
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.prompts.template import render
from printer.support.types import AgentRole
from printer.tracking.store import TrackingStore

if TYPE_CHECKING:
    from printer.agents.sleep.watcher_spec import WatcherSpec
    from printer.config import Settings

logger = structlog.get_logger().bind(component="watcher_optimizer")

_OPTIMIZER_SYSTEM_PROMPT = render("watcher_optimizer_system.jinja")
# Generous: a cold-start subprocess harness can spend ~30s on warmup + MCP
# handshake before the model reasons.
_OPTIMIZER_TIMEOUT_SECONDS = 120.0


def _format_user_prompt(watcher: WatcherSpec) -> str:
    symbols_line = f"\nSymbols: {', '.join(watcher.symbols)}" if watcher.symbols else ""
    baseline_block = f"\n\n## Baseline\n{watcher.baseline}" if watcher.baseline else ""
    return f"## Watcher prompt\n{watcher.prompt}{symbols_line}{baseline_block}"


async def gather_optimizer(store: TrackingStore, session_id: str) -> WatcherSpec | None:
    """The watcher on the session's newest report, as a resumed session reads
    it: the input the optimizer ran on for that report."""
    report = await load_last_report(store, session_id)
    return report.watcher if report else None


async def optimizer_step(
    watcher: WatcherSpec,
    *,
    harness: AgentHarness,
    store: TrackingStore,
    settings: Settings,
    session_id: str,
    cycle_id: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
) -> RoleRunResult[OptimizedWatcher]:
    """One optimizer run on *watcher*. Harnesses that route output via
    ``submit_output`` get a session scoped to that one tool; native-channel
    harnesses skip MCP entirely (nothing to call)."""
    needs_mcp = harness.harness_type.needs_output_model
    tools = (
        RoleTools(
            run_context=build_role_call_context(
                cycle_id=cycle_id,
                session_id=session_id,
                role=AgentRole.OPTIMIZER,
                harness_inst=harness,
                only_these_tools=(SUBMIT_FN_NAME,),
            ),
            registry=run_context_registry,
            mcp_http_url=mcp_http_url,
        )
        if needs_mcp
        else None
    )
    return await run_role_agent(
        spec=RoleRunSpec(
            role=AgentRole.OPTIMIZER,
            harness=harness,
            user_prompt=_format_user_prompt(watcher),
            system_prompt=_OPTIMIZER_SYSTEM_PROMPT,
            output_model=OptimizedWatcher,
            timeout=_OPTIMIZER_TIMEOUT_SECONDS,
        ),
        session_id=session_id,
        cycle_id=cycle_id,
        settings=settings,
        store=store,
        log=logger,
        tools=tools,
        subagents=(),
    )


async def optimize_watcher(
    *,
    watcher: WatcherSpec,
    optimizer_harness: AgentHarness,
    store: TrackingStore,
    settings: Settings,
    session_id: str,
    cycle_id: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
) -> tuple[OptimizedWatcher | None, str | None]:
    """Run the optimizer LLM and return ``(plan, run_id)``.

    ``plan`` is ``None`` when the optimizer run failed — the caller falls
    back to an empty plan (LLM tier still sees the full prompt) but can
    surface that the fast path is unarmed, which a silently-empty plan hid
    for whole watcher windows."""
    result = await optimizer_step(
        watcher,
        harness=optimizer_harness,
        store=store,
        settings=settings,
        session_id=session_id,
        cycle_id=cycle_id,
        run_context_registry=run_context_registry,
        mcp_http_url=mcp_http_url,
    )
    if result.parsed is None:
        logger.warning(
            "optimizer_failed_fast_path_unarmed",
            error=result.error,
            run_id=result.run_id,
            session_id=session_id,
        )
        return None, result.run_id
    logger.info(
        "optimizer_extracted",
        price_trigger_count=len(result.parsed.price_triggers),
        order_fill_trigger_count=len(result.parsed.order_fill_triggers),
        order_terminal_trigger_count=len(result.parsed.order_terminal_triggers),
        feed_poll_trigger_count=len(result.parsed.feed_poll_triggers),
        markets=sorted({t.market for t in result.parsed.price_triggers}),
    )
    return result.parsed, result.run_id
