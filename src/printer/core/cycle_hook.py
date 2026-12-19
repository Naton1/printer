"""Run the agent-authored cycle-start hook and capture its output.

The agent saves ``on_cycle_start.py`` in its session workspace; every
cycle runs it first and injects its stdout into the cycle prompt. Failures
and timeouts are injected too — the script is the agent's own, so it must
see them to fix it.

Each hook run gets an ``agent_runs`` row (agent_type=hook) so its MCP tool
calls persist to the audit trail under that run_id; run_cycle links the
row to the cycle once the cycle exists.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

import structlog

from printer.config import Settings, sanitized_env
from printer.core.strategy import Strategy
from printer.mcp.run_context import (
    RunContextRegistry,
    build_hook_context,
    registered_run_context,
)
from printer.prompts.system_rules import HOOK_OUTPUT_MAX_CHARS
from printer.support.paths import SCRIPT_FAILURE_PREFIX
from printer.support.proc import POSIX, CappedProcOutput, run_capped
from printer.support.sandbox import agent_spawn
from printer.support.sandbox_denials import refusal_lines
from printer.support.text import truncate
from printer.support.types import AgentHarnessType, AgentRole
from printer.support.utils import generate_id
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

HOOK_FILENAME = "on_cycle_start.py"
_TIMEOUT_SECONDS = 60.0
_MAX_STDOUT_BYTES = 64 * 1024
_MAX_STDERR_BYTES = 16 * 1024
_MAX_STDERR_CHARS = 2_000


@dataclass(frozen=True, slots=True)
class CycleHookResult:
    """Outcome of a hook run — prompt-ready text plus the run row id."""

    text: str
    run_id: str


async def run_cycle_start_hook(
    workspace: Path,
    strategy: Strategy,
    session_id: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    settings: Settings,
    store: TrackingStore,
) -> CycleHookResult | None:
    """Run ``{workspace}/on_cycle_start.py``; return prompt-ready section text
    plus the id of the ``agent_runs`` row recorded for the run.

    ``None`` when the hook can't apply (restricted deployment, scripted
    harness, no session) or the script doesn't exist. Once the script runs,
    every failure mode returns fail-visible text instead of raising.
    """
    if (
        not settings.unrestricted  # restricted agents can't author workspace files
        or not session_id
        # ScriptedHarness never reads the prompt, and no LLM exists to author the file.
        or strategy.harness is AgentHarnessType.SCRIPTED
    ):
        return None
    script = workspace / HOOK_FILENAME
    if not script.is_file():
        return None
    run_id = generate_id()
    log = logger.bind(strategy=strategy.name, session_id=session_id, component="cycle_hook")
    try:
        text = await _run(
            script,
            strategy,
            session_id,
            run_context_registry,
            mcp_http_url,
            settings,
            store,
            run_id,
            log,
        )
    except Exception as e:
        log.warning("cycle_hook_failed", exc_info=True)
        return CycleHookResult(text=f"[{HOOK_FILENAME} failed to run: {e}]", run_id=run_id)
    return CycleHookResult(text=text, run_id=run_id)


async def _run(
    script: Path,
    strategy: Strategy,
    session_id: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    settings: Settings,
    store: TrackingStore,
    run_id: str,
    log: structlog.stdlib.BoundLogger,
) -> str:
    run_context = build_hook_context(
        strategy, session_id=session_id, settings=settings, run_id=run_id
    )
    started = time.monotonic()
    async with store.agent_run(
        agent_type=AgentRole.HOOK, session_id=session_id, cycle_id=None, run_id=run_id
    ) as handle:
        try:
            async with registered_run_context(
                run_context_registry, run_context, mcp_http_url, settings=settings
            ) as (_, mcp_config):
                spawn = agent_spawn(settings, AgentRole.HOOK, session_id=session_id)
                argv, spawn_env = spawn.command(["python3", HOOK_FILENAME])
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(script.parent),
                    env=sanitized_env({**mcp_config.env_vars(), **spawn_env}),
                    start_new_session=POSIX,
                )
                out = await run_capped(
                    proc,
                    timeout=_TIMEOUT_SECONDS,
                    stdout_cap=_MAX_STDOUT_BYTES,
                    stderr_cap=_MAX_STDERR_BYTES,
                    reap_stragglers=True,
                )
        except Exception as e:
            handle.error = str(e)
            raise

        stdout = out.stdout.decode("utf-8", errors="replace").strip()
        stderr = out.stderr.decode("utf-8", errors="replace").strip()
        timed_out_killed = out.timed_out and not out.exited_before_timeout
        if proc.returncode != 0 or timed_out_killed:
            handle.status = AgentRunStatus.FAILED
            handle.error = (
                f"timed out after {_TIMEOUT_SECONDS:.0f}s and was killed"
                if timed_out_killed
                # The shim's refusal says why a confined hook never ran.
                else "\n".join([f"exited {proc.returncode}", *refusal_lines(stderr.splitlines())])
            )
        handle.result_json = json.dumps(
            {
                "exit_code": proc.returncode,
                "timed_out": out.timed_out,
                "stdout_chars": len(stdout),
            }
        )
    log.info(
        "cycle_hook_ran",
        run_id=run_id,
        duration_ms=int((time.monotonic() - started) * 1000),
        exit_code=proc.returncode,
        stdout_chars=len(stdout),
        timed_out=out.timed_out,
    )
    return _format(stdout, stderr, proc.returncode, out)


def _format(stdout: str, stderr: str, exit_code: int | None, out: CappedProcOutput) -> str:
    output = truncate(
        stdout,
        HOOK_OUTPUT_MAX_CHARS,
        marker=f"\n[output truncated at {HOOK_OUTPUT_MAX_CHARS} chars]",
    )
    parts = [output] if output else []
    overflows = [
        f"[{name} exceeded {cap} bytes — process killed]"
        for name, over, cap in (
            ("stdout", out.stdout_over, _MAX_STDOUT_BYTES),
            ("stderr", out.stderr_over, _MAX_STDERR_BYTES),
        )
        if over
    ]
    if out.timed_out:
        marker = (
            f"[{HOOK_FILENAME} exited but a background process kept its output open past "
            f"{_TIMEOUT_SECONDS:.0f}s — leftovers killed. Let the script finish on its own; "
            "background children are killed when it returns]"
            if out.exited_before_timeout
            else f"[{HOOK_FILENAME} timed out after {_TIMEOUT_SECONDS:.0f}s and was killed]"
        )
        return "\n".join([*parts, *overflows, marker])
    if exit_code != 0:
        parts.extend(overflows)
        parts.append(f"[{HOOK_FILENAME} exited {exit_code}]")
        if stderr_tail := stderr[-_MAX_STDERR_CHARS:]:
            parts.append(stderr_tail)
        return "\n".join(parts)
    # A clean exit can still carry the script client's failed-call count, and the
    # output above it is partial without it.
    failures = [line for line in stderr.splitlines() if line.startswith(SCRIPT_FAILURE_PREFIX)]
    return "\n".join([output or f"({HOOK_FILENAME} ran and printed nothing)", *failures])
