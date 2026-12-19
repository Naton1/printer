"""ScriptedHarness — runs a Python ``Script`` class instead of an LLM."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel

from printer.harnesses.base import (
    AgentResult,
    CompletionResult,
    EventSink,
    UsageCapture,
    emit_summary,
    require_trading_or_result,
)
from printer.harnesses.custom.mcp_client import MCPClient
from printer.harnesses.models import CycleReport
from printer.mcp.run_context import McpConfig
from printer.scripted.base import Script, ScriptContext, script_config_type
from printer.support.model_config import DEFAULTS
from printer.support.types import AgentErrorType, AgentHarnessType, AgentRole, ToolAccess
from printer.tracking.models import ErrorEvent, TextEvent

if TYPE_CHECKING:
    from printer.agents.subagents.spec import SubagentSpec
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credentials
    from printer.support.sandbox import Spawn

logger = structlog.get_logger()


class ScriptedHarness:
    """Harness implementation that delegates each cycle to a Python class.

    The class is supplied (already imported and validated by the Strategy YAML
    validator) at construction. Each ``run()`` call instantiates a fresh script
    so per-cycle state can't leak across cycles.
    """

    def __init__(
        self,
        *,
        script_class: type[Script],
        config: dict[str, Any],
    ) -> None:
        self.harness_type = AgentHarnessType.SCRIPTED
        self.credentials: Credentials | None = None  # takes no sign-ins
        self.model, self.effort = DEFAULTS[AgentRole.AGENT][AgentHarnessType.SCRIPTED]
        self._script_class = script_class
        # Validates here too (Strategy validates at YAML load) so the script gets a typed instance.
        config_model = script_config_type(script_class)
        self._resolved_config: Any = config_model.model_validate(config) if config_model else config
        self._log = logger.bind(
            component="scripted_harness",
            script_class=f"{script_class.__module__}:{script_class.__name__}",
        )

    async def run(
        self,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        *,
        spawn: Spawn,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        timeout: float | None = None,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[SubagentSpec] = (),
        workspace: Path | None = None,
        output_capture: OutputCapture | None = None,
        notices: RunNotices | None = None,
        usage_capture: UsageCapture | None = None,
    ) -> AgentResult:
        # Opening TEXT event so the dashboard timeline isn't blank if the script fails early.
        script_label = f"{self._script_class.__module__}:{self._script_class.__name__}"
        await output.emit(TextEvent(content=f"scripted cycle: {script_label}"))

        url_or_err = require_trading_or_result(mcp_config)
        if isinstance(url_or_err, AgentResult):
            return url_or_err
        mcp_url, bearer = url_or_err

        started = time.monotonic()
        log = self._log.bind(session_id=session_id)

        try:
            async with MCPClient(url=mcp_url, bearer_token=bearer) as mcp:
                ctx = ScriptContext(
                    session_id=session_id,
                    mcp=mcp,
                    log=log,
                    sink=output,
                )
                script = self._script_class(self._resolved_config)
                result: object = await asyncio.wait_for(
                    script.cycle(ctx),
                    timeout=timeout,
                )
        except TimeoutError:
            log.error("scripted_timeout", timeout=timeout)
            await output.emit(ErrorEvent(content=f"scripted cycle timed out after {timeout}s"))
            return AgentResult(
                output="",
                exit_code=1,
                error=f"scripted cycle timed out after {timeout}s",
                error_type=AgentErrorType.TIMEOUT,
            )
        except asyncio.CancelledError:
            log.info("scripted_cancelled")
            raise
        except Exception as e:
            log.exception("scripted_unhandled")
            await output.emit(ErrorEvent(content=f"{type(e).__name__}: {e}"))
            return AgentResult(
                output="",
                exit_code=1,
                error=f"{type(e).__name__}: {e}",
                error_type=AgentErrorType.RUNNER,
            )

        if not isinstance(result, CycleReport):
            msg = f"Script.cycle() must return CycleReport, got {type(result).__name__}"
            log.error("scripted_bad_return_type", actual_type=type(result).__name__)
            await output.emit(ErrorEvent(content=msg))
            return AgentResult(
                output="",
                exit_code=1,
                error=msg,
                error_type=AgentErrorType.RUNNER,
            )

        report_lines: list[str] = []
        if result.summary:
            report_lines.append(f"Summary: {result.summary}")
        if result.next_cycle_plan:
            report_lines.append(f"Next: {result.next_cycle_plan}")
        if result.wait_seconds is not None:
            report_lines.append(f"Wait: {int(result.wait_seconds)}s")
        if report_lines:
            await output.emit(TextEvent(content="\n".join(report_lines)))

        duration_ms = int((time.monotonic() - started) * 1000)
        await emit_summary(output.emit, duration_ms=duration_ms)

        return AgentResult(
            output=result.summary,
            exit_code=0,
            metadata={"model": self.model},
            structured_output=result,
        )

    async def aclose(self) -> None:
        """No-op: scripts hold no pooled resources."""

    async def complete(self, prompt: str, *, spawn: Spawn, timeout: float = 60) -> CompletionResult:
        """ScriptedHarness doesn't support text completion."""
        msg = "ScriptedHarness does not support .complete() — scripts are not LLMs"
        raise NotImplementedError(msg)
