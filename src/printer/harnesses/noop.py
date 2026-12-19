"""No-op agent harness for testing the orchestrator loop without trading."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from pydantic import BaseModel

from printer.harnesses.base import AgentResult, CompletionResult, EventSink, UsageCapture
from printer.harnesses.models import CycleReport
from printer.mcp.run_context import McpConfig
from printer.support.types import ToolAccess
from printer.tracking.models import SummaryEvent, TextEvent

if TYPE_CHECKING:
    from printer.agents.subagents.spec import SubagentSpec
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credentials
    from printer.support.sandbox import Spawn

logger = structlog.get_logger()


class NoOpHarness:
    """Returns a canned CycleReport without spawning any subprocess.

    Useful for testing the full orchestrator loop (tracking, portfolio
    snapshots, market clock injection, sleep scheduling) without
    incurring agent costs or placing trades.
    """

    def __init__(self, model: str = "noop", effort: str = "medium") -> None:
        from printer.support.types import AgentHarnessType

        self.harness_type = AgentHarnessType.NOOP
        self.credentials: Credentials | None = None  # takes no sign-ins
        self.model = model
        self.effort = effort
        self._log = logger.bind(component="noop_harness")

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
        """Return a no-op result immediately."""
        self._log.info("noop_cycle", prompt_length=len(prompt))

        text = "No-op cycle — no trades placed."
        await output.emit(TextEvent(content=text))
        await output.emit(SummaryEvent(content="noop | duration: 0s"))

        # NoOp returns a valid CycleReport when asked for one; for any other
        # output model (or a raw-text run) the caller is wired to handle a None —
        # letting downstream "no structured output" handling kick in instead of
        # spinning up a model_construct() with missing required fields
        # (e.g. AdvisorVerdict.agree).
        structured: BaseModel | None
        if output_model is CycleReport:
            structured = CycleReport(
                summary="No-op cycle. No actions taken.",
                next_cycle_plan="No-op — will repeat.",
                wait_seconds=900,
            )
        else:
            structured = None

        metadata: dict[str, str] = {"model": self.model}
        return AgentResult(
            output=text,
            exit_code=0,
            metadata=metadata,
            structured_output=structured,
        )

    async def aclose(self) -> None:
        """No-op: NoOpHarness holds no resources."""

    async def complete(
        self,
        prompt: str,
        *,
        spawn: Spawn,
        timeout: float = 60,
    ) -> CompletionResult:
        """No-op completion — returns empty result."""
        return CompletionResult(text="")
