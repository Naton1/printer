"""CustomHarness — implements the AgentHarness Protocol on top of AgentRunner."""

from __future__ import annotations

import asyncio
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
    require_output_slot,
    require_trading_or_result,
    resolve_workspace,
    run_with_timeout,
    submit_output_system_prompt,
)
from printer.harnesses.custom.mcp_client import MCPClient
from printer.harnesses.custom.provider import Provider, drain_text_stream, make_provider
from printer.harnesses.custom.runner import AgentRunner
from printer.harnesses.custom.subagent import SubagentRegistry
from printer.harnesses.custom.types import (
    Message,
    TextBlock,
)
from printer.mcp.run_context import McpConfig
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentErrorType, AgentHarnessType, ToolAccess

if TYPE_CHECKING:
    from printer.agents.subagents.spec import SubagentSpec
    from printer.harnesses.custom.openai_auth import OpenAIAuth
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credentials
    from printer.support.sandbox import Spawn


logger = structlog.get_logger()


class CustomHarness:
    """AgentHarness implementation using a custom in-process provider + AgentRunner."""

    @staticmethod
    def structured_system_prompt(model_cls: type[BaseModel], system_prompt: str) -> str:
        """The system prompt of a run that reports through ``submit_output``."""
        from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME

        return submit_output_system_prompt(model_cls, system_prompt, tool_name=SUBMIT_FN_NAME)

    def __init__(
        self,
        harness_type: AgentHarnessType,
        model: str | None = None,
        effort: str | None = None,
        *,
        openai_auth: OpenAIAuth,
        background_tasks: BackgroundTaskRegistry | None = None,
        native_web_search: bool = True,
    ) -> None:
        if not harness_type.is_custom:
            msg = f"CustomHarness runs custom_openai, got {harness_type}"
            raise ValueError(msg)
        self.harness_type = harness_type
        # Its one sign-in is the process's, shared through openai_auth.
        self.credentials: Credentials | None = None
        self._provider: Provider[Any] = make_provider(
            harness_type,
            model=model,
            effort=effort,
            openai_auth=openai_auth,
            native_web_search=native_web_search,
        )
        self.model = self._provider.model
        self.effort = self._provider.effort
        self._background_tasks = background_tasks
        self._log = logger.bind(component="custom_harness", harness=str(harness_type))

    async def aclose(self) -> None:
        """Release the provider's HTTP client (if any)."""
        await self._provider.aclose()

    # ── AgentHarness interface ──────────────────────────────────────────

    # Tool access is enforced by MCP tool tags (bash/write/edit = unrestricted-only);
    # all modes work here, but READ_ONLY gets no bash — unlike the CLI harnesses.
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
        try:
            return await run_with_timeout(
                self._run_inner(
                    prompt=prompt,
                    mcp_config=mcp_config,
                    session_id=session_id,
                    output=output,
                    system_prompt=system_prompt,
                    output_model=output_model,
                    output_capture=output_capture,
                    notices=notices,
                    usage_capture=usage_capture,
                    subagents=subagents,
                    workspace=workspace,
                ),
                timeout=timeout,
                log=self._log,
            )
        except Exception as e:
            # Surface as a failed AgentResult rather than crash the caller.
            self._log.exception("custom_harness_unhandled")
            return AgentResult(
                output="",
                exit_code=1,
                error=f"{type(e).__name__}: {e}",
                error_type=AgentErrorType.RUNNER,
            )

    async def complete(self, prompt: str, *, spawn: Spawn, timeout: float = 60) -> CompletionResult:
        """One-shot text completion — same provider/auth, no tools (native ones included).

        Raises ``ProviderError`` on auth/transient failures rather than
        silently returning empty text.
        """
        messages = [Message(role="user", content=[TextBlock(text=prompt)])]
        template = self._provider.prepare(system="", tools=[], native_tools=False)
        try:
            text, usage = await asyncio.wait_for(
                drain_text_stream(
                    self._provider.stream(template=template, messages=messages),
                    context="complete() failed",
                ),
                timeout=timeout,
            )
        except TimeoutError:
            raise TimeoutError(f"No answer within {timeout:.1f}s") from None
        metadata = self._billing(usage.metadata_fields(self._provider.cost_estimate(usage)))
        return CompletionResult(text=text, metadata=metadata)

    def _billing(self, metadata: dict[str, str]) -> dict[str, str]:
        """*metadata* marked as billed API-key spend when it is."""
        return metadata | {"billed": "true"} if self._provider.billed else metadata

    # ── Inner ───────────────────────────────────────────────────────────

    async def _run_inner(
        self,
        *,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        output: EventSink,
        system_prompt: str,
        output_model: type[BaseModel] | None,
        output_capture: OutputCapture | None,
        notices: RunNotices | None,
        usage_capture: UsageCapture | None,
        subagents: Sequence[SubagentSpec],
        workspace: Path | None,
    ) -> AgentResult:
        run_workspace = resolve_workspace(session_id, workspace)

        # Structured output flows through the submit_output MCP tool when the caller
        # wants a schema (output_model set): the in-process server writes the validated
        # value into output_capture, which the runner reads back. With no output model
        # the agent ends on a raw-text final message (natural stop). Gate on output_model
        # — it matches submit_output's visibility — and fail loud on the half-wired case.
        require_output_slot(output_model, output_capture)
        effective_system_prompt = (
            self.structured_system_prompt(output_model, system_prompt)
            if output_model is not None
            else system_prompt
        )

        # Raw-text role runs (e.g. a scripted run_agent with no schema) supply an empty
        # config: no trading server, the agent ends on a natural-stop final message.
        if mcp_config.is_empty:
            mcp_client = MCPClient.null()
            bearer = ""
        else:
            url_or_err = require_trading_or_result(mcp_config)
            if isinstance(url_or_err, AgentResult):
                return url_or_err
            mcp_url, bearer = url_or_err
            mcp_client = MCPClient(url=mcp_url, bearer_token=bearer)

        registry = SubagentRegistry.from_specs(subagents)

        # Take ownership of notice delivery: the runner injects due notices into
        # the conversation, and the flag tells the MCP middleware to stop
        # stamping this bearer's tool results (one carrier per bearer).
        if notices is not None:
            notices.native_delivery = True

        async with mcp_client as mcp:
            runner = AgentRunner(
                provider=self._provider,
                mcp_client=mcp,
                sink=output,
                workspace=run_workspace,
                system_prompt=effective_system_prompt,
                user_prompt=prompt,
                output_capture=output_capture,
                notices=notices,
                usage_capture=usage_capture,
                subagents=registry,
                background_tasks=self._background_tasks,
                session_scope=session_id,
            )
            self._log.info(
                "custom_harness_start",
                session_id=session_id,
                tools_count=len(mcp.list_descriptors()),
            )
            result = await runner.run()

        metadata = self._billing(
            {
                "model": self.model,
                # The window compaction measures against.
                "context_window": str(self._provider.context_window),
                **result.usage.metadata_fields(
                    result.cost_usd, peak_context_tokens=result.peak_context_tokens
                ),
            }
        )

        return AgentResult(
            output=result.output_text,
            exit_code=0 if result.success else 1,
            error=result.error,
            error_type=result.error_type,
            retry_after_s=result.retry_after_s,
            metadata=metadata,
            structured_output=result.structured_output,
            tool_uses=result.tool_uses,
        )
