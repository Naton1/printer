"""Integration test for the Claude Agent SDK harness's submit_output path.

Gated behind ``CC_SDK_INTEGRATION=1`` — actually launches the SDK (bundled
claude CLI) against a real in-process MCP server. Requires a Claude sign-in the
CLI can use.

Exercises the leak-fix path end-to-end: native ``output_format`` is OFF, the
agent must deliver its CycleReport via the ``submit_output`` MCP tool, and a
Stop hook re-prompts until it does. Uses a 1-tool (``submit_output``-only)
session — the exact shape the watcher optimizer/advisor register — to prove the
SDK does NOT abort with "trading server failed" when submit_output is its only
MCP tool.

Run manually:
  CC_SDK_INTEGRATION=1 uv run pytest tests/test_claude_agent_sdk_harness_integration.py -v -s
"""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path

import pytest
from fastmcp import FastMCP

from printer.config import RiskLimits, Settings
from printer.core.virtual_book import VirtualBook
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.harnesses.models import CycleReport
from printer.mcp.host import build_tool_catalog
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    OutputCapture,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.types import AgentHarnessType, AgentRole, MarketType, ToolAccess
from printer.tracking.models import CycleEvent, split_metadata
from printer.tracking.store import TrackingStore
from tests.helpers import UNCONFINED, loopback_socket, running_mcp_server

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("CC_SDK_INTEGRATION") != "1",
        reason="Set CC_SDK_INTEGRATION=1 to run (launches the SDK against a real MCP server)",
    ),
    pytest.mark.usefixtures("operator_environment"),
    pytest.mark.timeout(300),  # the harness run alone may take its full 120s
]


async def _build_test_mcp(
    registry: RunContextRegistry, settings: Settings, store: TrackingStore
) -> tuple[FastMCP, UnifiedResources]:
    resources = UnifiedResources(
        settings=settings,
        tracker=store,
        virtual_book=VirtualBook(store=store),
        registry=registry,
        mcp_http_url="http://127.0.0.1:0/mcp",
    )
    return create_unified_mcp(resources), resources


class _CapturingSink:
    def __init__(self) -> None:
        self.events: list[tuple[str, str | None, str]] = []

    async def emit(self, event: CycleEvent) -> None:
        tool_name, _, _ = split_metadata(event)
        self.events.append((event.event_type.value, tool_name, event.content))


@pytest.mark.asyncio
async def test_sdk_submit_output_one_tool_session_end_to_end(
    tmp_path: Path, tracking_store: TrackingStore
) -> None:
    """SDK + a submit_output-only MCP session: the agent must call submit_output
    (native output_format is off), OutputCapture is populated, and the run does
    NOT abort despite submit_output being the only MCP tool."""
    registry = RunContextRegistry()
    capture = OutputCapture()
    session = AgentRunContext(
        cycle_id="sdk-integration-test",
        session_id="sdk-integration-sess",
        strategy_name="integration",
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("0"),
        market_types=frozenset({MarketType.STOCKS}),
        role=AgentRole.AGENT,
        harness=AgentHarnessType.CLAUDE_AGENT_SDK,
        model="sonnet",  # cheaper for tests
        effort="low",
        run_id="sdk-integration-test",
        output_model=CycleReport,
        output_capture=capture,
        only_these_tools=(SUBMIT_FN_NAME,),  # 1-tool session, like the optimizer/advisor
        strategy_tools=StrategyToolFilters(),
    )
    settings = Settings()
    sock, port = loopback_socket()
    mcp, _resources = await _build_test_mcp(registry, settings, tracking_store)
    # Precompute the per-token allowlist from the catalog (mirrors McpHost.start),
    # required for only_these_tools to resolve against real tool names.
    registry.set_tool_catalog(await build_tool_catalog(mcp))
    token = registry.register(session, settings)

    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)  # SDK requires an existing cwd
    async with running_mcp_server(mcp, sock):
        mcp_config = McpConfig.for_trading(f"http://127.0.0.1:{port}/mcp", token)
        harness = ClaudeAgentSdkHarness(model="sonnet", effort="low")
        sink = _CapturingSink()
        prompt = (
            "This is an integration test. Write a one-line status summary in your "
            "CycleReport mentioning 'integration test' and submit it via the "
            "mcp__trading__submit_output tool."
        )
        result = await harness.run(
            prompt,
            mcp_config,
            session_id="sdk-integration-sess",
            output=sink,
            output_model=CycleReport,
            tool_access=ToolAccess.RESTRICTED,
            workspace=workspace,
            timeout=120.0,
            output_capture=capture,
            spawn=UNCONFINED,
        )

    assert result.exited_clean, f"harness failed: error={result.error!r} type={result.error_type!r}"
    assert isinstance(capture.value, CycleReport)
    assert capture.value is result.structured_output
    assert isinstance(result.structured_output, CycleReport)
    assert "integration" in result.structured_output.summary.lower()
    kinds = [e[0] for e in sink.events]
    assert "tool_call" in kinds, f"no tool_call events: {kinds!r}"
