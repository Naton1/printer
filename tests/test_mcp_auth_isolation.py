"""Per-run MCP auth isolation for in-process nested agent spawns.

Regression for a prod contamination bug: a role agent (advisor) spawned from
INSIDE another run's MCP tool call (the watcher's ``consult_advisor``) had its
HTTP requests execute under the PARENT run's bearer token. fastmcp's client
transport merges the ambient HTTP request's ``authorization`` header into a
client connecting inside a server handler when header forwarding is on (its
proxy mode; on by default in v3, opt-in in v4); a raw capital-A
``Authorization`` header survived that merge as a duplicate and the ambient
(watcher) token won at the server — so the advisor saw the watcher's advertised
submit schema, its submits validated against the WATCHER's output model and
overwrote the watcher's capture, while the advisor's own capture starved until
continuation exhaustion. ``MCPClient`` now authenticates via the httpx auth
flow, which replaces any ambient duplicate case-insensitively.

The test drives the REAL nested path: HTTP server, watcher-context client
calling the real ``consult_advisor`` tool, custom-harness advisor with a
scripted provider — with header forwarding forced ON for the advisor's client,
since v4's off-default would otherwise make a raw-header ``MCPClient`` pass
too. The provider's first submit is valid ONLY for the watcher's model — a
contamination detector: it must be REJECTED (advisor context) and must never
land in the watcher's capture.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.transports.base import TransportOptions

from printer.agents.sleep.watcher_spec import WatcherCheckResult
from printer.config import RiskLimits, Settings
from printer.core.virtual_book import VirtualBook
from printer.harnesses.custom.harness import CustomHarness
from printer.harnesses.custom.types import (
    MessageStopEvent,
    ProviderEvent,
    StopReason,
    TextDeltaEvent,
    TextStartEvent,
    TextStopEvent,
    Usage,
    UsageEvent,
)
from printer.mcp.host import build_tool_catalog
from printer.mcp.run_context import (
    AgentRunContext,
    OutputCapture,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth, ScriptedProvider, submit_turn
from tests.helpers import loopback_socket, mcp_client_roundtrip, running_mcp_server


def _text_turn(text: str) -> list[ProviderEvent]:
    return [
        TextStartEvent(),
        TextDeltaEvent(delta=text),
        TextStopEvent(),
        UsageEvent(usage=Usage(input_tokens=5, output_tokens=2)),
        MessageStopEvent(stop_reason=StopReason.END_TURN),
    ]


class _ForwardingClient(Client):  # type: ignore[type-arg]
    """fastmcp Client with ambient-header forwarding forced on, as the v3
    default had it and v4's proxy mode still does — the merge the original
    contamination bug rode in on."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._transport_options = TransportOptions(forward_incoming_headers=True)


@pytest.mark.asyncio
async def test_nested_advisor_runs_under_its_own_token(
    monkeypatch: pytest.MonkeyPatch,
    tracking_store: TrackingStore,
) -> None:
    monkeypatch.setattr("printer.harnesses.custom.mcp_client.Client", _ForwardingClient)
    settings = Settings()
    registry = RunContextRegistry()
    sock, port = loopback_socket()
    url = f"http://127.0.0.1:{port}/mcp"
    resources = UnifiedResources(
        settings=settings,
        tracker=tracking_store,
        virtual_book=VirtualBook(store=tracking_store),
        registry=registry,
        mcp_http_url=url,
    )
    mcp = create_unified_mcp(resources)
    registry.set_tool_catalog(await build_tool_catalog(mcp))

    # Advisor harness: first submit is watcher-shaped (the contamination
    # detector — valid ONLY against WatcherCheckResult), second is a valid
    # AdvisorVerdict; trailing text turns bound the runner's re-prompting.
    provider = ScriptedProvider(
        turns=[
            submit_turn({"triggered": True, "reason": "CONTAM-MARKER"}),
            submit_turn({"agree": True, "reason": "clean-path"}),
            _text_turn("done1"),
            _text_turn("done2"),
            _text_turn("done3"),
        ]
    )
    advisor_harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-5.4", "low", openai_auth=FakeOpenAIAuth()
    )
    advisor_harness._provider = provider  # no network
    resources.get_harness = lambda *_a, **_k: advisor_harness  # type: ignore[method-assign]

    watcher_capture = OutputCapture()
    watcher_ctx = AgentRunContext(
        cycle_id="cyc-w",
        session_id="sess-1",
        strategy_name="iso-test",
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("0"),
        market_types=frozenset({MarketType.STOCKS}),
        role=AgentRole.WATCHER,
        harness=AgentHarnessType.CUSTOM_OPENAI,
        model="gpt-5.6-sol",
        effort="low",
        run_id="watcher-run-1",
        output_model=WatcherCheckResult,
        output_capture=watcher_capture,
        strategy_tools=StrategyToolFilters(),
    )
    token_w = registry.register(watcher_ctx, settings)

    # Bounded: on the contaminated path the roundtrip errors rather than
    # completes, and a regression must fail the test, not stall it.
    async with asyncio.timeout(90), running_mcp_server(mcp, sock):
        result = await mcp_client_roundtrip(
            port,
            token_w,
            lambda c: c.call_tool(
                "consult_advisor",
                {
                    "question": "is this fire legit?",
                    "evidence": "USO printed 124.09 below 125.50",
                    "proposed_decision": "trigger because threshold crossed",
                },
                timeout=60,
            ),
        )

    # The watcher's capture must be untouched — the contamination bug wrote
    # the advisor's watcher-shaped submit here.
    assert watcher_capture.value is None
    # The advisor completed under its OWN context: watcher-shaped submit was
    # rejected, the AdvisorVerdict-shaped one landed and became the verdict.
    verdict = json.loads(result.content[0].text)  # type: ignore[union-attr]
    assert verdict["agree"] is True
    assert verdict["reason"] == "clean-path"
