"""Smoke test: exercise context compaction end-to-end with the real OpenAI provider.

Uses a fake MCP client that returns canned ~3kB blobs for one tool. The agent's
system prompt asks it to call that tool repeatedly so context bloats fast.
Compaction thresholds are dropped low so a real ``provider.summarize()`` call
fires within a couple of turns.

Usage:
    uv run python scripts/smoke_compaction.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from printer.config import Settings
from printer.harnesses.custom import compaction
from printer.harnesses.custom.openai_auth import load_openai_auth
from printer.harnesses.custom.openai_provider import OpenAIResponsesProvider
from printer.harnesses.custom.runner import AgentRunner
from printer.harnesses.custom.types import ToolSchema
from printer.mcp.run_context import OutputCapture
from printer.tracking.models import CycleEvent, EventType

# ── Fake MCP client ──────────────────────────────────────────────────────────


@dataclass
class _FakeToolResult:
    text: str
    is_error: bool = False
    chunks: list[Any] = field(default_factory=list)


class _FakeMCPClient:
    """Returns ~3kB of canned text per tool call to bulk up context fast."""

    url: str = "http://fake/mcp"
    bearer_token: str = "fake-bearer"

    def __init__(self, output_capture: OutputCapture) -> None:
        self._output_capture = output_capture

    def list_descriptors(self) -> list[ToolSchema]:
        return [
            ToolSchema(
                name="research_topic",
                description="Research a topic. Returns a multi-paragraph summary string.",
                input_schema={
                    "type": "object",
                    "properties": {"topic": {"type": "string"}},
                    "required": ["topic"],
                },
            ),
            ToolSchema(
                name="submit_output",
                description="Submit the final structured smoke-test report.",
                input_schema={
                    "type": "object",
                    "properties": {"output": _SmokeOutput.model_json_schema()},
                    "required": ["output"],
                    "additionalProperties": False,
                },
            ),
        ]

    def is_concurrency_safe(self, name: str) -> bool:
        return True

    async def call_tool(self, name: str, args: dict[str, Any], **kw: Any) -> _FakeToolResult:
        if name == "submit_output":
            self._output_capture.value = _SmokeOutput.model_validate(args["output"])
            return _FakeToolResult(text="Output submitted.")
        topic = str(args.get("topic", "unknown"))
        # ~3kB blob — chars/3 estimate ≈ 1000 tokens per call.
        body = (
            f"Research dossier on {topic}.\n"
            + "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 50
            + f"\nKey conclusion for {topic}: bullish on Q2."
        )
        return _FakeToolResult(text=body)


# ── Sink that just counts events ────────────────────────────────────────────


@dataclass
class _Sink:
    counts: dict[str, int] = field(default_factory=dict)
    last_compaction_text: str = ""

    async def emit(self, event: CycleEvent) -> None:
        key = event.event_type.value
        self.counts[key] = self.counts.get(key, 0) + 1
        if event.event_type == EventType.COMPACTION:
            self.last_compaction_text = event.content


class _SmokeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(default="", description="What you did and observed.")


SYSTEM_PROMPT = """You are running a smoke test for an internal compaction feature.

CRITICAL EXECUTION RULE: call research_topic ONE TOPIC AT A TIME. Do NOT batch
multiple research_topic calls in the same turn. Do NOT call submit_output
until you have completed at least 6 separate research turns. The test
specifically depends on accumulating turns serially, not in parallel.

Workflow:
  Turn 1: call research_topic(topic="AAPL")
  Turn 2: call research_topic(topic="MSFT")
  Turn 3: call research_topic(topic="NVDA")
  Turn 4: call research_topic(topic="GOOG")
  Turn 5: call research_topic(topic="ADBE")
  Turn 6: call research_topic(topic="TSLA")
  Turn 7: call submit_output with a one-paragraph summary.

One tool call per turn. Don't shortcut."""

USER_PROMPT = "Run the workflow above."


async def main() -> int:
    # Drop compaction thresholds aggressively so a single real cycle fires
    # compaction: 0.005 of the model's window is a few thousand tokens (printed
    # below).
    compaction.THRESHOLD_FRACTION = 0.005
    compaction.KEEP_RECENT_TOKENS = 500
    compaction.MIN_TURNS_BETWEEN = 1
    compaction.MAX_COMPACTIONS_PER_RUN = 3

    print("Constants:")
    print(f"  THRESHOLD_FRACTION = {compaction.THRESHOLD_FRACTION}")
    print(f"  KEEP_RECENT_TOKENS = {compaction.KEEP_RECENT_TOKENS}")
    print(f"  MIN_TURNS_BETWEEN  = {compaction.MIN_TURNS_BETWEEN}")
    print(f"  MAX_COMPACTIONS_PER_RUN = {compaction.MAX_COMPACTIONS_PER_RUN}")
    print()

    # Signs in as CUSTOM_OPENAI__AUTH_MODE says: the ChatGPT sign-in or an API key.
    auth = load_openai_auth(Settings())
    provider = OpenAIResponsesProvider(auth=auth)
    print(f"Provider: model={provider.model}, effort={provider.effort}")
    threshold = int(provider.context_window * compaction.THRESHOLD_FRACTION)
    print(f"Effective threshold (tokens): {threshold}")
    print()

    workspace = Path("/tmp/printer-smoke-compaction")
    workspace.mkdir(exist_ok=True)
    sink = _Sink()
    output_capture = OutputCapture()
    mcp = _FakeMCPClient(output_capture)

    runner = AgentRunner(
        provider=provider,
        mcp_client=mcp,  # type: ignore[arg-type]
        sink=sink,
        workspace=workspace,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        output_capture=output_capture,
        max_turns=20,
    )

    print("Running cycle...")
    try:
        result = await asyncio.wait_for(runner.run(), timeout=300)
    except TimeoutError:
        print("FAIL: cycle timed out after 5min")
        return 1
    finally:
        await provider.aclose()
        await auth.aclose()

    print()
    print("─" * 60)
    print("Result:")
    print(f"  success            = {result.success}")
    print(f"  error              = {result.error!r}")
    print(f"  num_turns          = {result.num_turns}")
    print(f"  peak_context_tokens= {result.peak_context_tokens}")
    print(f"  compactions        = {result.compactions}")
    print(f"  input_tokens       = {result.usage.input_tokens}")
    print(f"  output_tokens      = {result.usage.output_tokens}")
    print(f"  cost_usd           = {result.cost_usd}")
    print()
    print(f"Sink event counts: {json.dumps(sink.counts, indent=2)}")

    if result.compactions > 0:
        print()
        print("Last compaction sink payload (first 500 chars):")
        print(sink.last_compaction_text[:500])

    print()
    if result.compactions == 0:
        print("FAIL: no compaction fired")
        return 1
    if not result.success:
        print(f"FAIL: cycle errored — {result.error}")
        return 1
    print(f"PASS: compaction fired {result.compactions}x and cycle completed successfully")
    return 0


if __name__ == "__main__":
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    sys.exit(asyncio.run(main()))
