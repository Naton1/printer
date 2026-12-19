"""Challenger subagent — adversarial thesis stress-testing."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.mcp.tools.common import INTROSPECTION_TOOLS
from printer.prompts.template import render
from printer.support.types import AgentRole

DESCRIPTION = (
    "Adversarial thesis challenger. Stress-tests any trading hypothesis — "
    "whether you're considering an entry, questioning a hold, or debating an "
    "exit. Give it your thesis and reasoning — it will try to tear it apart. "
    "Has read-only access to market data, web search, news, and your session "
    "history. The stronger your conviction, the more you should use this."
)

PROMPT = render("subagents/challenger.jinja")

SPEC = SubagentSpec(
    name="challenger",
    description=DESCRIPTION,
    prompt=PROMPT,
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=(READONLY_TAG, *INTROSPECTION_TOOLS),
)
