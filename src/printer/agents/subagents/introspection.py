"""Introspection subagent — performance review and behavioral pattern analysis."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.tools.common import INTROSPECTION_TOOLS
from printer.prompts.template import render
from printer.support.types import AgentRole

DESCRIPTION = (
    "Performance introspection specialist. Use when you want to review your own "
    "past trading behavior — analyze decisions, investigate why trades worked or "
    "failed, check plan-action consistency, or identify recurring patterns. "
    "Has read-only access to your full cycle history, tool calls, thinking, "
    "round trips, and notes. Give it a specific question or area to investigate."
)

PROMPT = render("subagents/introspection.jinja")

SPEC = SubagentSpec(
    name="introspection",
    description=DESCRIPTION,
    prompt=PROMPT,
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=INTROSPECTION_TOOLS,
)
