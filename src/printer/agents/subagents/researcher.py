"""Researcher subagent — deep, multi-source research with citations."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.template import render
from printer.support.types import AgentRole

DESCRIPTION = (
    "Deep research specialist. Use for questions that need primary sources read "
    "and weighed, not just looked up. Returns findings with cited sources and "
    "identified gaps. For a quick lookup, use fetch_webpage or web_search directly."
)

PROMPT = render("subagents/researcher.jinja")

SPEC = SubagentSpec(
    name="researcher",
    description=DESCRIPTION,
    prompt=PROMPT,
    roles=frozenset({AgentRole.AGENT, AgentRole.DREAMER}),
    only_these_tools=(READONLY_TAG,),
)
