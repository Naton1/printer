"""Event finder subagent — scout candidate prediction markets for a discovery brief."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.template import render
from printer.support.types import AgentRole, MarketType

DESCRIPTION = (
    "Prediction market discovery scout. Surfaces markets relevant to a query — a "
    "theme, topic, category, or close-time window — and annotates each with the "
    "facts (pricing, volume, close time, event structure) you need to decide what "
    "is worth a closer look. It surfaces and annotates; it does not decide what to "
    "trade or run the deep analysis. Pairs with event_analyst: scout to surface "
    "candidate markets, then send the promising ones for a deep dive. Give it what "
    "you're looking for; expect a relevant, annotated list, not theses or "
    "recommendations."
)

PROMPT = render("subagents/event_finder.jinja")

SPEC = SubagentSpec(
    name="event_finder",
    description=DESCRIPTION,
    prompt=PROMPT,
    markets=frozenset({MarketType.PREDICTION}),
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=(READONLY_TAG,),
)
