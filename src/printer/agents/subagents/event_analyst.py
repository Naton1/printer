"""Event analyst subagent — prediction market research and probability assessment."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.template import render
from printer.support.types import AgentRole, MarketType

DESCRIPTION = (
    "Prediction market event analyst. Use for deep research on a specific "
    "event or market — reads the event rules and settlement criteria, researches "
    "the underlying topic (weather forecasts, economic data, political "
    "developments, etc.), estimates outcome probabilities with reasoning, and "
    "compares to current market-implied pricing. Give it the event/market ticker "
    "or topic."
)

PROMPT = render("subagents/event_analyst.jinja")

SPEC = SubagentSpec(
    name="event_analyst",
    description=DESCRIPTION,
    prompt=PROMPT,
    markets=frozenset({MarketType.PREDICTION}),
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=(READONLY_TAG,),
)
