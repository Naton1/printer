"""Stock finder subagent — scout candidate tickers for a discovery brief."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.template import render
from printer.support.types import AgentRole, MarketType

DESCRIPTION = (
    "Equity discovery scout. Use to turn a discovery brief — a style, "
    "criteria, sector, or kind of setup — into a small set of candidate "
    "tickers with a grounded reason for each and a pointer to what still "
    "needs verifying. Pairs with stock_analyst: scout first to find names, "
    "then send the promising ones for a deep dive. Give it the angle "
    "you're scouting for; expect names, not theses."
)

PROMPT = render("subagents/stock_finder.jinja")

SPEC = SubagentSpec(
    name="stock_finder",
    description=DESCRIPTION,
    prompt=PROMPT,
    markets=frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=(READONLY_TAG,),
)
