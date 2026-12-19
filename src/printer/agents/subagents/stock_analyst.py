"""Stock analyst subagent — deep ticker research and trade-ready report."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.template import render
from printer.support.types import AgentRole, MarketType

DESCRIPTION = (
    "Equity deep-dive analyst. Use for a specific ticker — reads company "
    "fundamentals, recent catalysts (news, filings, insider activity), and "
    "price action, then produces a research report with thesis, price context, "
    "and risks. Match research depth to the thesis: a pure technical setup may "
    "not need fundamentals; a fundamentals-driven name may not need indicators. "
    "For options trades it also covers the underlying and the volatility "
    "backdrop, leaving strike/expiry selection to the caller. Give it a ticker "
    "and the angle you're considering."
)

PROMPT = render("subagents/stock_analyst.jinja")

SPEC = SubagentSpec(
    name="stock_analyst",
    description=DESCRIPTION,
    prompt=PROMPT,
    markets=frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
    roles=frozenset({AgentRole.AGENT}),
    only_these_tools=(READONLY_TAG,),
)
