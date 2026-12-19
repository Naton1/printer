"""Learning validator subagent — verifies candidate learnings for the journal review."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.tools.common import DREAMER_TOOLS
from printer.prompts.template import render
from printer.support.types import AgentRole

DESCRIPTION = (
    "Learning validation specialist. Receives one candidate learning the journal "
    "review is considering recording and verifies or refutes it against the "
    "session's own history — guarding against overfitting to noise, recency bias, "
    "and spurious correlation. Give it the candidate learning, the cycles/trades "
    "it's drawn from, and what specifically needs checking."
)

SPEC = SubagentSpec(
    name="dream_validator",
    description=DESCRIPTION,
    prompt=render("subagents/dream_validator.jinja", running_memory=True),
    prompt_for=lambda s: render(
        "subagents/dream_validator.jinja", running_memory=s.light_dream_enabled
    ),
    roles=frozenset({AgentRole.DREAMER}),
    only_these_tools=DREAMER_TOOLS,
)
