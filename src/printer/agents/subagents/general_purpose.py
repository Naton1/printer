"""General-purpose subagent — a fresh-context delegate scoped to its parent's
own visible tools (never the parent's bearer, so no trades or report
submission under the parent's identity).

It takes the name of the CLI's built-in ``general-purpose`` agent, which the SDK
harness turns off (the built-in would run on the parent's MCP bearer), so this
definition, on its own bearer, is the one that resolves.
"""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.prompts.template import render
from printer.support.types import AgentRole

DESCRIPTION = (
    "General-purpose agent for researching complex questions, searching for code, "
    "and executing multi-step tasks. Use when you need a fresh context window for "
    "an investigation that would otherwise pollute yours, or when the task is "
    "well-scoped enough to hand off entirely."
)

PROMPT = render("subagents/general_purpose.jinja")

SPEC = SubagentSpec(
    name="general-purpose",
    description=DESCRIPTION,
    prompt=PROMPT,
    # The roles that demonstrably delegate (prod usage); watchers/screens/light
    # dreams are cheap fast-model loops that shouldn't carry a delegate's
    # schema payload.
    roles=frozenset({AgentRole.AGENT, AgentRole.DREAMER, AgentRole.OPS_MONITOR}),
    inherit_parent_tools=True,
)
