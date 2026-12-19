"""Ops investigator subagent — verifies potential findings for the ops monitor."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.tools.meta.agent_builtins import READ_TOOL_NAMES
from printer.prompts.template import render
from printer.support.paths import LOG_PATH, PROJECT_ROOT
from printer.support.types import AgentRole

DESCRIPTION = (
    "Ops investigation specialist. Receives a specific potential issue observed "
    "during the ops scan and verifies or refutes it with evidence from the "
    "database, logs, and source code. "
    "Give it the potential issue, which sessions/time range are involved, and "
    "what specifically needs verification."
)

PROMPT = render(
    "subagents/ops_investigator.jinja",
    log_path=str(LOG_PATH),
    project_root=str(PROJECT_ROOT),
)

SPEC = SubagentSpec(
    name="ops_investigator",
    description=DESCRIPTION,
    prompt=PROMPT,
    roles=frozenset({AgentRole.OPS_MONITOR}),
    # Where file tools are MCP tools (custom_openai), the read ones; a Claude run has its own.
    only_these_tools=("query_database", *READ_TOOL_NAMES),
)
