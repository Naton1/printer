"""Codebase subagent — source code exploration and system understanding."""

from __future__ import annotations

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.auth import READONLY_TAG
from printer.prompts.architecture import ARCHITECTURE, CODE_MAP
from printer.prompts.template import render
from printer.support.paths import PACKAGE_DIR
from printer.support.types import AgentRole

DESCRIPTION = (
    "Source code explorer. Use when you need to understand how your own system "
    "works — trace code paths, find configuration defaults, understand tool "
    "behavior, or answer questions about internal logic. Has read-only access "
    "to the source code that powers you (orchestrator, MCP tools, risk checks, "
    "harnesses, etc.) via Read/Grep/Glob. Give it a specific question about "
    "the codebase."
)

PROMPT = render(
    "subagents/codebase.jinja",
    pkg_dir=str(PACKAGE_DIR),
    architecture=ARCHITECTURE,
    code_map=CODE_MAP,
)

SPEC = SubagentSpec(
    name="codebase",
    description=DESCRIPTION,
    prompt=PROMPT,
    roles=frozenset({AgentRole.AGENT, AgentRole.DREAMER}),
    only_these_tools=(READONLY_TAG,),
)
