"""Subagent definitions, shared by every harness that runs subagents.

Each subagent is defined in its own module and registered here.
Add new subagents by creating a module with a ``SPEC`` attribute
and importing it below.
"""

from __future__ import annotations

from printer.agents.subagents import (
    challenger,
    codebase,
    dream_validator,
    event_analyst,
    event_finder,
    general_purpose,
    introspection,
    ops_investigator,
    researcher,
    stock_analyst,
    stock_finder,
)
from printer.agents.subagents.spec import SubagentSpec

SUBAGENTS: list[SubagentSpec] = [
    general_purpose.SPEC,
    researcher.SPEC,
    event_analyst.SPEC,
    event_finder.SPEC,
    stock_analyst.SPEC,
    stock_finder.SPEC,
    introspection.SPEC,
    challenger.SPEC,
    codebase.SPEC,
    ops_investigator.SPEC,
    dream_validator.SPEC,
]
