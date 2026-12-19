"""SubagentSpec — harness-agnostic subagent specification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from printer.support.types import AgentRole, MarketType

if TYPE_CHECKING:
    from printer.config import Settings


@dataclass(frozen=True, slots=True)
class SubagentSpec:
    """Harness-agnostic subagent specification.

    **Definition fields** are set statically in each subagent module.  They
    define the subagent's identity, capabilities, and filtering criteria.

    **Runtime fields** are set by the orchestrator via ``replace()`` after
    resolving tool filters and registering MCP run contexts.  Never set in
    subagent definitions.
    """

    # ── Definition ──────────────────────────────────────────────
    name: str
    description: str
    prompt: str
    prompt_for: Callable[[Settings], str] | None = None
    """Renders the prompt for a spec whose prompt depends on settings; ``prompt``
    is then its rendering under the defaults."""
    markets: frozenset[MarketType] = field(default_factory=frozenset)
    """Market type filter. Empty = all markets."""
    roles: frozenset[AgentRole] = field(default_factory=frozenset)
    """Agent role filter. Empty = all roles."""
    only_these_tools: tuple[str, ...] = ()
    """Exclusive tool filter (regex fullmatch against names and tags), plus
    the sandboxed execution builtins whenever the parent can see them.
    Example: ``("readonly",)``. Every spec must set either this or
    ``inherit_parent_tools`` — an empty filter with no inherit flag is
    refused at resolution."""
    inherit_parent_tools: bool = False
    """Scope the subagent to exactly the tools its parent context can see
    (Claude Code's ``tools: ['*']`` semantic) instead of a static allowlist —
    role-gated tools stay bound to the parent's role rather than leaking
    through a wildcard. The subagent context's read-only/write gates still
    apply on top. Mutually exclusive with ``only_these_tools``."""

    # ── Runtime (set by orchestrator) ───────────────────────────
    mcp_token: str = ""
    """Bearer token for a dedicated MCP run context with filtered tools."""
    parent_tool_names: tuple[str, ...] = ()
    """The full tool catalog (not just the parent's visible set) — used to
    build ``disallowedTools`` blocking the parent MCP server wholesale, so the
    subagent's inline MCP connection wins over inherited parent tools."""
