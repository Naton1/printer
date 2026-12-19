"""Unified MCP server — registers all tools with auth-based filtering.

A single FastMCP instance serves stocks, crypto, prediction, and common tools.
Each tool declares its metadata via ``@tool_spec`` (market, role, tags, etc.).
Registration reads those specs to build FastMCP tags and auth callbacks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import fastmcp
from fastmcp import FastMCP
from fastmcp.server.auth import AuthCheck

from printer.config import Settings
from printer.mcp.auth import (
    HIDDEN_FOR_ROLE_PREFIX,
    READONLY_TAG,
    ToolSpec,
    get_tool_spec,
    tool_filter_auth,
)
from printer.mcp.middleware.audit import AuditMiddleware
from printer.mcp.middleware.deadline import DeadlineMiddleware
from printer.mcp.middleware.notice import NoticeMiddleware
from printer.mcp.middleware.submit_schema import SubmitOutputSchemaMiddleware
from printer.mcp.middleware.tool_budget import ToolBudgetMiddleware
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.common import COMMON_TOOLS
from printer.mcp.tools.market.crypto import CRYPTO_TOOLS
from printer.mcp.tools.market.options import OPTIONS_TOOLS
from printer.mcp.tools.market.prediction import PREDICTION_TOOLS
from printer.mcp.tools.market.trading import STOCK_TOOLS
from printer.mcp.tools.meta.advisor import ADVISOR_TOOLS
from printer.mcp.tools.meta.agent_builtins import AGENT_BUILTIN_TOOLS
from printer.mcp.tools.meta.background_tasks import BACKGROUND_TASK_TOOLS
from printer.mcp.tools.meta.scripted import SCRIPTED_TOOLS
from printer.mcp.tools.meta.structured_output import STRUCTURED_OUTPUT_TOOLS
from printer.mcp.tools.research.fundamental import FUNDAMENTAL_TOOLS
from printer.mcp.tools.research.reddit import REDDIT_TOOLS
from printer.mcp.tools.research.scholar import SCHOLAR_TOOLS
from printer.mcp.tools.research.truth_social import TRUTH_SOCIAL_TOOLS
from printer.mcp.tools.research.web_fetch import FETCH_TOOLS
from printer.support.types import AGENT_ROLE_VALUES, MarketType


def compute_tool_tags(spec: ToolSpec) -> set[str]:
    """Compute the FastMCP tag set for a tool spec.

    Adds the market name(s), role name, ``hidden_for_role_*`` markers, and the
    synthetic ``readonly`` tag for tools that aren't role-restricted. Pure;
    used at registration time and unit-tested for parity.
    """
    tags: set[str] = set(spec.tags)
    if spec.market is not None:
        markets = {spec.market} if isinstance(spec.market, MarketType) else spec.market
        tags.update(m.value for m in markets)
    if spec.role is not None:
        tags.add(spec.role.value)
    for r in spec.hidden_for_roles:
        tags.add(f"{HIDDEN_FOR_ROLE_PREFIX}{r.value}")
    # Synthetic ``readonly`` tag powers broad subagent allowlists; role-tagged
    # tools opt out (they're already scoped to one role). Check both spec.role
    # AND any string-role tag in spec.tags — a tool declared with
    # tags="dreamer" (no role=) would otherwise leak into ``("readonly",)``
    # allowlists.
    is_role_restricted = spec.role is not None or bool(spec.tags & AGENT_ROLE_VALUES)
    if not is_role_restricted and spec.annotations.read_only_hint:
        tags.add(READONLY_TAG)
    return tags


ALL_TOOLS: tuple[Callable[..., Any], ...] = (
    *COMMON_TOOLS,
    *STOCK_TOOLS,
    *CRYPTO_TOOLS,
    *OPTIONS_TOOLS,
    *PREDICTION_TOOLS,
    *FUNDAMENTAL_TOOLS,
    *REDDIT_TOOLS,
    *FETCH_TOOLS,
    *SCHOLAR_TOOLS,
    *TRUTH_SOCIAL_TOOLS,
    *ADVISOR_TOOLS,
    *BACKGROUND_TASK_TOOLS,
    *AGENT_BUILTIN_TOOLS,
    *SCRIPTED_TOOLS,
    *STRUCTURED_OUTPUT_TOOLS,
)


def register_all_tools(
    mcp: FastMCP,
    settings: Settings,
    registry: RunContextRegistry,
) -> None:
    """Register all tools — reads ``@tool_spec`` metadata from each function."""

    # Shared by every tool — internal composition matches compute_run_context_tools.
    shared_auth: list[AuthCheck] = [tool_filter_auth(settings, registry)]

    for fn in ALL_TOOLS:
        spec = get_tool_spec(fn)

        # Settings gate — skip tools whose requirements aren't met
        if spec.requires is not None and not spec.requires(settings):
            continue

        mcp.tool(
            output_schema=None,
            tags=compute_tool_tags(spec),
            auth=shared_auth,
            annotations=spec.annotations,
        )(fn)


def create_unified_mcp(resources: UnifiedResources) -> FastMCP:
    """Create the single unified FastMCP server."""

    @asynccontextmanager
    async def http_lifespan(_app: FastMCP) -> AsyncIterator[UnifiedResources]:
        yield resources

    # A bearer's tool list is fixed for its life, so a listen stream would carry
    # nothing yet hold a request open per connected client. Revisit if tool lists
    # start changing mid-run.
    fastmcp.settings.enable_subscriptions_listen = False
    server = FastMCP(name="Printer", lifespan=http_lifespan)
    register_all_tools(server, resources.settings, resources.registry)
    server.add_middleware(SubmitOutputSchemaMiddleware(resources.registry))
    # Notices outside ToolBudget (first-added is outermost): budget accounting
    # runs first, so stamps never count into the char ledger and a stage
    # crossing is stamped onto the call that caused it.
    server.add_middleware(NoticeMiddleware(resources.registry))
    # Inside Notice, so the audited result is the tool's own; outside the gates,
    # so their refusals are audited too.
    server.add_middleware(AuditMiddleware(resources.registry, resources.tracker))
    server.add_middleware(DeadlineMiddleware(resources.registry))
    # Innermost, so a deadline-refused call never reaches the budget counters.
    server.add_middleware(ToolBudgetMiddleware(resources.registry))
    return server
