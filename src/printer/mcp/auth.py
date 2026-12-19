"""MCP tool auth checks and filtering — market visibility & tool allowlist/blocklist."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from fastmcp.server.auth import AuthContext
from fastmcp.server.dependencies import get_http_request
from mcp.types import ToolAnnotations

from printer.config import Settings
from printer.mcp.run_context import AgentRunContext, RunContextRegistry
from printer.support.types import AGENT_ROLE_VALUES, AgentHarnessType, AgentRole, MarketType

# ── MCP tool annotation presets ──────────────────────────────────────────────

MARKET_READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)
LOCAL_READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
TRADE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True
)
CANCEL = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=True
)
LOCAL_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
LOCAL_DELETE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)
# Local, non-destructive, non-idempotent (e.g. send_feedback, spawn_subagent).
LOCAL_NONIDEMPOTENT = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)

# Local, destructive, non-idempotent (shell exec, file overwrite).
LOCAL_EXEC = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
)


# ── Tool spec decorator ─────────────────────────────────────────────────────

_TOOL_SPEC_ATTR = "_tool_spec"


@dataclass(frozen=True)
class ToolSpec:
    """Declarative metadata for an MCP tool — attached via ``@tool_spec``.

    Registration reads these fields to build FastMCP tags, auth callbacks,
    and annotations automatically.
    """

    annotations: ToolAnnotations
    market: MarketType | frozenset[MarketType] | None = None
    """Adds a market-name tag, or one per market for a set. ``None`` = visible to
    all run contexts; a set restricts the tool to run contexts whose markets
    intersect it (e.g. ``frozenset(MarketType) - {MarketType.STOCKS}``)."""
    role: AgentRole | None = None
    """Adds a role-name tag so ``tool_filter_auth`` hides the tool from other roles."""
    tags: frozenset[str] = field(default_factory=frozenset)
    """Extra category tags (e.g. ``"core"``, ``"research"``, ``"fundamentals"``).
    ``"core"`` is behavioral, not just taxonomy: it marks own-state reads the
    tool budget keeps callable for acting roles past exhaustion (``CORE_TAG``)."""
    requires: Callable[[Settings], bool] | None = None
    """Gate: tool is only registered when this returns ``True``. ``None`` = always."""
    hidden_for_roles: frozenset[AgentRole] = field(default_factory=frozenset)
    """Roles that neither see this tool in ``list_tools`` nor can call it."""


def tool_spec(
    annotations: ToolAnnotations,
    *,
    market: MarketType | frozenset[MarketType] | None = None,
    role: AgentRole | None = None,
    tags: str | frozenset[str] = frozenset(),
    requires: Callable[[Settings], bool] | None = None,
    hidden_for_roles: frozenset[AgentRole] = frozenset(),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that attaches a :class:`ToolSpec` — the metadata
    ``register_all_tools`` registers the tool from. Usage::

        @tool_spec(TRADE, market=MarketType.STOCKS)
        async def place_stock_order(...): ...
    """
    resolved_tags = frozenset({tags}) if isinstance(tags, str) else tags
    spec = ToolSpec(
        annotations=annotations,
        market=market,
        role=role,
        tags=resolved_tags,
        requires=requires,
        hidden_for_roles=hidden_for_roles,
    )

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, _TOOL_SPEC_ATTR, spec)
        return fn

    return decorator


def get_tool_spec(fn: Callable[..., Any]) -> ToolSpec:
    """Read the :class:`ToolSpec` attached by ``@tool_spec``, or raise."""
    spec = getattr(fn, _TOOL_SPEC_ATTR, None)
    if spec is None:
        raise AttributeError(f"{fn.__name__} is missing @tool_spec decorator")
    return spec  # type: ignore[no-any-return]


# ── Tool filtering helpers ───────────────────────────────────────────────────


def compile_patterns(patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    """Pre-compile regex patterns for tool matching. Results cached by content."""
    return _compile_cached(tuple(patterns))


@functools.lru_cache
def _compile_cached(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)


def matches_any(
    name: str,
    patterns: Sequence[re.Pattern[str]],
    tags: frozenset[str] = frozenset(),
) -> bool:
    """Return True if *name* or any *tag* fully matches at least one compiled regex pattern."""
    candidates = {name} | tags
    return any(p.fullmatch(c) for p in patterns for c in candidates)


def _in_strategy_universe(
    name: str,
    *,
    only_these: Sequence[re.Pattern[str]],
    additional_enabled: Sequence[re.Pattern[str]],
    tags: frozenset[str] = frozenset(),
) -> bool:
    """True if name/tags match either strategy opt-in list (their union)."""
    return matches_any(name, only_these, tags) or matches_any(name, additional_enabled, tags)


def is_tool_enabled(
    name: str,
    *,
    additional_enabled: Sequence[re.Pattern[str]],
    additional_disabled: Sequence[re.Pattern[str]],
    only_these: Sequence[re.Pattern[str]],
    tags: frozenset[str] = frozenset(),
) -> bool:
    """Check per-strategy allow/block patterns against a tool name/tags.

    When ``only_these`` is set, the tool must match ``only_these`` or
    ``additional_enabled`` (union). ``additional_disabled`` wins over all.
    When ``only_these`` is empty, ``additional_enabled`` does not restrict
    anything here — it only matters elsewhere (soft-block opt-in in
    :func:`_passes_filter`, role-tag override in :func:`tool_filter_auth`).
    Patterns match against both the tool name and its tags.
    """
    if only_these and not _in_strategy_universe(
        name, only_these=only_these, additional_enabled=additional_enabled, tags=tags
    ):
        return False
    return not matches_any(name, additional_disabled, tags)


def _passes_filter(
    name: str,
    *,
    hard_blocked: Sequence[re.Pattern[str]],
    soft_blocked: Sequence[re.Pattern[str]],
    additional_enabled: Sequence[re.Pattern[str]],
    additional_disabled: Sequence[re.Pattern[str]],
    only_these: Sequence[re.Pattern[str]],
    tags: frozenset[str] = frozenset(),
) -> bool:
    if hard_blocked and matches_any(name, hard_blocked, tags):
        return False
    if (
        soft_blocked
        and matches_any(name, soft_blocked, tags)
        and not _in_strategy_universe(
            name, only_these=only_these, additional_enabled=additional_enabled, tags=tags
        )
    ):
        return False
    return is_tool_enabled(
        name,
        additional_enabled=additional_enabled,
        additional_disabled=additional_disabled,
        only_these=only_these,
        tags=tags,
    )


def filter_by_name(
    names: Sequence[str],
    *,
    env_default_disabled: Sequence[str],
    env_disabled: Sequence[str],
    additional_enabled: Sequence[str],
    additional_disabled: Sequence[str],
    only_these: Sequence[str],
) -> list[str]:
    """Filter names through the same 4-tier logic as :func:`tool_filter_auth`."""
    hard_blocked = compile_patterns(env_disabled)
    soft_blocked = compile_patterns(env_default_disabled)
    add_enabled = compile_patterns(additional_enabled)
    add_disabled = compile_patterns(additional_disabled)
    only = compile_patterns(only_these)

    return [
        name
        for name in names
        if _passes_filter(
            name,
            hard_blocked=hard_blocked,
            soft_blocked=soft_blocked,
            additional_enabled=add_enabled,
            additional_disabled=add_disabled,
            only_these=only,
        )
    ]


def resolve_delegate_tools(
    registry: RunContextRegistry,
    patterns: tuple[str, ...],
    parent: AgentRunContext,
    settings: Settings,
) -> tuple[str, ...]:
    """Resolve a delegate's allowlist *patterns* to tool names, minus what
    *parent*'s strategy blocks: an env soft-block it never opted into, or a tool
    it disables.

    The delegate's bearer carries these names as its ``only_these_tools`` and
    clears the parent's lists, so a soft-blocked name would count as opted in
    there — the strategy's blocks bind it here instead. Role-gated names stay: a
    delegate may be granted reads its parent can't see.
    """
    strategy = parent.strategy_tools
    soft_blocked = compile_patterns(settings.default_disabled_tools)
    disabled = compile_patterns(strategy.disabled)
    # Both strategy lists count as opt-ins; neither narrows the delegate's own allowlist.
    opted_in = compile_patterns((*strategy.only_these, *strategy.enabled))
    catalog = registry.tool_catalog
    return tuple(
        name
        for name in registry.resolve_tools(patterns)
        if not matches_any(name, disabled, catalog[name].tags)
        and (
            not matches_any(name, soft_blocked, catalog[name].tags)
            or matches_any(name, opted_in, catalog[name].tags)
        )
    )


# ── Run-context resolution ──────────────────────────────────────────────────

_RUN_CONTEXT_CACHE_ATTR = "_printer_resolved_run_context"


def bearer_token_from_request() -> str | None:
    """Raw bearer token from the current HTTP request, or None if absent.

    Returns None when there's no HTTP context (dashboard, tests) or the
    Authorization header is missing/non-bearer.
    """
    try:
        request = get_http_request()
    except RuntimeError:
        return None
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    return auth[7:]


SCRIPT_CALLER_HEADER = "X-Printer-Caller"
"""Sent as ``script`` by the workspace ``mcp_tools.py`` client: the call comes from
an agent's script under the agent's own bearer, not from the agent's turn."""


def request_from_script() -> bool:
    """Whether the current HTTP request carries the script caller tag."""
    try:
        request = get_http_request()
    except RuntimeError:
        return False
    return request.headers.get(SCRIPT_CALLER_HEADER) == "script"


def resolve_run_context_from_request(
    registry: RunContextRegistry,
) -> AgentRunContext | None:
    """Extract and cache the AgentRunContext from the current HTTP request.

    Parses the Authorization header, looks up the bearer token in the
    registry, and caches the result on ``request.state`` so that
    subsequent calls within the same request (``tool_filter_auth`` checks,
    ``get_state``, the audit middleware) don't repeat the work.
    """
    try:
        request = get_http_request()
    except RuntimeError:
        return None  # No HTTP context (dashboard, tests)

    cached = getattr(request.state, _RUN_CONTEXT_CACHE_ATTR, None)
    if cached is not None:
        return cached  # type: ignore[no-any-return]

    token = bearer_token_from_request()
    if token is None:
        return None
    run_context = registry.lookup(token)
    if run_context is not None:
        setattr(request.state, _RUN_CONTEXT_CACHE_ATTR, run_context)
    return run_context


# ── Auth check factories ────────────────────────────────────────────────────


_MARKET_TAG_VALUES: frozenset[str] = frozenset(m.value for m in MarketType)


def run_context_matches_tool_markets(
    run_context: AgentRunContext, tool_tags: frozenset[str]
) -> bool:
    """True iff ``run_context.market_types`` intersects any market tag on the tool.
    Tools without a market tag are unrestricted."""
    tool_markets = tool_tags & _MARKET_TAG_VALUES
    if not tool_markets:
        return True
    return bool(tool_markets & {m.value for m in run_context.market_types})


# ── Tag-gated run-context filters ───────────────────────────────────────────

CUSTOM_ONLY_TAG = "custom_only"
"""Tool tag for replacement built-ins (bash/read_file/write_file/etc.) that should
only be visible to run contexts on the custom harness. Excluded from Claude and
Codex run contexts to avoid duplicating their built-in tools."""

UNRESTRICTED_ONLY_TAG = "unrestricted_only"
"""Sandboxed-execution builtins (bash, write_file, edit_file): visible only to
``unrestricted`` run contexts. This is its own axis, distinct from broker/state
writes — carriers of this tag are exempt from the ``read_only`` gate (a
read-only subagent of an unrestricted session keeps its shell, matching the
native Bash the CLI harnesses give subagents outside MCP). The precomputed
allowlist is the sole gate; there is no call-time re-check."""

BACKGROUND_TASKS_TAG = "background_tasks_only"
"""Visible only to run contexts that can produce a task_id: the custom harness,
whose subagents run in the background."""

SCRIPTED_ONLY_TAG = "scripted_only"
"""Tools that must be hidden AND uncallable for non-SCRIPTED run contexts.
Hard-gated via the tag predicates (``_TAG_PREDICATES``) —
``additional_enabled_tools`` cannot bypass."""

REQUIRES_OUTPUT_MODEL_TAG = "requires_output_model"
"""Hides ``submit_output`` from run contexts whose harness uses a native
structured-output path (SDK json_schema, codex --output-schema)."""

HIDDEN_FOR_ROLE_PREFIX = "hidden_for_role_"

READONLY_TAG = "readonly"
"""Synthetic tag added at registration to non-role-restricted readonly tools so
broad subagent allowlists (``only_these_tools=("readonly",)``) work."""

# Own-state reads (positions, orders, notes, workspace). Behavioral: the tool
# budget never refuses core-tagged reads for acting roles past exhaustion.
CORE_TAG = "core"


def _hidden_for_role_predicate(role: AgentRole) -> Callable[[AgentRunContext], bool]:
    """Tool with this tag is hidden for run contexts whose role matches."""
    return lambda ctx: ctx.role != role


TagPredicate = tuple[str, Callable[[AgentRunContext], bool]]


# Tag → AgentRunContext predicate, AND'd across a tool's tags.
_TAG_PREDICATES: tuple[TagPredicate, ...] = (
    (CUSTOM_ONLY_TAG, lambda ctx: ctx.harness.is_custom),
    (UNRESTRICTED_ONLY_TAG, lambda ctx: ctx.unrestricted),
    (BACKGROUND_TASKS_TAG, lambda ctx: ctx.harness.is_custom),
    (SCRIPTED_ONLY_TAG, lambda ctx: ctx.harness == AgentHarnessType.SCRIPTED),
    # Gate on both — output_model is set on every role-run context, but
    # only submit_output harnesses route output through the tool.
    (
        REQUIRES_OUTPUT_MODEL_TAG,
        lambda ctx: ctx.harness.needs_output_model and ctx.output_model is not None,
    ),
    *((f"{HIDDEN_FOR_ROLE_PREFIX}{r.value}", _hidden_for_role_predicate(r)) for r in AgentRole),
)


def passes_tag_predicates(run_context: AgentRunContext, tool_tags: frozenset[str]) -> bool:
    """True if *run_context* satisfies every applicable tag predicate (AND)."""
    return all(pred(run_context) for tag, pred in _TAG_PREDICATES if tag in tool_tags)


def can_run_context_call(
    run_context: AgentRunContext,
    settings: Settings,
    *,
    tool_name: str,
    tool_tags: frozenset[str],
    read_only_hint: bool,
) -> bool:
    """True iff this run context would be permitted to call the named tool.

    Pure function — evaluates env blocklists, role gate, read-only check,
    and strategy allow/disable patterns. Does NOT consult tag predicates;
    see :func:`run_context_can_see_tool` for the full composed check.
    """
    hard_blocked = compile_patterns(settings.disabled_tools)
    if hard_blocked and matches_any(tool_name, hard_blocked, tool_tags):
        return False

    additional_enabled = compile_patterns(run_context.additional_enabled_tools)
    only_these = compile_patterns(run_context.only_these_tools)

    role_tags = tool_tags & AGENT_ROLE_VALUES
    if (
        role_tags
        and run_context.role.value not in role_tags
        and not _in_strategy_universe(
            tool_name,
            only_these=only_these,
            additional_enabled=additional_enabled,
            tags=tool_tags,
        )
    ):
        return False

    # read_only gates broker/state writes; execution builtins are the
    # unrestricted axis (see UNRESTRICTED_ONLY_TAG's docstring).
    if run_context.read_only and UNRESTRICTED_ONLY_TAG not in tool_tags and not read_only_hint:
        return False

    soft_blocked = compile_patterns(settings.default_disabled_tools)
    additional_disabled = compile_patterns(run_context.additional_disabled_tools)
    return _passes_filter(
        tool_name,
        hard_blocked=(),
        soft_blocked=soft_blocked,
        additional_enabled=additional_enabled,
        additional_disabled=additional_disabled,
        only_these=only_these,
        tags=tool_tags,
    )


# ── Unified run-context tool resolution (single source of truth) ────────────


def run_context_can_see_tool(
    *,
    run_context: AgentRunContext,
    settings: Settings,
    tool_name: str,
    tool_tags: frozenset[str],
    read_only_hint: bool,
) -> bool:
    """Composes :func:`run_context_matches_tool_markets`, :func:`can_run_context_call`,
    and :func:`passes_tag_predicates` into the single per-tool visibility check."""
    if not run_context_matches_tool_markets(run_context, tool_tags):
        return False
    if not can_run_context_call(
        run_context,
        settings,
        tool_name=tool_name,
        tool_tags=tool_tags,
        read_only_hint=read_only_hint,
    ):
        return False
    return passes_tag_predicates(run_context, tool_tags)


_BEARER_PREFIX = "Bearer "


def tool_filter_auth(
    settings: Settings,
    registry: RunContextRegistry,
) -> Callable[[AuthContext], bool]:
    """FastMCP auth callback: O(1) lookup against the run context's precomputed
    allowlist (built by :meth:`RunContextRegistry.register`).

    Runtime-only contexts:
    - No HTTP context (catalog building during ``mcp_host.start``) → permissive,
      modulo the env hard blocklist.
    - HTTP without a bearer token → fail closed. Every legitimate caller
      carries one (harness env, dashboard tool test/call, test-session,
      Inspector); an open branch would let the sandboxed agent's own shell
      curl the server and escape its token's role/read-only scoping, unaudited.
    - Bearer token → ``name in registry.allowed_tools(token)`` (empty set
      for unknown tokens fails closed).
    """
    hard_blocked = compile_patterns(settings.disabled_tools)

    def check(ctx: AuthContext) -> bool:
        name = ctx.component.name
        tags = frozenset(ctx.component.tags)

        if hard_blocked and matches_any(name, hard_blocked, tags):
            return False

        try:
            request = get_http_request()
        except RuntimeError:
            return True
        auth = request.headers.get("authorization", "")
        if not auth.startswith(_BEARER_PREFIX):
            return False

        return name in registry.allowed_tools(auth.removeprefix(_BEARER_PREFIX))

    return check


def compute_run_context_tools(
    registry: RunContextRegistry,
    run_context: AgentRunContext,
    settings: Settings,
) -> list[str]:
    """Compute the sorted list of tool names visible to *run_context*.

    Walks ``registry.tool_catalog`` and applies :func:`run_context_can_see_tool`
    (markets + role + tag predicates) per tool. Pure function — callers own
    persistence and how the result is consumed.
    """
    names = [
        name
        for name, meta in registry.tool_catalog.items()
        if run_context_can_see_tool(
            run_context=run_context,
            settings=settings,
            tool_name=name,
            tool_tags=meta.tags,
            read_only_hint=meta.read_only_hint,
        )
    ]
    names.sort()
    return names
