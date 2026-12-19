"""Subagent spec filtering — resolves effective specs for a given context."""

from dataclasses import replace
from datetime import datetime

from printer.agents.subagents import SUBAGENTS
from printer.agents.subagents.spec import SubagentSpec
from printer.config import Settings
from printer.core.strategy import Strategy
from printer.mcp.auth import filter_by_name
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.types import AgentRole
from printer.support.utils import DATETIME_FORMAT_FULL


def get_effective_subagents(
    settings: Settings,
    strategy: Strategy | None = None,
    role: AgentRole = AgentRole.AGENT,
) -> list[SubagentSpec]:
    """Filter the SUBAGENTS registry through env + strategy allow/blocklists + role.

    When *strategy* is ``None`` (e.g. ops monitor), strategy-level allow/blocklists
    pass everything through and specs with market-type constraints are excluded
    (no strategy to match against).  Only env-level and role filters apply.
    A spec whose prompt depends on settings carries it rendered for *settings*.
    """
    subagent_names = set(
        filter_by_name(
            [s.name for s in SUBAGENTS],
            env_default_disabled=settings.default_disabled_subagents,
            env_disabled=settings.disabled_subagents,
            additional_enabled=strategy.additional_enabled_subagents if strategy else [],
            additional_disabled=strategy.additional_disabled_subagents if strategy else [],
            only_these=strategy.only_these_subagents if strategy else [],
        )
    )
    strategy_markets = strategy.market_types if strategy else frozenset()
    selected = [
        s
        for s in SUBAGENTS
        if s.name in subagent_names
        and (not s.markets or (strategy_markets and s.markets & strategy_markets))
        and (not s.roles or role in s.roles)
    ]
    return [
        s if s.prompt_for is None else replace(s, prompt=s.prompt_for(settings)) for s in selected
    ]


def contextualize_subagents(
    subagents: list[SubagentSpec],
    now: datetime,
    *,
    confined_shell: bool,
    extra_context: str | None = None,
) -> list[SubagentSpec]:
    """Inject runtime context into subagent prompts.

    Always prepends the current date. *confined_shell* (confined subagents that have
    a shell) adds where their temporary files go. When *extra_context* is provided it
    is appended as a reference section — use this for caller-specific runtime
    context like a live DB schema.
    """
    if not subagents:
        return subagents

    preamble = f"Current date: {now.strftime(DATETIME_FORMAT_FULL)}\n\n"
    tmp = TMP_GUIDANCE if confined_shell else None
    suffix = "".join(f"\n\n{part}" for part in (tmp, extra_context) if part)
    return [replace(s, prompt=preamble + s.prompt + suffix) for s in subagents]
