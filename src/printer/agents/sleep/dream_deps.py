"""What a session's dreams run on: the dream screen, the review and the light dream."""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from structlog.stdlib import BoundLogger

from printer.agents.role_run import RoleTools
from printer.config import RiskLimits, Settings
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentHarness
from printer.mcp.run_context import RunContextRegistry, build_sleep_agent_context
from printer.mcp.tools.common import DREAMER_TOOLS, LIGHT_DREAM_TOOLS, SCREEN_TOOLS
from printer.support.types import AgentRole
from printer.tracking.store import TrackingStore


@dataclass(frozen=True, slots=True)
class DreamDeps:
    """What one session's dreams run on: the session, its strategy and the
    limits its tools enforce, the services their runs record through, the logger
    they log to, and the session's stop signal."""

    session_id: str
    strategy: Strategy
    risk_overrides: RiskLimits
    settings: Settings
    store: TrackingStore
    run_context_registry: RunContextRegistry
    mcp_http_url: str
    log: BoundLogger
    stop_requested: asyncio.Event | None = None

    def tools_for(
        self,
        role: AgentRole,
        harness: AgentHarness,
        *,
        cycle_id: str,
        delegate_share: float | None = None,
        soft_deadline: datetime | None = None,
        deadline_mode: Literal["block", "warn"] = "warn",
        read_budget_chars: int | None = None,
    ) -> RoleTools:
        """The read-only tools a *role* run on *harness* gets for cycle
        *cycle_id*: the role's fixed set, its subagents sharing
        ``subagent_call_share`` of the budget unless *delegate_share* says
        otherwise. The other arguments pass through to build_sleep_agent_context."""
        return RoleTools(
            run_context=build_sleep_agent_context(
                cycle_id=cycle_id,
                session_id=self.session_id,
                strategy=self.strategy,
                risk_overrides=self.risk_overrides,
                harness_inst=harness,
                only_these_tools=_tools(role),
                role=role,
                delegate_share=(
                    self.settings.subagent_call_share if delegate_share is None else delegate_share
                ),
                soft_deadline=soft_deadline,
                deadline_mode=deadline_mode,
                read_budget_chars=read_budget_chars,
            ),
            registry=self.run_context_registry,
            mcp_http_url=self.mcp_http_url,
        )


def _tools(role: AgentRole) -> tuple[str, ...]:
    match role:
        case AgentRole.DREAMER_SCREEN:
            return SCREEN_TOOLS
        case AgentRole.DREAMER:
            return DREAMER_TOOLS
        case AgentRole.LIGHT_DREAMER:
            return LIGHT_DREAM_TOOLS
        case _:
            raise ValueError(f"{role} is not a dream role")
