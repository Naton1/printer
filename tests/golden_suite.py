"""Golden-snapshot checks and the per-strategy renderings they pin."""

import difflib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import structlog
from pydantic import BaseModel

import printer
from printer.agents.subagents.effective import get_effective_subagents
from printer.agents.subagents.spec import SubagentSpec
from printer.config import PortfolioRiskLimits, Settings, effective_risk_limits
from printer.core.cycle import (
    _build_run_context,
    cycle_budgets,
    cycle_system_rules_params,
    resolve_cycle_risk,
)
from printer.core.orchestrator import _get_harness
from printer.core.strategy import Strategy, list_strategies, load_strategy, resolve_strategy_path
from printer.core.virtual_book import VirtualBook
from printer.harnesses.custom import synthetics
from printer.harnesses.custom.subagent import SubagentRegistry
from printer.harnesses.custom.types import ToolSchema
from printer.mcp.host import build_tool_catalog
from printer.mcp.run_context import (
    AgentRunContext,
    OutputCapture,
    RunContextRegistry,
    build_sleep_agent_context,
    resolve_subagent_contexts,
)
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.meta.background_tasks import ensure_run_tools_allowed
from printer.prompts.system_rules import build_system_rules
from printer.support.paths import PROJECT_ROOT
from printer.support.types import AgentRole, TradingMode
from printer.support.utils import ZERO
from printer.tracking.store import TrackingStore
from printer.trading.models import build_strategy_account
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    loopback_socket,
    make_settings,
    mcp_client_roundtrip,
    running_mcp_server,
)

_STRATEGIES_DIR = PROJECT_ROOT / "strategies"
# The strategy directories the goldens cover.
_BUNDLED_DIRS = frozenset({"examples", "_test"})
_WORKSPACE = "/home/printer/.printer/workspaces/sess0fixture"
# Equity pct risk limits resolve against when a strategy sets no allocation.
_FIXTURE_EQUITY = Decimal("10000")

# Machine-specific paths some prompts embed, longest first so nested ones win.
_PORTABLE_PATHS = sorted(
    {
        str(Path(printer.__file__).resolve().parent): "<printer-package>",
        str(PROJECT_ROOT): "<repo>",
        str(Path.home()): "<home>",
    }.items(),
    key=lambda kv: -len(kv[0]),
)


def _portable(text: str) -> str:
    for path, placeholder in _PORTABLE_PATHS:
        text = text.replace(path, placeholder)
    return text


def _regenerate(request: pytest.FixtureRequest) -> str:
    test_file = request.node.path.relative_to(request.config.rootpath)
    return f"uv run pytest {test_file} --update-goldens"


def _diff_message(rel_path: str, expected: str, actual: str, regenerate: str) -> str:
    diff = "".join(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            rel_path,
            f"{rel_path} (current)",
            n=2,
        )
    )
    return (
        f"{rel_path} changed ({len(actual) - len(expected):+,} chars). If intended, "
        f"regenerate with `{regenerate}`.\n{diff[:8000]}"
    )


def check_golden_dir(
    request: pytest.FixtureRequest, directory: str, files: Mapping[str, str]
) -> None:
    """Compare every file a test owns in *directory*, under the ``golden/`` beside its
    test file, including ones that went stale."""
    folder = request.node.path.parent / "golden" / directory
    regenerate = _regenerate(request)
    expected = {name: _portable(content) for name, content in files.items()}
    stale = sorted(p.name for p in folder.glob("*") if p.name not in expected)
    if request.config.getoption("--update-goldens"):
        folder.mkdir(parents=True, exist_ok=True)
        for name in stale:
            (folder / name).unlink()
        for name, content in expected.items():
            (folder / name).write_text(content)
        return
    problems = [
        f"stale golden {directory}/{name}; regenerate with `{regenerate}`" for name in stale
    ]
    for name, content in expected.items():
        path = folder / name
        if not path.exists():
            problems.append(f"missing golden {directory}/{name}; regenerate with `{regenerate}`")
        elif (current := path.read_text()) != content:
            problems.append(_diff_message(f"{directory}/{name}", current, content, regenerate))
    if problems:
        pytest.fail("\n\n".join(problems))


def dedupe(named: Mapping[str, str], suffix: str) -> dict[str, str]:
    """One file per distinct content, named after its first owner, plus an index."""
    files: dict[str, str] = {}
    index: dict[str, str] = {}
    by_content: dict[str, str] = {}
    for name in sorted(named):
        content = named[name]
        owner = by_content.setdefault(content, name)
        index[name] = f"{owner}{suffix}"
        files[f"{owner}{suffix}"] = content
    files["_index.json"] = json.dumps(index, indent=2, sort_keys=True) + "\n"
    return files


def full_surface_settings() -> Settings:
    """Every optional capability configured, so the full surface renders."""
    return make_settings(
        unrestricted=True,
        trading_mode=TradingMode.LIVE,
        kalshi_api_key_id="golden-kalshi",
        kalshi_private_key="golden-kalshi-key",
        fmp_api_key="golden-fmp",
        semantic_scholar_api_key="golden-scholar",
        portfolio_risk=PortfolioRiskLimits(restricted_symbols=["ACME"]),
    )


def strategies(settings: Settings) -> list[Strategy]:
    """The strategies under strategies/examples and strategies/_test."""
    return [
        load_strategy(name, trading_mode=settings.trading_mode)
        for name in list_strategies()
        if resolve_strategy_path(name).relative_to(_STRATEGIES_DIR).parts[0] in _BUNDLED_DIRS
    ]


def system_prompts(strategies: Sequence[Strategy], settings: Settings) -> dict[str, str]:
    """Each strategy's system rules as run_cycle renders them, for a session that
    holds nothing yet."""
    return {s.name: _system_prompt(s, settings) for s in strategies}


def _system_prompt(strategy: Strategy, settings: Settings) -> str:
    account = build_strategy_account(
        strategy.name, [], ZERO, strategy.capital_allocation or _FIXTURE_EQUITY
    )
    risk, pct_sources = resolve_cycle_risk(
        effective_risk_limits(settings, strategy), strategy, account, structlog.get_logger()
    )
    params = cycle_system_rules_params(
        strategy,
        settings,
        risk,
        pct_sources,
        cycle_budgets(strategy, settings),
        workspace_path=_WORKSPACE,
    )
    rules = build_system_rules(params.model_copy(update={"python_version": "3.14.0"}))
    subagents = ", ".join(s.name for s in get_effective_subagents(settings, strategy))
    return f"# subagents: {subagents or '(none)'}\n\n{rules}"


def tool_json(tool: ToolSchema) -> str:
    entry = {"description": tool.description, "input_schema": tool.input_schema}
    return json.dumps(entry, indent=2, sort_keys=True) + "\n"


def spawn_subagent_tools(strategies: Sequence[Strategy], settings: Settings) -> dict[str, str]:
    """The custom harness's spawn_subagent tool for each strategy that has subagents."""
    return {
        strategy.name: tool_json(synthetics.spawn_subagent_tool(SubagentRegistry.from_specs(specs)))
        for strategy in strategies
        if (specs := get_effective_subagents(settings, strategy))
    }


async def main_agent_tools(
    strategies: Sequence[Strategy], settings: Settings, tracking_store: TrackingStore
) -> dict[str, dict[str, dict[str, Any]]]:
    """Each strategy's tools as its main agent receives them on tools/list: name to
    description and input schema."""
    registry = RunContextRegistry()
    resources = UnifiedResources(
        settings=settings,
        tracker=tracking_store,
        virtual_book=VirtualBook(store=tracking_store),
        registry=registry,
        mcp_http_url="http://127.0.0.1:0/mcp",
    )
    mcp = create_unified_mcp(resources)
    registry.set_tool_catalog(await build_tool_catalog(mcp))
    surfaces: dict[str, dict[str, dict[str, Any]]] = {}
    sock, port = loopback_socket()
    async with running_mcp_server(mcp, sock):
        for strategy in strategies:
            context = _build_run_context(
                "cyc_golden",
                "sess_golden",
                strategy,
                settings,
                _get_harness(strategy, settings, openai_auth=FakeOpenAIAuth()),
                effective_risk_limits(settings, strategy),
                cycle_budgets(strategy, settings),
                output_capture=OutputCapture(),
                has_subagents=bool(get_effective_subagents(settings, strategy)),
            )
            token = registry.register(context, settings)
            tools = await mcp_client_roundtrip(port, token, lambda c: c.list_tools())
            registry.deregister(token)
            surfaces[strategy.name] = {
                tool.name: {"description": tool.description, "input_schema": tool.input_schema}
                for tool in tools
            }
    return surfaces


def tool_set(tools: Mapping[str, Any]) -> str:
    return "\n".join(sorted(tools)) + "\n"


def delegate_sections(
    registry: RunContextRegistry,
    role: str,
    parent: AgentRunContext,
    subagents: Sequence[SubagentSpec],
    settings: Settings,
) -> str:
    """Each delegate's visible tools under *parent*, delegates with one set grouped."""
    resolved, _ = resolve_subagent_contexts(registry, parent, subagents, settings=settings)
    by_set: dict[frozenset[str], list[str]] = {}
    for spec in resolved:
        by_set.setdefault(registry.allowed_tools(spec.mcp_token), []).append(spec.name)
    sections = [
        f"## {', '.join(f'{role}/{n}' for n in names)}\n" + "\n".join(sorted(tools))
        for tools, names in sorted(by_set.items(), key=lambda kv: kv[1])
    ]
    return "\n\n".join(sections) + "\n"


def bound_role_context(context: AgentRunContext, output_model: type[BaseModel]) -> AgentRunContext:
    """The parent bearer ``run_role_agent`` registers for a role run with subagents."""
    return ensure_run_tools_allowed(replace(context, output_model=output_model), has_subagents=True)


def delegate_tool_sets(
    strategies: Sequence[Strategy], registry: RunContextRegistry, settings: Settings
) -> dict[str, str]:
    """Which tools each strategy's delegates can call: its main agent's subagents
    and its deep dreamer's."""
    from printer.agents.sleep.dreamer import DreamReport
    from printer.core.sleep_phase import _get_role_harness
    from printer.mcp.tools.common import DREAMER_TOOLS

    sets: dict[str, str] = {}
    for strategy in strategies:
        risk = effective_risk_limits(settings, strategy)
        agent_subagents = get_effective_subagents(settings, strategy)
        agent = _build_run_context(
            "cyc_golden",
            "sess_golden",
            strategy,
            settings,
            _get_harness(strategy, settings, openai_auth=FakeOpenAIAuth()),
            risk,
            cycle_budgets(strategy, settings),
            output_capture=OutputCapture(),
            has_subagents=bool(agent_subagents),
        )
        dreamer = build_sleep_agent_context(
            cycle_id="cyc_golden",
            session_id="sess_golden",
            strategy=strategy,
            risk_overrides=risk,
            harness_inst=_get_role_harness(
                strategy, AgentRole.DREAMER, settings, openai_auth=FakeOpenAIAuth()
            ),
            only_these_tools=DREAMER_TOOLS,
            delegate_share=0.9,
        )
        sets[strategy.name] = "\n".join(
            delegate_sections(registry, role, parent, subagents, settings)
            for role, parent, subagents in (
                ("agent", agent, agent_subagents),
                (
                    "dreamer",
                    bound_role_context(dreamer, DreamReport),
                    get_effective_subagents(settings, strategy, role=AgentRole.DREAMER),
                ),
            )
            if subagents
        )
    return sets
