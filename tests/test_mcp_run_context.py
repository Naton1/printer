"""Tests for RunContextRegistry — token-based per-run MCP context."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from printer.agents.subagents.spec import SubagentSpec
from printer.config import RiskLimits
from printer.mcp.run_context import (
    AgentRunContext,
    RunContextRegistry,
    StrategyToolFilters,
    ToolBudget,
    ToolMeta,
    prepared_subagents,
    resolve_subagent_contexts,
)
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.types import AgentHarnessType, MarketType
from tests.helpers import make_settings

_SETTINGS = make_settings()


def _make_run_context(**overrides: object) -> AgentRunContext:
    defaults: dict[str, object] = {
        "cycle_id": "cycle-1",
        "session_id": "sess-1",
        "strategy_name": "test-strat",
        "read_only": False,
        "risk_overrides": RiskLimits(),
        "unrestricted": False,
        "capital_allocation": Decimal("10000"),
        "harness": AgentHarnessType.CLAUDE_AGENT_SDK,
        "model": "opus",
        "effort": "max",
        "market_types": frozenset({MarketType.STOCKS}),
        "strategy_tools": StrategyToolFilters(),
    }
    defaults.update(overrides)
    return AgentRunContext(**defaults)  # type: ignore[arg-type]


class TestRunContextRegistry:
    def test_register_returns_unique_tokens(self) -> None:
        registry = RunContextRegistry()
        t1 = registry.register(_make_run_context(cycle_id="c1"), _SETTINGS)
        t2 = registry.register(_make_run_context(cycle_id="c2"), _SETTINGS)
        assert t1 != t2

    def test_lookup_returns_correct_run_context(self) -> None:
        registry = RunContextRegistry()
        run_context = _make_run_context(strategy_name="my-strat")
        token = registry.register(run_context, _SETTINGS)
        result = registry.lookup(token)
        assert result is not None
        assert result.strategy_name == "my-strat"
        assert result.cycle_id == "cycle-1"

    def test_lookup_unknown_token_returns_none(self) -> None:
        registry = RunContextRegistry()
        assert registry.lookup("nonexistent-token") is None

    def test_deregister_removes_token(self) -> None:
        registry = RunContextRegistry()
        token = registry.register(_make_run_context(), _SETTINGS)
        assert registry.lookup(token) is not None
        registry.deregister(token)
        assert registry.lookup(token) is None

    def test_deregister_nonexistent_is_noop(self) -> None:
        registry = RunContextRegistry()
        registry.deregister("no-such-token")  # Should not raise

    def test_read_only_run_context(self) -> None:
        registry = RunContextRegistry()
        run_context = _make_run_context(read_only=True)
        token = registry.register(run_context, _SETTINGS)
        result = registry.lookup(token)
        assert result is not None
        assert result.read_only is True

    def test_fields_preserved(self) -> None:
        registry = RunContextRegistry()
        run_context = _make_run_context(
            cycle_id="c-abc",
            session_id="s-xyz",
            strategy_name="example-etf-portfolio",
            read_only=False,
            risk_overrides=RiskLimits(blocked_symbols=["GME"]),
            unrestricted=True,
            capital_allocation=Decimal("50000"),
            market_types=frozenset({MarketType.CRYPTO}),
        )
        token = registry.register(run_context, _SETTINGS)
        result = registry.lookup(token)
        assert result is not None
        assert result.cycle_id == "c-abc"
        assert result.session_id == "s-xyz"
        assert result.strategy_name == "example-etf-portfolio"
        assert result.unrestricted is True
        assert result.capital_allocation == Decimal("50000")
        assert result.risk_overrides == RiskLimits(blocked_symbols=["GME"])
        assert result.market_types == frozenset({MarketType.CRYPTO})

    def test_multi_market_run_context_preserved(self) -> None:
        """A run context with multiple market types is stored and retrieved correctly."""
        registry = RunContextRegistry()
        multi = frozenset({MarketType.STOCKS, MarketType.PREDICTION})
        run_context = _make_run_context(market_types=multi)
        token = registry.register(run_context, _SETTINGS)
        result = registry.lookup(token)
        assert result is not None
        assert result.market_types == multi

    def test_all_three_markets_run_context(self) -> None:
        registry = RunContextRegistry()
        all_markets = frozenset({MarketType.STOCKS, MarketType.CRYPTO, MarketType.PREDICTION})
        run_context = _make_run_context(market_types=all_markets)
        token = registry.register(run_context, _SETTINGS)
        result = registry.lookup(token)
        assert result is not None
        assert result.market_types == all_markets


class TestResolveTools:
    def _registry_with_catalog(self) -> RunContextRegistry:
        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {
                "get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True),
                "place_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False),
                "web_search": ToolMeta(
                    tags=frozenset({"research", "readonly"}), read_only_hint=True
                ),
                "get_event": ToolMeta(
                    tags=frozenset({"prediction", "readonly"}), read_only_hint=True
                ),
                "place_bet": ToolMeta(tags=frozenset({"prediction"}), read_only_hint=False),
            }
        )
        return registry

    def test_resolve_by_tag(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools(("readonly",)) == ("get_event", "get_quote", "web_search")

    def test_resolve_by_name(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools(("place_order",)) == ("place_order",)

    def test_resolve_by_regex(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools(("get_.*",)) == ("get_event", "get_quote")

    def test_resolve_multiple_patterns(self) -> None:
        reg = self._registry_with_catalog()
        result = reg.resolve_tools(("stocks", "research"))
        assert result == ("get_quote", "place_order", "web_search")

    def test_resolve_empty_returns_empty(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools(()) == ()

    def test_resolve_no_match_returns_empty(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools(("nonexistent",)) == ()

    def test_resolve_empty_catalog(self) -> None:
        reg = RunContextRegistry()
        assert reg.resolve_tools(("readonly",)) == ()

    def test_resolve_wildcard(self) -> None:
        reg = self._registry_with_catalog()
        assert reg.resolve_tools((".*",)) == (
            "get_event",
            "get_quote",
            "place_bet",
            "place_order",
            "web_search",
        )


class TestToolBudgetReserve:
    """The delegate ceilings — one shared ledger, two walls."""

    def test_share_scales_every_set_limit(self) -> None:
        budget = ToolBudget.for_run(call_limit=400, char_limit=1_000_000, delegate_share=0.75)
        assert budget.limits_for(delegated=False) == (400, 1_000_000)
        assert budget.limits_for(delegated=True) == (300, 750_000)

    def test_full_share_leaves_no_reserve(self) -> None:
        budget = ToolBudget.for_run(call_limit=400, delegate_share=1.0)
        assert budget.limits_for(delegated=True) == budget.limits_for(delegated=False)

    def test_unset_limits_stay_unset(self) -> None:
        budget = ToolBudget.for_run(call_limit=400, delegate_share=0.75)
        assert budget.limits_for(delegated=True) == (300, None)

    def test_tiny_budget_never_rounds_the_reserve_to_zero(self) -> None:
        # int(2 * 0.1) == 0, which would refuse a delegate's every call.
        assert ToolBudget.for_run(call_limit=2, delegate_share=0.1).delegate_call_limit == 1

    def test_delegates_hit_their_wall_first(self) -> None:
        budget = ToolBudget.for_run(call_limit=10, delegate_share=0.8)
        budget.calls = 8
        assert budget.exhausted_for(delegated=True)
        assert not budget.exhausted_for(delegated=False)
        assert budget.remaining_for(delegated=True) == (0, None)
        assert budget.remaining_for(delegated=False) == (2, None)
        # The persisted ledger reads the delegate wall as exhausted — the
        # ceiling never exceeds the run limit, so it means "any ceiling hit".
        metrics = budget.to_metrics()
        assert metrics is not None
        assert metrics.exhausted is True
        assert (metrics.call_limit, metrics.delegate_call_limit) == (10, 8)

    def test_to_metrics_none_when_nothing_enforced(self) -> None:
        assert ToolBudget().to_metrics() is None

    def test_to_metrics_snapshots_counts_and_limits(self) -> None:
        budget = ToolBudget.for_run(call_limit=10)
        budget.calls = 4
        metrics = budget.to_metrics()
        assert metrics is not None
        # No char limit → chars aren't accumulated, so None rather than 0.
        assert (metrics.calls, metrics.chars) == (4, None)
        assert (metrics.call_limit, metrics.char_limit) == (10, None)
        # No reserve: the delegate ceiling is the run limit, never NULL.
        assert (metrics.delegate_call_limit, metrics.delegate_char_limit) == (10, None)
        assert (metrics.refusals, metrics.exhausted) == (0, False)

    def test_remaining_never_reads_as_overspend(self) -> None:
        budget = ToolBudget.for_run(call_limit=10, delegate_share=0.8)
        budget.calls = 12  # concurrent delegates can overshoot between checks
        assert budget.remaining_for(delegated=True) == (0, None)

    def test_consumed_fraction_follows_the_binding_ceiling(self) -> None:
        budget = ToolBudget.for_run(call_limit=100, delegate_share=0.5)
        budget.calls = 25
        assert budget.consumed_fraction_for(delegated=False) == 0.25
        assert budget.consumed_fraction_for(delegated=True) == 0.5


class TestResolveSubagentContexts:
    def _registry_with_catalog(self) -> RunContextRegistry:
        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {
                "get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True),
                "place_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False),
                "query_database": ToolMeta(tags=frozenset(), read_only_hint=False),
            }
        )
        return registry

    def test_empty_subagents(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[]
        )
        assert resolved == []
        assert tokens == []

    def test_subagent_with_only_these_tools_gets_token(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(
            name="inv",
            description="Investigator",
            prompt="Investigate.",
            only_these_tools=("query_database",),
        )
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        assert len(resolved) == 1
        assert resolved[0].mcp_token != ""
        assert "query_database" in resolved[0].parent_tool_names
        assert len(tokens) == 1

    def test_subagent_spends_from_the_delegate_share(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context(
            tool_budget=ToolBudget.for_run(call_limit=10, delegate_share=0.8)
        )
        spec = SubagentSpec(
            name="inv",
            description="Investigator",
            prompt="Investigate.",
            only_these_tools=("query_database",),
        )
        resolved, _ = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        ctx = registry.lookup(resolved[0].mcp_token)
        assert ctx is not None
        assert ctx.delegated
        # One ledger for the tree; only which wall applies differs.
        assert ctx.tool_budget is parent.tool_budget

    def test_subagent_without_only_these_tools_raises(self) -> None:
        # An empty allowlist would inherit the parent's full read-write toolset,
        # so registration must refuse it rather than silently arm the subagent.
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(name="plain", description="Plain", prompt="Do stuff.")
        with pytest.raises(ValueError, match="empty only_these_tools"):
            resolve_subagent_contexts(registry, parent, settings=_SETTINGS, subagents=[spec])

    def test_inherit_parent_tools_scopes_to_parent_visible_set(self) -> None:
        """inherit_parent_tools resolves to what the parent can SEE, then the
        subagent's read-only gate trims writes on top."""
        registry = self._registry_with_catalog()
        parent = _make_run_context(read_only=False)
        spec = SubagentSpec(
            name="general-purpose",
            description="GP",
            prompt="Delegate.",
            inherit_parent_tools=True,
        )
        resolved, _ = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        ctx = registry.lookup(resolved[0].mcp_token)
        assert ctx is not None
        # The allowlist is the parent's visible set (read-write parent sees all 3)...
        assert set(ctx.only_these_tools) == {"get_quote", "place_order", "query_database"}
        # ...but the subagent's own read-only gate hides the writes.
        assert registry.allowed_tools(resolved[0].mcp_token) == {"get_quote"}

    def test_inherit_parent_tools_conflicts_with_allowlist(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(
            name="both",
            description="B",
            prompt="B.",
            only_these_tools=("readonly",),
            inherit_parent_tools=True,
        )
        with pytest.raises(ValueError, match="pick one"):
            resolve_subagent_contexts(registry, parent, settings=_SETTINGS, subagents=[spec])

    def test_subagent_context_is_read_only(self) -> None:
        # read_only is a second gate on top of the allowlist, regardless of the
        # parent's (read-write) read_only flag.
        registry = self._registry_with_catalog()
        parent = _make_run_context(read_only=False)
        spec = SubagentSpec(
            name="ro", description="RO", prompt="Read.", only_these_tools=("readonly",)
        )
        resolved, _ = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        ctx = registry.lookup(resolved[0].mcp_token)
        assert ctx is not None
        assert ctx.read_only is True

    def test_each_subagent_gets_own_run_context(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec_a = SubagentSpec(
            name="a", description="A", prompt="A.", only_these_tools=("readonly",)
        )
        spec_b = SubagentSpec(
            name="b", description="B", prompt="B.", only_these_tools=("readonly",)
        )
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec_a, spec_b]
        )
        assert len(resolved) == 2
        # Each subagent gets its own dedicated run context with its name baked in
        assert resolved[0].mcp_token != resolved[1].mcp_token
        assert len(tokens) == 2
        # Verify subagent_name is set on the derived run contexts
        lookup_a = registry.lookup(resolved[0].mcp_token)
        lookup_b = registry.lookup(resolved[1].mcp_token)
        assert lookup_a and lookup_a.subagent_name == "a"
        assert lookup_b and lookup_b.subagent_name == "b"

    def test_soft_deadline_rides_to_subagent(self) -> None:
        # The deep-dream soft deadline must reach the validator subagent so its
        # history reads are bounded by the same budget as the main dreamer's —
        # otherwise the validator can sweep unbounded past the deadline.
        registry = self._registry_with_catalog()
        deadline = datetime(2026, 1, 1, tzinfo=UTC)
        parent = _make_run_context(soft_deadline=deadline)
        spec = SubagentSpec(
            name="validator", description="V", prompt="V.", only_these_tools=("readonly",)
        )
        resolved, _ = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        sub_context = registry.lookup(resolved[0].mcp_token)
        assert sub_context is not None
        assert sub_context.soft_deadline == deadline

    def test_no_match_gets_sentinel(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(
            name="no_match",
            description="No match",
            prompt="X.",
            only_these_tools=("nonexistent_tag",),
        )
        resolved, _tokens = resolve_subagent_contexts(
            registry, parent, settings=_SETTINGS, subagents=[spec]
        )
        assert len(resolved) == 1
        assert resolved[0].mcp_token != ""
        # Verify the sub-context has sentinel only_these_tools (blocks all)
        sub_context = registry.lookup(resolved[0].mcp_token)
        assert sub_context is not None
        assert sub_context.only_these_tools == ("^$",)


class TestPreparedSubagents:
    def _registry_with_catalog(self) -> RunContextRegistry:
        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {
                "get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True),
                "query_database": ToolMeta(tags=frozenset(), read_only_hint=False),
            }
        )
        return registry

    async def test_resolves_and_deregisters(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(
            name="inv",
            description="Inv",
            prompt="Go.",
            only_these_tools=("query_database",),
        )
        async with prepared_subagents(
            registry, parent, [spec], settings=_SETTINGS, confined_shell=False
        ) as ready:
            assert len(ready) == 1
            assert ready[0].mcp_token != ""
            assert "Current date:" in ready[0].prompt
            # Token is live during the block
            assert registry.lookup(ready[0].mcp_token) is not None
        # Token deregistered after exit
        assert registry.lookup(ready[0].mcp_token) is None

    async def test_extra_context_appended(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        spec = SubagentSpec(
            name="t", description="d", prompt="Hello.", only_these_tools=("query_database",)
        )
        async with prepared_subagents(
            registry,
            parent,
            [spec],
            settings=_SETTINGS,
            confined_shell=False,
            extra_context="Schema:\ntables(id)",
        ) as ready:
            assert ready[0].prompt.endswith("Schema:\ntables(id)")

    async def test_confined_subagents_with_a_shell_are_told_where_temp_files_go(self) -> None:
        registry = self._registry_with_catalog()
        spec = SubagentSpec(
            name="t", description="d", prompt="Hello.", only_these_tools=("query_database",)
        )
        async with prepared_subagents(
            registry, _make_run_context(), [spec], settings=_SETTINGS, confined_shell=True
        ) as ready:
            assert TMP_GUIDANCE in ready[0].prompt

    async def test_empty_subagents(self) -> None:
        registry = self._registry_with_catalog()
        parent = _make_run_context()
        async with prepared_subagents(
            registry, parent, [], settings=_SETTINGS, confined_shell=False
        ) as ready:
            assert ready == []
