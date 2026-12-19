"""Tests for the subagents module — registry and harness adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from printer.agents.subagents import SUBAGENTS
from printer.agents.subagents.adapters import build_sdk_subagents, seed_codex_subagents
from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.run_context import McpConfig
from printer.support.types import AgentRole, MarketType


class TestSubagentDefinitions:
    def test_researcher_prompt_has_key_elements(self) -> None:
        researcher = next(s for s in SUBAGENTS if s.name == "researcher")
        prompt = researcher.prompt.lower()
        assert "research analyst" in prompt
        assert "primary source" in prompt
        assert "do not make up" in prompt
        assert "citation" in prompt
        assert "plan your approach" in prompt
        assert "close the gaps that matter, then stop" in prompt
        assert len(researcher.description) > 20

    def test_no_unbounded_research_escalators(self) -> None:
        """Opus 5 compounds with self-review passes and iterate-until-done
        rules — they drove 500+ tool-call research runs. Registry-wide so a new
        subagent can't reintroduce one."""
        for spec in SUBAGENTS:
            prompt = spec.prompt.lower()
            assert "before submitting" not in prompt, spec.name
            assert "iterate until complete" not in prompt, spec.name

    def test_subagents_registry(self) -> None:
        assert len(SUBAGENTS) >= 1
        researcher = next(s for s in SUBAGENTS if s.name == "researcher")
        assert "research" in researcher.description.lower()

    def test_sdk_subagents_dict(self) -> None:
        agents = build_sdk_subagents(SUBAGENTS)
        assert "researcher" in agents
        agent = agents["researcher"]
        assert agent.prompt  # type: ignore[union-attr]

    def test_codex_subagents_seeded(self, tmp_path: Path) -> None:
        seed_codex_subagents(tmp_path, SUBAGENTS)

        agent_file = tmp_path / "agents" / "researcher.toml"
        assert agent_file.exists()

        content = agent_file.read_text()
        assert "researcher" in content
        assert "developer_instructions" in content
        assert "research analyst" in content.lower()

    def test_empty_list_builds_empty_dict(self) -> None:
        agents = build_sdk_subagents([])
        assert agents == {}

    def test_event_analyst_in_registry(self) -> None:
        event_analyst = next(s for s in SUBAGENTS if s.name == "event_analyst")
        assert "prediction market" in event_analyst.description.lower()
        assert "probabilit" in event_analyst.description.lower()
        assert event_analyst.markets == frozenset({MarketType.PREDICTION})

    def test_researcher_available_to_all_markets(self) -> None:
        researcher = next(s for s in SUBAGENTS if s.name == "researcher")
        assert researcher.markets == frozenset()  # empty = available to all

    def test_event_analyst_prompt_has_key_elements(self) -> None:
        event_analyst = next(s for s in SUBAGENTS if s.name == "event_analyst")
        prompt = event_analyst.prompt.lower()
        assert "prediction market analyst" in prompt
        assert "settlement" in prompt
        assert "probability estimate" in prompt
        assert "get_market" in prompt
        assert "get_event" in prompt
        assert "edge assessment" in prompt
        assert "do not make up" in prompt
        assert "go back to step 2 once" in prompt

    def test_stock_analyst_in_registry(self) -> None:
        stock_analyst = next(s for s in SUBAGENTS if s.name == "stock_analyst")
        assert "equity" in stock_analyst.description.lower()
        assert "ticker" in stock_analyst.description.lower()
        assert stock_analyst.markets == frozenset({MarketType.STOCKS, MarketType.OPTIONS})
        assert stock_analyst.roles == frozenset({AgentRole.AGENT})
        assert stock_analyst.only_these_tools == ("readonly",)

    def test_stock_analyst_prompt_has_key_elements(self) -> None:
        stock_analyst = next(s for s in SUBAGENTS if s.name == "stock_analyst")
        prompt = stock_analyst.prompt.lower()
        assert "equity analyst" in prompt
        assert "ticker" in prompt
        assert "thesis" in prompt
        assert "primary source" in prompt
        assert "do not make up" in prompt
        assert "price context" in prompt
        assert "insufficient data" in prompt
        assert "get_option_chain" in prompt
        assert "options trade" in prompt

    def test_stock_finder_in_registry(self) -> None:
        stock_finder = next(s for s in SUBAGENTS if s.name == "stock_finder")
        assert "discovery" in stock_finder.description.lower()
        assert "candidate" in stock_finder.description.lower()
        assert stock_finder.markets == frozenset({MarketType.STOCKS, MarketType.OPTIONS})
        assert stock_finder.roles == frozenset({AgentRole.AGENT})
        assert stock_finder.only_these_tools == ("readonly",)

    def test_stock_finder_prompt_has_key_elements(self) -> None:
        stock_finder = next(s for s in SUBAGENTS if s.name == "stock_finder")
        prompt = stock_finder.prompt.lower()
        assert "stock discovery analyst" in prompt
        assert "primary source" in prompt
        assert "do not invent" in prompt
        assert "get_stock_movers" in prompt
        assert "screen_stocks" in prompt

    def test_event_finder_in_registry(self) -> None:
        event_finder = next(s for s in SUBAGENTS if s.name == "event_finder")
        assert "discovery" in event_finder.description.lower()
        assert "candidate" in event_finder.description.lower()
        assert event_finder.markets == frozenset({MarketType.PREDICTION})
        assert event_finder.roles == frozenset({AgentRole.AGENT})
        assert event_finder.only_these_tools == ("readonly",)

    def test_event_finder_prompt_has_key_elements(self) -> None:
        event_finder = next(s for s in SUBAGENTS if s.name == "event_finder")
        prompt = event_finder.prompt.lower()
        assert "prediction market discovery scout" in prompt
        assert "never invent" in prompt
        assert "search_markets" in prompt
        assert "get_market_categories" in prompt
        # Surfaces relevance; does not gatekeep on worth/tradability.
        assert "the caller decides" in prompt
        assert "leave the trade call to the caller" in prompt

    def test_introspection_in_registry(self) -> None:
        introspection = next(s for s in SUBAGENTS if s.name == "introspection")
        assert "introspection" in introspection.description.lower()
        assert introspection.markets == frozenset()  # available to all markets
        assert introspection.roles == frozenset({AgentRole.AGENT})

    def test_introspection_prompt_has_key_elements(self) -> None:
        introspection = next(s for s in SUBAGENTS if s.name == "introspection")
        prompt = introspection.prompt.lower()
        assert "trading logs" in prompt
        assert "read-only" in prompt
        assert "cycle" in prompt
        assert "round trip" in prompt
        assert "do not speculate" in prompt
        assert "process, not outcomes" in prompt

    def test_challenger_in_registry(self) -> None:
        da = next(s for s in SUBAGENTS if s.name == "challenger")
        assert "adversarial" in da.description.lower()
        assert da.markets == frozenset()  # available to all markets
        assert da.roles == frozenset({AgentRole.AGENT})
        assert da.only_these_tools[0] == "readonly"
        assert "get_cycle_events" in da.only_these_tools

    def test_challenger_prompt_has_key_elements(self) -> None:
        da = next(s for s in SUBAGENTS if s.name == "challenger")
        prompt = da.prompt.lower()
        assert "adversarial" in prompt
        assert "counter-evidence" in prompt
        assert "assumption" in prompt
        assert "worst case" in prompt
        assert "thesis strength" in prompt
        assert "do not give a buy/sell recommendation" in prompt
        assert "track record" in prompt or "introspection" in prompt
        assert "strong, moderate, or weak" in prompt

    def test_ops_investigator_in_registry(self) -> None:
        ops_inv = next(s for s in SUBAGENTS if s.name == "ops_investigator")
        assert "investigat" in ops_inv.description.lower()
        assert ops_inv.roles == frozenset({AgentRole.OPS_MONITOR})
        assert ops_inv.only_these_tools == ("query_database", "read_file", "grep", "glob")
        assert ops_inv.markets == frozenset()

    def test_ops_investigator_prompt_has_key_elements(self) -> None:
        ops_inv = next(s for s in SUBAGENTS if s.name == "ops_investigator")
        prompt = ops_inv.prompt.lower()
        assert "skeptical" in prompt
        assert "verdict" in prompt
        assert "confirmed" in prompt
        assert "refuted" in prompt
        assert "inconclusive" in prompt
        assert "query_database" in prompt
        assert "logs" in prompt
        assert "source code" in prompt
        assert "do not confirm" in prompt
        assert "evidence" in prompt

    def test_dream_validator_resolved_for_dreamer_role(self) -> None:
        """The journal review (DREAMER) resolves the validator; other roles don't."""
        from printer.agents.subagents.effective import get_effective_subagents
        from printer.config import Settings

        dreamer_subs = get_effective_subagents(Settings(), None, role=AgentRole.DREAMER)
        assert "dream_validator" in {s.name for s in dreamer_subs}

        agent_subs = get_effective_subagents(Settings(), None, role=AgentRole.AGENT)
        assert "dream_validator" not in {s.name for s in agent_subs}

    def test_dream_validator_in_registry(self) -> None:
        from printer.mcp.tools.common import DREAMER_TOOLS

        validator = next(s for s in SUBAGENTS if s.name == "dream_validator")
        assert "valida" in validator.description.lower()
        assert validator.roles == frozenset({AgentRole.DREAMER})
        assert validator.only_these_tools == DREAMER_TOOLS
        assert validator.markets == frozenset()

    def test_dream_validator_prompt_has_key_elements(self) -> None:
        validator = next(s for s in SUBAGENTS if s.name == "dream_validator")
        prompt = validator.prompt.lower()
        assert "skeptical" in prompt
        assert "verdict" in prompt
        assert "confirmed" in prompt
        assert "refuted" in prompt
        assert "inconclusive" in prompt
        assert "overfit" in prompt or "sample size" in prompt
        assert "recency" in prompt
        assert "spurious correlation" in prompt
        assert "evidence" in prompt
        # Agent-facing: refer to the review, not the internal "dreamer" term
        assert "dreamer" not in prompt

    def test_filtered_codex_seeding(self, tmp_path: Path) -> None:
        """Only subagents in the passed list are seeded."""
        extra = SubagentSpec(name="extra", description="Extra", prompt="Extra.")
        seed_codex_subagents(tmp_path, [extra])
        assert (tmp_path / "agents" / "extra.toml").exists()
        assert not (tmp_path / "agents" / "researcher.toml").exists()

    def test_subagents_have_only_these_tools(self) -> None:
        from printer.mcp.tools.common import INTROSPECTION_TOOLS

        researcher = next(s for s in SUBAGENTS if s.name == "researcher")
        event_analyst = next(s for s in SUBAGENTS if s.name == "event_analyst")
        introspection = next(s for s in SUBAGENTS if s.name == "introspection")
        challenger = next(s for s in SUBAGENTS if s.name == "challenger")
        assert researcher.only_these_tools == ("readonly",)
        assert event_analyst.only_these_tools == ("readonly",)
        assert introspection.only_these_tools == INTROSPECTION_TOOLS
        assert challenger.only_these_tools[0] == "readonly"
        assert "get_cycle_events" in challenger.only_these_tools
        assert "get_round_trip_analysis" in challenger.only_these_tools

    def test_sdk_no_tools_override_without_only_these_tools(self) -> None:
        spec = SubagentSpec(name="rw", description="Normal agent", prompt="Do stuff.")
        agents = build_sdk_subagents([spec])
        defn = agents["rw"]
        assert getattr(defn, "tools", None) is None

    def test_sdk_mcp_override_for_filtered_subagent(self) -> None:
        spec = SubagentSpec(
            name="ro",
            description="Read-only",
            prompt="Research.",
            only_these_tools=("readonly",),
            mcp_token="tok_readonly",
            parent_tool_names=("get_quote", "place_order", "get_positions"),
        )
        mcp_config = McpConfig.for_trading("http://localhost:9999/mcp", "parent_token")
        agents = build_sdk_subagents([spec], mcp_config)
        defn = agents["ro"]
        # Should have inline mcpServers under a per-subagent server name — if
        # parent and child share the name "trading", Claude Code dedupes the
        # connection and routes child tools/call through the parent's token,
        # wrecking server-side auth and audit attribution.
        mcp = defn.mcpServers  # type: ignore[union-attr]
        assert mcp is not None
        assert len(mcp) == 1
        assert "trading" not in mcp[0]
        assert "trading_ro" in mcp[0]
        server_cfg = mcp[0]["trading_ro"]
        assert server_cfg["url"] == "http://localhost:9999/mcp"
        assert server_cfg["headers"]["Authorization"] == "Bearer tok_readonly"
        # Parent tools blocked so subagent reaches for its own renamed server
        disallowed = defn.disallowedTools  # type: ignore[union-attr]
        assert disallowed is not None
        assert "mcp__trading__get_quote" in disallowed
        assert "mcp__trading__place_order" in disallowed
        assert "mcp__trading__get_positions" in disallowed
        assert getattr(defn, "tools", None) is None

    def test_sdk_server_name_is_unique_per_subagent(self) -> None:
        """Each subagent must get a distinct MCP server name so Claude Code
        doesn't dedupe connections and reroute through the parent's token."""
        spec_a = SubagentSpec(
            name="alpha",
            description="A",
            prompt="...",
            only_these_tools=("readonly",),
            mcp_token="tok_a",
            parent_tool_names=("get_quote",),
        )
        spec_b = SubagentSpec(
            name="beta",
            description="B",
            prompt="...",
            only_these_tools=("readonly",),
            mcp_token="tok_b",
            parent_tool_names=("get_quote",),
        )
        mcp_config = McpConfig.for_trading("http://x/mcp", "parent_token")
        agents = build_sdk_subagents([spec_a, spec_b], mcp_config)
        a_servers = agents["alpha"].mcpServers  # type: ignore[union-attr]
        b_servers = agents["beta"].mcpServers  # type: ignore[union-attr]
        assert a_servers and b_servers
        a_name = next(iter(a_servers[0]))
        b_name = next(iter(b_servers[0]))
        assert a_name == "trading_alpha"
        assert b_name == "trading_beta"
        assert a_name != b_name

    def test_sdk_no_mcp_override_without_token(self) -> None:
        spec = SubagentSpec(
            name="rw",
            description="Normal agent",
            prompt="Do stuff.",
        )
        mcp_config = McpConfig.for_trading("http://localhost:9999/mcp", "parent_token")
        agents = build_sdk_subagents([spec], mcp_config)
        defn = agents["rw"]
        assert getattr(defn, "mcpServers", None) is None
        assert getattr(defn, "disallowedTools", None) is None
        assert getattr(defn, "tools", None) is None

    def test_codex_mcp_override_for_filtered_subagent(self, tmp_path: Path) -> None:
        mcp_env: dict[str, str] = {}
        spec = SubagentSpec(
            name="ro",
            description="Read-only",
            prompt="Research.",
            only_these_tools=("readonly",),
            mcp_token="tok_readonly",
        )
        seed_codex_subagents(
            tmp_path,
            [spec],
            mcp_url="http://localhost:9999/mcp",
            mcp_env=mcp_env,
        )
        content = (tmp_path / "agents" / "ro.toml").read_text()
        assert "mcp_servers" in content
        assert "http://localhost:9999/mcp" in content
        assert "PRINTER_MCP_TOKEN_TRADING_RO" in content
        assert mcp_env["PRINTER_MCP_TOKEN_TRADING_RO"] == "tok_readonly"

    def test_general_purpose_seeds_with_own_bearer_everywhere(self, tmp_path: Path) -> None:
        """The registered general-purpose spec must reach the Claude agents dict
        (shadowing the CLI built-in) and the codex TOML with ITS token — and the
        hyphenated name must sanitize into a valid env-var identifier."""
        from dataclasses import replace

        from printer.agents.subagents.general_purpose import SPEC as GP_SPEC
        from printer.mcp.run_context import McpConfig

        spec = replace(GP_SPEC, mcp_token="tok-gp", parent_tool_names=("get_stock_quote",))
        mcp_config = McpConfig.for_trading("http://localhost:9999/mcp", "parent-tok")

        agents = build_sdk_subagents([spec], mcp_config)
        defn = agents["general-purpose"]
        servers = defn.mcpServers[0]
        assert "trading_general-purpose" in servers
        assert servers["trading_general-purpose"]["headers"]["Authorization"] == "Bearer tok-gp"
        assert "mcp__trading__get_stock_quote" in defn.disallowedTools

        mcp_env: dict[str, str] = {}
        seed_codex_subagents(tmp_path, [spec], mcp_url="http://localhost:9999/mcp", mcp_env=mcp_env)
        content = (tmp_path / "agents" / "general-purpose.toml").read_text()
        assert "PRINTER_MCP_TOKEN_TRADING_GENERAL_PURPOSE" in content  # no hyphen
        assert mcp_env["PRINTER_MCP_TOKEN_TRADING_GENERAL_PURPOSE"] == "tok-gp"

    def test_codex_token_without_mcp_url_raises(self, tmp_path: Path) -> None:
        # A token with no mcp_url would silently write a tool-less subagent.
        spec = SubagentSpec(
            name="ro",
            description="Read-only",
            prompt="Research.",
            only_these_tools=("readonly",),
            mcp_token="tok_readonly",
        )
        with pytest.raises(RuntimeError, match="MCP token but no mcp_url"):
            seed_codex_subagents(tmp_path, [spec])


class TestMcpConfigTradingUrl:
    def test_returns_url(self) -> None:
        cfg = McpConfig.for_trading("http://localhost:9999/mcp", "tok")
        assert cfg.trading_url == "http://localhost:9999/mcp"

    def test_returns_empty_when_absent(self) -> None:
        assert McpConfig.empty().trading_url == ""
