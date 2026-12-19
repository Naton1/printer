"""Tests for MCP tool inclusion/exclusion regex filtering."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import pytest
from fastmcp.server.auth import AuthContext
from fastmcp.tools import Tool
from mcp.types import ToolAnnotations

from printer.config import RiskLimits
from printer.mcp.auth import (
    MARKET_READ,
    TRADE,
    ToolSpec,
    compile_patterns,
    filter_by_name,
    is_tool_enabled,
    matches_any,
    tool_filter_auth,
)
from printer.mcp.run_context import (
    AgentRunContext,
    RunContextRegistry,
    StrategyToolFilters,
    ToolMeta,
)
from printer.support.types import AgentHarnessType, AgentRole
from printer.tracking.store import TrackingStore
from tests.helpers import make_populated_registry, make_settings, make_strategy

# Synthetic catalog covering every (tool, tags) pair these tests exercise. The
# tag-aware tests rely on these mappings for the precomputed allowlist to land
# on the expected names. RunContextRegistry.register walks this catalog.
_DEFAULT_TEST_CATALOG: dict[str, ToolMeta] = {
    "get_account": ToolMeta(tags=frozenset(), read_only_hint=True),
    "send_feedback": ToolMeta(tags=frozenset(), read_only_hint=False),
    "cancel_order": ToolMeta(tags=frozenset(), read_only_hint=False),
    "mystery_tool": ToolMeta(tags=frozenset(), read_only_hint=False),
    "never_allowed": ToolMeta(tags=frozenset(), read_only_hint=False),
    "get_crypto_quote": ToolMeta(tags=frozenset({"crypto"}), read_only_hint=True),
    "place_stock_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False),
    "place_prediction_order": ToolMeta(tags=frozenset({"prediction"}), read_only_hint=False),
    "save_note": ToolMeta(tags=frozenset({"core"}), read_only_hint=False),
    "fetch_webpage": ToolMeta(tags=frozenset({"research"}), read_only_hint=True),
    "search_reddit": ToolMeta(tags=frozenset({"research"}), read_only_hint=True),
    "get_stock_quote": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=True),
    "get_economic_calendar": ToolMeta(
        tags=frozenset({"stocks", "fundamentals"}), read_only_hint=True
    ),
    "get_cycle_events": ToolMeta(tags=frozenset({"dreamer"}), read_only_hint=True),
    "get_cycle_prompt": ToolMeta(tags=frozenset({"dreamer"}), read_only_hint=True),
    "get_cycle_tool_calls": ToolMeta(tags=frozenset({"dreamer"}), read_only_hint=True),
}


def _make_ctx(tool_name: str) -> AuthContext:
    """Build an AuthContext with a fake component carrying *tool_name*."""
    component = SimpleNamespace(name=tool_name, tags=set())
    return AuthContext(token=None, component=component)  # type: ignore[arg-type]


def _make_session(**overrides: object) -> AgentRunContext:
    defaults: dict[str, object] = {
        "cycle_id": "c1",
        "session_id": "s1",
        "strategy_name": "test",
        "read_only": False,
        "risk_overrides": {},
        "unrestricted": False,
        "capital_allocation": None,
        "harness": AgentHarnessType.CLAUDE_AGENT_SDK,
        "model": "opus",
        "effort": "max",
        "strategy_tools": StrategyToolFilters(),
    }
    defaults.update(overrides)
    return AgentRunContext(**defaults)  # type: ignore[arg-type]


# ── is_tool_enabled (low-level pattern matcher) ─────────────────────────────


def _enabled(
    name: str,
    *,
    add_enabled: tuple[re.Pattern[str], ...] = (),
    add_disabled: tuple[re.Pattern[str], ...] = (),
    only_these: tuple[re.Pattern[str], ...] = (),
    tags: frozenset[str] = frozenset(),
) -> bool:
    """Shorthand for is_tool_enabled with the triplet keyword args."""
    return is_tool_enabled(
        name,
        additional_enabled=add_enabled,
        additional_disabled=add_disabled,
        only_these=only_these,
        tags=tags,
    )


@pytest.fixture
async def registry(tracking_store: TrackingStore) -> RunContextRegistry:
    """A real registry with the full tool catalog populated."""
    return await make_populated_registry(settings=make_settings(), store=tracking_store)


class TestIsToolEnabled:
    """Unit tests for the low-level pattern matcher."""

    def test_no_filters(self) -> None:
        assert _enabled("get_account") is True

    def test_exact_disabled(self) -> None:
        d = compile_patterns(["send_feedback"])
        assert _enabled("send_feedback", add_disabled=d) is False
        assert _enabled("get_account", add_disabled=d) is True

    def test_regex_disabled(self) -> None:
        d = compile_patterns(["get_crypto_.*"])
        assert _enabled("get_crypto_quote", add_disabled=d) is False
        assert _enabled("get_stock_quote", add_disabled=d) is True

    def test_only_these_exact(self) -> None:
        o = compile_patterns(["get_account"])
        assert _enabled("get_account", only_these=o) is True
        assert _enabled("send_feedback", only_these=o) is False

    def test_only_these_regex(self) -> None:
        o = compile_patterns(["get_.*"])
        assert _enabled("get_account", only_these=o) is True
        assert _enabled("place_stock_order", only_these=o) is False

    def test_additional_enabled_expands_only_these(self) -> None:
        """additional_enabled contributes to the only_these universe (union)."""
        o = compile_patterns(["get_.*"])
        e = compile_patterns(["place_stock_order"])
        assert _enabled("get_account", only_these=o, add_enabled=e) is True
        assert _enabled("place_stock_order", only_these=o, add_enabled=e) is True
        assert _enabled("cancel_order", only_these=o, add_enabled=e) is False

    def test_additional_disabled_wins_over_only_these(self) -> None:
        o = compile_patterns(["get_.*"])
        d = compile_patterns(["get_crypto_.*"])
        assert _enabled("get_stock_quote", only_these=o, add_disabled=d) is True
        assert _enabled("get_crypto_quote", only_these=o, add_disabled=d) is False
        assert _enabled("place_stock_order", only_these=o, add_disabled=d) is False

    def test_additional_enabled_alone_does_not_restrict(self) -> None:
        """Without only_these, additional_enabled doesn't gate anything."""
        e = compile_patterns(["send_feedback"])
        assert _enabled("send_feedback", add_enabled=e) is True
        assert _enabled("anything_else", add_enabled=e) is True

    def test_fullmatch_not_partial(self) -> None:
        d = compile_patterns(["get"])
        assert _enabled("get_account", add_disabled=d) is True
        assert _enabled("get", add_disabled=d) is False

    def test_empty_triplet_is_noop(self) -> None:
        assert _enabled("anything") is True


# ── matches_any ─────────────────────────────────────────────────────────────


class TestMatchesAny:
    def test_exact(self) -> None:
        assert matches_any("send_feedback", compile_patterns(["send_feedback"])) is True

    def test_regex(self) -> None:
        assert matches_any("debug_dump", compile_patterns(["debug_.*"])) is True
        assert matches_any("get_account", compile_patterns(["debug_.*"])) is False

    def test_empty_patterns(self) -> None:
        assert matches_any("anything", ()) is False

    def test_matches_tag(self) -> None:
        assert matches_any("get_stock_quote", compile_patterns(["stocks"]), frozenset({"stocks"}))

    def test_no_tag_match_without_tags(self) -> None:
        assert matches_any("get_stock_quote", compile_patterns(["stocks"])) is False

    def test_tag_match_when_name_does_not_match(self) -> None:
        assert matches_any("fetch_webpage", compile_patterns(["research"]), frozenset({"research"}))

    def test_name_match_still_works_with_tags(self) -> None:
        assert matches_any("fetch_webpage", compile_patterns(["fetch_.*"]), frozenset({"research"}))


# ── is_tool_enabled with tags ──────────────────────────────────────────────


class TestIsToolEnabledWithTags:
    """Tag-based matching through is_tool_enabled."""

    def test_only_these_by_tag(self) -> None:
        o = compile_patterns(["stocks"])
        assert _enabled("get_stock_quote", only_these=o, tags=frozenset({"stocks"}))

    def test_disabled_by_tag(self) -> None:
        d = compile_patterns(["research"])
        assert _enabled("fetch_webpage", add_disabled=d, tags=frozenset({"research"})) is False

    def test_tag_blocklist_wins_over_tag_only_these(self) -> None:
        o = compile_patterns(["stocks", "research"])
        d = compile_patterns(["research"])
        assert (
            _enabled("fetch_webpage", only_these=o, add_disabled=d, tags=frozenset({"research"}))
            is False
        )
        assert (
            _enabled("get_stock_quote", only_these=o, add_disabled=d, tags=frozenset({"stocks"}))
            is True
        )

    def test_mixed_name_and_tag_only_these(self) -> None:
        """only_these can mix name patterns and tag patterns."""
        o = compile_patterns(["stocks", "get_economic_calendar"])
        # Tag match
        assert _enabled("get_stock_quote", only_these=o, tags=frozenset({"stocks"})) is True
        # Name match
        assert (
            _enabled("get_economic_calendar", only_these=o, tags=frozenset({"fundamentals"}))
            is True
        )
        # Neither name nor tag matches
        assert _enabled("fetch_webpage", only_these=o, tags=frozenset({"research"})) is False


# ── tool_filter_auth (integration) ──────────────────────────────────────────


class TestToolFilterAuthNoSession:
    """tool_filter_auth with no HTTP context (catalog building path).

    Without HTTP context, the check is permissive — only env hard blocks apply.
    This path is used when McpHost calls list_tools() to build the tool catalog.
    """

    def test_no_filters(self) -> None:
        settings = make_settings()
        check = tool_filter_auth(settings, RunContextRegistry())
        assert check(_make_ctx("get_account")) is True

    def test_env_hard_block(self) -> None:
        settings = make_settings(disabled_tools=["send_feedback"])
        check = tool_filter_auth(settings, RunContextRegistry())
        assert check(_make_ctx("send_feedback")) is False
        assert check(_make_ctx("get_account")) is True

    def test_soft_block_permissive_without_http_context(self) -> None:
        """Soft-blocked tools pass without HTTP context (catalog sees all tools)."""
        settings = make_settings(default_disabled_tools=["send_feedback"])
        check = tool_filter_auth(settings, RunContextRegistry())
        assert check(_make_ctx("send_feedback")) is True
        assert check(_make_ctx("get_account")) is True


class TestToolFilterAuthAnonymousHttp:
    """HTTP requests without a bearer token fail closed for every tool.

    Every legitimate caller mints a token (harness env, dashboard tool
    test/call, test-session, Inspector); an open branch would let the
    sandboxed agent's shell escape its token's scoping via bare curl.
    """

    def _call_anonymous(
        self, check: object, tool_name: str, headers: dict[str, str] | None = None
    ) -> bool:
        fake_request = SimpleNamespace(headers=headers or {}, state=SimpleNamespace())
        with patch("printer.mcp.auth.get_http_request", return_value=fake_request):
            return check(_make_ctx(tool_name))  # type: ignore[operator]

    def test_no_authorization_header_blocks_everything(self) -> None:
        check = tool_filter_auth(make_settings(), RunContextRegistry())
        for tool in ("query_database", "fetch_webpage", "get_current_time", "get_account"):
            assert self._call_anonymous(check, tool) is False

    def test_non_bearer_authorization_blocked(self) -> None:
        check = tool_filter_auth(make_settings(), RunContextRegistry())
        headers = {"authorization": "Basic dXNlcjpwdw=="}
        assert self._call_anonymous(check, "get_account", headers) is False

    def test_unknown_bearer_blocked(self) -> None:
        check = tool_filter_auth(make_settings(), RunContextRegistry())
        headers = {"authorization": "Bearer not-a-registered-token"}
        assert self._call_anonymous(check, "get_account", headers) is False


class _AuthCheckBase:
    """Shared ``_setup`` helper for session-based tool_filter_auth tests."""

    def _setup(
        self,
        *,
        env_disabled: list[str] | None = None,
        env_default_disabled: list[str] | None = None,
        additional_enabled: tuple[str, ...] = (),
        additional_disabled: tuple[str, ...] = (),
        only_these: tuple[str, ...] = (),
    ) -> tuple[object, str]:
        kwargs: dict[str, object] = {}
        if env_disabled is not None:
            kwargs["disabled_tools"] = env_disabled
        if env_default_disabled is not None:
            kwargs["default_disabled_tools"] = env_default_disabled
        settings = make_settings(**kwargs)
        registry = RunContextRegistry()
        registry.set_tool_catalog(dict(_DEFAULT_TEST_CATALOG))
        session = _make_session(
            additional_enabled_tools=additional_enabled,
            additional_disabled_tools=additional_disabled,
            only_these_tools=only_these,
        )
        token = registry.register(session, settings)
        check = tool_filter_auth(settings, registry)
        return check, token


class TestToolFilterAuthWithSession(_AuthCheckBase):
    """tool_filter_auth with a mocked HTTP request and registered session."""

    def _call(self, check: object, token: str, tool_name: str) -> bool:
        """Invoke check with mocked HTTP request carrying bearer token."""
        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"},
            state=SimpleNamespace(),
        )
        with patch("printer.mcp.auth.get_http_request", return_value=fake_request):
            return check(_make_ctx(tool_name))  # type: ignore[operator]

    def test_env_hard_block_overrides_strategy(self) -> None:
        check, token = self._setup(
            env_disabled=["send_feedback"],
            additional_enabled=("send_feedback",),
        )
        assert self._call(check, token, "send_feedback") is False

    def test_env_hard_block_overrides_only_these(self) -> None:
        check, token = self._setup(
            env_disabled=["send_feedback"],
            only_these=("send_feedback",),
        )
        assert self._call(check, token, "send_feedback") is False

    def test_soft_block_without_strategy_optin(self) -> None:
        check, token = self._setup(env_default_disabled=["send_feedback"])
        assert self._call(check, token, "send_feedback") is False
        assert self._call(check, token, "get_account") is True

    def test_strategy_opts_into_soft_blocked_tool_via_additional(self) -> None:
        check, token = self._setup(
            env_default_disabled=["send_feedback"],
            additional_enabled=("send_feedback",),
        )
        assert self._call(check, token, "send_feedback") is True

    def test_strategy_opts_into_soft_blocked_tool_via_only_these(self) -> None:
        check, token = self._setup(
            env_default_disabled=["send_feedback"],
            only_these=("send_feedback",),
        )
        assert self._call(check, token, "send_feedback") is True

    def test_only_these_acts_as_exclusive_allowlist(self) -> None:
        check, token = self._setup(
            only_these=("get_.*", "place_stock_order"),
        )
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "place_stock_order") is True
        assert self._call(check, token, "cancel_order") is False

    def test_additional_enabled_alone_does_not_restrict(self) -> None:
        """Without only_these, additional_enabled does not scope down."""
        check, token = self._setup(additional_enabled=("get_.*",))
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "cancel_order") is True

    def test_only_these_union_with_additional_enabled(self) -> None:
        """When both are set, the universe is the union."""
        check, token = self._setup(
            only_these=("get_.*",),
            additional_enabled=("place_stock_order",),
        )
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "place_stock_order") is True
        assert self._call(check, token, "cancel_order") is False

    def test_additional_disabled_blocks(self) -> None:
        check, token = self._setup(additional_disabled=("get_crypto_.*",))
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "get_crypto_quote") is False

    def test_additional_disabled_wins_over_only_these(self) -> None:
        check, token = self._setup(
            only_these=("get_.*",),
            additional_disabled=("get_crypto_.*",),
        )
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "get_crypto_quote") is False

    def test_full_layering(self) -> None:
        """All tiers active: hard block, soft block, only_these, additional_disabled."""
        check, token = self._setup(
            env_disabled=["never_allowed"],
            env_default_disabled=["send_feedback"],
            only_these=("send_feedback", "get_.*", "place_stock_order"),
            additional_disabled=("get_crypto_.*",),
        )
        # Hard blocked
        assert self._call(check, token, "never_allowed") is False
        # Soft blocked but strategy opted in via only_these
        assert self._call(check, token, "send_feedback") is True
        # In only_these
        assert self._call(check, token, "get_account") is True
        assert self._call(check, token, "place_stock_order") is True
        # Not in only_these
        assert self._call(check, token, "cancel_order") is False
        # In only_these but additional_disabled
        assert self._call(check, token, "get_crypto_quote") is False


# ── Tag-based tool_filter_auth (integration) ─────────────────────────────────


class TestToolFilterAuthTags(_AuthCheckBase):
    """tool_filter_auth with tag-based matching through all 4 tiers."""

    def _call(
        self, check: object, token: str, tool_name: str, tags: set[str] | None = None
    ) -> bool:
        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"},
            state=SimpleNamespace(),
        )
        ctx = _make_tagged_ctx(tool_name, tags or set())
        with patch("printer.mcp.auth.get_http_request", return_value=fake_request):
            return check(ctx)  # type: ignore[operator]

    def test_disable_by_tag(self) -> None:
        """additional_disabled_tools pattern matching a tag blocks all tools with that tag."""
        check, token = self._setup(additional_disabled=("research",))
        assert self._call(check, token, "fetch_webpage", {"research"}) is False
        assert self._call(check, token, "search_reddit", {"research"}) is False
        assert self._call(check, token, "get_stock_quote", {"stocks"}) is True

    def test_only_these_by_tag(self) -> None:
        """only_these_tools with tag patterns acts as an allowlist."""
        check, token = self._setup(only_these=("stocks", "core"))
        assert self._call(check, token, "get_stock_quote", {"stocks"}) is True
        assert self._call(check, token, "save_note", {"core"}) is True
        assert self._call(check, token, "fetch_webpage", {"research"}) is False

    def test_mixed_name_and_tag_only_these(self) -> None:
        """only_these can combine tag patterns with name patterns."""
        check, token = self._setup(
            only_these=("stocks", "get_economic_calendar"),
        )
        # Tag match
        assert self._call(check, token, "get_stock_quote", {"stocks"}) is True
        # Name match
        assert self._call(check, token, "get_economic_calendar", {"fundamentals"}) is True
        # Neither
        assert self._call(check, token, "fetch_webpage", {"research"}) is False

    def test_env_hard_block_by_tag(self) -> None:
        """Env hard blocklist by tag overrides strategy opt-in."""
        check, token = self._setup(
            env_disabled=["research"],
            additional_enabled=("research",),
        )
        assert self._call(check, token, "fetch_webpage", {"research"}) is False

    def test_env_soft_block_by_tag(self) -> None:
        """Env soft blocklist by tag blocks unless strategy opts in."""
        check, token = self._setup(env_default_disabled=["research"])
        assert self._call(check, token, "fetch_webpage", {"research"}) is False
        assert self._call(check, token, "get_stock_quote", {"stocks"}) is True

    def test_strategy_opts_into_soft_blocked_tag_via_additional(self) -> None:
        """additional_enabled_tools can opt into a soft-blocked tag."""
        check, token = self._setup(
            env_default_disabled=["research"],
            additional_enabled=("research",),
        )
        assert self._call(check, token, "fetch_webpage", {"research"}) is True

    def test_strategy_opts_into_soft_blocked_tag_via_only_these(self) -> None:
        """only_these_tools can opt into a soft-blocked tag."""
        check, token = self._setup(
            env_default_disabled=["research"],
            only_these=("research",),
        )
        assert self._call(check, token, "fetch_webpage", {"research"}) is True

    def test_env_hard_block_by_tag_no_session(self) -> None:
        """Env hard block by tag works without a session (dashboard path)."""
        settings = make_settings(disabled_tools=["research"])
        check = tool_filter_auth(settings, RunContextRegistry())
        assert check(_make_tagged_ctx("fetch_webpage", {"research"})) is False
        assert check(_make_tagged_ctx("get_stock_quote", {"stocks"})) is True

    def test_env_soft_block_by_tag_no_http_context(self) -> None:
        """Without HTTP context, soft blocks are permissive (catalog building)."""
        settings = make_settings(default_disabled_tools=["research"])
        check = tool_filter_auth(settings, RunContextRegistry())
        assert check(_make_tagged_ctx("fetch_webpage", {"research"})) is True
        assert check(_make_tagged_ctx("get_stock_quote", {"stocks"})) is True

    def test_full_layering_with_tags(self) -> None:
        """All 4 tiers with tag-based matching."""
        check, token = self._setup(
            env_disabled=["prediction"],
            env_default_disabled=["research"],
            only_these=("stocks", "core", "research"),
            additional_disabled=("fundamentals",),
        )
        # Hard blocked by tag
        assert self._call(check, token, "place_prediction_order", {"prediction"}) is False
        # Soft blocked but opted in by tag
        assert self._call(check, token, "fetch_webpage", {"research"}) is True
        # In only_these (by tag)
        assert self._call(check, token, "get_stock_quote", {"stocks"}) is True
        assert self._call(check, token, "save_note", {"core"}) is True
        # Not in only_these
        assert self._call(check, token, "get_crypto_quote", {"crypto"}) is False
        # In only_these but additional_disabled by tag
        assert (
            self._call(check, token, "get_economic_calendar", {"stocks", "fundamentals"}) is False
        )


# ── Readonly filtering ───────────────────────────────────────────────────────


def _make_tool_ctx(tool_name: str, annotations: ToolAnnotations | None = None) -> AuthContext:
    """Build an AuthContext with a real Tool component (has annotations)."""
    component = Tool(name=tool_name, description="test", parameters={}, annotations=annotations)
    return AuthContext(token=None, component=component)


class TestToolFilterReadonly:
    """tool_filter_auth hides non-readonly tools when session.read_only=True."""

    def _setup(self, *, read_only: bool = True) -> tuple[object, str]:
        settings = make_settings()
        registry = RunContextRegistry()
        registry.set_tool_catalog(dict(_DEFAULT_TEST_CATALOG))
        session = _make_session(read_only=read_only)
        token = registry.register(session, settings)
        check = tool_filter_auth(settings, registry)
        return check, token

    def _call(
        self,
        check: object,
        token: str,
        tool_name: str,
        annotations: ToolAnnotations | None = None,
    ) -> bool:
        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"},
            state=SimpleNamespace(),
        )
        with patch("printer.mcp.auth.get_http_request", return_value=fake_request):
            return check(_make_tool_ctx(tool_name, annotations))  # type: ignore[operator]

    def test_readonly_hides_write_tools(self) -> None:
        check, token = self._setup(read_only=True)
        assert self._call(check, token, "place_stock_order", TRADE) is False

    def test_readonly_shows_read_tools(self) -> None:
        check, token = self._setup(read_only=True)
        assert self._call(check, token, "get_stock_quote", MARKET_READ) is True

    def test_readonly_hides_tools_without_annotations(self) -> None:
        check, token = self._setup(read_only=True)
        assert self._call(check, token, "mystery_tool", None) is False

    def test_non_readonly_shows_all_tools(self) -> None:
        check, token = self._setup(read_only=False)
        assert self._call(check, token, "place_stock_order", TRADE) is True
        assert self._call(check, token, "get_stock_quote", MARKET_READ) is True


# ── filter_by_name (standalone name filter) ─────────────────────────────────


class TestFilterByName:
    """Tests for filter_by_name — same 4-tier logic as tool_filter_auth."""

    _NAMES: ClassVar[list[str]] = ["researcher", "analyst", "data_cleaner", "crypto_watcher"]

    def test_no_filters(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=[],
            only_these=[],
        )
        assert result == self._NAMES

    def test_hard_block(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=["researcher"],
            additional_enabled=[],
            additional_disabled=[],
            only_these=[],
        )
        assert "researcher" not in result
        assert "analyst" in result

    def test_hard_block_overrides_strategy_optin(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=["researcher"],
            additional_enabled=["researcher"],
            additional_disabled=[],
            only_these=[],
        )
        assert "researcher" not in result

    def test_soft_block_without_optin(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=["researcher"],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=[],
            only_these=[],
        )
        assert "researcher" not in result
        assert "analyst" in result

    def test_soft_block_with_additional_enabled_optin(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=["researcher"],
            env_disabled=[],
            additional_enabled=["researcher"],
            additional_disabled=[],
            only_these=[],
        )
        assert "researcher" in result

    def test_soft_block_with_only_these_optin(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=["researcher"],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=[],
            only_these=["researcher"],
        )
        assert "researcher" in result

    def test_only_these_scopes_down(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=[],
            only_these=["researcher", "analyst"],
        )
        assert result == ["researcher", "analyst"]

    def test_only_these_union_with_additional_enabled(self) -> None:
        """Both set: the universe is the union of both lists."""
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=["analyst"],
            additional_disabled=[],
            only_these=["researcher"],
        )
        assert set(result) == {"researcher", "analyst"}

    def test_additional_enabled_alone_does_not_restrict(self) -> None:
        """Without only_these, additional_enabled is purely additive (no scope-down)."""
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=["researcher"],
            additional_disabled=[],
            only_these=[],
        )
        assert result == self._NAMES

    def test_additional_disabled(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=["crypto_.*"],
            only_these=[],
        )
        assert "crypto_watcher" not in result
        assert "researcher" in result

    def test_regex_patterns(self) -> None:
        result = filter_by_name(
            self._NAMES,
            env_default_disabled=[],
            env_disabled=[".*_watcher"],
            additional_enabled=[],
            additional_disabled=[],
            only_these=[],
        )
        assert "crypto_watcher" not in result
        assert "researcher" in result

    def test_full_layering(self) -> None:
        """All tiers: hard block, soft block with opt-in, only_these, additional_disabled."""
        result = filter_by_name(
            ["always_blocked", "soft_blocked", "researcher", "analyst", "banned_by_strategy"],
            env_default_disabled=["soft_blocked"],
            env_disabled=["always_blocked"],
            additional_enabled=["soft_blocked"],
            additional_disabled=["banned_by_strategy"],
            only_these=["researcher", "analyst", "banned_by_strategy", "soft_blocked"],
        )
        assert "always_blocked" not in result  # hard blocked
        assert "soft_blocked" in result  # soft blocked but opted in
        assert "researcher" in result  # in only_these
        assert "analyst" in result  # in only_these
        assert "banned_by_strategy" not in result  # additional_disabled wins

    def test_empty_names(self) -> None:
        result = filter_by_name(
            [],
            env_default_disabled=[],
            env_disabled=[],
            additional_enabled=[],
            additional_disabled=[],
            only_these=[],
        )
        assert result == []


# ── Role-based tool filtering ───────────────────────────────────────────────


def _make_tagged_ctx(tool_name: str, tags: set[str]) -> AuthContext:
    """Build an AuthContext with tags on the component."""
    component = SimpleNamespace(name=tool_name, tags=tags)
    return AuthContext(token=None, component=component)  # type: ignore[arg-type]


class TestToolFilterRoleTags:
    """tool_filter_auth hides role-tagged tools from sessions without that role."""

    def _setup(self, *, role: AgentRole) -> tuple[object, str]:
        settings = make_settings()
        registry = RunContextRegistry()
        registry.set_tool_catalog(dict(_DEFAULT_TEST_CATALOG))
        session = _make_session(role=role)
        token = registry.register(session, settings)
        check = tool_filter_auth(settings, registry)
        return check, token

    def _call(
        self, check: object, token: str, tool_name: str, tags: set[str] | None = None
    ) -> bool:
        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"},
            state=SimpleNamespace(),
        )
        ctx = _make_tagged_ctx(tool_name, tags or set())
        with patch("printer.mcp.auth.get_http_request", return_value=fake_request):
            return check(ctx)  # type: ignore[operator]

    def test_dreamer_tagged_hidden_from_agent(self) -> None:
        check, token = self._setup(role=AgentRole.AGENT)
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is False

    def test_dreamer_tagged_visible_to_dreamer(self) -> None:
        check, token = self._setup(role=AgentRole.DREAMER)
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is True

    def test_untagged_tool_visible_to_all_roles(self) -> None:
        check, token = self._setup(role=AgentRole.AGENT)
        assert self._call(check, token, "get_account", set()) is True

    def test_dreamer_tagged_hidden_from_unrelated_role(self) -> None:
        # role is a required AgentRunContext field — the closest thing to "no
        # role" is a role unrelated to the tag.
        check, token = self._setup(role=AgentRole.ADVISOR)
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is False

    def test_only_these_overrides_role_tag(self) -> None:
        """Explicit only_these_tools grants access to role-tagged tools."""
        settings = make_settings()
        registry = RunContextRegistry()
        registry.set_tool_catalog(dict(_DEFAULT_TEST_CATALOG))
        session = _make_session(
            role=AgentRole.AGENT,
            only_these_tools=("get_cycle_events", "get_cycle_tool_calls"),
        )
        token = registry.register(session, settings)
        check = tool_filter_auth(settings, registry)
        # Dreamer-tagged tools visible because explicitly in only_these_tools
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is True
        assert self._call(check, token, "get_cycle_tool_calls", {"dreamer"}) is True
        # Dreamer-tagged tool NOT in only_these_tools stays hidden
        assert self._call(check, token, "get_cycle_prompt", {"dreamer"}) is False

    def test_additional_enabled_overrides_role_tag(self) -> None:
        """additional_enabled_tools also grants access to role-tagged tools."""
        settings = make_settings()
        registry = RunContextRegistry()
        registry.set_tool_catalog(dict(_DEFAULT_TEST_CATALOG))
        session = _make_session(
            role=AgentRole.AGENT,
            additional_enabled_tools=("get_cycle_events",),
        )
        token = registry.register(session, settings)
        check = tool_filter_auth(settings, registry)
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is True
        assert self._call(check, token, "get_cycle_prompt", {"dreamer"}) is False

    def test_role_override_requires_explicit_match(self) -> None:
        """Empty strategy lists do not override role tag hiding."""
        check, token = self._setup(role=AgentRole.AGENT)
        assert self._call(check, token, "get_cycle_events", {"dreamer"}) is False


class TestDreamerToolsReadOnly:
    """DREAMER_TOOLS must never include write operations."""

    _FORBIDDEN: ClassVar[set[str]] = {
        "place_order",
        "cancel_order",
        "replace_order",
        "save_note",
        "delete_note",
    }

    def test_no_trading_tools(self) -> None:
        from printer.mcp.tools.common import DREAMER_TOOLS

        violations = self._FORBIDDEN & set(DREAMER_TOOLS)
        assert not violations, f"DREAMER_TOOLS contains forbidden write tools: {violations}"

    def test_is_non_empty(self) -> None:
        from printer.mcp.tools.common import DREAMER_TOOLS

        assert len(DREAMER_TOOLS) > 0, "DREAMER_TOOLS should not be empty"


class TestIntrospectionTools:
    """INTROSPECTION_TOOLS is explicitly defined and read-only."""

    def test_is_non_empty(self) -> None:
        from printer.mcp.tools.common import INTROSPECTION_TOOLS

        assert len(INTROSPECTION_TOOLS) > 0

    def test_has_key_tools(self) -> None:
        from printer.mcp.tools.common import INTROSPECTION_TOOLS

        tools = set(INTROSPECTION_TOOLS)
        assert "get_cycle_events" in tools
        assert "get_cycle_tool_calls" in tools
        assert "get_round_trip_analysis" in tools
        assert "get_session_metrics" in tools
        assert "get_previous_reviews" in tools

    def test_no_write_tools(self) -> None:
        from printer.mcp.tools.common import INTROSPECTION_TOOLS

        forbidden = {"place_order", "cancel_order", "replace_order", "save_note", "delete_note"}
        violations = forbidden & set(INTROSPECTION_TOOLS)
        assert not violations, f"INTROSPECTION_TOOLS contains write tools: {violations}"


class TestComputeToolTags:
    """``compute_tool_tags`` builds the FastMCP tag set per ToolSpec at
    registration time. The synthetic ``readonly`` tag is the load-bearing one:
    it powers broad subagent allowlists (e.g. ``only_these_tools=("readonly",)``).
    Role-scoped tools must opt out so they don't bleed across roles.
    """

    @staticmethod
    def _spec(
        *,
        role: AgentRole | None = None,
        tags: frozenset[str] = frozenset(),
        annotations: ToolAnnotations | None = None,
    ) -> ToolSpec:
        from printer.mcp.auth import LOCAL_READ

        return ToolSpec(
            annotations=annotations or LOCAL_READ,
            role=role,
            tags=tags,
        )

    def test_role_field_excludes_readonly(self) -> None:
        """A spec with ``role=`` is role-restricted — no synthetic readonly tag."""
        from printer.mcp.server import compute_tool_tags

        spec = self._spec(role=AgentRole.DREAMER)
        tags = compute_tool_tags(spec)
        assert "dreamer" in tags
        assert "readonly" not in tags

    def test_string_role_tag_excludes_readonly(self) -> None:
        """A spec with ``tags="dreamer"`` (string-role) and no ``role=`` is also
        role-restricted — must NOT get the synthetic readonly tag (would leak
        the tool into broad ``only_these_tools=("readonly",)`` allowlists)."""
        from printer.mcp.server import compute_tool_tags

        spec = self._spec(tags=frozenset({"dreamer"}))
        tags = compute_tool_tags(spec)
        assert "dreamer" in tags
        assert "readonly" not in tags, (
            "string-role tag must trigger role-restriction parity with role= field"
        )

    def test_plain_readonly_tool_gets_readonly_tag(self) -> None:
        """Baseline: a read-only tool with no role at all gets ``readonly``."""
        from printer.mcp.server import compute_tool_tags

        spec = self._spec()
        tags = compute_tool_tags(spec)
        assert "readonly" in tags

    def test_non_readonly_tool_skips_readonly_tag(self) -> None:
        """Write tools never get the synthetic readonly tag."""
        from printer.mcp.server import compute_tool_tags

        spec = self._spec(annotations=TRADE)
        tags = compute_tool_tags(spec)
        assert "readonly" not in tags

    def test_single_market_emits_one_market_tag(self) -> None:
        """Back-compat: a single MarketType emits exactly that market tag."""
        from printer.mcp.auth import LOCAL_READ
        from printer.mcp.server import compute_tool_tags
        from printer.support.types import MarketType

        tags = compute_tool_tags(ToolSpec(annotations=LOCAL_READ, market=MarketType.STOCKS))
        assert "stocks" in tags
        assert "crypto" not in tags
        assert "prediction" not in tags

    def test_market_set_emits_a_tag_per_market(self) -> None:
        """A frozenset of markets emits one tag per member (multi-market gating)."""
        from printer.mcp.auth import LOCAL_READ
        from printer.mcp.server import compute_tool_tags
        from printer.support.types import MarketType

        tags = compute_tool_tags(
            ToolSpec(
                annotations=LOCAL_READ,
                market=frozenset({MarketType.CRYPTO, MarketType.PREDICTION}),
            )
        )
        assert "crypto" in tags
        assert "prediction" in tags
        assert "stocks" not in tags
        assert "options" not in tags


# ── compute_run_context_tools: per-run audit list parity with runtime auth ───────


class TestComputeSessionTools:
    """``compute_run_context_tools`` shares its filtering primitives
    (``run_context_can_see_tool`` and helpers) with the single FastMCP auth callback.
    These tests verify the audit-time resolver produces the expected list across
    representative session shapes used by the orchestrator and role agents.
    """

    async def test_main_agent_sees_market_scoped_subset(self, registry: RunContextRegistry) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        session = _make_session(market_types=frozenset({MarketType.STOCKS}))
        names = compute_run_context_tools(registry, session, make_settings())

        # Stocks-only session sees stocks tools, not crypto/prediction-only tools.
        joined = " ".join(names)
        assert "get_stock_quote" in names, "stocks session should see get_stock_quote"
        assert "place_stock_order" in names, "stocks session should see stocks trade tools"
        for forbidden in ("get_crypto_quote", "place_crypto_order", "get_markets"):
            assert forbidden not in names, f"stocks-only session leaked {forbidden}: {joined}"

    async def test_read_only_unrestricted_context_keeps_execution_builtins(
        self, registry: RunContextRegistry
    ) -> None:
        """read_only gates broker/state writes; sandboxed execution builtins
        follow the unrestricted axis — a read-only subagent of an unrestricted
        custom session keeps bash/write_file/edit_file (CLI harnesses give
        subagents native Bash outside MCP; the MCP twin matches)."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import AgentHarnessType, MarketType

        session = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            read_only=True,
            unrestricted=True,
            harness=AgentHarnessType.CUSTOM_OPENAI,
        )
        names = set(compute_run_context_tools(registry, session, make_settings()))
        for builtin in ("bash", "write_file", "edit_file"):
            assert builtin in names, f"read-only unrestricted context lost {builtin}"
        for write in ("place_stock_order", "save_note"):
            assert write not in names, f"read-only context leaked broker/state write {write}"

    async def test_read_only_restricted_context_has_no_execution_builtins(
        self, registry: RunContextRegistry
    ) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import AgentHarnessType, MarketType

        session = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            read_only=True,
            unrestricted=False,
            harness=AgentHarnessType.CUSTOM_OPENAI,
        )
        names = set(compute_run_context_tools(registry, session, make_settings()))
        for builtin in ("bash", "write_file", "edit_file"):
            assert builtin not in names, f"restricted context leaked {builtin}"

    async def test_general_purpose_subagent_isolation_end_to_end(
        self, registry: RunContextRegistry
    ) -> None:
        """The registered general-purpose spec: own bearer scoped to the
        parent's visible reads + execution builtins — no trade tools, no
        submit_output (report hijack closed), no role-gated tools the parent
        can't see."""
        from printer.agents.subagents.general_purpose import SPEC as GP_SPEC
        from printer.harnesses.models import CycleReport
        from printer.mcp.run_context import resolve_subagent_contexts
        from printer.support.types import AgentHarnessType, MarketType

        parent = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            read_only=False,
            unrestricted=True,
            harness=AgentHarnessType.CUSTOM_OPENAI,
            output_model=CycleReport,
        )
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=make_settings(), subagents=[GP_SPEC]
        )
        try:
            names = registry.allowed_tools(resolved[0].mcp_token)
            assert "get_stock_quote" in names  # parent's reads
            assert "bash" in names  # execution follows the unrestricted axis
            assert "place_stock_order" not in names  # no trades under its own identity
            assert "save_note" not in names  # no state writes
            assert "submit_output" not in names  # can't submit the parent's report
            assert "get_cycle_events" not in names  # role-gated tool the parent can't see
            ctx = registry.lookup(resolved[0].mcp_token)
            assert ctx is not None and ctx.subagent_name == "general-purpose"
        finally:
            for t in tokens:
                registry.deregister(t)

    @pytest.mark.parametrize(
        ("harness", "unrestricted", "parent_disabled", "expected_exec"),
        [
            (AgentHarnessType.CUSTOM_OPENAI, True, (), {"bash", "write_file", "edit_file"}),
            (AgentHarnessType.CUSTOM_OPENAI, False, (), set()),
            (AgentHarnessType.CUSTOM_OPENAI, True, ("bash",), {"write_file", "edit_file"}),
            (AgentHarnessType.CLAUDE_AGENT_SDK, True, (), set()),  # native Bash instead
        ],
    )
    async def test_allowlisted_subagent_execution_follows_parent(
        self,
        registry: RunContextRegistry,
        harness: AgentHarnessType,
        unrestricted: bool,
        parent_disabled: tuple[str, ...],
        expected_exec: set[str],
    ) -> None:
        """A ``("readonly",)`` specialist gets the execution builtins exactly
        when its parent sees them."""
        from printer.agents.subagents.stock_analyst import SPEC as STOCK_ANALYST_SPEC
        from printer.mcp.run_context import resolve_subagent_contexts
        from printer.support.types import MarketType

        parent = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            unrestricted=unrestricted,
            harness=harness,
            additional_disabled_tools=parent_disabled,
        )
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=make_settings(), subagents=[STOCK_ANALYST_SPEC]
        )
        try:
            names = registry.allowed_tools(resolved[0].mcp_token)
            assert "get_stock_quote" in names
            assert names & {"bash", "write_file", "edit_file"} == expected_exec
        finally:
            for t in tokens:
                registry.deregister(t)

    @pytest.mark.parametrize(
        ("enabled", "disabled", "expected"),
        [
            ((), (), {"fetch_webpage"}),  # env soft-block holds for the delegates too
            (
                ("get_truth_social_posts",),
                (),
                {"fetch_webpage", "get_truth_social_posts"},
            ),  # parent opted in
            ((), ("fetch_webpage",), set()),  # the parent's own disable binds them
        ],
    )
    async def test_delegates_honour_parent_strategy_blocks(
        self,
        registry: RunContextRegistry,
        enabled: tuple[str, ...],
        disabled: tuple[str, ...],
        expected: set[str],
    ) -> None:
        """A ``("readonly",)`` specialist and the challenger see a soft-blocked
        or parent-disabled tool exactly when the parent does; the challenger
        keeps its introspection grant, which the parent can't see."""
        from printer.agents.subagents.challenger import SPEC as CHALLENGER_SPEC
        from printer.agents.subagents.researcher import SPEC as RESEARCHER_SPEC
        from printer.mcp.auth import compute_run_context_tools
        from printer.mcp.run_context import StrategyToolFilters, resolve_subagent_contexts
        from printer.support.types import MarketType

        settings = make_settings()
        parent = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            additional_enabled_tools=enabled,
            additional_disabled_tools=disabled,
            strategy_tools=StrategyToolFilters(enabled=enabled, disabled=disabled),
        )
        probed = {"get_truth_social_posts", "fetch_webpage"}
        assert set(compute_run_context_tools(registry, parent, settings)) & probed == expected
        resolved, tokens = resolve_subagent_contexts(
            registry, parent, settings=settings, subagents=[RESEARCHER_SPEC, CHALLENGER_SPEC]
        )
        try:
            for spec in resolved:
                names = registry.allowed_tools(spec.mcp_token)
                assert names & probed == expected, spec.name
                assert "get_stock_quote" in names
            assert "get_cycle_events" in registry.allowed_tools(resolved[1].mcp_token)
        finally:
            for t in tokens:
                registry.deregister(t)

    @pytest.mark.parametrize("opted_in", [False, True])
    async def test_dream_delegates_follow_the_strategy_not_the_dreamers_allowlist(
        self, registry: RunContextRegistry, opted_in: bool
    ) -> None:
        """The dreamer's own allowlist is its role's, so its researcher takes the
        strategy's opt-ins and disables instead, and the dreamer stays as curated."""
        from printer.agents.subagents.researcher import SPEC as RESEARCHER_SPEC
        from printer.harnesses.noop import NoOpHarness
        from printer.mcp.auth import compute_run_context_tools
        from printer.mcp.run_context import build_sleep_agent_context, resolve_subagent_contexts
        from printer.mcp.tools.common import DREAMER_TOOLS

        settings = make_settings()
        strategy = make_strategy(
            additional_enabled_tools=["get_truth_social_posts"] if opted_in else [],
            additional_disabled_tools=["search_reddit"],
        )
        dreamer = build_sleep_agent_context(
            cycle_id="c1",
            session_id="s1",
            strategy=strategy,
            risk_overrides=RiskLimits(),
            harness_inst=NoOpHarness(),
            only_these_tools=DREAMER_TOOLS,
            delegate_share=0.5,
        )
        assert set(compute_run_context_tools(registry, dreamer, settings)) == set(DREAMER_TOOLS)
        resolved, tokens = resolve_subagent_contexts(
            registry, dreamer, settings=settings, subagents=[RESEARCHER_SPEC]
        )
        try:
            names = registry.allowed_tools(resolved[0].mcp_token)
            assert ("get_truth_social_posts" in names) is opted_in
            assert "search_reddit" not in names
            assert "get_stock_quote" in names
        finally:
            for t in tokens:
                registry.deregister(t)

    async def test_only_these_tools_restricts_universe(self, registry: RunContextRegistry) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        # only_these_tools acts as an exclusive allowlist
        session = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            only_these_tools=("get_stock_quote", "get_portfolio"),
        )
        names = set(compute_run_context_tools(registry, session, make_settings()))
        assert "get_stock_quote" in names
        assert "get_portfolio" in names
        assert "place_stock_order" not in names, (
            f"only_these_tools should hide everything outside the allowlist: {sorted(names)}"
        )

    async def test_additional_disabled_blocks_specific_tool(
        self, registry: RunContextRegistry
    ) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        baseline = _make_session(market_types=frozenset({MarketType.STOCKS}))
        baseline_names = set(compute_run_context_tools(registry, baseline, make_settings()))
        assert "get_stock_quote" in baseline_names

        session = _make_session(
            market_types=frozenset({MarketType.STOCKS}),
            additional_disabled_tools=("get_stock_quote",),
        )
        names = set(compute_run_context_tools(registry, session, make_settings()))
        assert "get_stock_quote" not in names, "additional_disabled_tools should hide the tool"

    async def test_hidden_for_role_excludes_role(self, registry: RunContextRegistry) -> None:
        """``hidden_for_role_<role>`` tag must remove a tool from that role's list."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        # get_running_memory is hidden_for_roles={AGENT, LIGHT_DREAMER}
        agent = _make_session(market_types=frozenset({MarketType.STOCKS}), role=AgentRole.AGENT)
        dreamer = _make_session(market_types=frozenset({MarketType.STOCKS}), role=AgentRole.DREAMER)
        agent_tools = set(compute_run_context_tools(registry, agent, make_settings()))
        dreamer_tools = set(compute_run_context_tools(registry, dreamer, make_settings()))
        assert "get_running_memory" not in agent_tools
        assert "get_running_memory" in dreamer_tools

    async def test_no_market_types_yields_market_less_subset(
        self, registry: RunContextRegistry
    ) -> None:
        """Pure-reasoning role sessions (advisor/optimizer) have ``market_types=frozenset()``
        — they must see common tools but no market-scoped trade tools."""
        from printer.mcp.auth import compute_run_context_tools

        session = _make_session(market_types=frozenset())
        names = set(compute_run_context_tools(registry, session, make_settings()))
        # No market tools at all
        for forbidden in (
            "place_stock_order",
            "place_crypto_order",
            "get_markets",
        ):
            assert forbidden not in names, f"empty market_types leaked {forbidden}: {sorted(names)}"

    async def test_advisor_market_tags_resolve_to_readonly_market_tools(
        self, registry: RunContextRegistry
    ) -> None:
        """The advisor grants read-only market data by listing the watched market
        tags in ``only_these_tools`` with ``read_only=True`` — resolving to read
        tools for those markets and never trade tools, so it can verify a price
        against the live feed instead of web search."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        session = _make_session(
            role=AgentRole.ADVISOR,
            read_only=True,
            market_types=frozenset({MarketType.STOCKS}),
            only_these_tools=("submit_output", "stocks"),
        )
        names = set(compute_run_context_tools(registry, session, make_settings()))
        assert "get_stock_quote" in names
        assert "get_stock_snapshot" in names
        assert "place_stock_order" not in names, (
            f"advisor is read-only — must not see trade tools: {sorted(names)}"
        )
        assert "get_crypto_quote" not in names, "stocks-only advisor should not see crypto tools"

    async def test_clockless_market_tool_gated_to_crypto_and_prediction(
        self, registry: RunContextRegistry
    ) -> None:
        """get_current_time is gated to markets without a clock tool of their own —
        hidden from stocks/options sessions, shown to crypto and prediction."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        settings = make_settings()
        stocks = _make_session(market_types=frozenset({MarketType.STOCKS}))
        crypto = _make_session(market_types=frozenset({MarketType.CRYPTO}))
        prediction = _make_session(market_types=frozenset({MarketType.PREDICTION}))

        assert "get_current_time" not in compute_run_context_tools(registry, stocks, settings)
        assert "get_current_time" in compute_run_context_tools(registry, crypto, settings)
        assert "get_current_time" in compute_run_context_tools(registry, prediction, settings)

    async def test_results_are_sorted(self, registry: RunContextRegistry) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        session = _make_session(market_types=frozenset({MarketType.STOCKS}))
        names = compute_run_context_tools(registry, session, make_settings())
        assert names == sorted(names), "compute_run_context_tools must return sorted names"

    @pytest.mark.parametrize("role", [AgentRole.AGENT, AgentRole.WATCHER, AgentRole.DREAMER])
    async def test_task_tools_follow_the_custom_harness(
        self, registry: RunContextRegistry, role: AgentRole
    ) -> None:
        """Only the custom harness hands back task ids, for its background
        subagents, so task_status and kill_task go to its contexts of every
        role and to no other harness's."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        for harness in AgentHarnessType:
            session = _make_session(
                market_types=frozenset({MarketType.STOCKS}), role=role, harness=harness
            )
            names = set(compute_run_context_tools(registry, session, make_settings()))
            assert ({"task_status", "kill_task"} <= names) is harness.is_custom, harness

    async def test_registry_set_matches_compute_run_context_tools(
        self, registry: RunContextRegistry
    ) -> None:
        """Structural identity: the set the registry stores at register() time
        is exactly what compute_run_context_tools returns. Forecloses drift between
        precomputation and audit."""
        from printer.mcp.auth import compute_run_context_tools
        from printer.support.types import MarketType

        settings = make_settings()
        session = _make_session(market_types=frozenset({MarketType.STOCKS}), role=AgentRole.AGENT)
        token = registry.register(session, settings)
        assert registry.allowed_tools(token) == frozenset(
            compute_run_context_tools(registry, session, settings)
        )

    async def test_runtime_callback_uses_registry_set(
        self, registry: RunContextRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Runtime: tool_filter_auth's bearer-token branch returns True iff name
        is in the precomputed set."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from fastmcp.server.auth import AuthContext

        from printer.mcp.auth import tool_filter_auth
        from printer.support.types import MarketType

        settings = make_settings()
        session = _make_session(market_types=frozenset({MarketType.STOCKS}), role=AgentRole.AGENT)
        token = registry.register(session, settings)
        allowed = registry.allowed_tools(token)
        assert len(allowed) > 0

        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"},
            state=SimpleNamespace(),
        )
        monkeypatch.setattr("printer.mcp.auth.get_http_request", lambda: fake_request)
        check = tool_filter_auth(settings, registry)

        for name, meta in registry.tool_catalog.items():
            component = SimpleNamespace(name=name, tags=meta.tags)
            ctx = AuthContext(token=MagicMock(), component=component)  # type: ignore[arg-type]
            expected = name in allowed
            assert check(ctx) is expected, (
                f"runtime callback disagreed with allowlist for {name}: "
                f"check={check(ctx)}, name_in_allowed={expected}"
            )


class TestExecutionTagInvariant:
    async def test_unrestricted_only_tag_is_execution_builtins_only(
        self, registry: RunContextRegistry
    ) -> None:
        """The read-only gate exempts unrestricted_only carriers, so the tag
        must never spread beyond the sandboxed agent builtins — a write-shaped
        tool gaining it would silently become callable by every read-only
        unrestricted context."""
        from printer.mcp.auth import UNRESTRICTED_ONLY_TAG
        from printer.mcp.tools.meta.agent_builtins import AGENT_BUILTIN_TOOLS

        builtin_names = {fn.__name__ for fn in AGENT_BUILTIN_TOOLS}
        carriers = {
            name
            for name, meta in registry.tool_catalog.items()
            if UNRESTRICTED_ONLY_TAG in meta.tags
        }
        assert carriers, "expected the execution builtins to carry the tag"
        assert carriers <= builtin_names, (
            f"tag leaked beyond agent builtins: {carriers - builtin_names}"
        )
