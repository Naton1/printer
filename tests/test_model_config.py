"""Model and effort resolution for custom endpoints: effort ``none``, which custom_openai
alone takes, and ``CUSTOM_OPENAI__MODEL``/``__EFFORT``, the default of every
custom_openai role."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from printer.config import Settings
from printer.core.strategy import Strategy
from printer.harnesses.base import create_harness
from printer.support.model_config import (
    DEFAULTS,
    RoleConfig,
    RoleDefaults,
    resolve_role,
    resolved_agent_effort,
    resolved_agent_model,
)
from printer.support.types import AgentHarnessType, AgentRole

CUSTOM = AgentHarnessType.CUSTOM_OPENAI
CODEX = AgentHarnessType.CODEX
CLAUDE = AgentHarnessType.CLAUDE_AGENT_SDK

# ── Effort none ──────────────────────────────────────────────────────────────


def test_custom_openai_takes_effort_none_from_every_setting() -> None:
    defaults = RoleDefaults(watcher=RoleConfig(effort="none"))
    assert resolve_role(AgentRole.WATCHER, CUSTOM, defaults=defaults)[2] == "none"
    roles = {"light": RoleConfig(harness=CUSTOM, model="qwen3:32b", effort="none")}
    assert resolve_role(AgentRole.LIGHT_DREAMER, CLAUDE, strategy_roles=roles)[2] == "none"
    assert resolved_agent_effort("none", CUSTOM, None) == "none"
    agent_default = RoleDefaults(agent=RoleConfig(effort="none"))
    assert resolved_agent_effort(None, CUSTOM, agent_default) == "none"
    strategy = Strategy(
        name="local", harness=CUSTOM, model="qwen3:32b", effort="none", strategy="Trade."
    )
    assert strategy.effort == "none"


def test_an_explicit_effort_none_on_another_harness_fails_at_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError, match=r"Effort 'none' \(strategy effort\).*codex"):
        Strategy(name="gpt", harness=CODEX, effort="none", strategy="Trade.")
    with pytest.raises(ValidationError, match="is for the custom_openai harness alone"):
        RoleConfig(harness=CODEX, effort="none")
    monkeypatch.setenv("MODELS__WATCHER__HARNESS", "claude_agent_sdk")
    monkeypatch.setenv("MODELS__WATCHER__EFFORT", "none")
    with pytest.raises(ValidationError, match="claude_agent_sdk needs another effort"):
        Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.mark.parametrize("harness", [CODEX, CLAUDE])
def test_an_inherited_effort_none_fails_when_its_harness_is_built(
    harness: AgentHarnessType,
) -> None:
    # A global none meant for GPT sessions, on a session of another harness.
    defaults = RoleDefaults(watcher=RoleConfig(effort="none"))
    _, model, effort = resolve_role(AgentRole.WATCHER, harness, defaults=defaults)
    with pytest.raises(ValueError, match=rf"\(model {model}\).*{harness.value} needs another"):
        create_harness(
            harness, model, effort, native_web_search=True, claude_api_key=None, openai_auth=None
        )


def test_a_harness_that_runs_no_model_ignores_effort_none() -> None:
    # A scripted strategy's watcher is noop: a global none set for GPT sessions passes.
    defaults = RoleDefaults(watcher=RoleConfig(effort="none"))
    harness, model, effort = resolve_role(
        AgentRole.WATCHER, AgentHarnessType.SCRIPTED, defaults=defaults
    )
    assert harness is AgentHarnessType.NOOP
    create_harness(
        harness, model, effort, native_web_search=True, claude_api_key=None, openai_auth=None
    )


# ── CUSTOM_OPENAI__MODEL and CUSTOM_OPENAI__EFFORT ───────────────────────────


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_the_custom_openai_default_sits_below_each_roles_own_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _settings(
        monkeypatch,
        CUSTOM_OPENAI__MODEL="qwen3:32b",
        CUSTOM_OPENAI__EFFORT="none",
        MODELS__WATCHER__MODEL="qwen3:8b",
    ).models
    assert resolve_role(AgentRole.ADVISOR, CUSTOM, defaults=models) == (CUSTOM, "qwen3:32b", "none")
    # MODELS__<ROLE>__* wins, field by field.
    assert resolve_role(AgentRole.WATCHER, CUSTOM, defaults=models) == (CUSTOM, "qwen3:8b", "none")
    # A strategy's roles block wins over both.
    roles = {"advisor": RoleConfig(model="qwen3:235b")}
    resolved = resolve_role(AgentRole.ADVISOR, CUSTOM, defaults=models, strategy_roles=roles)
    assert resolved == (CUSTOM, "qwen3:235b", "none")
    # The agent: a strategy's own model and effort win.
    assert resolved_agent_model("", CUSTOM, models) == "qwen3:32b"
    assert resolved_agent_model("qwen3:235b", CUSTOM, models) == "qwen3:235b"
    assert resolved_agent_effort(None, CUSTOM, models) == "none"
    assert resolved_agent_effort("low", CUSTOM, models) == "low"
    # Roles on another harness keep their own defaults.
    assert resolve_role(AgentRole.ADVISOR, CLAUDE, defaults=models) == (
        CLAUDE,
        *DEFAULTS[AgentRole.ADVISOR][CLAUDE],
    )


def test_a_custom_openai_default_model_alone_keeps_the_built_in_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _settings(monkeypatch, CUSTOM_OPENAI__MODEL="qwen3:32b").models
    resolved = resolve_role(AgentRole.DREAMER, CUSTOM, defaults=models)
    assert resolved == (CUSTOM, "qwen3:32b", DEFAULTS[AgentRole.DREAMER][CUSTOM][1])


def test_unset_custom_openai_defaults_change_no_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _settings(monkeypatch).models
    for role in DEFAULTS:
        for harness in DEFAULTS[role]:
            assert resolve_role(role, harness, defaults=models) == resolve_role(role, harness)
