"""Centralized model/effort defaults for each harness and role.

Provides hardcoded defaults and a resolution chain that checks
settings-level and strategy-level overrides before falling back.

Roles are keyed by :class:`AgentRole`; each configurable role's
``config_key`` names it in Settings ``models``, Strategy ``roles`` and the
``MODELS__<KEY>__<FIELD>`` env overrides.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, PrivateAttr, model_validator

from printer.support.types import AgentHarnessType, AgentRole

# Agent uses the strategy's top-level harness field; ops is system-wide.
STRATEGY_DISALLOWED: frozenset[str] = frozenset(
    (AgentRole.AGENT.config_key, AgentRole.OPS_MONITOR.config_key)
)

# The Claude harness a role falls back to when none is configured.
DEFAULT_CLAUDE_HARNESS = AgentHarnessType.CLAUDE_AGENT_SDK


# ── Model context windows ────────────────────────────────────────────────────
# Best-effort context window per wire model id, shared by the orchestrator's
# high-context alert and the custom harness's compaction. Lives here (the model-
# knowledge module) rather than in a harness so both read one source of truth.

DEFAULT_CONTEXT_WINDOW = 200_000

# (substring, window) scanned in order, first match wins — so most-specific
# rows come first. Substrings cover wire ids ("claude-opus-4-8") and Printer
# aliases ("opus").
#
# Claude: opus (4.6+), sonnet (4.6+), haiku 5.5, and fable/mythos 5 default to
# 1M context (standard window, no beta header); Haiku 4.5 is 200k, and bare
# "haiku" is the CLI alias for 5.5. CLIs below MIN_CLAUDE_CLI_VERSION guess
# the window for the newer models.
# GPT: windows are the caps of the ChatGPT backend that plan runs reach (codex, and
# custom_openai's Sign in with ChatGPT route in front of it; the public OpenAI API
# documents 1.05M). The backend model catalog's
# ``max_context_window`` is the ceiling the Codex CLI clamps to: 872k for the
# gpt-6 and gpt-5.6 lines, 272k for gpt-5.5 (its ``context_window`` field is a
# client-side advisory). Live probes: gpt-6-sol accepted 765,231 input tokens
# (2026-09-22); gpt-5.6-sol accepted 595,901 and rejected 1,028,972
# (2026-07-30) — gpt-5.6 keeps that verified-accepted floor. gpt-6.2-sol and
# gpt-6.3-astra take the catalog's 872k (2026-12-01, 2026-12-12) unprobed.
# Specific rows must precede the broad "gpt-5" row.
_MODEL_CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("[1m]", 1_000_000),
    ("haiku-4", 200_000),
    ("haiku", 1_000_000),
    ("opus", 1_000_000),
    ("sonnet", 1_000_000),
    ("fable", 1_000_000),
    ("mythos", 1_000_000),
    ("gpt-6", 872_000),
    ("gpt-5.6", 595_000),
    ("gpt-5.4-mini", 200_000),
    ("gpt-5.4-nano", 200_000),
    ("gpt-5", 272_000),
    ("gpt-4", 128_000),
)

# Warn when a cycle's peak context reaches this fraction of the model window.
HIGH_CONTEXT_ALERT_FRACTION = 0.75


def known_context_window(model: str) -> int | None:
    """The table's context window for a wire model id; None when no row matches."""
    for needle, window in _MODEL_CONTEXT_WINDOWS:
        if needle in model:
            return window
    return None


def context_window_for(model: str) -> int:
    """Best-effort context window for a wire model id. Falls back to 200k."""
    return known_context_window(model) or DEFAULT_CONTEXT_WINDOW


# ── Efforts ──────────────────────────────────────────────────────────────────

# The effort that asks for no reasoning at all: custom_openai leaves the request's
# reasoning field out, which servers need for a model that can't reason.
NO_REASONING_EFFORT = "none"

# noop and scripted call no model, so any effort passes through them unread.
_NO_REASONING_HARNESSES = frozenset(
    (AgentHarnessType.CUSTOM_OPENAI, AgentHarnessType.NOOP, AgentHarnessType.SCRIPTED)
)


def check_effort(harness: AgentHarnessType, effort: str, *, where: str) -> None:
    """Raise ``ValueError`` for effort ``none`` on a harness that always sends one;
    *where* names the setting or model in the message."""
    if effort == NO_REASONING_EFFORT and harness not in _NO_REASONING_HARNESSES:
        msg = (
            f"Effort {NO_REASONING_EFFORT!r} ({where}) is for the custom_openai harness "
            f"alone; {harness.value} needs another effort"
        )
        raise ValueError(msg)


# ── Shared types ─────────────────────────────────────────────────────────────


class RoleConfig(BaseModel):
    """Optional per-role overrides for harness, model, and/or effort.

    Used at both the settings level (global defaults) and strategy level
    (per-strategy overrides).  All fields are optional — only explicitly-set
    values participate in resolution.
    """

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    harness: AgentHarnessType | None = None
    """Runtime for the role, any but `scripted`. Unset: `MODELS__<ROLE>__HARNESS`, else
    the strategy's own."""
    model: str | None = None
    """Model id for the role. Unset: `MODELS__<ROLE>__MODEL`, else the harness's default
    for the role."""
    effort: str | None = None
    """Thinking level for the role. Unset: `MODELS__<ROLE>__EFFORT`, else the harness's
    default for the role."""

    @model_validator(mode="after")
    def _effort_fits_harness(self) -> RoleConfig:
        if self.harness is not None and self.effort is not None:
            check_effort(self.harness, self.effort, where="role settings")
        return self


class RoleDefaults(BaseModel):
    """Global per-role model defaults, configurable via env vars.

    Env vars follow the pattern ``MODELS__{ROLE}__{FIELD}``, e.g.
    ``MODELS__WATCHER__MODEL=haiku`` or ``MODELS__OPS__HARNESS=codex``.
    """

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    agent: RoleConfig = RoleConfig()
    """The trading agent."""
    watcher: RoleConfig = RoleConfig()
    """Checks the agent's wake conditions while it sleeps."""
    advisor: RoleConfig = RoleConfig()
    """A stronger model that verifies a watcher's wake before the agent gets it."""
    optimizer: RoleConfig = RoleConfig()
    """Turns a watcher's conditions into triggers checked without a model."""
    dreamer: RoleConfig = RoleConfig()
    """The deep dream, which reviews the agent's recent cycles."""
    screen: RoleConfig = RoleConfig()
    """Decides when a deep-dream review is due; runs on the dreamer's harness unless its
    own is set."""
    light: RoleConfig = RoleConfig()
    """The light dream, which keeps the running memory after each cycle."""
    ops: RoleConfig = RoleConfig()
    """The ops monitor."""
    summarize: RoleConfig = RoleConfig()
    """Summarizes fetched web pages."""
    webprobe: RoleConfig = RoleConfig()
    """Flags fetched pages that came back blocked or empty."""

    # Not a field, so no MODELS__ variable sets it.
    _custom_openai: RoleConfig = PrivateAttr(default_factory=RoleConfig)

    @property
    def custom_openai(self) -> RoleConfig:
        """The model and effort of every custom_openai role that names none of its own."""
        return self._custom_openai

    def with_custom_openai(self, model: str | None, effort: str | None) -> RoleDefaults:
        """A copy whose custom_openai roles take *model* and *effort* where their own
        settings name none."""
        copy = self.model_copy()
        copy._custom_openai = RoleConfig(model=model, effort=effort)
        return copy


# The config keys users can write: the RoleDefaults fields, one per configurable role.
ROLE_KEYS: frozenset[str] = frozenset(RoleDefaults.model_fields)


# ── Hardcoded defaults (harness → model, effort) ───────────────────────────
# Models are concrete wire ids, never short aliases — the model version is an
# explicit, version-controlled choice here, decoupled from any CLI/SDK default.
# This table is the single place to bump a role's model on a new release.

# Oldest Claude Code CLI that runs the default Claude models below (Opus 5.6
# and Sonnet 5.6 set it) — older builds reject a new model id or silently run it
# with unknown pricing and a guessed window (200k below 2.1.323, 1M from it). Bump
# it with the defaults; a test fails while the pinned SDK bundles a CLI below it.
MIN_CLAUDE_CLI_VERSION: tuple[int, ...] = (2, 1, 354)

_SCRIPTED_SLEEP_NOOP_ROLES: frozenset[AgentRole] = frozenset(
    (
        AgentRole.WATCHER,
        AgentRole.DREAMER,
        AgentRole.DREAMER_SCREEN,
        AgentRole.LIGHT_DREAMER,
        AgentRole.ADVISOR,
        AgentRole.OPTIMIZER,
    )
)


DEFAULTS: dict[AgentRole, dict[AgentHarnessType, tuple[str, str]]] = {
    AgentRole.AGENT: {
        # Opus 5.6 — the main trading agent's model. "xhigh" is Anthropic's
        # recommended level for long-horizon agentic work.
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-opus-5-6", "xhigh"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "max"),
        AgentHarnessType.NOOP: ("noop", "medium"),
        AgentHarnessType.SCRIPTED: ("scripted", "n/a"),
    },
    AgentRole.WATCHER: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-haiku-5-5", "medium"),
        AgentHarnessType.CODEX: ("gpt-6-luna", "medium"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.ADVISOR: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-sonnet-5-6", "medium"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "medium"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.OPTIMIZER: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-sonnet-5-6", "medium"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "medium"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.DREAMER: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-opus-5-6", "xhigh"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "max"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.DREAMER_SCREEN: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-haiku-5-5", "low"),
        AgentHarnessType.CODEX: ("gpt-6-luna", "low"),
        AgentHarnessType.NOOP: ("noop", "low"),
    },
    AgentRole.LIGHT_DREAMER: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-sonnet-5-6", "medium"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "medium"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.OPS_MONITOR: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-opus-5-6", "high"),
        AgentHarnessType.CODEX: ("gpt-6.2-sol", "max"),
        AgentHarnessType.NOOP: ("noop", "medium"),
    },
    AgentRole.SUMMARIZE: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-sonnet-5-6", "low"),
        # Not gpt-6.2-sol: a summarize harness set globally serves every session, GPT or not.
        AgentHarnessType.CODEX: ("gpt-6-sol", "low"),
        AgentHarnessType.NOOP: ("noop", "low"),
    },
    AgentRole.WEB_PROBE: {
        AgentHarnessType.CLAUDE_AGENT_SDK: ("claude-haiku-5-5", "low"),
        AgentHarnessType.CODEX: ("gpt-6-luna", "low"),
        AgentHarnessType.NOOP: ("noop", "low"),
    },
}

# custom_openai uses codex's model defaults.
DEFAULTS = {
    role: {**harnesses, AgentHarnessType.CUSTOM_OPENAI: harnesses[AgentHarnessType.CODEX]}
    for role, harnesses in DEFAULTS.items()
}


def _get_global_override(defaults: RoleDefaults, role: AgentRole) -> RoleConfig:
    """The global override for *role*: the ``RoleDefaults`` field its config key names."""
    override: RoleConfig = dict(defaults)[role.config_key]
    return override


# ── Public resolvers ─────────────────────────────────────────────────────────


def _resolve_model_effort(
    role: AgentRole,
    harness: AgentHarnessType,
    defaults: RoleDefaults | None,
    *overrides: RoleConfig | None,
) -> tuple[str, str]:
    """The hardcoded model and effort, then the harness's own default, then each of
    *overrides* in turn (least specific first), each field set replacing the last."""
    model, effort = DEFAULTS[role][harness]
    harness_default = (
        defaults.custom_openai if defaults and harness is AgentHarnessType.CUSTOM_OPENAI else None
    )
    for layer in (harness_default, *overrides):
        if layer is None:
            continue
        if layer.model is not None:
            model = layer.model
        if layer.effort is not None:
            effort = layer.effort
    return model, effort


def resolve_role(
    role: AgentRole,
    fallback_harness: AgentHarnessType,
    *,
    defaults: RoleDefaults | None = None,
    strategy_roles: Mapping[str, RoleConfig] | None = None,
) -> tuple[AgentHarnessType, str, str]:
    """Resolve ``(harness, model, effort)`` for a role.

    Priority (most specific wins):
      1. the role's entry in *strategy_roles* — the strategy's ``roles`` block
      2. *defaults* — global ``Settings.models`` entry
      3. the harness's own default (``CUSTOM_OPENAI__MODEL``/``__EFFORT``)
      4. ``DEFAULTS[role][harness]`` — hardcoded fallback

    The *fallback_harness* is used when neither override specifies a harness
    (typically ``strategy.harness``).
    """
    global_cfg = _get_global_override(defaults, role) if defaults else None
    strategy_override = strategy_roles.get(role.config_key) if strategy_roles else None

    # Resolve harness first (needed to look up hardcoded defaults)
    harness = fallback_harness
    if strategy_override and strategy_override.harness is not None:
        harness = strategy_override.harness
    elif global_cfg and global_cfg.harness is not None:
        harness = global_cfg.harness

    harness = _substitute_scripted(role, harness)

    model, effort = _resolve_model_effort(role, harness, defaults, global_cfg, strategy_override)
    return harness, model, effort


def resolve_session_role(
    role: AgentRole,
    strategy_harness: AgentHarnessType,
    *,
    defaults: RoleDefaults | None = None,
    strategy_roles: Mapping[str, RoleConfig] | None = None,
) -> tuple[AgentHarnessType, str, str]:
    """``resolve_role`` for one of a session's roles, falling back to the strategy's
    harness; the review screen falls back to the dreamer's instead, as it only gates
    the dreamer and shares its sign-in."""
    fallback = strategy_harness
    if role == AgentRole.DREAMER_SCREEN:
        fallback = resolve_role(
            AgentRole.DREAMER, strategy_harness, defaults=defaults, strategy_roles=strategy_roles
        )[0]
    return resolve_role(role, fallback, defaults=defaults, strategy_roles=strategy_roles)


def _substitute_scripted(role: AgentRole, harness: AgentHarnessType) -> AgentHarnessType:
    """SCRIPTED is only valid as the main agent harness; substitute an LLM default
    for sleep / summarize / watcher roles since scripts don't run there."""
    if harness != AgentHarnessType.SCRIPTED or role == AgentRole.AGENT:
        return harness
    return AgentHarnessType.NOOP if role in _SCRIPTED_SLEEP_NOOP_ROLES else DEFAULT_CLAUDE_HARNESS


def resolve_model(
    role: AgentRole,
    harness: AgentHarnessType,
    *,
    defaults: RoleDefaults | None = None,
) -> tuple[str, str]:
    """Resolve ``(model, effort)`` when the harness is already known: the global
    ``Settings.models`` entry, else the harness's own default, else the hardcoded one."""
    harness = _substitute_scripted(role, harness)
    global_cfg = _get_global_override(defaults, role) if defaults else None
    return _resolve_model_effort(role, harness, defaults, global_cfg)


def resolved_agent_model(
    strategy_model: str,
    harness: AgentHarnessType,
    defaults: RoleDefaults | None,
) -> str:
    """The main agent's effective model: strategy YAML wins, else the
    global/agent-role default. Strategies leaving ``model:`` unset track the
    configured default instead of pinning a hardcoded one at load time."""
    return strategy_model or resolve_model(AgentRole.AGENT, harness, defaults=defaults)[0]


def resolved_agent_effort(
    strategy_effort: str | None,
    harness: AgentHarnessType,
    defaults: RoleDefaults | None,
) -> str:
    """The main agent's effective effort, resolved like :func:`resolved_agent_model`."""
    return strategy_effort or resolve_model(AgentRole.AGENT, harness, defaults=defaults)[1]
