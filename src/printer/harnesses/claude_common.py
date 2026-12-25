"""The Claude SDK harness's tool sets, structured-output wrap-up, error signals
and usage pricing."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from printer.harnesses.base import AgentResult
from printer.harnesses.models import CLAUDE_WEB_SEARCH_TOOL
from printer.support.types import AgentErrorType, ToolAccess

if TYPE_CHECKING:
    from printer.support.credentials import Credential, Credentials

# Declared locally so we don't import claude_agent_sdk at module load.
ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]
VALID_EFFORTS: frozenset[str] = frozenset(get_args(ClaudeEffort))


# ── Post-submit wrap-up ──────────────────────────────────────────────────────

# Wall-clock the agent gets to wrap up after submit_output lands before the
# harness stops reading. The happy path exits earlier on the terminal result, so
# this is the fixed toll a run that won't stop pays — kept short because role
# runs share it and a watcher's whole median runtime is ~23s.
POST_SUBMIT_GRACE = 30.0
# Transcript marker for a run the harness ended at that window's edge, so the
# agent's next wake and the review agents can see the cut instead of a
# transcript that stops mid-thought.
POST_SUBMIT_CUT_NOTE = (
    f"Run ended: the {int(POST_SUBMIT_GRACE)}s wrap-up window after submit_output "
    "elapsed with the agent still working. The submitted report is final; nothing "
    "after it is part of the report."
)


# Built-in tools that don't make sense for a headless trading agent.
# SendMessage is deliberately absent: it is the CLI's channel for continuing a
# finished subagent (the completed Agent result prints the instruction), the
# CLI-native counterpart of the custom harness's message_subagent.
ALWAYS_DISALLOWED: tuple[str, ...] = (
    "ExitPlanMode",
    "EnterPlanMode",
    "EnterWorktree",
    "ExitWorktree",
    "AskUserQuestion",
    "Skill",
    "ListMcpResourcesTool",
    "ReadMcpResourceTool",
    "NotebookEdit",
    "CronCreate",
    "CronDelete",
    "CronList",
    "RemoteTrigger",
    # Lists this session's subagents and every other Claude session of this OS
    # user; the peer list is why it is denied. Continuing a subagent needs only
    # SendMessage.
    "ListAgents",
    # The task-list (todo) family (CLI 2.1.268+ only registers it on pre-Opus-5
    # models; denying an unregistered tool is a no-op). Not TaskStop: it stops
    # *background* work (subagents, background commands), which the agent needs
    # to collect before submit_output.
    "TodoWrite",
    "TaskCreate",
    "TaskUpdate",
    "TaskGet",
    "TaskList",
    # Loop/orchestration built-ins (claude 2.1.x) — irrelevant to a cycle-driven
    # trading agent that schedules itself via CycleReport.wait_seconds.
    "ScheduleWakeup",
    "Workflow",
    # Code-review / editor plumbing the CLI registers by default (2.1.27x+).
    "ReportFindings",
    "LSP",
    # Replaced by our MCP fetch_webpage. Only half the block: the CLI's built-in
    # web-fetch subagent carries its own WebFetch — pinned off in AGENT_ENV below.
    "WebFetch",
)

RESTRICTED_DISALLOWED: tuple[str, ...] = ("Bash", "Write", "Edit")


def disallowed_tools_for(tool_access: ToolAccess, *, native_web_search: bool = True) -> list[str]:
    """Disallowed-tools list for a tool access mode, plus the built-in web
    search when that's off. Fresh list — callers may extend without mutating
    the shared tuples."""
    web = [] if native_web_search else [CLAUDE_WEB_SEARCH_TOOL]
    match tool_access:
        case ToolAccess.UNRESTRICTED:
            return [*ALWAYS_DISALLOWED, *web]
        case ToolAccess.READ_ONLY:
            # Bash stays — ops_monitor needs it for read-only DB/log queries.
            return [*ALWAYS_DISALLOWED, "Write", "Edit", *web]
        case ToolAccess.RESTRICTED:
            return [*ALWAYS_DISALLOWED, *RESTRICTED_DISALLOWED, *web]
        case _:
            msg = f"Unknown tool access: {tool_access}"
            raise ValueError(msg)


# Built-ins every mode gets. The CLI registers no built-in outside the allowlist
# it is given, so one a new release adds reaches no agent until it is named here.
# The deny lists stay as a second layer: before CLI 2.1.295 the allowlist let
# through built-ins that register after launch.
_BUILTIN_TOOLS: tuple[str, ...] = (
    "Agent",
    "Read",
    # Unused. Kept so adopting the allowlist changed no agent's tool list.
    "ReadMcpResourceDirTool",
    "SendMessage",
    "TaskStop",
    # Registered only while an MCP server is reconnecting.
    "WaitForMcpServers",
)


def builtin_tools_for(tool_access: ToolAccess, *, native_web_search: bool = True) -> list[str]:
    """Built-in tool allowlist for a tool access mode, plus the built-in web
    search when that's on. MCP tools are outside it."""
    web = [CLAUDE_WEB_SEARCH_TOOL] if native_web_search else []
    # Glob and Grep only where Bash is absent: beside Bash the CLI serves search
    # through the shell and leaves them out, but naming them here brings them back.
    # Monitor only where Bash is: a background watcher over a shell command or a
    # WebSocket, it has no capability Bash lacks.
    match tool_access:
        case ToolAccess.UNRESTRICTED:
            return [*_BUILTIN_TOOLS, "Bash", "Monitor", "Write", "Edit", *web]
        case ToolAccess.READ_ONLY:
            return [*_BUILTIN_TOOLS, "Bash", "Monitor", *web]
        case ToolAccess.RESTRICTED:
            return [*_BUILTIN_TOOLS, "Glob", "Grep", *web]
        case _:
            msg = f"Unknown tool access: {tool_access}"
            raise ValueError(msg)


# ── Rate-limit interpretation (what settles the credential) ──────────────────

# Exact error tokens from the Claude Code core, which surfaces them as the SDK's
# AssistantMessage.error (`error == "rate_limit"`). Kept
# exact-match and curated on purpose: a loose substring match would misread
# overload/quota-config errors as one of these and cool the sign-in for nothing.
# Add newly-observed strings here, never a broad regex.
#
# Usage cap hit — lifts on its own.
_RATE_LIMIT_SIGNALS: frozenset[str] = frozenset({"rate_limit", "rate_limit_error"})
# The credential itself refused, not the request — a revoked token, an org that has
# closed the subscription to Claude Code (`oauth_org_not_allowed`, HTTP 403), an org
# awaiting verification, an account on hold, or billing. Account- or token-scoped, so
# any model's call reports it. The CLI's own error kinds, which outrun the Python
# SDK's typed literal.
_AUTH_SIGNALS: frozenset[str] = frozenset(
    {
        "authentication_failed",
        "oauth_org_not_allowed",
        "verification_required",
        "account_on_hold",
        "billing_error",
    }
)
# The API itself failed after the CLI's own retries — any 5xx, 529 "at capacity",
# a lost connection, no response; the CLI's own transient predicate (2.1.29x).
_TRANSIENT_SIGNALS: frozenset[str] = frozenset({"server_error", "overloaded"})


def normalize_error_type(raw: str | None) -> str:
    """Canonicalize a harness error string. A known usage-cap signal becomes
    ``rate_limit``, a known credential refusal ``auth``, a known provider-side
    failure ``transient``; anything else passes through unchanged (``None`` → ``""``)."""
    if not raw:
        return ""
    token = raw.strip().lower()
    if token in _RATE_LIMIT_SIGNALS:
        return AgentErrorType.RATE_LIMIT
    if token in _AUTH_SIGNALS:
        return AgentErrorType.AUTH
    if token in _TRANSIENT_SIGNALS:
        return AgentErrorType.TRANSIENT
    return raw


async def settle_credential(
    credentials: Credentials | None,
    cred: Credential | None,
    result: AgentResult,
    *,
    succeeded: bool,
) -> None:
    """Settle a run's credential. No-op without one.

    - capped → cool the account (escalating cooldown), keeping the provider's limit
    - refused → mark it refused until a live success clears it
    - ``succeeded`` → clear its cooldown + reset escalation
    - anything else (stall/timeout/config error) → leave the cooldown untouched, so
      a transient error on a still-capped account doesn't reset its backoff."""
    if credentials is None or cred is None:
        return
    if result.is_rate_limited:
        await credentials.mark_rate_limited(cred, limit=result.usage_limit)
    elif result.is_auth_rejected:
        await credentials.mark_auth_rejected(cred, error=result.error)
    elif succeeded:
        await credentials.note_success(cred)


async def settle_completion(
    credentials: Credentials | None,
    cred: Credential | None,
    raw_error: str | None,
    error: str,
) -> None:
    """Report a one-shot completion's refusal. No-op without a credential.
    *raw_error* is the CLI's error token; *error* what the operator is told.

    Only a refusal is reported: it is account-scoped, while a completion's success or
    cap may hold for its own model alone, so those are left to the runs."""
    if credentials is None or cred is None:
        return
    if normalize_error_type(raw_error) == AgentErrorType.AUTH:
        await credentials.mark_auth_rejected(cred, error=error)


# USD per million tokens, keyed by wire model id. On a subscription sign-in these list
# prices are telemetry, not real spend; on an API key they estimate what it bills.
# Cache reads are 0.1x input, except 0.05x on Opus and Sonnet 5.5 and 5.6 and
# 0.025x on Fable 5.1 and 5.2. Cache writes are the 5-minute rate, 1.25x input.
CLAUDE_COST_PER_MTOK: dict[str, dict[str, Decimal]] = {
    "claude-fable-5-2": {
        "input": Decimal("8.0"),
        "output": Decimal("40.0"),
        "cache_read": Decimal("0.20"),
        "cache_write": Decimal("10.0"),
    },
    # The CLI (2.1.345+) answers a message safeguards flag on Fable 5.2 with 5.1.
    "claude-fable-5-1": {
        "input": Decimal("10.0"),
        "output": Decimal("50.0"),
        "cache_read": Decimal("0.25"),
        "cache_write": Decimal("12.50"),
    },
    "claude-fable-5": {
        "input": Decimal("10.0"),
        "output": Decimal("50.0"),
        "cache_read": Decimal("1.0"),
        "cache_write": Decimal("12.50"),
    },
    "claude-opus-5-6": {
        "input": Decimal("4.0"),
        "output": Decimal("20.0"),
        "cache_read": Decimal("0.20"),
        "cache_write": Decimal("5.0"),
    },
    "claude-opus-5-5": {
        "input": Decimal("4.0"),
        "output": Decimal("20.0"),
        "cache_read": Decimal("0.20"),
        "cache_write": Decimal("5.0"),
    },
    "claude-opus-5": {
        "input": Decimal("5.0"),
        "output": Decimal("25.0"),
        "cache_read": Decimal("0.50"),
        "cache_write": Decimal("6.25"),
    },
    "claude-opus-4-8": {
        "input": Decimal("5.0"),
        "output": Decimal("25.0"),
        "cache_read": Decimal("0.50"),
        "cache_write": Decimal("6.25"),
    },
    "claude-opus-4-7": {
        "input": Decimal("5.0"),
        "output": Decimal("25.0"),
        "cache_read": Decimal("0.50"),
        "cache_write": Decimal("6.25"),
    },
    "claude-sonnet-4-6": {
        "input": Decimal("3.0"),
        "output": Decimal("15.0"),
        "cache_read": Decimal("0.30"),
        "cache_write": Decimal("3.75"),
    },
    "claude-sonnet-5-6": {
        "input": Decimal("2.0"),
        "output": Decimal("10.0"),
        "cache_read": Decimal("0.10"),
        "cache_write": Decimal("2.50"),
    },
    "claude-sonnet-5-5": {
        "input": Decimal("2.0"),
        "output": Decimal("10.0"),
        "cache_read": Decimal("0.10"),
        "cache_write": Decimal("2.50"),
    },
    "claude-sonnet-5": {
        "input": Decimal("2.0"),
        "output": Decimal("10.0"),
        "cache_read": Decimal("0.20"),
        "cache_write": Decimal("2.50"),
    },
    # Rates for prompts up to 100k tokens; longer prompts bill 5x. Not modeled:
    # the ledger prices per-model run totals, not individual requests.
    "claude-haiku-5-5": {
        "input": Decimal("0.10"),
        "output": Decimal("0.50"),
        "cache_read": Decimal("0.01"),
        "cache_write": Decimal("0.125"),
    },
    "claude-haiku-4-5": {
        "input": Decimal("1.0"),
        "output": Decimal("5.0"),
        "cache_read": Decimal("0.10"),
        "cache_write": Decimal("1.25"),
    },
}


def estimate_claude_cost(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
) -> Decimal | None:
    """List-price USD estimate for Claude token usage, or ``None`` when the
    model's pricing isn't known (caller omits cost rather than reporting $0).
    ``input_tokens`` is the fresh (uncached) count — cache reads and writes are
    priced separately."""
    prices = CLAUDE_COST_PER_MTOK.get(model)
    if prices is None:
        return None
    return (
        Decimal(input_tokens) * prices["input"]
        + Decimal(output_tokens) * prices["output"]
        + Decimal(cache_read_tokens) * prices["cache_read"]
        + Decimal(cache_creation_tokens) * prices["cache_write"]
    ) / Decimal(1_000_000)


@dataclass(slots=True)
class ModelTally:
    """Token totals for one model. ``input_tokens`` is the fresh (uncached) slice."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @classmethod
    def from_usage(cls, usage: Mapping[str, Any]) -> ModelTally:
        """Read one API response's usage in Anthropic's wire shape."""
        return cls(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
            cache_creation_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        )

    @property
    def reported_input_tokens(self) -> int:
        """Cache-inclusive input, the shape the ``input_tokens`` column stores."""
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens


class UsageLedger:
    """Per-model token tallies accumulated across a run's API responses.

    Tracks usage per model so cost can be priced at each model's own rate — a run
    mixes models whenever it delegates to subagents. Cost is a list-price estimate,
    the same telemetry-only basis as :data:`CLAUDE_COST_PER_MTOK`.
    """

    def __init__(self) -> None:
        self._by_model: dict[str, ModelTally] = {}

    def add(self, model: str, tally: ModelTally) -> None:
        """Fold one response's tally into *model*'s running total."""
        running = self._by_model.setdefault(model, ModelTally())
        running.input_tokens += tally.input_tokens
        running.output_tokens += tally.output_tokens
        running.cache_read_tokens += tally.cache_read_tokens
        running.cache_creation_tokens += tally.cache_creation_tokens

    def totals(self) -> ModelTally:
        """Summed tally across every model."""
        combined = ModelTally()
        for tally in self._by_model.values():
            combined.input_tokens += tally.input_tokens
            combined.output_tokens += tally.output_tokens
            combined.cache_read_tokens += tally.cache_read_tokens
            combined.cache_creation_tokens += tally.cache_creation_tokens
        return combined

    def cost(self) -> Decimal | None:
        """Summed list-price estimate, or ``None`` when any model's pricing isn't
        known: a partial sum would read as the whole run's spend."""
        if not self._by_model:
            return None
        total = Decimal(0)
        for model, tally in self._by_model.items():
            priced = estimate_claude_cost(
                model,
                input_tokens=tally.input_tokens,
                output_tokens=tally.output_tokens,
                cache_read_tokens=tally.cache_read_tokens,
                cache_creation_tokens=tally.cache_creation_tokens,
            )
            if priced is None:
                return None
            total += priced
        return total


def tally_token_fields(totals: ModelTally) -> dict[str, str]:
    """The tally's token counts in the string-keyed ``AgentResult.metadata`` shape
    that ``TokenMetrics.from_metadata`` parses back."""
    return {
        "input_tokens": str(totals.reported_input_tokens),
        "output_tokens": str(totals.output_tokens),
        "cache_read_input_tokens": str(totals.cache_read_tokens),
        "cache_creation_input_tokens": str(totals.cache_creation_tokens),
    }


# ENABLE_TOOL_SEARCH=false → all tool schemas load inline every turn (no lazy
# deferral behind a search tool). This is the canonical control, and the reason
# ToolSearch isn't in ALWAYS_DISALLOWED: with search off the tool isn't
# registered, so denying it just warns "matches no known tool".
# MCP_CONNECTION_NONBLOCKING=0 — SDK 0.2.x blocking init so cli_init's
# MCP-tool guard doesn't fire before tools finish loading.
AGENT_ENV: dict[str, str] = {
    "ENABLE_TOOL_SEARCH": "false",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "MCP_CONNECTION_NONBLOCKING": "0",
    # Built-in "web-fetch" subagent (CLI 2.1.233+): carries its own WebFetch,
    # bypassing our MCP fetch_webpage (url guard, browser fallback, audit) — the
    # other half of the WebFetch entry in ALWAYS_DISALLOWED. CLI 2.1.259 parses
    # this as a tri-state: "0"/"false"/"no"/"off" pin it off; "" (the pre-2.1.259
    # off value) now means unset and defers to the rollout flag instead.
    "CLAUDE_CODE_WEB_FETCH_AGENT": "0",
    # A fork subagent runs on its parent's MCP bearer; CLI 2.1.302+ offers it
    # unless pinned off.
    "CLAUDE_CODE_FORK_SUBAGENT": "0",
}

# Claude sessions of one OS user can deliver messages into each other's
# conversations by default; every Printer session refuses them. Auto memory is
# pinned off because setting sources don't gate it: the CLI would load a
# MEMORY.md from the agent-writable ~/.claude into every run.
SESSION_ISOLATION_SETTINGS: dict[str, str | bool] = {
    "crossSessionInbound": "refuse",
    "autoMemoryEnabled": False,
}


def bundled_cli_path() -> Path:
    """Where the claude-agent-sdk wheel keeps its own ``claude`` binary."""
    import claude_agent_sdk

    name = "claude.exe" if sys.platform == "win32" else "claude"
    return Path(claude_agent_sdk.__file__).parent / "_bundled" / name
