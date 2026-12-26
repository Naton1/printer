"""Secret-hygiene + rate-limit-classification tests for the agent harnesses.

The security-critical invariant: secrets — broker/API credentials (every
Settings ``SecretStr`` field), harness-owned auth vars, and the Claude sign-in —
must NOT reach an agent subprocess by inheritance. A Claude run gets its own token,
injected as ``CLAUDE_CODE_OAUTH_TOKEN``.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from printer.config import Settings, blanked_secret_env, sanitize_agent_env, sanitized_env
from printer.harnesses.base import CREDENTIAL_ERROR_TYPES, AgentResult
from printer.harnesses.claude_common import (
    normalize_error_type,
    settle_credential,
)
from printer.support.credentials import (
    Credential,
    Credentials,
)
from printer.support.hardening import seal_secret_env
from printer.support.types import AgentErrorType, TradingMode
from tests.helpers import UNCONFINED


def _set_secrets(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-a")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_LABEL", "a")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR", "3")
    monkeypatch.setenv("ALPACA_API_KEY", "ak-live")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY", "kalshi-pem")
    monkeypatch.setenv("PRINTER_PASSWORD", "hunter2")
    monkeypatch.setenv("PRINTER_API_TOKEN", "api-token-of-at-least-32-characters")
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks/secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    # An API key, or an eval trial's ChatGPT access token.
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "sk-or-plan-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api")
    monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", "codex-auth-json")
    monkeypatch.setenv("PRINTER_CODEX_OTHER", "codex-other")
    monkeypatch.setenv("TRUTH_SOCIAL_PROXY_URL", "http://user:pass@proxy")
    # Sign-ins the Claude and Codex CLIs would read from their environment.
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "example-gateway-token")
    monkeypatch.setenv("CODEX_API_KEY", "sk-example-codex")
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "example-agent-identity")
    # pydantic-settings loads env vars case-insensitively — a lowercase-exported
    # secret is live in Settings and must be stripped just the same.
    monkeypatch.setenv("alpaca_secret_key", "ak-lowercase")


_SECRET_KEYS = (
    "CLAUDE_CODE_OAUTH_LABEL",
    "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR",
    "ALPACA_API_KEY",
    "KALSHI_PRIVATE_KEY",
    "PRINTER_PASSWORD",
    "PRINTER_API_TOKEN",
    "ALERT_WEBHOOK_URL",
    "OPENAI_API_KEY",
    "CUSTOM_OPENAI__API_KEY",
    "ANTHROPIC_API_KEY",
    "PRINTER_CODEX_CLI_AUTH",
    "PRINTER_CODEX_OTHER",
    "TRUTH_SOCIAL_PROXY_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "CODEX_API_KEY",
    "CODEX_ACCESS_TOKEN",
    "alpaca_secret_key",  # case-insensitive match
)


def test_sanitize_agent_env_strips_all_secret_classes(monkeypatch) -> None:
    _set_secrets(monkeypatch)

    env = dict(os.environ)
    sanitize_agent_env(env)
    for key in (*_SECRET_KEYS, "CLAUDE_CODE_OAUTH_TOKEN"):
        assert key not in env


def test_sdk_blanked_env_overlays_empty(monkeypatch) -> None:
    _set_secrets(monkeypatch)

    blanked = blanked_secret_env()

    for key in (*_SECRET_KEYS, "CLAUDE_CODE_OAUTH_TOKEN"):
        assert blanked[key] == ""


def test_codex_env_drops_claude_identity(monkeypatch) -> None:
    """Codex auth is the copied auth.json — the Claude OAuth token isn't its
    identity and must not reach the codex agent's shell."""
    _set_secrets(monkeypatch)

    env = sanitized_env({"CODEX_HOME": "/tmp/codex-home"})

    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    for key in _SECRET_KEYS:
        assert key not in env
    assert env["CODEX_HOME"] == "/tmp/codex-home"
    assert "PATH" in env


@pytest.mark.parametrize("mode", list(TradingMode))
def test_agent_env_never_says_what_kind_of_account_it_trades(mode: TradingMode) -> None:
    """The container loads .env into the server's environment, which agent processes inherit.
    The mode is replaced, not dropped: with none there, settings an agent loaded on a live
    instance would say paper."""
    kind = {
        "TRADING_MODE": mode.value,
        "KALSHI_PAPER_VENUE": "simulated",
        "KALSHI_PAPER_BALANCE": "5000",
    }
    with patch.dict(os.environ, kind):
        seal_secret_env()
        for env in (os.environ, sanitized_env(), {**os.environ, **blanked_secret_env()}):
            assert {k: env[k] for k in kind if k in env} == {"TRADING_MODE": "withheld"}
        with pytest.raises(ValidationError, match="trading_mode"):
            Settings()


def test_normalize_error_type_maps_cap_signals() -> None:
    assert normalize_error_type("rate_limit") == "rate_limit"
    assert normalize_error_type("rate_limit_error") == "rate_limit"
    assert normalize_error_type("RATE_LIMIT") == "rate_limit"


def test_normalize_error_type_passes_through_others() -> None:
    assert normalize_error_type(None) == ""
    assert normalize_error_type("") == ""
    # unknown/stall errors must NOT be misread as rate limits or refusals
    assert normalize_error_type("authentication_error") == "authentication_error"
    assert normalize_error_type("stall") == "stall"


def test_normalize_error_type_recognizes_credential_refusals() -> None:
    """The provider refusing the sign-in itself (HTTP 403) is its own class — never a cap."""
    for raw in (
        "oauth_org_not_allowed",
        "authentication_failed",
        "account_on_hold",
        "billing_error",
    ):
        assert normalize_error_type(raw) == "auth"
    assert normalize_error_type("OAUTH_ORG_NOT_ALLOWED") == "auth"


def test_normalize_error_type_recognizes_provider_errors() -> None:
    """The API failing after the CLI's own retries is a provider error — it lifts
    when the provider recovers and never touches the account."""
    for raw in ("server_error", "overloaded", "SERVER_ERROR"):
        assert normalize_error_type(raw) == AgentErrorType.TRANSIENT
    assert normalize_error_type("unknown") == "unknown"
    assert AgentErrorType.TRANSIENT not in CREDENTIAL_ERROR_TYPES


async def test_settle_credential_only_clears_cooldown_on_success() -> None:
    """A stall/error on a capped account must NOT reset its escalating cooldown —
    only a genuine success does. (Otherwise a transient error resets the backoff
    and the next cycle re-hits the still-capped account.)"""
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    cred = Credential(token="sk-ant-a", label="a")
    credentials = Credentials(cred, base_cooldown_seconds=60.0)
    await credentials.mark_rate_limited(cred, now=now)

    # stall (neither rate-limited nor success) leaves the cooldown intact
    stalled = AgentResult(output="", exit_code=1, error="stall", error_type="stall")
    await settle_credential(credentials, cred, stalled, succeeded=False)
    assert cred.consecutive_caps == 1
    assert cred.cooldown_until is not None

    # genuine success clears it
    await settle_credential(credentials, cred, AgentResult(output=""), succeeded=True)
    assert cred.consecutive_caps == 0
    assert cred.cooldown_until is None


def test_verification_required_is_a_refusal() -> None:
    """A sign-in awaiting verification is refused like any other refusal."""
    assert normalize_error_type("verification_required") == "auth"


async def test_completion_injects_the_token_it_acquired(monkeypatch) -> None:
    from claude_agent_sdk import ResultMessage

    from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness

    _set_secrets(monkeypatch)
    seen: list[Any] = []

    async def fake_query(*, prompt: str, options: Any) -> Any:
        seen.append(options)
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
            result="ok",
        )

    monkeypatch.setattr("claude_agent_sdk.query", fake_query)
    cred = Credential(token="sk-ant-under-test", label="a")

    await ClaudeAgentSdkHarness(credentials=Credentials(cred)).complete("hi", spawn=UNCONFINED)

    (options,) = seen
    # Over the blanked inherited one ("sk-ant-a"): the run's own.
    assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-under-test"
    for key in _SECRET_KEYS:
        assert options.env[key] == ""
    assert options.max_turns == 1
    assert "Bash" in options.disallowed_tools


def test_create_harness_resolves_credentials_by_harness_type() -> None:
    """The single boundary: create_harness hands each harness its own credentials from the
    per-type map; a Claude harness absent from the map, or a harness that takes no
    sign-in, gets None."""
    from printer.harnesses.base import create_harness
    from printer.support.types import AgentHarnessType

    credentials = Credentials(Credential(token="sk-ant-a", label="a"))
    by_harness = {AgentHarnessType.CLAUDE_AGENT_SDK: credentials}

    sdk = create_harness(
        AgentHarnessType.CLAUDE_AGENT_SDK,
        "opus",
        "high",
        credentials=by_harness,
        native_web_search=True,
        claude_api_key=None,
        openai_auth=None,
    )
    assert sdk.credentials is credentials
    # a Claude harness absent from the map → None
    unmapped = create_harness(
        AgentHarnessType.CLAUDE_AGENT_SDK,
        "opus",
        "high",
        credentials={},
        native_web_search=True,
        claude_api_key=None,
        openai_auth=None,
    )
    assert unmapped.credentials is None
    # a harness that takes no sign-in → None
    codex = create_harness(
        AgentHarnessType.CODEX,
        "gpt-5",
        "high",
        native_web_search=True,
        claude_api_key=None,
        openai_auth=None,
    )
    assert codex.credentials is None


def test_an_api_key_replaces_the_claude_credentials(monkeypatch) -> None:
    """With the key set no Claude credentials are built, so every Claude harness bills the
    key; a harness handed both is a wiring bug and refuses to build."""
    from pydantic import SecretStr

    from printer.config import Settings
    from printer.harnesses.base import create_harness, load_harness_credentials
    from printer.support.types import AgentHarnessType

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-a")
    assert AgentHarnessType.CLAUDE_AGENT_SDK in load_harness_credentials(Settings())  # type: ignore[call-arg]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-fake")
    assert load_harness_credentials(Settings()) == {}  # type: ignore[call-arg]

    credentials = Credentials(Credential(token="sk-ant-a", label="a"))
    with pytest.raises(ValueError, match="no credentials"):
        create_harness(
            AgentHarnessType.CLAUDE_AGENT_SDK,
            "opus",
            "high",
            credentials={AgentHarnessType.CLAUDE_AGENT_SDK: credentials},
            native_web_search=True,
            claude_api_key=SecretStr("sk-ant-api03-fake"),
            openai_auth=None,
        )


def test_settings_api_key_is_sealed_and_blank_means_unset(monkeypatch) -> None:
    """The key is a Settings secret, so the seal strips it from every agent env;
    an empty value in .env leaves subscription auth on."""
    from printer.config import Settings, secret_env_keys

    assert "ANTHROPIC_API_KEY" in secret_env_keys()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  ")
    assert Settings().anthropic_api_key is None  # type: ignore[call-arg]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-fake")
    monkeypatch.setenv("DAILY_API_SPEND_ALERT_USD", "25")
    settings = Settings()  # type: ignore[call-arg]
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-api03-fake"
    assert "sk-ant-api03-fake" not in repr(settings)
    assert str(settings.daily_api_spend_alert_usd) == "25"
