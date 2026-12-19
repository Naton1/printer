"""OpenAI auth for the custom harness: settings, the sign-in record, refresh, the plan pause."""

import asyncio
import errno
import json
import os
import re
import stat
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import structlog
from pydantic import SecretStr, ValidationError

from printer.config import (
    OPENAI_API_BASE_URL,
    CustomOpenAISettings,
    OpenAIAuthMode,
    Settings,
    _secret_env_names,
    secret_env_keys,
)
from printer.harnesses.custom.openai_auth import (
    ApiKeyAuth,
    ChatGPTPlanAuth,
    LoginNeededError,
    PlanPausedError,
    TokenUnavailableError,
    load_openai_auth,
)
from printer.harnesses.custom.openai_record import (
    AuthFiles,
    RecordError,
    SignInRecord,
    load_record,
    record_lock,
    save_record,
)
from printer.support.alerts import AlertManager
from printer.support.types import AgentHarnessType
from tests.agent_fakes import (
    SIGNED_IN_AT,
    TokenEndpoint,
    TokenReply,
    make_sign_in_record,
    token_response,
)

NOW = SIGNED_IN_AT


class Clock:
    def __init__(self, now: float = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class RecordingAlerts(AlertManager):
    def __init__(self) -> None:
        super().__init__(None)
        self.sent: list[tuple[str, str]] = []

    def send_nowait(self, event: Any, title: str, body: str, **kwargs: Any) -> None:
        self.sent.append((kwargs.get("severity", "warning"), title))


_record = make_sign_in_record
_token = token_response


def _auth(
    files: AuthFiles,
    endpoint: TokenEndpoint,
    clock: Clock | None = None,
    alerts: AlertManager | None = None,
) -> ChatGPTPlanAuth:
    return ChatGPTPlanAuth(
        files,
        web_search=True,
        user_agent="printer/test",
        alerts=alerts or AlertManager(None),
        http=endpoint.client(),
        clock=clock or Clock(),
    )


async def _join_flight(auth: ChatGPTPlanAuth) -> None:
    """Wait for the refresh running in the background, if one is."""
    if (flight := auth._flight) is not None:
        await flight
    assert auth._flight is None


@pytest.fixture
def files(tmp_path: Path) -> AuthFiles:
    return AuthFiles(tmp_path / "auth")


# ── Settings ────────────────────────────────────────────────────────────────


def test_settings_default_to_a_chatgpt_sign_in() -> None:
    cfg = Settings(_env_file=None).custom_openai  # type: ignore[call-arg]
    assert cfg.auth_mode == OpenAIAuthMode.CHATGPT
    assert cfg.base_url == "https://api.openai.com/v1"
    assert cfg.offers_web_search is True


def test_api_key_mode_needs_the_printer_scoped_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stray")
    with pytest.raises(ValidationError, match="CUSTOM_OPENAI__API_KEY is required"):
        Settings(_env_file=None)  # type: ignore[call-arg]
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "sk-printer")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", "http://127.0.0.1:9000/v1/")
    cfg = Settings(_env_file=None).custom_openai  # type: ignore[call-arg]
    assert cfg.api_key is not None and cfg.api_key.get_secret_value() == "sk-printer"
    assert cfg.base_url == "http://127.0.0.1:9000/v1"


def test_a_stray_openai_api_key_never_changes_billing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stray")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert isinstance(load_openai_auth(settings), ChatGPTPlanAuth)


def test_another_base_url_is_refused_with_a_chatgpt_sign_in() -> None:
    CustomOpenAISettings(base_url="https://api.openai.com/v1/")  # the default fits
    with pytest.raises(ValidationError, match="applies to CUSTOM_OPENAI__AUTH_MODE=api_key"):
        CustomOpenAISettings(base_url="https://proxy.example/v1")
    with pytest.raises(ValidationError, match="must be an http"):
        CustomOpenAISettings(auth_mode=OpenAIAuthMode.API_KEY, api_key="k", base_url="ftp://x")


def test_the_env_example_lines_uncommented_or_blank_boot(tmp_path: Path) -> None:
    example = (Path(__file__).parent.parent / ".env.example").read_text().splitlines()
    lines = [m[1] for ln in example if (m := re.fullmatch(r"# (CUSTOM_OPENAI__\w+=.*)", ln))]
    assert len(lines) == 7
    env = tmp_path / ".env"
    defaults = (OpenAIAuthMode.CHATGPT, None, OPENAI_API_BASE_URL, True, None, None, None)
    for written in (lines, [ln.partition("=")[0] + "=" for ln in lines]):
        env.write_text("\n".join(written))
        cfg = Settings(_env_file=env).custom_openai  # type: ignore[call-arg]
        shown = (cfg.auth_mode, cfg.api_key, cfg.base_url, cfg.offers_web_search)
        assert (*shown, cfg.context_window, cfg.model, cfg.effort) == defaults


def test_a_settings_error_never_quotes_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # A contradiction: a non-default URL with a ChatGPT sign-in.
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "sk-proj-SECRET-TAIL")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(ValidationError) as direct:
        CustomOpenAISettings(api_key="sk-proj-SECRET-TAIL", base_url="https://proxy.example/v1")
    # pydantic truncates a long input before "SECRET": the echo itself must be gone.
    for error in (caught.value, direct.value):
        assert "input_value" not in str(error) and "sk-proj" not in str(error)


def test_the_api_key_is_stripped_from_agent_environments() -> None:
    assert "CUSTOM_OPENAI__API_KEY" in secret_env_keys()
    env = {"CUSTOM_OPENAI__API_KEY": "k", "OPENAI_API_KEY": "k", "CUSTOM_OPENAI__WEB_SEARCH": "1"}
    assert sorted(_secret_env_names(env)) == ["CUSTOM_OPENAI__API_KEY", "OPENAI_API_KEY"]


def test_load_openai_auth_follows_the_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "sk-printer")
    monkeypatch.setenv("CUSTOM_OPENAI__WEB_SEARCH", "false")
    auth = load_openai_auth(Settings(_env_file=None, build_sha="abcdef0123456789"))  # type: ignore[call-arg]
    assert isinstance(auth, ApiKeyAuth)
    assert (auth.billed, auth.web_search, auth.user_agent) == (True, False, "printer/abcdef012345")


@pytest.mark.parametrize(
    ("base_url", "setting", "offered"),
    [
        (OPENAI_API_BASE_URL, None, True),
        (OPENAI_API_BASE_URL, "false", False),
        ("http://127.0.0.1:11434/v1", None, False),
        ("http://127.0.0.1:11434/v1", "", False),
        ("http://127.0.0.1:11434/v1", "true", True),
    ],
)
def test_hosted_web_search_defaults_on_for_openai_only_and_a_setting_wins(
    monkeypatch: pytest.MonkeyPatch, base_url: str, setting: str | None, offered: bool
) -> None:
    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "placeholder")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", base_url)
    if setting is not None:
        monkeypatch.setenv("CUSTOM_OPENAI__WEB_SEARCH", setting)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.custom_openai.offers_web_search is offered
    assert load_openai_auth(settings).web_search is offered
    assert settings.web_search_for(AgentHarnessType.CUSTOM_OPENAI) is offered


def test_an_api_key_status_says_billed_for_openai_and_where_runs_go_elsewhere() -> None:
    def status(base_url: str) -> tuple[str, str]:
        auth = ApiKeyAuth(SecretStr("k"), base_url=base_url, web_search=False, user_agent="u")
        return auth.status().label, auth.status().detail

    assert status(OPENAI_API_BASE_URL) == (
        "API key (billed)",
        f"every run bills {OPENAI_API_BASE_URL}",
    )
    local = "http://127.0.0.1:11434/v1"
    assert status(local) == ("API key", f"every run goes to {local}")


async def test_an_api_key_lease_is_the_key_and_a_401_is_final() -> None:
    auth = ApiKeyAuth(
        SecretStr("sk-1"), base_url="https://api.openai.com/v1", web_search=True, user_agent="u"
    )
    async with auth.admit() as lease:
        assert await lease.bearer() == "sk-1"
        assert await lease.renew_after_401("sk-1") is False


# ── The record ──────────────────────────────────────────────────────────────


def test_a_saved_record_is_private_and_never_shows_a_token(files: AuthFiles) -> None:
    record = _record(files)
    save_record(files, record)
    assert stat.S_IMODE(os.stat(files.record).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(files.directory).st_mode) == 0o700
    assert load_record(files) == record
    shown = repr(record)
    assert "access-1" not in shown and "refresh-1" not in shown and "id-token-secret" not in shown


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"scopes": ["openid"]}, "scope wasn't granted"),
        ({"background_use_consented_at": None}, "no consent"),
        ({"access_token": ""}, "empty field 'access_token'"),
    ],
)
def test_a_record_without_plan_scope_consent_or_tokens_is_refused(
    files: AuthFiles, change: dict[str, Any], reason: str
) -> None:
    data = _record(files).to_json() | change
    with pytest.raises(RecordError, match=reason):
        SignInRecord.from_json(data)


def test_an_unreadable_record_names_only_its_path(files: AuthFiles) -> None:
    files.write(files.record, {"access_token": "access-secret"})
    with pytest.raises(RecordError) as caught:
        load_record(files)
    assert str(files.record) in str(caught.value)
    assert "access-secret" not in str(caught.value)


def test_refresh_starts_five_minutes_out_but_never_inside_the_last_minute(
    files: AuthFiles,
) -> None:
    exp = NOW + 3600
    assert _record(files, earliest_refresh_at=None).refresh_due_at == exp - 300
    assert _record(files, earliest_refresh_at=exp - 3600).refresh_due_at == exp - 300
    assert _record(files, earliest_refresh_at=exp - 200).refresh_due_at == exp - 200
    assert _record(files, earliest_refresh_at=exp + 600).refresh_due_at == exp - 60


# ── Refresh ─────────────────────────────────────────────────────────────────


async def test_a_refresh_sends_the_documented_form_and_saves_atomically(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(2))
    clock = Clock(NOW + 3500)
    auth = _auth(files, endpoint, clock)
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-1"  # still valid: refreshes in the background
        await _join_flight(auth)
        assert await lease.bearer() == "access-2"
    (form,) = endpoint.forms
    assert form == {
        "grant_type": "refresh_token",
        "client_id": "app_issued",
        "refresh_token": "refresh-1",
        "resource": "https://api.openai.com/v1",
    }
    saved = load_record(files)
    assert saved is not None
    assert (saved.access_token, saved.refresh_token) == ("access-2", "refresh-2")
    assert saved.refreshed_at == NOW + 3500
    await auth.aclose()


async def test_one_refresh_for_32_callers_with_a_lapsed_token(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    gate = asyncio.Event()

    async def slow(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return _token(2)

    endpoint = TokenEndpoint(slow)
    auth = _auth(files, endpoint)

    async def caller() -> str:
        async with auth.admit() as lease:
            return await lease.bearer()

    tasks = [asyncio.create_task(caller()) for _ in range(32)]
    await asyncio.sleep(0.05)
    gate.set()
    assert set(await asyncio.gather(*tasks)) == {"access-2"}
    assert len(endpoint.forms) == 1


async def test_one_refresh_for_8_concurrent_401s(files: AuthFiles) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)

    async def rejected() -> bool:
        async with auth.admit() as lease:
            token = await lease.bearer()
            return await lease.renew_after_401(token)

    assert await asyncio.gather(*(rejected() for _ in range(8))) == [True] * 8
    assert len(endpoint.forms) == 1


async def test_one_refresh_across_two_processes(files: AuthFiles) -> None:
    """Each object stands for a process: the second re-reads the record under the
    flock, finds it refreshed, and sends nothing."""
    save_record(files, _record(files))
    clock = Clock(NOW + 3500)
    first, second = TokenEndpoint(_token(2)), TokenEndpoint(_token(3))
    a, b = _auth(files, first, clock), _auth(files, second, clock)
    async with a.admit() as lease_a, b.admit() as lease_b:
        await asyncio.gather(lease_a.bearer(), lease_b.bearer())
        await asyncio.gather(_join_flight(a), _join_flight(b))
        assert await lease_a.bearer() == await lease_b.bearer() != "access-1"
    assert len(first.forms) + len(second.forms) == 1


async def test_a_held_flock_never_blocks_the_event_loop(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)
    ticks = 0

    async def heartbeat() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    beat = asyncio.create_task(heartbeat())
    with record_lock(files):
        async with auth.admit() as lease:
            waiting = asyncio.create_task(lease.bearer())
            await asyncio.sleep(0.2)
            assert not waiting.done()
            assert ticks >= 5
    assert await waiting == "access-2"
    beat.cancel()


async def test_the_startup_proof_refreshes_a_record_never_refreshed_here(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files, refreshed_at=None))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)
    auth.start()  # synchronous: nothing waits on the proof
    await _join_flight(auth)
    assert len(endpoint.forms) == 1
    saved = load_record(files)
    assert saved is not None and saved.refreshed_at == NOW

    proven = _auth(files, TokenEndpoint(_token(3)))
    proven.start()
    await _join_flight(proven)
    assert proven._record == saved  # refreshed once already: no second proof


async def test_an_import_is_picked_up_while_signed_out_and_proven(files: AuthFiles) -> None:
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)
    auth.start()
    with pytest.raises(LoginNeededError, match="printer setup"):
        async with auth.admit():
            pass
    save_record(files, _record(files, refreshed_at=None))
    async with auth.admit() as lease:
        await _join_flight(auth)
        assert await lease.bearer() == "access-2"
    assert len(endpoint.forms) == 1


async def test_a_lost_sign_in_is_replaced_by_a_new_import(files: AuthFiles) -> None:
    save_record(files, _record(files, needs_sign_in=True))
    auth = _auth(files, TokenEndpoint(_token(2)))
    with pytest.raises(LoginNeededError, match="lost"):
        async with auth.admit():
            pass
    save_record(files, _record(files, access_token="access-9", signed_in_at=NOW))
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-9"


@pytest.mark.parametrize(
    ("bad", "problem"),
    [("foreign", "for another machine"), ("garbled", "unreadable")],
)
async def test_a_rejected_record_is_reported_once_until_it_changes(
    files: AuthFiles, bad: str, problem: str
) -> None:
    if bad == "foreign":
        save_record(files, _record(files, ext_agent_host_id="urn:uuid:other"))
    else:
        files.write(files.record, {"access_token": "access-secret"})
    auth = _auth(files, TokenEndpoint(_token(2)))
    with structlog.testing.capture_logs() as logs:
        for _ in range(3):
            with pytest.raises(LoginNeededError):
                async with auth.admit():
                    pass
        status = auth.status()
    [logged] = [log["problem"] for log in logs if log["event"] == "openai_record_rejected"]
    assert logged.startswith(f"The sign-in record is {problem}: sign in again")
    assert (status.state, status.configured) == ("refused", True)
    assert problem in status.detail and "access-secret" not in status.detail
    # A good record replacing it is picked up.
    save_record(files, _record(files, access_token="access-9", signed_in_at=NOW))
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-9"


async def test_a_never_sent_refresh_backs_off_and_retries(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(httpx.ConnectError("down"), _token(2))
    clock = Clock()
    auth = _auth(files, endpoint, clock)
    async with auth.admit() as lease:
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
        with pytest.raises(TokenUnavailableError):  # still backing off: no new attempt
            await lease.bearer()
        assert len(endpoint.forms) == 1
        assert 30 <= auth._next_attempt_at - clock.now <= 37.5  # as long as a sent one
        clock.now = auth._next_attempt_at
        assert await lease.bearer() == "access-2"
    assert len(endpoint.forms) == 2


async def test_an_ambiguous_refresh_keeps_the_record_and_resends_the_same_token(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(
        httpx.ReadTimeout("no answer"), httpx.Response(502), httpx.Response(503), _token(2)
    )
    clock = Clock()
    alerts = RecordingAlerts()
    auth = _auth(files, endpoint, clock, alerts)
    async with auth.admit() as lease:
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
        assert load_record(files) == _record(files, expires_at=NOW - 1)
        assert 30 <= auth._next_attempt_at - clock.now <= 37.5
        clock.now = auth._next_attempt_at
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
        assert 60 <= auth._next_attempt_at - clock.now <= 75
        clock.now = auth._next_attempt_at
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
        assert 120 <= auth._next_attempt_at - clock.now <= 150
        clock.now = auth._next_attempt_at
        assert await lease.bearer() == "access-2"
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1"] * 4
    # One warning when the token lapsed, however many attempts failed.
    assert alerts.sent == [("warning", "ChatGPT Token Lapsed")]


async def test_a_non_terminal_refusal_is_retried(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(httpx.Response(429, json={"error": "slow_down"}), _token(2))
    clock = Clock()
    auth = _auth(files, endpoint, clock)
    async with auth.admit() as lease:
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
        clock.now = auth._next_attempt_at
        assert await lease.bearer() == "access-2"


@pytest.mark.parametrize(
    "body",
    [{"error": "invalid_grant"}, {"error": {"code": "refresh_token_reused", "message": "x"}}],
)
async def test_a_terminal_refusal_loses_the_chain_and_alerts(
    files: AuthFiles, body: dict[str, Any]
) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    alerts = RecordingAlerts()
    auth = _auth(files, TokenEndpoint(httpx.Response(400, json=body)), alerts=alerts)
    async with auth.admit() as lease:
        with pytest.raises(LoginNeededError, match="lost"):
            await lease.bearer()
    saved = load_record(files)
    assert saved is not None and saved.needs_sign_in
    assert alerts.sent == [("critical", "ChatGPT Sign-in Lost")]
    with pytest.raises(LoginNeededError):
        async with auth.admit():
            pass


def _disk_full(*args: Any) -> None:
    raise OSError(errno.ENOSPC, "No space left on device")


async def test_a_renewal_that_cant_be_saved_keeps_serving_the_new_token(
    files: AuthFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old refresh token is spent once the endpoint answers: a failed save keeps
    the renewal in memory, warns, and never resends the spent token."""
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(_token(2), _token(3))
    clock = Clock()
    alerts = RecordingAlerts()
    auth = _auth(files, endpoint, clock, alerts)
    monkeypatch.setattr("printer.harnesses.custom.openai_auth.save_record", _disk_full)
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-2"
        assert await lease.bearer() == "access-2"
    assert alerts.sent == [("warning", "ChatGPT Sign-in Not Saved")]
    assert len(endpoint.forms) == 1
    # Due again: the next refresh sends the renewed token, not the spent one on disk.
    clock.now += 3500
    async with auth.admit() as lease:
        await lease.bearer()
        await _join_flight(auth)
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1", "refresh-2"]


async def test_an_unsaved_renewal_leaves_the_lapse_warning_its_own_cooldown(
    files: AuthFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both warnings land: the failed save, then the renewed token lapsing while the
    endpoint stopped answering."""
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(_token(2), httpx.ReadTimeout("no answer"))
    clock = Clock()
    alerts = AlertManager("https://hooks.slack.com/services/T/B/X")
    auth = _auth(files, endpoint, clock, alerts)
    monkeypatch.setattr("printer.harnesses.custom.openai_auth.save_record", _disk_full)
    monkeypatch.setattr(alerts, "_dispatch", dispatch := AsyncMock())
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-2"
    clock.now += 3600
    async with auth.admit() as lease:
        with pytest.raises(TokenUnavailableError):
            await lease.bearer()
    await alerts.close()
    titles = [c.args[0] for c in dispatch.call_args_list]
    assert titles == ["ChatGPT Sign-in Not Saved", "ChatGPT Token Lapsed"]


async def test_a_lost_chain_alerts_even_when_it_cant_be_saved(
    files: AuthFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(httpx.Response(400, json={"error": "refresh_token_reused"}))
    alerts = RecordingAlerts()
    auth = _auth(files, endpoint, alerts=alerts)
    monkeypatch.setattr("printer.harnesses.custom.openai_auth.save_record", _disk_full)
    for _ in range(5):
        with pytest.raises(LoginNeededError):
            async with auth.admit() as lease:
                await lease.bearer()
    assert alerts.sent == [("critical", "ChatGPT Sign-in Lost")]
    assert len(endpoint.forms) == 1


async def _malformed_200(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"access_token": "a", "expires_in": "soon"})


@pytest.mark.parametrize(
    "failure",
    [httpx.DecodingError("bad gzip"), _malformed_200],
    ids=["decoding-error", "malformed-200"],
)
async def test_any_other_refresh_failure_is_ambiguous_with_backoff(
    files: AuthFiles, failure: TokenReply
) -> None:
    """Anything that fails after the send may have rotated the token: the record is
    kept, callers get a transient failure, and the next attempt waits."""
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(failure)
    clock = Clock()
    auth = _auth(files, endpoint, clock)
    for _ in range(3):
        with pytest.raises(TokenUnavailableError):
            async with auth.admit() as lease:
                await lease.bearer()
    assert len(endpoint.forms) == 1
    assert 30 <= auth._next_attempt_at - clock.now <= 60
    assert load_record(files) == _record(files, expires_at=NOW - 1)


async def test_a_refusal_logs_only_a_code_shaped_value(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    refusal = httpx.Response(400, json={"error": "unknown token refresh-1"})
    auth = _auth(files, TokenEndpoint(refusal))
    with structlog.testing.capture_logs() as logs, pytest.raises(TokenUnavailableError):
        async with auth.admit() as lease:
            await lease.bearer()
    assert [log["detail"] for log in logs if log["event"] == "openai_refresh_retry"] == [
        "unrecognised"
    ]


async def test_a_refresh_without_the_plan_scope_loses_the_chain(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    alerts = RecordingAlerts()
    auth = _auth(files, TokenEndpoint(_token(2, scope="openid offline_access")), alerts=alerts)
    with pytest.raises(LoginNeededError):
        async with auth.admit() as lease:
            await lease.bearer()
    assert alerts.sent == [("critical", "ChatGPT Sign-in Lost")]
    saved = load_record(files)
    assert saved is not None and saved.needs_sign_in


async def test_the_stored_expiry_counts_from_the_send(files: AuthFiles) -> None:
    save_record(files, _record(files, expires_at=NOW - 1))
    clock = Clock()

    async def slow(request: httpx.Request) -> httpx.Response:
        clock.now += 100  # the answer takes 100 s
        return _token(2)

    auth = _auth(files, TokenEndpoint(slow), clock)
    async with auth.admit() as lease:
        await lease.bearer()
    saved = load_record(files)
    assert saved is not None and saved.expires_at == NOW + 3600


async def test_a_401_after_another_process_refreshed_needs_no_post(files: AuthFiles) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(5))
    auth = _auth(files, endpoint)
    async with auth.admit() as lease:
        token = await lease.bearer()
        other = _record(files, access_token="access-2", refresh_token="refresh-2", refreshed_at=NOW)
        save_record(files, other)
        assert await lease.renew_after_401(token) is True
        assert await lease.bearer() == "access-2"
    assert endpoint.forms == []


async def test_a_token_renewed_for_a_401_isnt_renewed_again(files: AuthFiles) -> None:
    """A lapsed plan refuses every token: one refresh per token, not one per request."""
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(2), _token(3))
    clock = Clock()
    auth = _auth(files, endpoint, clock)
    for _ in range(3):
        async with auth.admit() as lease:
            token = await lease.bearer()
            if await lease.renew_after_401(token):
                assert await lease.renew_after_401(await lease.bearer()) is False
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1"]
    # A restored plan recovers within the longest backoff.
    clock.now += 301
    async with auth.admit() as lease:
        assert await lease.renew_after_401(await lease.bearer()) is True
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1", "refresh-2"]


async def test_an_import_over_a_working_sign_in_takes_effect_with_a_proof(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(7))
    auth = _auth(files, endpoint)
    auth.start()
    assert auth.status().state == "available"
    imported = _record(files, access_token="access-9", signed_in_at=NOW, refreshed_at=None)
    save_record(files, imported)
    with structlog.testing.capture_logs() as logs:
        assert auth.status().state == "available"
        await _join_flight(auth)
    assert "openai_startup_proof" in [log["event"] for log in logs]
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1"]
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-7"


async def test_a_missing_sign_in_shows_once_something_asks_for_it(files: AuthFiles) -> None:
    auth = _auth(files, TokenEndpoint(_token(2)))
    assert auth.status().configured is False
    with pytest.raises(LoginNeededError):
        async with auth.admit():
            pass
    status = auth.status()
    assert (status.detail, status.configured) == ("Not signed in", True)


async def test_a_lock_that_fails_backs_off(
    files: AuthFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unopenable(files: AuthFiles) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("printer.harnesses.custom.openai_auth.async_record_lock", unopenable)
    save_record(files, _record(files, expires_at=NOW - 1))
    clock = Clock()
    auth = _auth(files, TokenEndpoint(_token(2)), clock)
    for _ in range(3):
        with pytest.raises(TokenUnavailableError):
            async with auth.admit() as lease:
                await lease.bearer()
    assert auth._next_attempt_at > clock.now


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches any directory")
async def test_an_unsearchable_auth_dir_fails_gpt_runs_only(files: AuthFiles) -> None:
    """A root exec can leave auth/ root-owned: GPT runs fail, the server still boots."""
    save_record(files, _record(files))
    auth = _auth(files, TokenEndpoint(_token(2)))
    files.directory.chmod(0)
    try:
        with structlog.testing.capture_logs() as logs:
            auth.start()
            detail = auth.status().detail
            assert "PermissionError" in detail and "owner or permissions" in detail
            assert "sign in" not in detail
            with pytest.raises(LoginNeededError, match="owner or permissions"):
                async with auth.admit():
                    pass
    finally:
        files.directory.chmod(0o700)
    assert [log["event"] for log in logs].count("openai_record_rejected") == 1


async def test_an_import_inside_a_waiting_refresh_is_proved(files: AuthFiles) -> None:
    """The importer holds the lock while a due refresh waits on it: the refresh that
    then finds the unproven import proves it."""
    save_record(files, _record(files, expires_at=NOW - 1))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)
    auth.start()
    imported = _record(
        files,
        access_token="access-9",
        refresh_token="refresh-9",
        signed_in_at=NOW,
        refreshed_at=None,
    )
    with structlog.testing.capture_logs() as logs:
        async with auth.admit() as lease:
            with record_lock(files):
                waiting = asyncio.create_task(lease.bearer())
                await asyncio.sleep(0.1)
                save_record(files, imported)
            assert await waiting == "access-2"
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-9"]
    assert "openai_startup_proof" in [log["event"] for log in logs]


async def test_a_401_on_a_superseded_token_retries_with_the_newer_one(files: AuthFiles) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint)
    async with auth.admit() as lease:
        assert await lease.renew_after_401("access-1") is True
        # access-2 came from a 401's refresh; a newer sign-in supersedes it.
        save_record(files, _record(files, access_token="access-9", signed_in_at=NOW))
        assert await lease.renew_after_401("access-2") is True
        assert await lease.bearer() == "access-9"
    assert len(endpoint.forms) == 1


async def test_a_proof_that_failed_is_retried_by_the_next_request(files: AuthFiles) -> None:
    save_record(files, _record(files, refreshed_at=None))
    endpoint = TokenEndpoint(httpx.ConnectError("down"), _token(2))
    clock = Clock()
    auth = _auth(files, endpoint, clock)
    auth.start()
    await _join_flight(auth)
    clock.now = auth._next_attempt_at + 1
    async with auth.admit() as lease:
        assert await lease.bearer() == "access-1"  # still valid: the proof runs behind it
    await _join_flight(auth)
    assert len(endpoint.forms) == 2
    saved = load_record(files)
    assert saved is not None and saved.refreshed_at is not None


async def test_a_removed_record_signs_the_server_out(files: AuthFiles) -> None:
    save_record(files, _record(files))
    auth = _auth(files, TokenEndpoint(_token(2)))
    async with auth.admit():
        pass
    files.record.unlink()
    assert auth.status().detail == "Not signed in"
    with pytest.raises(LoginNeededError, match="Sign in with ChatGPT"):
        async with auth.admit():
            pass


async def test_an_unreadable_host_file_keeps_the_failure_on_the_gpt_path(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files))
    files.host.write_text("{not json")
    auth = _auth(files, TokenEndpoint(_token(2)))
    auth.start()
    assert auth.status().detail.startswith("The sign-in record is unreadable: sign in again")


# ── A token lasting a while ─────────────────────────────────────────────────


async def test_a_token_that_lasts_long_enough_is_handed_over_as_is(files: AuthFiles) -> None:
    save_record(files, _record(files))
    endpoint = TokenEndpoint(_token(2))
    auth = _auth(files, endpoint, Clock(NOW + 1000))
    assert await auth.token_lasting(600) == ("access-1", 2590)  # short of the margin
    assert endpoint.forms == []


async def test_a_token_lapsing_sooner_is_refreshed_once_for_every_caller(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files))
    clock = Clock(NOW + 3100)  # 500 s left: before the proactive refresh, short of 600
    gate = asyncio.Event()

    async def slow(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return _token(2)

    endpoint = TokenEndpoint(slow)
    auth = _auth(files, endpoint, clock)
    callers = [asyncio.create_task(auth.token_lasting(600)) for _ in range(4)]
    await asyncio.sleep(0.05)
    gate.set()
    assert set(await asyncio.gather(*callers)) == {("access-2", 3590)}
    assert [f["refresh_token"] for f in endpoint.forms] == ["refresh-1"]
    saved = load_record(files)
    assert saved is not None and saved.refresh_token == "refresh-2"


async def test_a_token_refreshed_by_another_process_needs_no_post(files: AuthFiles) -> None:
    save_record(files, _record(files))
    clock = Clock(NOW + 3100)
    endpoint = TokenEndpoint(_token(3))
    auth = _auth(files, endpoint, clock)
    assert auth.status().state == "available"  # loaded the old record
    renewed = _record(files, access_token="access-2", expires_at=NOW + 7000, refreshed_at=NOW)
    save_record(files, renewed)
    assert await auth.token_lasting(600) == ("access-2", 3890)
    assert endpoint.forms == []


async def test_a_refresh_that_doesnt_land_leaves_the_current_token_while_it_lasts(
    files: AuthFiles,
) -> None:
    save_record(files, _record(files))
    clock = Clock(NOW + 3100)
    endpoint = TokenEndpoint(httpx.ConnectError("down"), httpx.ConnectError("down"), _token(2))
    auth = _auth(files, endpoint, clock)
    assert await auth.token_lasting(600) == ("access-1", 490)
    assert await auth.token_lasting(600) == ("access-1", 490)  # backing off: no new attempt
    assert len(endpoint.forms) == 1
    # 5 s left, inside the margin a request treats as lapsed, and the next attempt fails too.
    clock.now = NOW + 3595
    with pytest.raises(TokenUnavailableError, match="isn't answering"):
        await auth.token_lasting(600)
    assert len(endpoint.forms) == 2
    clock.now = auth._next_attempt_at
    # A fresh token is the longest there is, even when shorter than asked.
    assert await auth.token_lasting(4000) == ("access-2", 3590)


async def test_a_token_lasting_needs_a_sign_in_that_still_holds(files: AuthFiles) -> None:
    endpoint = TokenEndpoint(httpx.Response(400, json={"error": "invalid_grant"}))
    auth = _auth(files, endpoint)
    with pytest.raises(LoginNeededError, match="Sign in with ChatGPT"):
        await auth.token_lasting(600)
    save_record(files, _record(files, expires_at=NOW + 100))
    with pytest.raises(LoginNeededError, match="lost"):
        await auth.token_lasting(600)
    with pytest.raises(LoginNeededError, match="lost"):
        await auth.token_lasting(0)
    assert len(endpoint.forms) == 1


# ── Usage-limit pause ───────────────────────────────────────────────────────


@pytest.fixture
def plan(files: AuthFiles) -> tuple[ChatGPTPlanAuth, Clock]:
    save_record(files, _record(files))
    clock = Clock()
    return _auth(files, TokenEndpoint(_token(2)), clock), clock


async def _refused(auth: ChatGPTPlanAuth) -> float:
    with pytest.raises(PlanPausedError) as caught:
        async with auth.admit():
            pass
    return caught.value.retry_after


async def test_a_cap_pauses_everyone_with_a_positive_wait(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    auth, clock = plan
    async with auth.admit() as lease:
        lease.capped()
    assert [await _refused(auth) for _ in range(3)] == [300.0] * 3
    clock.now += 200
    assert await _refused(auth) == 100.0
    assert auth.status().state == "capped"


async def test_simultaneous_caps_advance_the_step_once(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    auth, _ = plan
    async with auth.admit() as a, auth.admit() as b, auth.admit() as c:
        for lease in (a, b, c):
            lease.capped()
    assert auth._pause.caps == 1
    assert await _refused(auth) == 300.0


async def test_once_the_pause_runs_out_every_request_goes(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    """No probe: each request admitted once the wait ends reaches the plan, and their
    refusals of a limit that still holds advance the step once."""
    auth, clock = plan
    async with auth.admit() as lease:
        lease.capped()
    clock.now = auth._pause.until
    async with auth.admit() as a, auth.admit() as b:
        a.capped()
        b.capped()
    assert await _refused(auth) == 600.0


async def test_the_step_grows_until_a_response_completes(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    auth, clock = plan
    waits = []
    for _ in range(6):
        async with auth.admit() as lease:
            lease.capped()
        waits.append(await _refused(auth))
        clock.now = auth._pause.until + 1
    assert waits == [300.0, 600.0, 1200.0, 2400.0, 3600.0, 3600.0]
    async with auth.admit() as lease:
        lease.completed()
    async with auth.admit() as lease:
        lease.capped()
    assert await _refused(auth) == 300.0


async def test_a_pause_that_ran_out_reads_as_checking_until_a_response_completes(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    auth, clock = plan
    async with auth.admit() as lease:
        lease.capped()
    assert auth.status().detail == "Usage limit reached; next try in 5 min"
    clock.now = auth._pause.until + 1
    assert auth.status().detail == "Usage limit reached; checking whether it has reset"
    async with auth.admit() as lease:
        lease.completed()
    assert auth.status().state == "available"


async def test_a_response_admitted_before_a_cap_doesnt_reset_its_step(
    plan: tuple[ChatGPTPlanAuth, Clock],
) -> None:
    auth, clock = plan
    async with auth.admit() as early, auth.admit() as capped:
        capped.capped()
        early.completed()  # admitted before the cap: says nothing about the plan now
    clock.now = auth._pause.until + 1
    async with auth.admit() as lease:
        lease.capped()
    assert await _refused(auth) == 600.0


async def test_an_api_key_never_pauses() -> None:
    auth = ApiKeyAuth(SecretStr("k"), base_url="https://x/v1", web_search=True, user_agent="u")
    for _ in range(3):
        async with auth.admit() as lease:
            lease.capped()


def test_status_reflects_the_sign_in(files: AuthFiles) -> None:
    auth = _auth(files, TokenEndpoint(_token(2)))
    assert auth.status().state == "refused"
    save_record(files, _record(files))
    status = _auth(files, TokenEndpoint(_token(2))).status()
    assert (status.state, status.manage_url) == ("available", "https://chatgpt.com/settings/usage")
    save_record(files, replace(_record(files), needs_sign_in=True))
    assert _auth(files, TokenEndpoint(_token(2))).status().detail.startswith("Sign-in lost")
    assert json.loads(files.host.read_text())["ext_agent_host_id"].startswith("urn:uuid:")
