"""``Credentials``: the Claude sign-in and its health."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import structlog
from structlog.testing import capture_logs

from printer.support.alerts import AlertEvent, AlertManager
from printer.support.credentials import (
    Credential,
    Credentials,
    UsageLimit,
    credentials_from_env,
)
from printer.tracking.store import TrackingStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _sign_in(**state: object) -> tuple[Credentials, Credential]:
    cred = Credential(token="sk-ant-a", label="a", **state)  # type: ignore[arg-type]
    return Credentials(cred, base_cooldown_seconds=60.0, provider="Claude"), cred


def test_from_env_reads_the_token_and_its_label() -> None:
    assert Credentials.from_env({}) is None
    built = Credentials.from_env({"CLAUDE_CODE_OAUTH_TOKEN": " sk-ant-a "})
    assert built is not None
    assert built.env() == {
        "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a",
        "CLAUDE_CODE_OAUTH_LABEL": "subscription",
    }
    labeled = Credentials.from_env(
        {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CODE_OAUTH_LABEL": "me"}
    )
    assert labeled is not None
    assert labeled.status().label == "me"


def test_from_env_skips_a_token_that_is_not_one() -> None:
    with capture_logs() as logs:
        assert Credentials.from_env({"CLAUDE_CODE_OAUTH_TOKEN": "garbage"}) is None
    assert [e["event"] for e in logs] == ["credential_token_invalid"]


def test_env_is_what_from_env_reads() -> None:
    env = Credentials(Credential(token="sk-ant-a", label="me")).env()
    assert env == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CODE_OAUTH_LABEL": "me"}
    rebuilt = Credentials.from_env(env)
    assert rebuilt is not None
    assert rebuilt.env() == env


def test_from_env_builds_the_sign_in_with_its_cooldown() -> None:
    built = Credentials.from_env(
        {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-a", "CLAUDE_CREDENTIAL_COOLDOWN_SECONDS": "5"}
    )
    assert built is not None
    assert (built.provider, built._base_cooldown) == ("Claude", 5.0)


def test_credentials_from_env_is_empty_without_a_sign_in() -> None:
    assert credentials_from_env({}) == {}


async def test_acquire_hands_out_a_cooling_sign_in() -> None:
    credentials, cred = _sign_in()
    await credentials.mark_rate_limited(cred, now=NOW)

    assert await credentials.acquire("s1", now=NOW) is cred  # cooling: acquire never waits
    assert await credentials.acquire(now=NOW) is cred
    assert cred.last_used == NOW


async def test_a_cap_cools_and_escalates_and_a_success_clears() -> None:
    credentials, cred = _sign_in()
    await credentials.mark_rate_limited(cred, now=NOW)
    assert cred.cooldown_until == NOW + timedelta(seconds=60)
    assert not credentials.can_serve(now=NOW)
    assert credentials.seconds_until_available(now=NOW) == 60.0

    later = NOW + timedelta(seconds=61)
    await credentials.mark_rate_limited(cred, now=later)
    assert cred.cooldown_until == later + timedelta(seconds=120)

    await credentials.note_success(cred, now=later)
    assert cred.consecutive_caps == 0
    assert cred.cooldown_until is None
    assert credentials.can_serve(now=later)


async def test_a_capped_run_waits_out_the_cooldown_unless_the_sign_in_served_since() -> None:
    credentials, cred = _sign_in()
    log = structlog.get_logger()
    await credentials.mark_rate_limited(cred)
    with capture_logs() as logs:
        cooling = credentials.retry_delay(log, ceiling=3600)
        assert credentials.retry_delay(log, ceiling=30) == 30
        await credentials.note_success(cred)  # another session's run got through
        assert credentials.retry_delay(log, ceiling=3600) == 5
    assert 55 <= cooling <= 60
    assert [(e["event"], e.get("sleep_seconds")) for e in logs] == [
        ("credential_cooling", cooling),
        ("credential_cooling", 30),
        ("credential_recovered", None),
        ("credential_serving", None),
    ]


async def test_a_refusal_alerts_once_and_a_session_run_is_a_try() -> None:
    credentials, cred = _sign_in()
    credentials.alerts = alerts = MagicMock(spec=AlertManager)

    await credentials.mark_auth_rejected(cred, error="refused", now=NOW)
    await credentials.mark_auth_rejected(cred, error="refused", now=NOW)

    assert [c.args[0] for c in alerts.send_nowait.call_args_list] == [
        AlertEvent.CREDENTIALS_EXHAUSTED
    ]
    assert credentials.status(now=NOW).state == "refused"
    later = NOW + timedelta(minutes=5)
    assert await credentials.acquire(now=later) is cred
    assert cred.last_check_at == NOW  # a completion is no try
    assert await credentials.acquire("s1", now=later) is cred
    assert cred.last_check_at == later

    await credentials.note_success(cred, now=later)
    assert alerts.send_nowait.call_args.args[0] is AlertEvent.CREDENTIAL_RECOVERED
    assert credentials.status(now=later).state == "available"


async def test_a_restored_refusal_alerts_once(tracking_store: TrackingStore) -> None:
    """A refusal the store kept stands after a restart and tells the operator again,
    once: a run that meets it again doesn't repeat the alert."""
    cred = Credential(token="sk-ant-a", label="a")
    await tracking_store.save_credential(cred.fingerprint, "a", 0, NOW, "refused")
    credentials = Credentials(cred)
    credentials.alerts = alerts = MagicMock(spec=AlertManager)
    later = NOW + timedelta(hours=3)

    await credentials.bind_state_store(tracking_store, now=later)
    await credentials.mark_auth_rejected(cred, error="refused", now=later)

    (alert,) = alerts.send_nowait.call_args_list
    assert alert.args[:2] == (AlertEvent.CREDENTIALS_EXHAUSTED, "Claude Sign-in Refused")
    assert alert.args[2].endswith("\na — since Jan 01 00:00Z: refused")
    assert credentials.status(now=later).state == "refused"


async def test_a_run_capped_as_the_sign_in_turned_refused_retries_after_its_cooldown() -> None:
    credentials, cred = _sign_in()
    await credentials.mark_rate_limited(cred, now=NOW)
    await credentials.mark_auth_rejected(cred, error="refused", now=NOW)

    assert not credentials.can_serve(now=NOW)
    assert credentials.seconds_until_available(now=NOW) == 60.0


async def test_status_reports_cooling_as_capped() -> None:
    credentials, cred = _sign_in()
    await credentials.acquire("s1", now=NOW)

    row = credentials.status(now=NOW)
    assert (row.label, row.state, row.last_used) == ("a", "available", NOW)

    await credentials.mark_rate_limited(cred, now=NOW)
    capped = credentials.status(now=NOW)
    assert (capped.state, capped.available_at) == ("capped", NOW + timedelta(seconds=60))
    # Once the cooldown lapses the sign-in reads available.
    lapsed = credentials.status(now=NOW + timedelta(seconds=61))
    assert lapsed.state == "available"


_WEEKLY = UsageLimit("seven_day", NOW + timedelta(days=6))


async def test_a_caps_usage_limit_is_shown_until_its_reset_and_never_decides() -> None:
    """The provider's word on a cap stands past the short cooldown, for the operator
    to read; the next run and the retry clock run exactly as without it."""
    credentials, cred = _sign_in()
    await credentials.mark_rate_limited(cred, limit=_WEEKLY, now=NOW)
    capped = credentials.status(now=NOW)
    assert (capped.state, capped.usage_limit) == ("capped", _WEEKLY)

    lapsed = NOW + timedelta(seconds=61)
    row = credentials.status(now=lapsed)
    assert (row.state, row.available_at, row.usage_limit) == ("available", None, _WEEKLY)
    assert credentials.can_serve(now=lapsed)
    assert credentials.seconds_until_available(now=lapsed) == 0.0
    assert await credentials.acquire("s1", now=lapsed) is cred

    # A cap that names no limit leaves the last word; past its reset it no longer stands.
    await credentials.mark_rate_limited(cred, now=lapsed)
    assert (cred.usage_limit, cred.consecutive_caps) == (_WEEKLY, 2)
    reset = credentials.status(now=NOW + timedelta(days=6))
    assert reset.usage_limit is None


async def test_a_success_clears_the_usage_limit() -> None:
    credentials, cred = _sign_in()
    await credentials.mark_rate_limited(cred, limit=_WEEKLY, now=NOW)
    await credentials.note_success(cred, now=NOW)
    assert cred.usage_limit is None
    row = credentials.status(now=NOW)
    assert (row.state, row.usage_limit) == ("available", None)


def test_a_limit_with_no_reset_stands_until_a_success() -> None:
    assert UsageLimit("seven_day", None).stands(NOW + timedelta(days=365))
    assert not _WEEKLY.stands(NOW + timedelta(days=6))
