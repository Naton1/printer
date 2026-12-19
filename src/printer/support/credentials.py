"""The Claude sign-in and its health.

``Credentials`` hands every run the sign-in and keeps what the provider said about it:
a cap cools it down on an escalating ladder, a refusal (revoked, org-blocked, unbilled)
marks it refused until a live success clears it, and a success clears both. One
instance is built at startup and shared by every harness that runs on it.

Cooldowns are *soft hints*, never trusted reset times: ``acquire`` never sleeps or
blocks, and the escalating cooldown is a bounded probe interval that self-corrects on
the next live success.

A cap's ``UsageLimit`` is the provider's word on it (which limit, when it resets),
kept for the operator to read until a live success. Nothing decides on it: the reset
time it gives is shown, never waited for.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol, Self

import structlog
from structlog.stdlib import BoundLogger

from printer.config import merged_env
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.backoff import exponential_backoff
from printer.support.types import AgentHarnessType
from printer.support.utils import format_duration

logger = structlog.get_logger()

BASE_COOLDOWN_SECONDS = 60.0  # first cap; escalates per consecutive cap (configurable)
MAX_COOLDOWN_SECONDS = 3600.0  # 1h ceiling — only reached after a sustained cap streak
# The sign-in has served since it capped a run: that run's retry follows this soon.
RETRY_SOON_SECONDS = 5

TOKEN_PREFIX = "sk-ant-"
TOKEN_VAR = "CLAUDE_CODE_OAUTH_TOKEN"
LABEL_VAR = "CLAUDE_CODE_OAUTH_LABEL"
_COOLDOWN_VAR = "CLAUDE_CREDENTIAL_COOLDOWN_SECONDS"
DEFAULT_LABEL = "subscription"


@dataclass(frozen=True, slots=True)
class UsageLimit:
    """A usage limit the provider said refused a run: its own name for the limit
    (``seven_day``, ``five_hour``, …) and when it said the limit resets (UTC), each
    None when it didn't say."""

    kind: str | None
    resets_at: datetime | None

    def stands(self, now: datetime) -> bool:
        """Whether the provider's figure still holds: until the reset it gave, or with
        none given, until a live success clears it."""
        return self.resets_at is None or self.resets_at > now


@dataclass
class Credential:
    token: str
    label: str
    cooldown_until: datetime | None = None  # UTC; None == healthy
    last_used: datetime | None = None
    consecutive_caps: int = 0  # escalating cooldown; reset on success
    # Start of the current refusal episode (the provider rejected the credential
    # itself); None == accepted. Independent of the cap fields above.
    refused_since: datetime | None = None
    refusal_error: str | None = None  # provider's text, for the operator only
    # When a session's run last tried it while refused, the refusal itself being the
    # first try; None while accepted, and after a restart until a run tries it.
    last_check_at: datetime | None = None
    # What the provider said of the latest cap that named its limit, for the operator
    # only; cleared by a live success. Not persisted.
    usage_limit: UsageLimit | None = None

    @property
    def fingerprint(self) -> str:
        """Stable identity for persisted state. Keyed off the token, not the label,
        which the operator can edit: a replaced token reads as a fresh sign-in."""
        return hashlib.sha256(self.token.encode()).hexdigest()[:16]

    @property
    def is_refused(self) -> bool:
        return self.refused_since is not None

    def is_healthy(self, *, now: datetime) -> bool:
        return self.cooldown_until is None or self.cooldown_until <= now


CredentialState = Literal["available", "capped", "refused"]


@dataclass(frozen=True, slots=True)
class CredentialStatus:
    """A read-only view of the sign-in. ``available_at`` is its cooldown's end while it
    is ``capped``. ``last_check_at`` is when a run last tried it while ``refused``.
    ``usage_limit`` is the provider's word on its latest cap while that stands; nothing
    decides on it."""

    label: str
    fingerprint: str
    state: CredentialState
    available_at: datetime | None
    consecutive_caps: int
    refused_since: datetime | None
    refusal_error: str | None
    last_check_at: datetime | None
    last_used: datetime | None
    usage_limit: UsageLimit | None


@dataclass(frozen=True, slots=True)
class SavedCredential:
    """A credential's persisted provider evidence: its cap streak, its refusal, and when
    the row was last written."""

    consecutive_caps: int
    updated_at: datetime
    refused_since: datetime | None
    refusal_error: str | None


class CredentialStateStore(Protocol):
    """Durable provider evidence per credential, keyed by ``Credential.fingerprint``.

    Holds what the provider said — caps in a row, an open refusal — never Printer's own
    timer: a saved cooldown is not evidence the upstream cap still holds, so the
    sign-in is re-probed live after every restart."""

    async def load_credentials(self) -> Mapping[str, SavedCredential]: ...

    async def save_credential(
        self,
        fingerprint: str,
        label: str,
        consecutive_caps: int,
        refused_since: datetime | None,
        refusal_error: str | None,
    ) -> None: ...


def _base_cooldown_from(source: Mapping[str, str | None]) -> float:
    """The first rung of the cap ladder: ``CLAUDE_CREDENTIAL_COOLDOWN_SECONDS``, else
    the default."""
    raw = (source.get(_COOLDOWN_VAR) or "").strip()
    if not raw:
        return BASE_COOLDOWN_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    # Reject non-positive / non-finite: a 0/negative cooldown would leave a
    # just-capped sign-in "healthy" and hammer it; 'nan' would crash timedelta.
    if not (math.isfinite(value) and value > 0):
        logger.warning("credential_cooldown_invalid", value=raw)
        return BASE_COOLDOWN_SECONDS
    return value


class Credentials:
    """The Claude sign-in every run uses, and its health.

    ``from_env`` reads it from ``CLAUDE_CODE_OAUTH_TOKEN``."""

    def __init__(
        self,
        credential: Credential,
        *,
        base_cooldown_seconds: float = BASE_COOLDOWN_SECONDS,
        provider: str = "",
    ) -> None:
        self._cred = credential
        self._base_cooldown = base_cooldown_seconds
        self.provider = provider
        self._lock = asyncio.Lock()
        self._state: CredentialStateStore | None = None
        self._log = logger.bind(component="credentials")
        # Where a refusal and its end reach the operator; the host's, set at its start.
        self.alerts: AlertManager = NOOP_ALERTS

    # ── Configuration ─────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls, source: Mapping[str, str | None]) -> Self | None:
        """The sign-in *source* configures (``CLAUDE_CODE_OAUTH_TOKEN``, labeled by
        ``CLAUDE_CODE_OAUTH_LABEL``), or None when it configures none. A token that
        isn't an ``sk-ant-`` token is skipped with a warning."""
        token = (source.get(TOKEN_VAR) or "").strip()
        if not token:
            return None
        if not token.startswith(TOKEN_PREFIX):
            logger.warning("credential_token_invalid", var=TOKEN_VAR)
            return None
        label = (source.get(LABEL_VAR) or "").strip() or DEFAULT_LABEL
        return cls(
            Credential(token=token, label=label),
            base_cooldown_seconds=_base_cooldown_from(source),
            provider="Claude",
        )

    def env(self) -> dict[str, str]:
        """The variables that configure this sign-in, as ``from_env`` reads them."""
        return {TOKEN_VAR: self._cred.token, LABEL_VAR: self._cred.label}

    # ── Runs ──────────────────────────────────────────────────────────────────

    async def acquire(
        self, session_id: str | None = None, *, now: datetime | None = None
    ) -> Credential:
        """The sign-in for this run, stamped as used. Never sleeps or blocks: the
        caller decides whether to wait. A session's run on a refused sign-in is a try
        at it; a one-shot completion (``session_id=None``) is not, since only a run's
        success clears a refusal."""
        async with self._lock:
            now = now or datetime.now(UTC)
            cred = self._cred
            cred.last_used = now
            if session_id is not None and cred.is_refused:
                cred.last_check_at = now
            return cred

    def retry_delay(self, log: BoundLogger, *, ceiling: float) -> int:
        """Seconds a run the provider just capped waits before its retry: a few when the
        sign-in has served since, else the rest of its cooldown, at most *ceiling*. A
        probe interval, not a verdict: the retry's live answer decides."""
        if self.can_serve():
            log.info("credential_serving")
            return RETRY_SOON_SECONDS
        seconds = max(1, int(min(self.seconds_until_available(), ceiling)))
        log.warning("credential_cooling", sleep_seconds=seconds)
        return seconds

    # ── What the provider said ────────────────────────────────────────────────

    async def bind_state_store(
        self, store: CredentialStateStore, *, now: datetime | None = None
    ) -> None:
        """Make provider evidence durable: restore saved state, then write through on change.

        A restored cap streak never makes the sign-in wait: its cooldown comes back
        already over, so the first attempt after a restart probes live rather than
        waiting out a timer we have no evidence is still in force. What the streak buys
        is a continuous escalation ladder: a still-capped sign-in cools at the rung it
        had reached instead of starting over at the base.

        A restored refusal stands until a run succeeds, and the operator is told again
        that the sign-in is refused."""
        async with self._lock:
            now = now or datetime.now(UTC)
            cred = self._cred
            saved = (await store.load_credentials()).get(cred.fingerprint)
            if saved is not None and saved.consecutive_caps > 0:
                cred.consecutive_caps = saved.consecutive_caps
                cred.cooldown_until = min(saved.updated_at, now)
            if saved is not None and saved.refused_since is not None:
                cred.refused_since = saved.refused_since
                cred.refusal_error = saved.refusal_error
                self._alert_refused(cred, saved.refused_since)
            self._state = store
        self._log.info(
            "credential_state_restored",
            label=cred.label,
            consecutive_caps=cred.consecutive_caps,
            refused_since=cred.refused_since.isoformat() if cred.refused_since else None,
        )

    async def _persist(self, cred: Credential) -> None:
        """Write a credential's evidence through to durable state. Bookkeeping only —
        a storage failure must never fail the cycle that triggered it."""
        if self._state is None:
            return
        try:
            await self._state.save_credential(
                cred.fingerprint,
                cred.label,
                cred.consecutive_caps,
                cred.refused_since,
                cred.refusal_error,
            )
        except Exception:
            self._log.warning("credential_state_save_failed", label=cred.label, exc_info=True)

    async def mark_rate_limited(
        self, cred: Credential, *, limit: UsageLimit | None = None, now: datetime | None = None
    ) -> None:
        """Cool *cred* after a cap with a bounded escalating cooldown
        (60s, 2m, 4m, … capped at 1h).

        Escalates only on a *fresh* cap (*cred* currently healthy): sessions share a
        sign-in, so a burst of concurrent agents can all cap it at once (e.g. every
        session's roles resuming together after a deploy), and counting each would
        rocket the cooldown to the ceiling for one transient episode. A still-cooling
        sign-in keeps its cooldown; genuine persistence re-escalates on the next probe
        cycle, once it has recovered and is capped again.

        A cap on a refused sign-in means the provider accepts it again: the refusal
        clears and it is capped instead.

        *limit* is what the provider said of this cap, kept for the operator; a cap
        that names none leaves the last one in place."""
        async with self._lock:
            now = now or datetime.now(UTC)
            if limit is not None:
                cred.usage_limit = limit
            since = self._clear_refusal(cred, now=now)
            if self._cool(cred, now=now) or since is not None:
                await self._persist(cred)
            if since is not None:
                self._alert_readmitted(cred, since, "A live run hit a usage cap", now)

    async def mark_auth_rejected(
        self, cred: Credential, *, error: str, now: datetime | None = None
    ) -> None:
        """The provider refused the credential itself — revoked, org-blocked, unbilled.

        Marks it refused until a live success clears it and tells the operator, once
        per refusal. Its cap streak and cooldown are left alone. ``error`` is what the
        operator is told."""
        async with self._lock:
            now = now or datetime.now(UTC)
            if cred.refused_since is None:
                cred.refused_since = now
                cred.last_check_at = now
                cred.refusal_error = error
                self._log.warning("credential_refused", label=cred.label, error=error)
                await self._persist(cred)
                self._alert_refused(cred, now)
            elif error != cred.refusal_error:
                cred.refusal_error = error
                await self._persist(cred)

    def _cool(self, cred: Credential, *, now: datetime) -> bool:
        """Escalate *cred*'s cooldown one rung when it is healthy; leave it alone while
        it cools. Returns whether it escalated. Caller holds the lock and persists."""
        if not cred.is_healthy(now=now):
            return False
        cred.consecutive_caps += 1
        seconds = exponential_backoff(
            cred.consecutive_caps,
            base_seconds=self._base_cooldown,
            max_seconds=MAX_COOLDOWN_SECONDS,
        )
        cred.cooldown_until = now + timedelta(seconds=seconds)
        self._log.warning(
            "credential_cooldown",
            label=cred.label,
            reason="rate_limit",
            consecutive_caps=cred.consecutive_caps,
            cooldown_seconds=int(seconds),
        )
        return True

    def _clear_refusal(self, cred: Credential, *, now: datetime) -> datetime | None:
        """End a refusal episode; returns its start, or None when there was none.
        Caller holds the lock and persists."""
        since = cred.refused_since
        if since is None:
            return None
        cred.refused_since = None
        cred.refusal_error = None
        cred.last_check_at = None
        self._log.info(
            "credential_readmitted",
            label=cred.label,
            after=format_duration(int((now - since).total_seconds())),
        )
        return since

    async def note_success(self, cred: Credential, *, now: datetime | None = None) -> None:
        """The sign-in just served → clear its cooldown, its refusal, its usage limit
        and the escalation counter. This is where escalation resets — never in
        ``acquire``."""
        async with self._lock:
            if (
                cred.consecutive_caps == 0
                and cred.cooldown_until is None
                and cred.usage_limit is None
                and not cred.is_refused
            ):
                return
            now = now or datetime.now(UTC)
            since = self._clear_refusal(cred, now=now)
            cred.consecutive_caps = 0
            cred.cooldown_until = None
            cred.usage_limit = None
            self._log.info("credential_recovered", label=cred.label)
            await self._persist(cred)
            if since is not None:
                self._alert_readmitted(cred, since, "A live run succeeded", now)

    # ── Telling the operator ──────────────────────────────────────────────────

    def _alert_refused(self, cred: Credential, since: datetime) -> None:
        """The provider refuses the sign-in, as it has since *since*: no Claude run can
        be served until the operator fixes it. Keeps the alert cooldown, so a sign-in
        that flaps can't alert every few minutes."""
        self.alerts.send_nowait(
            AlertEvent.CREDENTIALS_EXHAUSTED,
            "Claude Sign-in Refused",
            "The provider refuses the Claude sign-in, so Claude sessions can't run until "
            "it is fixed on claude.ai or its token is replaced.\n"
            f"{cred.label} — since {since:%b %d %H:%MZ}: {cred.refusal_error or 'refused'}",
            severity="critical",
            link_path="/ops#accounts",
        )

    def _alert_readmitted(self, cred: Credential, since: datetime, how: str, now: datetime) -> None:
        """The refusal that began at *since* is over: *how* says what showed it."""
        refused_for = format_duration(int((now - since).total_seconds()))
        until = cred.cooldown_until
        capped = f" (capped, next try {until:%H:%MZ})" if until is not None and until > now else ""
        self.alerts.send_nowait(
            AlertEvent.CREDENTIAL_RECOVERED,
            "Claude Sign-in Back",
            f"Sign-in: {cred.label}\n{how} after {refused_for} refused; back in service{capped}.",
            severity="info",
            skip_cooldown=True,  # once per refusal already
            link_path="/ops#accounts",
        )

    # ── Lock-free tolerant reads (retry decisions, status) ────────────────────

    def can_serve(self, *, now: datetime | None = None) -> bool:
        """Whether the sign-in can serve a run now: neither refused nor cooling."""
        now = now or datetime.now(UTC)
        return not self._cred.is_refused and self._cred.is_healthy(now=now)

    def seconds_until_available(self, *, now: datetime | None = None) -> float:
        """Seconds until the sign-in comes off cooldown; 0 when it isn't cooling."""
        now = now or datetime.now(UTC)
        until = self._cred.cooldown_until
        return max(0.0, (until - now).total_seconds()) if until is not None else 0.0

    def status(self, *, now: datetime | None = None) -> CredentialStatus:
        """The sign-in's state, as the operator's views show it."""
        now = now or datetime.now(UTC)
        cred = self._cred
        state: CredentialState
        if cred.is_refused:
            state = "refused"
        elif cred.is_healthy(now=now):
            state = "available"
        else:
            state = "capped"
        limit = cred.usage_limit
        return CredentialStatus(
            label=cred.label,
            fingerprint=cred.fingerprint,
            state=state,
            available_at=cred.cooldown_until if state == "capped" else None,
            consecutive_caps=cred.consecutive_caps,
            refused_since=cred.refused_since,
            refusal_error=cred.refusal_error,
            last_check_at=cred.last_check_at,
            last_used=cred.last_used,
            usage_limit=limit if limit is not None and limit.stands(now) else None,
        )


# ── Loading ───────────────────────────────────────────────────────────────────

type HarnessCredentials = Mapping[AgentHarnessType, Credentials]


def credentials_from_env(
    source: Mapping[str, str | None] | None = None,
) -> dict[AgentHarnessType, Credentials]:
    """The sign-in *source* configures (``.env`` merged under ``os.environ`` by
    default), keyed by the harness that runs on it; empty when it configures none."""
    creds = Credentials.from_env(merged_env() if source is None else source)
    return {AgentHarnessType.CLAUDE_AGENT_SDK: creds} if creds is not None else {}
