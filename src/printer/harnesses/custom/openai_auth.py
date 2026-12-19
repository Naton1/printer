"""How the custom harness signs OpenAI requests: a ChatGPT plan sign-in or an API key.

One auth object per server process, shared by every session, role run, background
subagent and the page summarizer. Each provider request holds one lease for all its
attempts: :meth:`OpenAIAuth.admit` hands it out (or refuses while the plan is paused
or no sign-in exists), :meth:`Lease.bearer` gives each attempt a valid token, and
:meth:`Lease.capped` and :meth:`Lease.completed` tell the usage-limit pause how it
went.

A ChatGPT sign-in (:mod:`.openai_record`) renews itself here, in the server process:
one refresh attempt at a time, serialized across processes by a ``flock``. A refresh
whose outcome is unknown keeps the credential and resends the same token after a
pause; only a terminal refresh code declares the chain lost.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from importlib.metadata import version
from typing import Any

import httpx
import structlog
from filelock import Timeout
from pydantic import SecretStr

from printer.config import OPENAI_API_BASE_URL, OpenAIAuthMode, Settings
from printer.harnesses.custom._http import json_or_none, request_id
from printer.harnesses.custom.openai_record import (
    MANAGE_USAGE_URL,
    PLAN_SCOPE,
    SIGN_IN_HINT,
    TOKEN_URL,
    AuthFiles,
    RecordError,
    SignInRecord,
    async_record_lock,
    default_auth_files,
    load_host,
    load_record,
    optional_float,
    refusal_code,
    save_record,
)
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.backoff import backoff, exponential_backoff
from printer.support.credentials import CredentialState

logger = structlog.get_logger()

# Refresh codes that mean the refresh token is gone for good.
TERMINAL_REFRESH_CODES = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
        "invalid_client",
    }
)
# An access token this close to expiry counts as lapsed.
_LAPSE_MARGIN_SECONDS = 10.0
_CLOSE_WAIT_SECONDS = 10.0
_REFRESH_TIMEOUT = httpx.Timeout(30.0, read=120.0)
# A refresh that didn't land is resent, with the same token, after 30 s doubling to
# 5 min: one that was sent may still be finishing server-side.
_RETRY_BASE_SECONDS = 30.0
_RETRY_MAX_SECONDS = 300.0
# A usage limit pauses the plan 5 min, doubling to 60 while refusals continue.
_PAUSE_BASE_SECONDS = 300.0
_PAUSE_MAX_SECONDS = 3600.0

_LOST = f"The ChatGPT sign-in was lost. {SIGN_IN_HINT}"
_UNANSWERED = "the ChatGPT token endpoint isn't answering"
_SIGN_IN_AGAIN = "sign in again (`printer setup`, or `printer openai-auth import`)"
_UNREADABLE = f"The sign-in record is unreadable: {_SIGN_IN_AGAIN}"
_FOREIGN = f"The sign-in record is for another machine: {_SIGN_IN_AGAIN}"


class LoginNeededError(Exception):
    """No usable ChatGPT sign-in; the message says how to sign in."""


class PlanPausedError(Exception):
    """The plan hit its usage limit; new requests wait ``retry_after`` seconds."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"ChatGPT plan paused for {retry_after:.0f}s after a usage limit")
        self.retry_after = retry_after


class TokenUnavailableError(Exception):
    """The access token lapsed and no refresh has landed: a transient failure."""


# ── Interface ───────────────────────────────────────────────────────────────


class Lease(abc.ABC):
    """One provider request's hold on the auth, across all of its attempts."""

    @abc.abstractmethod
    async def bearer(self) -> str:
        """A valid token for the next attempt, refreshing when due. Raises
        ``LoginNeededError`` or ``TokenUnavailableError``."""

    @abc.abstractmethod
    async def renew_after_401(self, rejected: str) -> bool:
        """Replace *rejected* after a 401: True when a new token is ready, False when
        none will come (the 401 is final). Raises ``TokenUnavailableError``."""

    def capped(self, *, request_id: str | None = None) -> None:
        """The request hit the plan's usage limit."""
        return

    def completed(self) -> None:
        """A response completed: the plan answered in full."""
        return


@dataclass(frozen=True)
class AuthStatus:
    """One line of the auth's state for the dashboard and ``ctl status``."""

    label: str
    state: CredentialState
    detail: str
    manage_url: str | None = None
    # False when there is no sign-in and nothing has tried to use one: no status line.
    configured: bool = True


class OpenAIAuth(abc.ABC):
    """The endpoint the custom harness calls and how it signs requests."""

    base_url: str
    # API-key spend (True) or plan usage (False).
    billed: bool
    # Whether the hosted web_search tool is offered (also gated by the research tools).
    web_search: bool
    # Whether function tools go out grouped in one namespace, the shape the plan route
    # documents, rather than top-level.
    namespaced_tools: bool
    # Tokens: every model's context window when set, over the built-in table.
    context_window: int | None
    user_agent: str

    @abc.abstractmethod
    def admit(self) -> contextlib.AbstractAsyncContextManager[Lease]:
        """A lease for one provider request. Raises ``PlanPausedError`` while the plan is
        paused and ``LoginNeededError`` when there is no usable sign-in, without network."""

    @abc.abstractmethod
    def status(self) -> AuthStatus: ...

    def start(self) -> None:
        """Begin background work (the startup proof). Needs a running loop."""
        return

    async def aclose(self) -> None:
        return


# ── API key ─────────────────────────────────────────────────────────────────


class _KeyLease(Lease):
    def __init__(self, key: str) -> None:
        self._key = key

    async def bearer(self) -> str:
        return self._key

    async def renew_after_401(self, rejected: str) -> bool:
        return False


class ApiKeyAuth(OpenAIAuth):
    """An API key: billed, never paused, a 401 is final."""

    billed = True
    namespaced_tools = False

    def __init__(
        self,
        api_key: SecretStr,
        *,
        base_url: str,
        web_search: bool,
        user_agent: str,
        context_window: int | None = None,
    ) -> None:
        self._key = api_key
        self.base_url = base_url
        self.web_search = web_search
        self.context_window = context_window
        self.user_agent = user_agent

    @contextlib.asynccontextmanager
    async def admit(self) -> AsyncIterator[Lease]:
        yield _KeyLease(self._key.get_secret_value())

    def status(self) -> AuthStatus:
        if self.base_url != OPENAI_API_BASE_URL:
            # Whether another endpoint bills its key isn't known: a local server doesn't.
            return AuthStatus(
                label="API key", state="available", detail=f"every run goes to {self.base_url}"
            )
        return AuthStatus(
            label="API key (billed)", state="available", detail=f"every run bills {self.base_url}"
        )


# ── Usage-limit pause ───────────────────────────────────────────────────────


class _PlanPause:
    """After a usage-limit refusal every plan request waits, 5 min doubling to 60 while
    refusals continue; once the wait runs out, requests go again. A response that
    completes after it resets the step."""

    def __init__(self, clock: Callable[[], float], log: structlog.stdlib.BoundLogger) -> None:
        self._clock = clock
        self._log = log
        self.until = 0.0
        # Refusals since the last completed response: the step they earned.
        self.caps = 0

    def check(self) -> None:
        if (wait := self.until - self._clock()) > 0:
            raise PlanPausedError(wait)

    def capped(self, request_id: str | None) -> None:
        if self._clock() < self.until:
            return  # another refusal of the limit that started this wait
        self.caps += 1
        wait = exponential_backoff(
            self.caps, base_seconds=_PAUSE_BASE_SECONDS, max_seconds=_PAUSE_MAX_SECONDS
        )
        self.until = self._clock() + wait
        self._log.warning(
            "openai_plan_paused",
            pause_seconds=wait,
            request_id=request_id,
            message=(
                "Usage limit reached. Review your plan or this app's limit in "
                f"ChatGPT settings → Usage ({MANAGE_USAGE_URL})."
            ),
        )

    def completed(self) -> None:
        if self._clock() >= self.until:  # one finishing inside a wait began before it
            self.caps = 0


# ── ChatGPT plan ────────────────────────────────────────────────────────────


class _PlanLease(Lease):
    def __init__(self, auth: ChatGPTPlanAuth) -> None:
        self._auth = auth

    async def bearer(self) -> str:
        return await self._auth._bearer()

    async def renew_after_401(self, rejected: str) -> bool:
        return await self._auth._renew(rejected)

    def capped(self, *, request_id: str | None = None) -> None:
        self._auth._pause.capped(request_id)

    def completed(self) -> None:
        self._auth._pause.completed()


class ChatGPTPlanAuth(OpenAIAuth):
    """A ChatGPT plan sign-in, renewed in this process and serialized across processes.

    One refresh runs at a time, and none starts while a failed one backs off. One starts:
    - in the background, when a request finds the token due (``refresh_due_at``), or
      when the server loads a record this host never refreshed (the startup proof);
    - and is waited for, when a request finds the token lapsed, the server refuses it
      (a 401), or ``token_lasting`` needs more than it has left.
    Under the record lock it re-reads the record and sends only if that is still due or
    still holds the token being replaced: another process's refresh is used, not repeated.
    """

    base_url = OPENAI_API_BASE_URL
    billed = False
    namespaced_tools = True

    def __init__(
        self,
        files: AuthFiles,
        *,
        web_search: bool,
        user_agent: str,
        context_window: int | None = None,
        alerts: AlertManager = NOOP_ALERTS,
        http: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._files = files
        self.web_search = web_search
        self.context_window = context_window
        self.user_agent = user_agent
        self._alerts = alerts
        self._http = http
        self._clock = clock
        self._log = logger.bind(component="openai_auth")
        self._pause = _PlanPause(clock, self._log)
        self._record: SignInRecord | None = None
        # Why the record on disk isn't in use, and the file version last read, so an
        # unchanged file is neither re-read nor re-logged.
        self._problem: str | None = None
        self._seen: tuple[int, int, int] | None = None
        # The token a refresh answered a 401 with, and when: refused too, it's renewed
        # again only after the longest refresh backoff.
        self._renewed_for_401: tuple[str, float] | None = None
        # Something asked for a token while there was no sign-in.
        self._wanted = False
        self._flight: asyncio.Task[None] | None = None
        self._next_attempt_at = 0.0
        self._failures = 0
        self._lapse_alerted = False
        self._proofs = False

    # ── OpenAIAuth ──────────────────────────────────────────────────────

    @contextlib.asynccontextmanager
    async def admit(self) -> AsyncIterator[Lease]:
        record = self._reload()
        if record is None:
            self._wanted = True
            raise LoginNeededError(self._problem or SIGN_IN_HINT)
        if record.needs_sign_in:
            raise LoginNeededError(_LOST)
        self._pause.check()
        yield _PlanLease(self)

    def status(self) -> AuthStatus:
        record = self._reload()
        label = "ChatGPT plan"
        if record is None:
            if self._problem is not None:
                return AuthStatus(label, "refused", self._problem)
            return AuthStatus(label, "refused", "Not signed in", configured=self._wanted)
        if record.needs_sign_in:
            return AuthStatus(label, "refused", "Sign-in lost: sign in again")
        if self._pause.caps:
            wait = self._pause.until - self._clock()
            detail = (
                f"Usage limit reached; next try in {wait / 60:.0f} min"
                if wait > 0
                else "Usage limit reached; checking whether it has reset"
            )
            return AuthStatus(label, "capped", detail, MANAGE_USAGE_URL)
        return AuthStatus(
            label, "available", f"Using ChatGPT plan ({record.email})", MANAGE_USAGE_URL
        )

    def start(self) -> None:
        """Enable the startup proof and load the record: a record this host never
        refreshed gets one refresh in the background, which proves it owns the chain."""
        self._proofs = True
        if (record := self._reload()) is not None:
            self._prove(record)

    async def aclose(self) -> None:
        flight = self._flight
        if flight is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(flight), _CLOSE_WAIT_SECONDS)
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # ── Tokens ──────────────────────────────────────────────────────────

    async def token_lasting(self, seconds: float) -> tuple[str, float]:
        """An access token and how long it stays valid, short of the lapse margin:
        refreshed first, in the same single flight as every other refresh, when the
        current one lapses within *seconds*, or the current one still if that refresh
        doesn't land. Keep *seconds* under a fresh token's life, or every call
        refreshes. Raises ``LoginNeededError``, or ``TokenUnavailableError`` when none
        is valid now."""
        record = self._reload()
        if record is None:
            raise LoginNeededError(self._problem or SIGN_IN_HINT)
        if record.needs_sign_in:
            raise LoginNeededError(_LOST)
        if self._left(record) <= seconds:
            await self._join_or_start(replacing=record.access_token)
            record = self._usable()
        if (left := self._left(record)) <= 0:
            raise TokenUnavailableError(_UNANSWERED)
        return record.access_token, left

    def _reload(self) -> SignInRecord | None:
        """The record in use after re-reading the file if it changed, so an import or a
        fresh sign-in takes effect without a restart. Adopting a record this host never
        refreshed starts its proof."""
        try:
            st = os.stat(self._files.record)
        except FileNotFoundError:
            # Removed: signed out.
            self._record = self._problem = self._seen = None
            return None
        except OSError as e:
            # An auth dir this process can't search fails GPT runs alone, never the
            # server's boot. Forgetting the version re-reads the file once it recovers.
            self._seen = None
            self._reject(self._unreachable(e), error=type(e).__name__)
            return self._record
        version_key = (st.st_ino, st.st_mtime_ns, st.st_size)
        if version_key == self._seen:
            return self._record
        self._seen = version_key
        try:
            disk = load_record(self._files)
            host = load_host(self._files)
        except RecordError as e:
            self._reject(_UNREADABLE, error=type(e).__name__)
            return self._record
        except OSError as e:
            self._reject(self._unreachable(e), error=type(e).__name__)
            return self._record
        self._problem = None
        if disk is None or not _supersedes(disk, self._record):
            return self._record
        if disk.ext_agent_host_id != host.ext_agent_host_id:
            self._reject(_FOREIGN)
            return self._record
        self._adopt(disk)
        return self._record

    def _unreachable(self, error: OSError) -> str:
        """The fix for sign-in files this process can't read: signing in again can't."""
        return (
            f"The sign-in files can't be read ({type(error).__name__}): fix the owner or "
            f"permissions of {self._files.directory} (a root-owned auth/ is the usual cause)"
        )

    def _reject(self, problem: str, **log: str) -> None:
        if problem != self._problem:
            self._log.error("openai_record_rejected", problem=problem, **log)
        self._problem = problem

    def _adopt(self, record: SignInRecord) -> None:
        self._record = record
        self._reset_retry_state()
        self._prove(record)

    def _prove(self, record: SignInRecord) -> None:
        if not record.needs_sign_in and self._unproven(record):
            self._start_refresh()

    def _unproven(self, record: SignInRecord) -> bool:
        """Never refreshed on this host, with proofs on (``start()``): its first refresh
        proves the chain is this host's."""
        return self._proofs and record.refreshed_at is None

    def _reset_retry_state(self) -> None:
        self._failures = 0
        self._next_attempt_at = 0.0
        self._lapse_alerted = False

    async def _bearer(self) -> str:
        record = self._reload()
        if record is None or record.needs_sign_in:
            raise LoginNeededError(SIGN_IN_HINT)
        if self._left(record) > 0:
            if self._refresh_due(record):
                self._start_refresh()  # in the background: this token still serves
            return record.access_token
        await self._join_or_start()
        record = self._usable()
        if self._left(record) > 0:
            return record.access_token
        self._alert_lapse()
        raise TokenUnavailableError(_UNANSWERED)

    def _left(self, record: SignInRecord) -> float:
        """How long *record*'s access token stays usable: to its expiry, less the margin."""
        return record.expires_at - _LAPSE_MARGIN_SECONDS - self._clock()

    async def _renew(self, rejected: str) -> bool:
        record = self._reload()
        if record is None or record.needs_sign_in:
            return False
        if record.access_token != rejected:
            return True
        if self._renewed_recently(rejected):
            return False
        if not await self._join_or_start(replacing=rejected):
            raise TokenUnavailableError(_UNANSWERED)
        try:
            record = self._usable()
        except LoginNeededError:
            return False
        if record.access_token == rejected:
            raise TokenUnavailableError(_UNANSWERED)
        self._renewed_for_401 = (record.access_token, self._clock())
        return True

    def _renewed_recently(self, token: str) -> bool:
        """Whether *token* came from a 401's refresh within the longest backoff: refused
        too, the refusal isn't about the token (a lapsed plan), so another refresh would
        only rotate the chain."""
        if self._renewed_for_401 is None:
            return False
        renewed, at = self._renewed_for_401
        return token == renewed and self._clock() < at + _RETRY_MAX_SECONDS

    async def _join_or_start(self, *, replacing: str | None = None) -> bool:
        """Wait for the refresh running, or a new one unless backing off; False when
        neither ran."""
        if (flight := self._start_refresh(replacing=replacing)) is None:
            return False
        await asyncio.shield(flight)
        return True

    def _usable(self) -> SignInRecord:
        """The record after a refresh attempt; ``LoginNeededError`` if the chain is gone."""
        record = self._record
        if record is None or record.needs_sign_in:
            raise LoginNeededError(_LOST)
        return record

    # ── Refresh ─────────────────────────────────────────────────────────

    def _start_refresh(self, *, replacing: str | None = None) -> asyncio.Task[None] | None:
        """Start a refresh unless one is running or a failed one is backing off; the
        running one, or None. *replacing* is a token the caller can't use: it is
        replaced even before the record's due time."""
        if self._flight is None and self._clock() >= self._next_attempt_at:
            self._flight = asyncio.create_task(self._attempt(replacing=replacing))
            self._flight.add_done_callback(self._flight_done)
        return self._flight

    def _flight_done(self, task: asyncio.Task[None]) -> None:
        if self._flight is task:
            self._flight = None

    async def _attempt(self, *, replacing: str | None) -> None:
        """At most one refresh POST, under the record lock, after re-reading the record.
        Never raises: whatever fails backs off."""
        try:
            lock = async_record_lock(self._files)
            try:
                await lock.acquire()
            except Timeout:
                self._retry_later(detail="lock timeout")
                return
            try:
                # The freshest view: another process may have refreshed it already.
                record = self._reload()
                if (
                    record is not None
                    and not record.needs_sign_in
                    and (record.access_token == replacing or self._refresh_due(record))
                ):
                    if self._unproven(record):
                        self._log.info("openai_startup_proof")
                    await self._post_refresh(record)
            finally:
                await lock.release()
        except Exception as e:
            # Once sent, the token may have rotated whatever failed: keep the record and
            # resend it later.
            self._log.exception("openai_refresh_failed")
            self._retry_later(detail=type(e).__name__)

    def _refresh_due(self, record: SignInRecord) -> bool:
        """Due a refresh whatever any request saw: unproven, or past its due time."""
        return self._unproven(record) or self._clock() >= record.refresh_due_at

    async def _post_refresh(self, record: SignInRecord) -> None:
        form = {
            "grant_type": "refresh_token",
            "client_id": record.client_id,
            "refresh_token": record.refresh_token,
            "resource": OPENAI_API_BASE_URL,
        }
        sent_at = self._clock()
        try:
            resp = await self._client().post(
                TOKEN_URL, data=form, headers={"Accept": "application/json"}
            )
        except httpx.HTTPError as e:
            # Sent or not, the record stays as it was: the next attempt resends the
            # same token.
            self._retry_later(detail=type(e).__name__)
            return
        payload = json_or_none(resp.text)
        code = refusal_code(payload)
        if code in TERMINAL_REFRESH_CODES:
            self._lose_chain(record, code, request_id(resp))
        elif resp.status_code == 200 and isinstance(payload, dict) and payload.get("access_token"):
            self._save_refreshed(record, payload, sent_at, request_id(resp))
        else:
            self._retry_later(
                detail=code or f"HTTP {resp.status_code}", request_id=request_id(resp)
            )

    def _save_refreshed(
        self,
        record: SignInRecord,
        payload: dict[str, Any],
        sent_at: float,
        request_id: str | None,
    ) -> None:
        scopes = tuple(str(payload.get("scope", "")).split()) or record.scopes
        if PLAN_SCOPE not in scopes:
            self._lose_chain(record, "plan scope withdrawn", request_id)
            return
        renewed = replace(
            record,
            access_token=str(payload["access_token"]),
            refresh_token=str(payload.get("refresh_token") or record.refresh_token),
            # From the send, not the answer: the stored expiry never runs late.
            expires_at=sent_at + float(payload.get("expires_in", 3600)),
            earliest_refresh_at=optional_float(payload.get("earliest_refresh_at")),
            scopes=scopes,
            refreshed_at=sent_at,
        )
        # In memory first: the old refresh token is spent, so a failed save must not
        # take the new one with it.
        self._record = renewed
        self._reset_retry_state()
        try:
            save_record(self._files, renewed)
        except OSError as e:
            self._log.error("openai_refresh_unsaved", error=e.strerror)
            self._alerts.send_nowait(
                AlertEvent.OPENAI_SIGNIN_UNSAVED,
                "ChatGPT Sign-in Not Saved",
                f"A renewed ChatGPT sign-in couldn't be saved ({e.strerror}). This process "
                "keeps using it; a restart before the next save would lose it.",
                severity="warning",
            )
            return
        self._log.info(
            "openai_refresh_success", expires_in=round(renewed.expires_at - self._clock())
        )

    def _lose_chain(self, record: SignInRecord, code: str, request_id: str | None) -> None:
        self._record = replace(record, needs_sign_in=True)
        self._log.error("openai_chain_lost", code=code, request_id=request_id)
        self._alerts.send_nowait(
            AlertEvent.CREDENTIAL_REFUSED,
            "ChatGPT Sign-in Lost",
            f"ChatGPT sign-in lost ({code}). {SIGN_IN_HINT}. GPT runs fail until then.",
            severity="critical",
            skip_cooldown=True,
        )
        try:
            save_record(self._files, self._record)
        except OSError as e:
            self._log.error("openai_chain_lost_unsaved", error=e.strerror)

    def _retry_later(self, *, detail: str, request_id: str | None = None) -> None:
        self._failures += 1
        wait = backoff(
            self._failures, base_seconds=_RETRY_BASE_SECONDS, max_seconds=_RETRY_MAX_SECONDS
        )
        self._next_attempt_at = self._clock() + wait
        self._log.warning(
            "openai_refresh_retry", detail=detail, request_id=request_id, retry_in_s=round(wait)
        )

    def _alert_lapse(self) -> None:
        if self._lapse_alerted:
            return
        self._lapse_alerted = True
        self._log.warning("openai_token_lapsed")
        self._alerts.send_nowait(
            AlertEvent.OPENAI_TOKEN_LAPSED,
            "ChatGPT Token Lapsed",
            "The ChatGPT access token expired and the token endpoint isn't answering. "
            "GPT runs wait for a refresh; the sign-in itself is kept.",
            severity="warning",
        )

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=_REFRESH_TIMEOUT, follow_redirects=False)
        return self._http


def _supersedes(disk: SignInRecord, current: SignInRecord | None) -> bool:
    """Whether the record on disk replaces the one in memory: a later sign-in, or a later
    refresh of the same one. A re-read never revives a chain lost in memory, nor
    replaces a renewal whose save failed."""
    if current is None:
        return True
    if disk.signed_in_at != current.signed_in_at:
        return disk.signed_in_at > current.signed_in_at
    return (disk.refreshed_at or 0.0) > (current.refreshed_at or 0.0)


# ── Construction ────────────────────────────────────────────────────────────


def user_agent(settings: Settings) -> str:
    return f"printer/{settings.build_sha[:12] or version('printer')}"


def load_openai_auth(settings: Settings, alerts: AlertManager = NOOP_ALERTS) -> OpenAIAuth:
    """The process's one auth object, as ``CUSTOM_OPENAI__AUTH_MODE`` selects it."""
    cfg = settings.custom_openai
    match cfg.auth_mode:
        case OpenAIAuthMode.API_KEY:
            if cfg.api_key is None:
                raise ValueError("api_key mode without CUSTOM_OPENAI__API_KEY")
            return ApiKeyAuth(
                cfg.api_key,
                base_url=cfg.base_url,
                web_search=cfg.offers_web_search,
                user_agent=user_agent(settings),
                context_window=cfg.context_window,
            )
        case OpenAIAuthMode.CHATGPT:
            return ChatGPTPlanAuth(
                default_auth_files(),
                web_search=cfg.offers_web_search,
                user_agent=user_agent(settings),
                context_window=cfg.context_window,
                alerts=alerts,
            )
        case _:
            raise ValueError(f"Unknown auth mode: {cfg.auth_mode!r}")
