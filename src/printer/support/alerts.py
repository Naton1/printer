"""Lightweight webhook alerting for critical operational events."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import html
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Literal
from urllib.parse import urlparse

import httpx
import structlog

from printer.support.retry import is_retryable_http, retry_async
from printer.support.telegram import telegram_params
from printer.support.text import truncate, truncate_utf16, utf16_len


class AlertEvent(StrEnum):
    AGENT_FEEDBACK = "agent_feedback"
    API_SPEND_HIGH = "api_spend_high"
    BACKGROUND_TASK_CRASHED = "background_task_crashed"
    CIRCUIT_BREAKER = "circuit_breaker"
    CONSECUTIVE_FAILURES = "consecutive_failures"
    CREDENTIAL_RECOVERED = "credential_recovered"
    CREDENTIAL_REFUSED = "credential_refused"
    CREDENTIALS_EXHAUSTED = "credentials_exhausted"
    DB_BACKUP_FAILED = "db_backup_failed"
    DISK_SPACE_LOW = "disk_space_low"
    HIGH_CONTEXT_USAGE = "high_context_usage"
    INCOME_UNATTRIBUTED = "income_unattributed"
    LEDGER_REPLAY_MISMATCH = "ledger_replay_mismatch"
    MEMORY_PRESSURE = "memory_pressure"
    NEWS_SOURCE_CHANGED = "news_source_changed"
    OOM_KILL = "oom_kill"
    OPENAI_SIGNIN_UNSAVED = "openai_signin_unsaved"
    OPENAI_TOKEN_LAPSED = "openai_token_lapsed"
    OPS_REPORT = "ops_report"
    ORDER_FILLED = "order_filled"
    ORDER_UNRECORDED = "order_unrecorded"
    POSITION_ADJUSTED = "position_adjusted"
    POSITION_DRIFT_DETECTED = "position_drift_detected"
    REVIEW_STALLED = "review_stalled"
    SANDBOX_DENIAL = "sandbox_denial"
    SESSION_AUTO_STOPPED = "session_auto_stopped"
    SESSION_CRASHED = "session_crashed"
    SESSION_NOT_RESUMED = "session_not_resumed"
    SESSION_RATE_LIMITED = "session_rate_limited"
    SLEEP_AGENT_DEGRADED = "sleep_agent_degraded"
    UNCLEAN_RESTART = "unclean_restart"
    WATCHER_CHECKS_FAILING = "watcher_checks_failing"
    WATCHER_RAN_BLIND = "watcher_ran_blind"


logger = structlog.get_logger()

_DISCORD_MAX_CONTENT = 2000
_TELEGRAM_MAX_TEXT = 4096

# How long close() waits for in-flight webhook POSTs before abandoning them.
_CLOSE_DRAIN_SECONDS = 2.0

# Cooldowns prevent alert spam — one alert per (event, session, scope) per window.
# A higher severity still gets through: warn-then-critical checks always fire
# the warning first, so keying on the window alone would suppress every
# escalation — the one alert that most needs to land.
_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "critical": 2}

_COOLDOWNS: dict[str, timedelta] = {
    "critical": timedelta(minutes=30),
    "warning": timedelta(hours=1),
    "info": timedelta(0),
}


class AlertManager:
    """Sends webhook alerts for critical operational events.

    Auto-detects payload format from the webhook URL:
    - Slack (hooks.slack.com): ``{"text": "..."}``, ``&<>`` escaped
    - Discord (discord.com): ``{"content": "..."}``, mentions not parsed
    - ntfy (ntfy in hostname): plain-text POST with Title/Priority headers
    - Telegram (api.telegram.org, a Bot API ``sendMessage`` URL with ``chat_id``
      in its query): the query's parameters plus ``text`` as HTML, ``&<>`` escaped
    - Generic: ``{"text": "..."}``, verbatim

    Rate-limits per (event, session_id, cooldown_scope) to avoid spam. No-ops when
    ``webhook_url`` is None. Never raises once built — all errors are logged.

    With ``dashboard_url`` set, each alert carries a link into the dashboard:
    ``link_path`` when given, else the session page for session-scoped alerts.
    """

    def __init__(self, webhook_url: str | None, *, dashboard_url: str | None = None) -> None:
        self._url = webhook_url
        parsed = urlparse(webhook_url or "")
        self._hostname = parsed.hostname or ""
        self._telegram_params = telegram_params(webhook_url) if webhook_url else None
        if self._telegram_params is not None:
            self._url = parsed._replace(query="").geturl()
        self._dashboard_url = dashboard_url.rstrip("/") if dashboard_url else None
        self._client: httpx.AsyncClient | None = None
        self._cooldowns: dict[str, tuple[datetime, int]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._log = logger.bind(component="alerts")

    async def send(
        self,
        event: AlertEvent,
        title: str,
        body: str,
        *,
        severity: Literal["critical", "warning", "info"] = "warning",
        session_id: str | None = None,
        strategy: str | None = None,
        skip_cooldown: bool = False,
        cooldown_until: datetime | None = None,
        cooldown_scope: str | None = None,
        link_path: str | None = None,
    ) -> None:
        """Send an alert if not rate-limited. Never raises. *cooldown_until* ends
        the cooldown there instead of after the severity's window; *cooldown_scope*
        gives each scope of one event (e.g. each broker) its own cooldown."""
        if not self._url:
            return

        now = datetime.now(UTC)
        # Evict expired cooldowns to prevent unbounded growth
        self._cooldowns = {k: v for k, v in self._cooldowns.items() if v[0] > now}

        key = f"{event}:{session_id or 'global'}"
        if cooldown_scope is not None:
            key += f":{cooldown_scope}"
        rank = _SEVERITY_RANK.get(severity, _SEVERITY_RANK["warning"])
        if not skip_cooldown:
            active = self._cooldowns.get(key)
            if active is not None and now < active[0] and rank <= active[1]:
                # Leave a trace in the operator log, so a run of suppressed
                # alerts doesn't read as one isolated alert.
                self._log.info(
                    "alert_suppressed",
                    alert_event=str(event),
                    session_id=session_id,
                    cooldown_scope=cooldown_scope,
                    severity=severity,
                    cooldown_until=active[0].isoformat(),
                )
                return

        if self._client is None:
            self._client = httpx.AsyncClient()

        try:
            await retry_async(
                self._dispatch,
                title,
                body,
                severity,
                self._link(link_path, session_id),
                is_retryable=is_retryable_http,
                event_name="alert_retry",
                max_attempts=5,
                backoff_base=5.0,
            )
        except Exception:
            self._log.warning("alert_send_failed", alert_event=event, exc_info=True)
            return

        # Arm the cooldown and log success only after delivery lands — a failed
        # send must not suppress the next alert for the same event. (Two concurrent
        # same-key sends may both dispatch within the window; a duplicate beats
        # silently dropping an alert during an incident.)
        if not skip_cooldown:
            until = cooldown_until or now + _COOLDOWNS.get(severity, _COOLDOWNS["warning"])
            self._cooldowns[key] = (until, rank)
        self._log.info(
            "alert_sent",
            alert_event=event,
            severity=severity,
            strategy=strategy,
            session_id=session_id,
            cooldown_scope=cooldown_scope,
        )

    def send_nowait(
        self,
        event: AlertEvent,
        title: str,
        body: str,
        *,
        severity: Literal["critical", "warning", "info"] = "warning",
        session_id: str | None = None,
        strategy: str | None = None,
        skip_cooldown: bool = False,
        cooldown_until: datetime | None = None,
        cooldown_scope: str | None = None,
        link_path: str | None = None,
    ) -> None:
        """Fire-and-forget alert. Schedules send() as a background task."""
        if not self._url:
            return
        task = asyncio.create_task(
            self.send(
                event,
                title,
                body,
                severity=severity,
                session_id=session_id,
                strategy=strategy,
                skip_cooldown=skip_cooldown,
                cooldown_until=cooldown_until,
                cooldown_scope=cooldown_scope,
                link_path=link_path,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self) -> None:
        """Drain pending alerts briefly, then close the HTTP client.

        Bounded because close() runs on the shutdown path: a webhook POST makes
        up to 5 attempts off a 5s backoff, so draining one can outlast the
        container's stop grace period and turn a clean exit into a SIGKILL.
        Losing a queued alert costs less than losing the rest of the shutdown.
        """
        if self._tasks:
            # Snapshot: the done-callback mutates _tasks while we wait. And wait,
            # not wait_for — cancelling would make us await the very teardown the
            # timeout exists to bound.
            _done, pending = await asyncio.wait(set(self._tasks), timeout=_CLOSE_DRAIN_SECONDS)
            for task in pending:
                task.cancel()
            if pending:
                logger.warning("alerts_dropped_on_close", count=len(pending))
        if self._client is not None:
            # A just-cancelled send may still hold a connection. Closing is
            # post-hoc work on the shutdown path, and raising here would skip
            # the caller's remaining teardown (mcp_host.stop, store.close).
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None

    def _link(self, link_path: str | None, session_id: str | None) -> str | None:
        if self._dashboard_url is None:
            return None
        path = link_path or (f"/sessions/{session_id}" if session_id else None)
        return f"{self._dashboard_url}{path}" if path else None

    async def _dispatch(
        self, title: str, body: str, severity: str, link: str | None = None
    ) -> None:
        """Send to the configured webhook, auto-detecting format.

        ntfy gets the link as its tap action; the text formats append it in
        angle brackets, which Slack renders as a link and Discord won't unfurl.

        A webhook URL is its own credential, and httpx names the URL in its
        errors, so every error raised here names only the host.
        """
        if self._client is None or self._url is None:
            raise RuntimeError("AlertManager not started — client/url unset")

        hostname = self._hostname
        suffix = f"\n\nOpen: <{link}>" if link else ""
        try:
            if "ntfy" in hostname:
                headers: dict[str, str] = {"Title": _ntfy_header(title)}
                if severity == "critical":
                    headers["Priority"] = "urgent"
                    headers["Tags"] = "rotating_light"
                if link:
                    headers["Click"] = link
                r = await self._client.post(self._url, content=body, headers=headers, timeout=10.0)
            elif "discord.com" in hostname:
                text = truncate(
                    f"**{title}**\n{body}", _DISCORD_MAX_CONTENT - len(suffix), marker="..."
                )
                # Bodies carry agent text; a mention in it must not ping anyone.
                payload = {"content": text + suffix, "allowed_mentions": {"parse": []}}
                r = await self._client.post(self._url, json=payload, timeout=10.0)
            elif self._telegram_params is not None:
                # Telegram counts its limit in UTF-16 units of the text as shown.
                room = _TELEGRAM_MAX_TEXT - utf16_len(f"{title}\n{suffix}")
                body = truncate_utf16(body, room, marker="...")
                text = f"<b>{html.escape(title, quote=False)}</b>\n" + html.escape(
                    body + suffix, quote=False
                )
                payload = {
                    **self._telegram_params,
                    "text": text,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                }
                r = await self._client.post(self._url, json=payload, timeout=10.0)
            else:
                # Slack and generic webhooks
                text = f"*{title}*\n{body}"
                if "hooks.slack.com" in hostname:
                    # Slack's control characters are exactly &, < and > (links,
                    # mentions); the suffix is the one real link.
                    text = html.escape(text, quote=False)
                r = await self._client.post(self._url, json={"text": text + suffix}, timeout=10.0)
        except httpx.RequestError as e:
            raise type(e)(f"{type(e).__name__} posting to {hostname}") from None
        if not r.is_success:
            raise httpx.HTTPStatusError(
                f"{hostname} answered HTTP {r.status_code}", request=r.request, response=r
            )


def _ntfy_header(value: str) -> str:
    """``value`` as an ntfy header: unchanged when ASCII, else one RFC 2047 encoded word,
    which ntfy decodes (httpx refuses a non-ASCII header value)."""
    if value.isascii():
        return value
    return f"=?UTF-8?B?{base64.b64encode(value.encode()).decode()}?="


# Shared no-op instance for use as a default argument.
NOOP_ALERTS = AlertManager(None)
