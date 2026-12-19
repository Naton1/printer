"""Ops monitor helpers for display and data fetching."""

import re
from datetime import datetime
from typing import Any

from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.core.ops_schedule import ops_schedule
from printer.dashboard.formatters import fmt_duration, fmt_duration_ms
from printer.dashboard.routes._data import PageInfo
from printer.harnesses.custom.openai_auth import AuthStatus
from printer.support.credentials import (
    Credentials,
    CredentialState,
    CredentialStatus,
    HarnessCredentials,
    UsageLimit,
)
from printer.support.text import truncate
from printer.support.utils import format_age, format_duration, pluralize
from printer.tracking.models import AgentRunStatus, OperatorOutcome, OpsFindingRow, OpsRunRow
from printer.tracking.store import TrackingStore

_OUTCOME_NOTE_MAX = 500
_SUMMARY_MAX = 160
# First sentence when it fits; a '.' must be followed by whitespace so "$1,234.56" doesn't end one.
_FIRST_SENTENCE = re.compile(rf"^(.{{20,{_SUMMARY_MAX}}}?[.!?])(?:\s|$)", re.S)


def finding_summary(text: str) -> str:
    """One scannable line for a collapsed finding card: its first sentence, or a cut."""
    flat = " ".join(text.split())
    if m := _FIRST_SENTENCE.match(flat):
        return m.group(1)
    return truncate(flat, _SUMMARY_MAX)


def ops_finding_severity_class(severity: str) -> str:
    """CSS class for a finding severity badge."""
    match severity:
        case "critical":
            return "negative"
        case "warning":
            return "status-stopping"
        case _:
            raise ValueError(f"Unknown ops finding severity: {severity!r}")


def build_ops_finding_rows(findings: list[OpsFindingRow]) -> list[dict[str, Any]]:
    """Enrich finding dicts with a severity CSS class and summary for template rendering."""
    return [
        {
            **f,
            "severity_class": ops_finding_severity_class(f["severity"]),
            "summary": finding_summary(f["finding"]),
        }
        for f in findings
    ]


def parse_outcome(
    outcome_value: str, note: str | None
) -> tuple[OperatorOutcome | None, str | None]:
    """A submitted outcome (``"open"`` reopens, as None) and its stripped note.

    Raises ``ValueError`` on a bad outcome value or a note over
    ``_OUTCOME_NOTE_MAX`` characters.
    """
    if outcome_value == "open":
        outcome = None
    else:
        try:
            outcome = OperatorOutcome(outcome_value)
        except ValueError:
            choices = ", ".join(["open", *(o.value for o in OperatorOutcome)])
            raise ValueError(f"outcome must be one of: {choices}") from None
    cleaned = (note or "").strip()
    if len(cleaned) > _OUTCOME_NOTE_MAX:
        raise ValueError(f"note is {len(cleaned)} characters; the limit is {_OUTCOME_NOTE_MAX}")
    return outcome, cleaned or None


async def findings_context(
    store: TrackingStore, *, show: str, page: int, per_page: int
) -> dict[str, Any]:
    """Template context for the findings list: open findings unless ``show == "all"``."""
    open_only = show != "all"
    counts = await store.count_ops_findings()
    page_info = PageInfo.validated(page, per_page, counts.open if open_only else counts.total)
    findings = await store.get_ops_findings(
        limit=page_info.per_page, offset=page_info.offset, open_only=open_only, severity_first=True
    )
    return {
        "findings": build_ops_finding_rows(findings),
        "findings_page_info": page_info,
        "findings_show": "open" if open_only else "all",
        "open_count": counts.open,
    }


async def feedback_context(
    store: TrackingStore, *, show: str, page: int, per_page: int
) -> dict[str, Any]:
    """Template context for agent feedback across sessions: the open queue unless
    ``show == "all"``."""
    open_only = show != "all"
    counts = await store.count_all_feedback()
    page_info = PageInfo.validated(page, per_page, counts.open if open_only else counts.total)
    rows = await store.get_all_feedback(
        open_only=open_only, limit=page_info.per_page, offset=page_info.offset
    )
    return {
        "feedback_rows": rows,
        "feedback_page_info": page_info,
        "feedback_show": "open" if open_only else "all",
        "feedback_open_count": counts.open,
    }


def outcome_label(outcome: str | None) -> str:
    """Confirmation text for a just-applied outcome."""
    return "Reopened" if outcome is None else f"Marked {outcome}"


def next_ops_run_label(
    attempts: list[tuple[str, AgentRunStatus]],
    interval_hours: float,
    *,
    enabled: bool,
    reviewable: bool,
    signed_in: bool,
) -> tuple[str, bool]:
    """Return ``(label, degraded)`` for the next scheduled ops run.

    Reads the same schedule the manager loop sleeps on, so a run of aborted
    reviews shows the retry it's actually waiting on rather than a stuck clock.
    Without a model *signed_in* to run on, no review runs at all; a monitor that
    isn't *enabled* runs only on demand; without a *reviewable* session the loop
    skips the run.
    """
    if not signed_in:
        return "Idle: no model sign-in", False
    if not enabled:
        return "Scheduled reviews off — run on demand", False
    if not reviewable:
        return "Idle: no active sessions", False
    schedule = ops_schedule(attempts, interval_hours * 3600.0)
    if schedule.last_attempt is None:
        return f"Next run in ~{int(interval_hours)}h", False
    wait = format_duration(int(schedule.wait_seconds))
    if schedule.consecutive_failures:
        return f"Retry in {wait}", True
    return f"Next run in {wait}", False


def build_ops_run_rows(runs: list[OpsRunRow]) -> list[dict[str, Any]]:
    """Format ops run rows for table display."""
    return [
        {
            "id": run["id"],
            "status": run["status"],
            "started_at": run["started_at"],
            "duration": fmt_duration_ms(run.get("duration_ms")),
            "assessment": (run.get("assessment") or "")[:120],
            "assessment_truncated": len(run.get("assessment") or "") > 120,
            "error": run.get("error"),
        }
        for run in runs
    ]


_ACCOUNT_STATE_DISPLAY: dict[CredentialState, tuple[str, str]] = {
    "available": ("Available", "positive"),
    "capped": ("Capped", "warning"),
    "refused": ("Refused", "negative"),
}


def _iso(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment is not None else None


# The provider's names for its usage limits, in the operator's words.
_LIMIT_NAMES = {
    "five_hour": "5-hour",
    "seven_day": "weekly",
    "seven_day_opus": "weekly Opus",
    "seven_day_sonnet": "weekly Sonnet",
}


def usage_limit_text(limit: UsageLimit) -> str:
    """The provider's word on a cap, labelled as the provider's: which limit, and when
    it said the limit resets. A limit name not known here is shown as given."""
    name = "usage" if limit.kind is None else _LIMIT_NAMES.get(limit.kind, limit.kind)
    resets = f" · resets {limit.resets_at:%b %d %H:%MZ}" if limit.resets_at is not None else ""
    return f"{name} limit reached{resets} (provider)"


def shown_state(account: CredentialStatus) -> CredentialState:
    """The state an account reads as: capped also while the provider's limit on it
    stands, though its cooldown has lapsed and the next run tries it."""
    if account.state == "available" and account.usage_limit is not None:
        return "capped"
    return account.state


def account_detail(account: CredentialStatus, now: datetime) -> str:
    """One line on where an account stands: when it was last used or is next tried,
    or how long it has been refused and when a run last tried it. The provider's word
    on a cap leads while it stands."""
    limit = [usage_limit_text(account.usage_limit)] if account.usage_limit is not None else []
    caps = f"{pluralize(account.consecutive_caps, 'cap')} in a row"
    match account.state:
        case "capped" if account.available_at is not None:
            until = account.available_at
            next_try = f"next try {until:%H:%MZ} (in {fmt_duration(now, until)})"
            return " · ".join([*limit, next_try, caps])
        case "available" if limit:
            return " · ".join([*limit, "next try due", caps])
        case "available" | "capped":
            parts = list(limit)
            if account.last_used:
                parts.append(f"used {format_age(account.last_used, now)}")
            if account.consecutive_caps:
                parts.append(caps)
            return " · ".join(parts)
        case "refused":
            since = account.refused_since or now
            parts = [f"since {since:%b %d %H:%MZ} ({fmt_duration(since, now)})"]
            if account.last_check_at is not None:
                parts.append(f"tried {account.last_check_at:%H:%MZ}")
            return " · ".join(parts)
        case _:
            raise ValueError(f"Unknown credential state: {account.state!r}")


def _account_row(
    account: CredentialStatus, detail: str, *, manage_url: str | None = None
) -> dict[str, Any]:
    state = shown_state(account)
    state_label, state_class = _ACCOUNT_STATE_DISPLAY[state]
    limit = account.usage_limit
    return {
        "label": account.label,
        "fingerprint": account.fingerprint,
        "state": state,
        "state_label": state_label,
        "state_class": state_class,
        "detail": detail,
        "refusal_error": account.refusal_error,
        "usage_limit": (
            {"kind": limit.kind, "resets_at": _iso(limit.resets_at)} if limit is not None else None
        ),
        "available_at": _iso(account.available_at),
        "consecutive_caps": account.consecutive_caps,
        "refused_since": _iso(account.refused_since),
        "last_check_at": _iso(account.last_check_at),
        "last_used": _iso(account.last_used),
        "manage_url": manage_url,
    }


def sign_in_row(credentials: Credentials, now: datetime) -> dict[str, Any]:
    """The sign-in *credentials* hold, as an account row."""
    status = credentials.status(now=now)
    return _account_row(status, account_detail(status, now))


def _openai_row(status: AuthStatus) -> dict[str, Any]:
    """The custom_openai sign-in as an account row, with its usage link."""
    account = _untracked_account(status.label, status.state)
    return _account_row(account, status.detail, manage_url=status.manage_url)


def _untracked_account(label: str, state: CredentialState) -> CredentialStatus:
    """An account row no ``Credentials`` tracks: nothing to settle."""
    return CredentialStatus(
        label=label,
        fingerprint="",
        state=state,
        available_at=None,
        consecutive_caps=0,
        refused_since=None,
        refusal_error=None,
        last_check_at=None,
        last_used=None,
        usage_limit=None,
    )


# The Claude row while an API key is set.
_API_KEY_ACCOUNT = _untracked_account("API key (billed)", "available")


def manager_account_rows(
    manager: StrategyManager, settings: Settings, now: datetime
) -> list[dict[str, Any]]:
    """``build_account_rows`` for this instance's accounts."""
    return build_account_rows(
        manager.credentials,
        now,
        claude_api_key=settings.has_anthropic_api_key,
        openai=manager.openai_auth.status(),
    )


def build_account_rows(
    credentials: HarnessCredentials,
    now: datetime,
    *,
    claude_api_key: bool,
    openai: AuthStatus,
) -> list[dict[str, Any]]:
    """Read-only status of the accounts, by provider, for the /ops panel, the API and
    ``ctl status``. *claude_api_key* shows the key Claude runs bill, and *openai* how
    custom_openai runs sign in, unless nothing set it up or asked for it."""
    rows: list[dict[str, Any]] = []
    if claude_api_key:
        key_row = _account_row(_API_KEY_ACCOUNT, "every Claude run bills it")
        rows.append(_provider_entry("Claude", key_row))
    if openai.configured:
        rows.append(_provider_entry("OpenAI", _openai_row(openai)))
    rows.extend(
        _provider_entry(sign_in.provider, sign_in_row(sign_in, now))
        for sign_in in credentials.values()
    )
    return rows


def _provider_entry(provider: str, row: dict[str, Any]) -> dict[str, Any]:
    """*provider*'s entry: the title its account shows under, and the account's row."""
    return {"provider": provider, "title": f"{provider} account", "accounts": [row]}
