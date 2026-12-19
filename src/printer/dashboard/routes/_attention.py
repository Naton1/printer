"""Home attention line: what needs the operator now, or one dim all-clear line."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta

from printer.dashboard.formatters import fmt_duration
from printer.dashboard.routes._formatting import (
    RECENT_STOP_WINDOW,
    LinkedText,
    session_labels,
    session_status_note,
)
from printer.dashboard.routes._ops import finding_summary, shown_state, usage_limit_text
from printer.support.credentials import CredentialStatus, HarnessCredentials
from printer.support.utils import ensure_utc, pluralize
from printer.tracking.models import SessionStatus
from printer.tracking.store import TrackingStore

#: A rate-limit streak this long is worth a mention; shorter ones clear themselves.
_RATE_LIMITED_NOTED_AFTER = timedelta(hours=1)
#: An open critical finding raises the alarm this long; after that it is one the
#: operator is holding open: counted, not raised. The monitor files a new finding
#: when the problem changes or worsens, which raises it again.
_CRITICAL_RAISED_FOR = timedelta(days=7)
_DRIFT_SYMBOLS_SHOWN = 3
_DRIFT_TITLE = (
    "Printer never manages or closes a position no session opened. If you closed one at the "
    "broker, record it with printer ctl record-close."
)


def account_attention(
    provider: str, account: CredentialStatus, now: datetime
) -> tuple[list[LinkedText], LinkedText]:
    """What *provider*'s sign-in needs from the operator, and its word on the status
    line."""
    needs_you: list[LinkedText] = []
    state = shown_state(account)
    if account.state == "refused" and account.refused_since is not None:
        ago = fmt_duration(account.refused_since, now, compact=True)
        text = f"{provider} account {account.label} refused {ago}"
        needs_you.append(LinkedText(text, "/ops#accounts", account.refusal_error or ""))
    if state == "capped":
        # A lapsed cooldown has no wait: the next run tries the account.
        until = account.available_at
        due = f"in {fmt_duration(now, until, compact=True)}" if until is not None else "due"
        parts = [f"{provider} account capped", f"next try {due}"]
        if account.usage_limit is not None:
            parts.insert(1, usage_limit_text(account.usage_limit))
        needs_you.append(LinkedText(" · ".join(parts), "/ops#accounts"))
    return needs_you, LinkedText(f"{provider} {state}", "/ops#accounts")


@dataclass(frozen=True, slots=True)
class Attention:
    """``needs_you``: what only the operator can clear. ``status``: the dim line that
    reads as the all-clear — active sessions, accounts, findings, agent feedback — plus
    long rate-limit streaks, which recover on their own."""

    needs_you: list[LinkedText]
    status: list[LinkedText]


async def build_attention(
    store: TrackingStore, credentials: HarnessCredentials, now: datetime
) -> Attention:
    """Collect what needs the operator, from session streaks and stops, account
    state, standing position drift, open critical findings and open agent feedback."""
    sessions, critical, finding_counts, feedback_counts = await asyncio.gather(
        store.list_live_sessions(ended_since=now - RECENT_STOP_WINDOW),
        store.get_ops_findings(severity="critical", open_only=True),
        store.count_ops_findings(),
        store.count_all_feedback(),
    )
    stopped = [s for s in sessions if s.status is SessionStatus.STOPPED]
    live = [s for s in sessions if s.status is not SessionStatus.STOPPED]
    last_events = await store.get_latest_lifecycle_events([s.id for s in stopped])
    labels = session_labels(sessions)

    needs_you: list[LinkedText] = []
    noted: list[LinkedText] = []
    for s in [*live, *stopped]:
        note = session_status_note(s, last_events.get(s.id), now)
        if note is None:
            continue
        text = f"{labels[s.id]} {note.detail or note.text}"
        item = LinkedText(text, f"/sessions/{s.id}", note.title)
        if note.alert:
            needs_you.append(item)
        elif (limited := s.rate_limited_since) and now - limited >= _RATE_LIMITED_NOTED_AFTER:
            noted.append(item)

    accounts: list[LinkedText] = []
    for sign_in in credentials.values():
        needs, summary = account_attention(sign_in.provider, sign_in.status(now=now), now)
        needs_you += needs
        accounts.append(summary)

    if drifted := store.virtual_book.standing_drift_symbols():
        more = len(drifted) - _DRIFT_SYMBOLS_SHOWN
        shown = ", ".join(drifted[:_DRIFT_SYMBOLS_SHOWN]) + (f" (+{more})" if more > 0 else "")
        text = f"Broker positions differ from the session books: {shown}"
        needs_you.append(LinkedText(text, "/logs?event=position_drift", _DRIFT_TITLE))

    recent = [f for f in critical if now - ensure_utc(f["created_at"]) < _CRITICAL_RAISED_FOR]
    if len(recent) == 1:
        (f,) = recent
        age = fmt_duration(ensure_utc(f["created_at"]), now, compact=True)
        text = f"Critical finding open {age}: {finding_summary(f['finding'])}"
        needs_you.append(LinkedText(text, f"/ops/findings/{f['id']}"))
    elif recent:
        oldest = fmt_duration(min(ensure_utc(f["created_at"]) for f in recent), now, compact=True)
        text = f"{len(recent)} critical findings open, oldest {oldest}"
        needs_you.append(LinkedText(text, "/ops#findings"))

    open_findings = finding_counts.open
    findings_text = (
        pluralize(open_findings, "open finding") if open_findings else "no open findings"
    )
    if held := len(critical) - len(recent):
        findings_text += f", {held} older critical"
    open_feedback = feedback_counts.open
    feedback_text = (
        pluralize(open_feedback, "open agent feedback", "open agent feedback")
        if open_feedback
        else "no open agent feedback"
    )
    status = [
        LinkedText(f"{len(live)} active", "#sessions"),
        *accounts,
        LinkedText(findings_text, "/ops#findings"),
        LinkedText(feedback_text, "/ops#feedback"),
        *noted,
    ]
    return Attention(needs_you=needs_you, status=status)
