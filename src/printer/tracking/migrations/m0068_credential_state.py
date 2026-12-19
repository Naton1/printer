"""Durable cap-streak state for Claude credentials.

``Credential.consecutive_caps`` drives the escalating rate-limit cooldown, but it
lived only in memory — every process start rebuilt the credentials and reset the
ladder to zero, so a restart during an upstream cap re-hammered the sign-in at 60s
instead of continuing toward the 1h ceiling.

Keyed by a token fingerprint rather than the label, which the operator can edit: a
replaced token starts a fresh history. ``label`` is carried for human-readable
debugging.

``updated_at`` is load-bearing, not just an audit column: it is restored as the
streak's anchor in time. It is never used as a cooldown to wait out.

The table holds provider evidence (m0094 adds the open refusal), never Printer's
own timer.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=68,
    description="Add credential_state for durable cap streaks",
    sql="""\
CREATE TABLE IF NOT EXISTS credential_state (
    fingerprint      TEXT PRIMARY KEY,
    label            TEXT NOT NULL,
    consecutive_caps INTEGER NOT NULL,
    updated_at       TEXT NOT NULL
);
""",
)
