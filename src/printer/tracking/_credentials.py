"""Credentials mixin — durable provider evidence for Claude credentials."""

from collections.abc import Mapping
from datetime import datetime

from printer.support.credentials import SavedCredential
from printer.tracking._base import TrackingStoreBase
from printer.tracking._helpers import _now_iso, _parse_dt, _ts


class CredentialsMixin(TrackingStoreBase):
    """Cap streaks and open refusals, keyed by credential fingerprint.

    ``updated_at`` doubles as the cap streak's anchor in time: it is restored with the
    streak, but never waited on.
    """

    async def load_credentials(self) -> Mapping[str, SavedCredential]:
        """Saved credential state, keyed by credential fingerprint."""
        cursor = await self._conn.execute(
            "SELECT fingerprint, consecutive_caps, updated_at, refused_since, refusal_error "
            "FROM credential_state"
        )
        rows = await cursor.fetchall()
        return {
            str(r["fingerprint"]): SavedCredential(
                consecutive_caps=int(r["consecutive_caps"]),
                updated_at=_parse_dt(str(r["updated_at"])),
                refused_since=_parse_dt(r["refused_since"]) if r["refused_since"] else None,
                refusal_error=r["refusal_error"],
            )
            for r in rows
        }

    async def save_credential(
        self,
        fingerprint: str,
        label: str,
        consecutive_caps: int,
        refused_since: datetime | None,
        refusal_error: str | None,
    ) -> None:
        """Upsert one credential's state, stamping when it was last touched."""
        await self._write(
            "INSERT INTO credential_state "
            "(fingerprint, label, consecutive_caps, updated_at, refused_since, refusal_error) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(fingerprint) DO UPDATE SET "
            "label = excluded.label, consecutive_caps = excluded.consecutive_caps, "
            "updated_at = excluded.updated_at, refused_since = excluded.refused_since, "
            "refusal_error = excluded.refusal_error",
            (
                fingerprint,
                label,
                consecutive_caps,
                _now_iso(),
                _ts(refused_since) if refused_since is not None else None,
                refusal_error,
            ),
        )
