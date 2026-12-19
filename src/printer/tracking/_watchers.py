"""Watchers mixin — watcher CRUD, checks, and stats."""

import json
from datetime import datetime
from typing import Protocol

from printer.support.utils import generate_id
from printer.tracking._converters import row_to_watcher, row_to_watcher_check
from printer.tracking._helpers import _in_clause, _now_iso, _parse_dt
from printer.tracking._runs import RunsMixin
from printer.tracking.models import (
    WatcherCheckRow,
    WatcherCheckStats,
    WatcherRowFull,
    WatcherStatus,
    WatchWindow,
    WatchWindowCheck,
)


class _WatcherLike(Protocol):
    """Structural type for a ``WatcherSpec``, so the store needn't import the agents layer."""

    prompt: str
    symbols: list[str]
    poll_seconds: int
    baseline: str


class WatchersMixin(RunsMixin):
    """Watcher CRUD, check logging, and aggregate stats."""

    async def create_watcher(
        self,
        session_id: str,
        cycle_id: str,
        watcher: _WatcherLike,
        *,
        triggers_json: str,
        optimizer_run_id: str | None = None,
    ) -> str:
        """Create a watcher record and return its ID.

        ``triggers_json`` and ``optimizer_run_id`` carry the Tier 1 fast-path
        extraction from the watcher optimizer: an empty plan when it extracted
        nothing or failed.
        """
        watcher_id = generate_id()
        now = _now_iso()
        await self._write(
            "INSERT INTO watchers (id, session_id, cycle_id, prompt, symbols_json, "
            "poll_seconds, status, created_at, baseline, triggers_json, optimizer_run_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                watcher_id,
                session_id,
                cycle_id,
                watcher.prompt,
                json.dumps(watcher.symbols),
                watcher.poll_seconds,
                WatcherStatus.ACTIVE,
                now,
                watcher.baseline,
                triggers_json,
                optimizer_run_id,
            ),
        )
        self._log.info("watcher_created", watcher_id=watcher_id, session_id=session_id)
        return watcher_id

    async def get_active_watchers(self, session_id: str) -> list[WatcherRowFull]:
        """Active watchers for a session, newest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM watchers WHERE session_id = ? AND status = 'active' "
            "ORDER BY created_at DESC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_watcher(r) for r in rows]

    async def trigger_watcher(self, watcher_id: str, trigger_details: str) -> None:
        """Mark a watcher as triggered with reason (only if currently active)."""
        now = _now_iso()
        await self._write(
            "UPDATE watchers SET status = ?, triggered_at = ?, "
            "trigger_details = ? WHERE id = ? AND status = ?",
            (WatcherStatus.TRIGGERED, now, trigger_details, watcher_id, WatcherStatus.ACTIVE),
        )

    async def expire_session_watchers(self, session_id: str) -> int:
        """Expire all active watchers for a session. Returns count expired."""
        now = _now_iso()
        cursor = await self._write(
            "UPDATE watchers SET status = ?, expired_at = ? WHERE session_id = ? AND status = ?",
            (WatcherStatus.EXPIRED, now, session_id, WatcherStatus.ACTIVE),
        )
        return cursor.rowcount

    async def get_watcher(self, watcher_id: str) -> WatcherRowFull | None:
        """Get a single watcher by its ID."""
        cursor = await self._conn.execute("SELECT * FROM watchers WHERE id = ?", (watcher_id,))
        row = await cursor.fetchone()
        return row_to_watcher(row) if row else None

    async def get_cycle_watcher(self, cycle_id: str) -> WatcherRowFull | None:
        """Get the watcher for a cycle (if any) for the cycle detail page."""
        cursor = await self._conn.execute(
            "SELECT * FROM watchers WHERE cycle_id = ? ORDER BY created_at DESC LIMIT 1",
            (cycle_id,),
        )
        row = await cursor.fetchone()
        return row_to_watcher(row) if row else None

    async def has_active_watcher_by_session(self, session_ids: list[str]) -> set[str]:
        """Return session IDs that have at least one active watcher."""
        if not session_ids:
            return set()
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT DISTINCT session_id FROM watchers WHERE session_id IN ({ph}) AND status = ?",
            (*ids, WatcherStatus.ACTIVE),
        )
        rows = await cursor.fetchall()
        return {row["session_id"] for row in rows}

    async def save_watcher_check_extras(
        self,
        run_id: str,
        *,
        watcher_id: str,
        check_number: int,
        triggered: bool,
        summary: str = "",
        reason: str = "",
        error: str | None = None,
    ) -> None:
        """Insert the ``watcher_checks`` row for an existing ``agent_runs`` row.

        Paired with ``RunsMixin.agent_run()`` for the streaming watcher path.
        Idempotent on ``run_id`` so the caller can invoke it once per check
        without coordinating with success vs. timeout branches.
        """
        await self._write(
            "INSERT OR IGNORE INTO watcher_checks "
            "(id, watcher_id, check_number, triggered, summary, reason, error) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, watcher_id, check_number, int(triggered), summary, reason, error),
        )

    async def get_latest_watcher_check(self, watcher_id: str) -> WatcherCheckRow | None:
        """Get the most recent check for a watcher."""
        cursor = await self._conn.execute(
            "SELECT * FROM watcher_checks_full "
            "WHERE watcher_id = ? ORDER BY check_number DESC LIMIT 1",
            (watcher_id,),
        )
        row = await cursor.fetchone()
        return row_to_watcher_check(row) if row else None

    async def get_firing_check_id(self, watcher_id: str) -> str | None:
        """The watcher's last check that triggered, if a check (not a fast-path
        trigger) fired it."""
        cursor = await self._conn.execute(
            "SELECT id FROM watcher_checks "
            "WHERE watcher_id = ? AND triggered = 1 ORDER BY check_number DESC LIMIT 1",
            (watcher_id,),
        )
        row = await cursor.fetchone()
        return row["id"] if row else None

    async def get_watcher_checks(self, watcher_id: str) -> list[WatcherCheckRow]:
        """Get all checks for a watcher, ordered by check_number."""
        cursor = await self._conn.execute(
            "SELECT * FROM watcher_checks_full WHERE watcher_id = ? ORDER BY check_number",
            (watcher_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_watcher_check(r) for r in rows]

    async def get_last_watcher_check_seed(self, session_id: str) -> tuple[str, datetime | None]:
        """Get the summary and timestamp from the most recent watcher check.

        Used to seed the next watcher's previous_summary so context carries
        across watcher instances — prevents re-triggering on the same events.
        The timestamp lets the next watcher's prompt show when the prior
        observation was recorded, which the LLM needs to interpret cross-session
        labels like "Check #1, 2h mark" without confusing them for the current
        watcher's own header.

        Failed checks are skipped: the timeout path records ``summary="timeout"``,
        which would otherwise win the ordering and be handed to the next watcher
        as the last observed market state.
        """
        cursor = await self._conn.execute(
            "SELECT wc.summary, wc.timestamp FROM watcher_checks_full wc "
            "JOIN watchers w ON wc.watcher_id = w.id "
            "WHERE w.session_id = ? AND wc.summary != '' AND wc.status != 'error' "
            "ORDER BY wc.timestamp DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return "", None
        return row["summary"], _parse_dt(row["timestamp"])

    async def get_last_watcher_check_time(self, session_id: str) -> datetime | None:
        """Timestamp of the session's most recent watcher check, across watcher generations.

        Unlike ``get_last_watcher_check_seed`` this counts checks with no summary
        (errors, timeouts) — they still consumed a poll interval.
        """
        cursor = await self._conn.execute(
            "SELECT timestamp FROM watcher_checks_full "
            "WHERE session_id = ? ORDER BY timestamp DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return _parse_dt(row["timestamp"]) if row else None

    async def get_watch_window(self, session_id: str, cycle_id: str) -> WatchWindow:
        """When *cycle_id*'s first watcher was armed, and every check its watchers ran
        (a restart mid-sleep arms another)."""
        window = (session_id, cycle_id)
        cursor = await self._conn.execute(
            "SELECT MIN(created_at) AS first FROM watchers WHERE session_id = ? AND cycle_id = ?",
            window,
        )
        row = await cursor.fetchone()
        first_armed_at = _parse_dt(row["first"]) if row and row["first"] else None
        # LEFT JOIN: a check whose run row never landed still counts as attempted.
        cursor = await self._conn.execute(
            "SELECT wc.id, wc.triggered, wc.error, ar.ended_at FROM watchers w "
            "JOIN watcher_checks wc ON wc.watcher_id = w.id "
            "LEFT JOIN agent_runs ar ON ar.id = wc.id "
            "WHERE w.session_id = ? AND w.cycle_id = ? "
            "ORDER BY w.created_at, wc.check_number",
            window,
        )
        checks = [
            WatchWindowCheck(
                id=r["id"],
                triggered=bool(r["triggered"]),
                error=r["error"],
                ended_at=_parse_dt(r["ended_at"]) if r["ended_at"] else None,
            )
            for r in await cursor.fetchall()
        ]
        return WatchWindow(first_armed_at=first_armed_at, checks=checks)

    async def get_watcher_check(self, check_id: str) -> WatcherCheckRow | None:
        """Get a single watcher check by its ID."""
        cursor = await self._conn.execute(
            "SELECT * FROM watcher_checks_full WHERE id = ?", (check_id,)
        )
        row = await cursor.fetchone()
        return row_to_watcher_check(row) if row else None

    async def get_watcher_check_stats(self, watcher_ids: list[str]) -> dict[str, WatcherCheckStats]:
        """Get aggregate check stats for multiple watchers.

        Returns a dict mapping watcher_id to check stats.
        """
        if not watcher_ids:
            return {}
        ph, ids = _in_clause(watcher_ids)
        cursor = await self._conn.execute(
            f"SELECT watcher_id, COUNT(*) as check_count, "
            f"SUM(triggered) as trigger_count, "
            f"SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as error_count, "
            f"AVG(duration_ms) as avg_duration_ms "
            f"FROM watcher_checks_full WHERE watcher_id IN ({ph}) "
            f"GROUP BY watcher_id",
            ids,
        )
        rows = await cursor.fetchall()
        return {
            r["watcher_id"]: WatcherCheckStats(
                check_count=r["check_count"],
                trigger_count=r["trigger_count"],
                error_count=r["error_count"],
                avg_duration_ms=int(r["avg_duration_ms"]) if r["avg_duration_ms"] else 0,
            )
            for r in rows
        }
