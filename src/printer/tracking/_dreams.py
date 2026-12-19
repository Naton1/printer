"""Dreams mixin — dream CRUD and delivery tracking."""

import json
from datetime import datetime

from printer.tracking._converters import row_to_dream, row_to_dream_screen
from printer.tracking._helpers import _now_iso, _ts
from printer.tracking._runs import RunsMixin
from printer.tracking._search import SearchMixin
from printer.tracking.models import AgentRunStatus, DreamRow, DreamScreenRow, HistorySource


def _review_search_text(assessment: str | None, learnings_json: str | None) -> str:
    """Searchable text for a completed review: assessment + learning insights.

    Learning ``evidence`` stays out — it is audit-only and never agent-visible.
    """
    parts = [assessment] if assessment else []
    if learnings_json:
        parts.extend(
            insight for entry in json.loads(learnings_json) if (insight := entry.get("insight"))
        )
    return "\n".join(parts)


class DreamsMixin(RunsMixin, SearchMixin):
    """Dream creation, completion, querying, and delivery tracking."""

    async def save_dream_extras(
        self,
        run_id: str,
        *,
        reason: str | None = None,
        assessment: str | None = None,
        learnings_json: str | None = None,
        error: str | None = None,
    ) -> None:
        """Persist dream-specific extension columns for an existing agent_runs row.

        The paired ``agent_runs`` header is managed by ``RunsMixin.agent_run()``
        — this only writes the ``dreams`` row.  Insert-or-update so callers
        can invoke it at dream start (to set the reason) and again at dream
        completion (to set assessment / learnings / error).  Every field is
        coalesced — pass None to leave existing values untouched.
        Completion calls also index the review text for search_history.
        """
        async with self._transaction():
            await self._conn.execute(
                "INSERT INTO dreams (id, reason, "
                "assessment, learnings_json, error) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "reason = COALESCE(excluded.reason, reason), "
                "assessment = COALESCE(excluded.assessment, assessment), "
                "learnings_json = COALESCE(excluded.learnings_json, learnings_json), "
                "error = COALESCE(excluded.error, error)",
                (run_id, reason, assessment, learnings_json, error),
            )
            if assessment is not None or learnings_json is not None:
                await self._history_index_from_run(
                    source=HistorySource.REVIEW,
                    run_id=run_id,
                    content=_review_search_text(assessment, learnings_json),
                )

    async def get_dream(self, dream_id: str) -> DreamRow | None:
        cursor = await self._conn.execute("SELECT * FROM dreams_full WHERE id = ?", (dream_id,))
        row = await cursor.fetchone()
        return row_to_dream(row) if row else None

    async def get_session_dreams(
        self,
        session_id: str,
        *,
        status: AgentRunStatus | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[DreamRow]:
        """Get dreams for a session, most recent first."""
        sql = "SELECT * FROM dreams_full WHERE session_id = ?"
        params: list[object] = [session_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status.value)
        sql += " ORDER BY started_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        return [row_to_dream(r) for r in rows]

    async def get_latest_dream(self, session_id: str) -> DreamRow | None:
        """Get the most recent dream for a session (any status)."""
        cursor = await self._conn.execute(
            "SELECT * FROM dreams_full WHERE session_id = ? ORDER BY started_at DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return row_to_dream(row) if row else None

    async def get_latest_completed_dream(
        self, session_id: str, *, started_before: datetime | None = None
    ) -> DreamRow | None:
        """Get the most recent completed dream for a session, optionally only
        among those started at or before *started_before*."""
        sql = "SELECT * FROM dreams_full WHERE session_id = ? AND status = ?"
        params: list[object] = [session_id, AgentRunStatus.COMPLETED]
        if started_before is not None:
            sql += " AND started_at <= ?"
            params.append(_ts(started_before))
        cursor = await self._conn.execute(sql + " ORDER BY started_at DESC LIMIT 1", params)
        row = await cursor.fetchone()
        return row_to_dream(row) if row else None

    async def mark_dream_delivered(self, dream_id: str, *, cycle_id: str) -> None:
        """Record the cycle that first received a dream's findings. The review
        keeps standing in later prompts; this only anchors delivery tracking."""
        await self._write(
            "UPDATE dreams SET delivered_at = ?, delivered_cycle_id = ? WHERE id = ?",
            (_now_iso(), cycle_id, dream_id),
        )

    async def count_session_dreams(
        self, session_id: str, *, status: AgentRunStatus | None = None
    ) -> int:
        """Count dreams for a session."""
        sql = "SELECT COUNT(*) FROM dreams_full WHERE session_id = ?"
        params: list[object] = [session_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status.value)
        return await self._count(sql, tuple(params))

    # ── Dream screens ──────────────────────────────────────────────────────

    async def save_dream_screen_extras(
        self,
        run_id: str,
        *,
        approved: bool,
        reason: str = "",
    ) -> None:
        """Insert the ``dream_screens`` row for an existing ``agent_runs`` row.

        The paired ``agent_runs`` header is owned by ``RunsMixin.agent_run()``.
        Idempotent — re-running with the same run_id is a no-op so the
        streaming-path caller can call it whether or not the harness
        actually produced a structured result.
        """
        await self._write(
            "INSERT OR IGNORE INTO dream_screens (id, approved, reason) VALUES (?, ?, ?)",
            (run_id, int(approved), reason),
        )

    async def has_dream_screen_for_cycle(self, session_id: str, cycle_id: str) -> bool:
        """Check if a dream screen already exists for this cycle."""
        return await self._exists(
            "SELECT 1 FROM dream_screens_full WHERE session_id = ? AND cycle_id = ? LIMIT 1",
            (session_id, cycle_id),
        )

    async def get_dream_screen(self, screen_id: str) -> DreamScreenRow | None:
        """Get a single dream screen by ID."""
        cursor = await self._conn.execute(
            "SELECT * FROM dream_screens_full WHERE id = ?", (screen_id,)
        )
        row = await cursor.fetchone()
        return row_to_dream_screen(row) if row else None

    async def get_session_dream_screens(
        self,
        session_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[DreamScreenRow]:
        """Get dream screens for a session, newest first."""
        cursor = await self._conn.execute(
            "SELECT id, session_id, cycle_id, approved, reason, "
            "duration_ms, created_at, prompt FROM dream_screens_full WHERE session_id = ? "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (session_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_dream_screen(r) for r in rows]

    async def count_session_dream_screens(self, session_id: str) -> int:
        """Count dream screens for a session."""
        return await self._count(
            "SELECT COUNT(*) FROM dream_screens_full WHERE session_id = ?",
            (session_id,),
        )
