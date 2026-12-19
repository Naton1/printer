"""Notes mixin — agent persistent key-value notes with version archiving."""

from printer.support.utils import generate_id
from printer.tracking._converters import row_to_note, row_to_note_history
from printer.tracking._helpers import _now_iso
from printer.tracking._search import SearchMixin
from printer.tracking.models import (
    SCRIPT_STATE_KEY_PREFIX,
    AgentNote,
    HistorySource,
    NoteHistoryEntry,
    NotesBudgetError,
)

# GLOB, not LIKE: the prefix's underscores are LIKE wildcards.
_NOT_SCRIPT = f"key NOT GLOB '{SCRIPT_STATE_KEY_PREFIX}*'"

_UPSERT_SQL = (
    "INSERT INTO notes (session_id, key, content, created_at, updated_at) "
    "VALUES (?, ?, ?, ?, ?) "
    "ON CONFLICT(session_id, key) DO UPDATE SET content = ?, updated_at = ?"
)


def _note_index_text(key: str, content: str) -> str:
    """Searchable text for a note version — keys carry agent-authored labels
    (tickers, thesis names) worth matching alongside the body."""
    return f"{key}\n{content}"


class NotesMixin(SearchMixin):
    """Agent note storage (key-value pairs within a session).

    Overwrites and deletes archive the prior version to ``notes_history`` and
    keep the ``history_search`` index in sync. Scripted state keys
    (``__script:``) skip both — machine JSON rewritten every cycle.
    """

    async def save_note(
        self, session_id: str, key: str, content: str, *, budget_chars: int | None = None
    ) -> int:
        """Save or update a note within a session, archiving any replaced version.
        Returns the session's resulting agent-note content total in chars.

        With *budget_chars*, a write that would grow that total past the budget
        raises ``NotesBudgetError`` and writes nothing. A write that shrinks the
        total always succeeds, so a store already over budget can only ratchet
        down. The check and the upsert share one transaction, so concurrent
        saves can't slip past it together. Script state (``__script:`` keys) is
        neither counted nor bounded.
        """
        now = _now_iso()
        params = (session_id, key, content, now, now, content, now)
        async with self._transaction():
            sizes = await self._note_sizes(session_id)
            if key.startswith(SCRIPT_STATE_KEY_PREFIX):
                await self._conn.execute(_UPSERT_SQL, params)
                return sum(sizes.values())
            before = sum(sizes.values())
            sizes[key] = len(content)
            after = sum(sizes.values())
            if budget_chars is not None and after > max(budget_chars, before):
                raise NotesBudgetError(
                    total=after,
                    budget=budget_chars,
                    sizes=sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])),
                )
            cursor = await self._conn.execute(
                "SELECT content, updated_at FROM notes WHERE session_id = ? AND key = ?",
                (session_id, key),
            )
            prior = await cursor.fetchone()
            await self._conn.execute(_UPSERT_SQL, params)
            if prior is not None and prior["content"] != content:
                await self._archive_note_version(
                    session_id=session_id,
                    key=key,
                    content=prior["content"],
                    updated_at=prior["updated_at"],
                    superseded_at=now,
                    reason="overwrite",
                )
            await self._history_index_replace(
                session_id=session_id,
                source=HistorySource.NOTE,
                ref=key,
                content=_note_index_text(key, content),
                created_at=now,
            )
            return after

    async def _note_sizes(self, session_id: str) -> dict[str, int]:
        """Content size per agent note (script state excluded)."""
        cursor = await self._conn.execute(
            f"SELECT key, length(content) AS chars FROM notes "
            f"WHERE session_id = ? AND {_NOT_SCRIPT}",
            (session_id,),
        )
        return {row["key"]: row["chars"] for row in await cursor.fetchall()}

    async def get_notes(self, session_id: str) -> list[AgentNote]:
        """All agent notes for a session (script state excluded), most recently
        updated first."""
        cursor = await self._conn.execute(
            f"SELECT session_id, key, content, updated_at FROM notes "
            f"WHERE session_id = ? AND {_NOT_SCRIPT} ORDER BY updated_at DESC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_note(r) for r in rows]

    async def count_notes(self, session_id: str) -> int:
        """Count a session's agent notes (script state excluded)."""
        return await self._count(
            f"SELECT COUNT(*) FROM notes WHERE session_id = ? AND {_NOT_SCRIPT}", (session_id,)
        )

    async def get_note(self, session_id: str, key: str) -> AgentNote | None:
        """Get a single note by key, or None if not found."""
        cursor = await self._conn.execute(
            "SELECT session_id, key, content, updated_at FROM notes "
            "WHERE session_id = ? AND key = ?",
            (session_id, key),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return row_to_note(row)

    async def delete_note(self, session_id: str, key: str) -> bool:
        """Delete a note by key, archiving the deleted version. Returns True if it existed."""
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT content, updated_at FROM notes WHERE session_id = ? AND key = ?",
                (session_id, key),
            )
            prior = await cursor.fetchone()
            if prior is None:
                return False
            await self._conn.execute(
                "DELETE FROM notes WHERE session_id = ? AND key = ?", (session_id, key)
            )
            if not key.startswith(SCRIPT_STATE_KEY_PREFIX):
                await self._archive_note_version(
                    session_id=session_id,
                    key=key,
                    content=prior["content"],
                    updated_at=prior["updated_at"],
                    superseded_at=_now_iso(),
                    reason="delete",
                )
                await self._history_index_delete(
                    session_id=session_id, source=HistorySource.NOTE, ref=key
                )
            return True

    async def get_note_history_counts(self, session_id: str) -> dict[str, int]:
        """Archived version counts per note key (only keys with history appear)."""
        cursor = await self._conn.execute(
            "SELECT key, COUNT(*) AS n FROM notes_history WHERE session_id = ? GROUP BY key",
            (session_id,),
        )
        return {row["key"]: row["n"] for row in await cursor.fetchall()}

    async def get_note_history(
        self, session_id: str, key: str | None = None, *, limit: int | None = 20
    ) -> list[NoteHistoryEntry]:
        """Get archived note versions, most recently superseded first (all with ``limit=None``)."""
        sql = (
            "SELECT id, session_id, key, content, updated_at, superseded_at, reason "
            "FROM notes_history WHERE session_id = ?"
        )
        params: list[object] = [session_id]
        if key is not None:
            sql += " AND key = ?"
            params.append(key)
        sql += " ORDER BY superseded_at DESC LIMIT ?"
        params.append(-1 if limit is None else limit)  # SQLite: LIMIT -1 is unbounded
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        return [row_to_note_history(row) for row in rows]

    async def _archive_note_version(
        self,
        *,
        session_id: str,
        key: str,
        content: str,
        updated_at: str,
        superseded_at: str,
        reason: str,
    ) -> None:
        await self._write(
            "INSERT INTO notes_history (id, session_id, key, content, "
            "updated_at, superseded_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (generate_id(), session_id, key, content, updated_at, superseded_at, reason),
        )
        await self._history_index_append(
            session_id=session_id,
            source=HistorySource.NOTE_HISTORY,
            ref=key,
            content=_note_index_text(key, content),
            created_at=updated_at,
        )
