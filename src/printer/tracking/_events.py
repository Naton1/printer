"""Events mixin — cycle event storage and streaming."""

from collections.abc import Collection

from printer.support.sandbox_denials import SCANNED_TOOLS, DenialSource
from printer.support.types import AgentRole
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_event_block
from printer.tracking._helpers import _in_clause, _now_iso
from printer.tracking.models import EventBlock, EventChunk


class EventsMixin(TrackingStoreBase):
    """Cycle event append, retrieval, and streaming support."""

    async def append_event(
        self,
        run_id: str,
        *,
        seq: int,
        event_type: str,
        content: str,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        role: AgentRole = AgentRole.AGENT,
        parent_tool_use_id: str | None = None,
    ) -> None:
        """Append a typed event row for live streaming."""
        now = _now_iso()
        await self._write(
            "INSERT INTO cycle_events "
            "(run_id, seq, event_type, timestamp, "
            "content, tool_name, tool_call_id, role, parent_tool_use_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                seq,
                event_type,
                now,
                content,
                tool_name,
                tool_call_id,
                role,
                parent_tool_use_id,
            ),
        )

    async def denial_cursor(self) -> tuple[int, str]:
        """Where a sandbox denial scan starts: past every event and run so far."""
        return await self._count("SELECT COALESCE(MAX(rowid), 0) FROM cycle_events"), _now_iso()

    async def denial_sources(
        self, after: tuple[int, str]
    ) -> tuple[tuple[int, str], list[DenialSource]]:
        """Agent output since the cursor ``after`` that can show a sandbox denial: the
        results of the tools that run confined, each with its call's input, and the
        errors of runs that ended since. Returns the cursor past them, and them."""
        after_rowid, ended_after = after
        now = _now_iso()
        placeholders, tools = _in_clause(sorted(SCANNED_TOOLS))
        cursor = await self._conn.execute(
            "SELECT e.rowid, r.session_id, r.agent_type, e.tool_name, e.content, "
            "COALESCE(c.content, '') FROM cycle_events e JOIN agent_runs r ON r.id = e.run_id "
            "LEFT JOIN cycle_events c ON c.run_id = e.run_id AND c.event_type = 'tool_call' "
            "AND c.tool_call_id = e.tool_call_id "
            "WHERE e.rowid > ? AND e.event_type IN ('tool_result', 'tool_error') "
            f"AND e.tool_name IN ({placeholders}) ORDER BY e.rowid",
            (after_rowid, *tools),
        )
        events = list(await cursor.fetchall())
        cursor = await self._conn.execute(
            "SELECT r.session_id, r.agent_type, r.error, c.error FROM agent_runs r "
            "LEFT JOIN cycles c ON c.id = r.id WHERE r.ended_at > ? AND r.ended_at <= ? "
            "AND (r.error IS NOT NULL OR c.error IS NOT NULL)",
            (ended_after, now),
        )
        errors = await cursor.fetchall()
        sources = [DenialSource(*row[1:]) for row in events]
        sources += [
            DenialSource(sid, role, None, "\n".join(filter(None, (run_error, cycle_error))))
            for sid, role, run_error, cycle_error in errors
        ]
        return (events[-1][0] if events else after_rowid, now), sources

    async def get_live_output_incremental(
        self, run_id: str, after_seq: int = -1
    ) -> tuple[list[EventChunk], int]:
        """Get event chunks after a given seq number.

        Returns (list of EventChunk, max_seq).
        """
        cursor = await self._conn.execute(
            "SELECT seq, event_type, content, tool_name, timestamp, "
            "tool_call_id, parent_tool_use_id "
            "FROM cycle_events "
            "WHERE run_id = ? AND seq > ? ORDER BY seq",
            (run_id, after_seq),
        )
        rows = list(await cursor.fetchall())
        events = [
            EventChunk(
                row["event_type"],
                row["content"],
                row["tool_name"] or "",
                row["timestamp"] or "",
                row["tool_call_id"] or "",
                row["parent_tool_use_id"] or "",
            )
            for row in rows
        ]
        max_seq = rows[-1]["seq"] if rows else after_seq
        return events, max_seq

    async def get_event_blocks(
        self,
        run_id: str,
        event_types: Collection[str] | None = None,
        tool_name: str | None = None,
        search: str | None = None,
        limit: int = 0,
        offset: int = 0,
        seq: int | None = None,
    ) -> tuple[list[EventBlock], int]:
        """Get cycle_events rows for *run_id*, optionally filtered.

        Each row is one atomic block — its ``seq`` doubles as the block
        identifier callers can pass back via *seq* to fetch full content.
        Returns ``(rows, total)`` where total is the count before pagination.
        When *limit* is 0 (default), returns all rows without a COUNT query.
        """
        conditions = ["run_id = ?"]
        params: list[object] = [run_id]
        if event_types:
            placeholders, values = _in_clause(event_types)
            conditions.append(f"event_type IN ({placeholders})")
            params.extend(values)
        if tool_name:
            conditions.append("tool_name = ?")
            params.append(tool_name)
        if seq is not None:
            conditions.append("seq = ?")
            params.append(seq)
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("content LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")

        where = " AND ".join(conditions)
        base_sql = (
            f"SELECT seq, event_type, timestamp, content, "
            f"tool_name, tool_call_id, parent_tool_use_id "
            f"FROM cycle_events WHERE {where} ORDER BY seq"
        )

        if limit:
            total = await self._count(
                f"SELECT COUNT(*) FROM cycle_events WHERE {where}", tuple(params)
            )
            cursor = await self._conn.execute(
                f"{base_sql} LIMIT ? OFFSET ?", [*params, limit, offset]
            )
            rows = [row_to_event_block(row) for row in await cursor.fetchall()]
        else:
            cursor = await self._conn.execute(base_sql, params)
            rows = [row_to_event_block(row) for row in await cursor.fetchall()]
            total = len(rows)

        return rows, total
