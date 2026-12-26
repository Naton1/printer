"""Cycles mixin — cycle CRUD, history, and bulk queries."""

import json
from collections import defaultdict
from datetime import datetime

from printer.support.types import AgentRole, TradingMode
from printer.support.utils import generate_id
from printer.tracking._converters import row_to_cycle, row_to_order
from printer.tracking._helpers import (
    _build_filter,
    _cycle_number_map,
    _in_clause,
    _now,
    _numbered_cycles,
    _parse_dt,
    _ts,
)
from printer.tracking._runs import RunsMixin, TokenMetrics
from printer.tracking._search import SearchMixin
from printer.tracking.models import (
    FINISHED_CYCLE_STATUSES,
    OUTCOME_CYCLE_STATUSES,
    TRADING_MODE_SNAPSHOT_KEY,
    Cycle,
    CycleBreakdown,
    CycleHistoryEntry,
    CycleStatus,
    HistorySource,
    LastReport,
    OmittedCycleEntry,
    OrderLog,
    PendingMemoryCycle,
    RunModel,
    UnfinishedRows,
)

# The cycle's agent made a tool call: how rows tell an attempt that acted, since they
# don't keep AgentResult.tool_uses.
_AGENT_CALLED = (
    f"EXISTS (SELECT 1 FROM tool_calls t WHERE t.cycle_id = c.id AND t.role = '{AgentRole.AGENT}')"
)


class CyclesMixin(RunsMixin, SearchMixin):
    """Cycle CRUD, history retrieval, and cycle-scoped bulk queries."""

    def _report_fields(self, structured_output: str | None, cycle_id: str) -> tuple[str, str]:
        """Parse (summary, next_cycle_plan) from a report blob.

        Corrupt input warns and yields empty fields — callers (indexing,
        history rendering) degrade rather than fail.
        """
        if not structured_output:
            return "", ""
        try:
            parsed = json.loads(structured_output)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            self._log.warning(
                "structured_output_corrupt",
                cycle_id=cycle_id,
                raw=structured_output[:200],
            )
            return "", ""
        return parsed.get("summary", ""), parsed.get("next_cycle_plan", "")

    async def create_cycle(
        self,
        harness: str,
        model: str,
        agent_role: AgentRole,
        strategy_name: str = "",
        config_snapshot: dict[str, object] | None = None,
        prompt: str = "",
        session_id: str = "",
        wake_reason: str | None = None,
        effort: str | None = None,
    ) -> str:
        """Create a new cycle and return its ID.

        Increments the session's cycle_count in the same transaction so the
        two stay in sync even if the process crashes. ``wake_reason`` records
        the watcher trigger when a cycle was woken early.
        """
        cycle_id = generate_id()
        now = _now()
        config_json = json.dumps(config_snapshot or {})

        async with self._transaction():
            await self._conn.execute(
                "INSERT INTO cycles (id, harness, model, agent_role, "
                "strategy_name, config_snapshot, wake_reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    cycle_id,
                    harness,
                    model,
                    agent_role.value,
                    strategy_name,
                    config_json,
                    wake_reason,
                ),
            )
            await self.start_agent_run(
                run_id=cycle_id,
                agent_type=agent_role,
                session_id=session_id,
                cycle_id=cycle_id,
                started_at=now,
                prompt=prompt,
                status=CycleStatus.RUNNING,
                run_model=RunModel(harness, model, effort),
            )
            if session_id:
                await self._conn.execute(
                    "UPDATE sessions SET cycle_count = cycle_count + 1 WHERE id = ?",
                    (session_id,),
                )
        self._log.info("cycle_created", cycle_id=cycle_id, harness=harness, role=agent_role.value)
        return cycle_id

    async def complete_cycle(
        self,
        cycle_id: str,
        status: CycleStatus,
        structured_output: str | None = None,
        token_metrics: TokenMetrics | None = None,
        error: str | None = None,
    ) -> None:
        """Mark a cycle as finished.

        ``structured_output`` (the agent's JSON output blob) is mirrored into
        ``agent_runs.result_json`` so the generic ``/runs/{id}`` page renders
        it alongside every other agent type's structured output. ``error``
        records the failure reason for a FAILED or RATE_LIMITED cycle.
        """
        now = _now()
        summary, plan = self._report_fields(structured_output, cycle_id)
        report_text = "\n\n".join(p for p in (summary, plan) if p)
        async with self._transaction():
            await self._conn.execute(
                "UPDATE cycles SET structured_output = ?, error = ? WHERE id = ?",
                (structured_output, error, cycle_id),
            )
            await self.complete_agent_run(
                cycle_id,
                status=status,
                ended_at=now,
                result_json=structured_output,
                token_metrics=token_metrics,
            )
            await self._history_index_from_run(
                source=HistorySource.CYCLE_REPORT, run_id=cycle_id, content=report_text
            )
        self._log.info("cycle_completed", cycle_id=cycle_id, status=status)

    async def get_cycle(self, cycle_id: str) -> Cycle | None:
        """Get a cycle by ID."""
        cursor = await self._conn.execute("SELECT * FROM cycles_full WHERE id = ?", (cycle_id,))
        row = await cursor.fetchone()
        if not row:
            return None
        return row_to_cycle(row)

    async def get_cycles_bulk(self, cycle_ids: list[str]) -> list[Cycle]:
        """Get multiple cycles by ID in a single query."""
        if not cycle_ids:
            return []
        placeholders, params = _in_clause(cycle_ids)
        cursor = await self._conn.execute(
            f"SELECT * FROM cycles_full WHERE id IN ({placeholders})", params
        )
        rows = await cursor.fetchall()
        return [row_to_cycle(r) for r in rows]

    async def get_next_cycle_start(self, session_id: str, started_at: datetime) -> datetime | None:
        """When the session's next cycle after one started at *started_at*
        began; None for its latest cycle."""
        cursor = await self._conn.execute(
            "SELECT MIN(started_at) FROM cycles_full WHERE session_id = ? AND started_at > ?",
            (session_id, _ts(started_at)),
        )
        row = await cursor.fetchone()
        return _parse_dt(row[0]) if row and row[0] else None

    async def list_cycles(
        self,
        limit: int | None = 50,
        strategy_name: str | None = None,
        session_id: str | None = None,
        offset: int = 0,
    ) -> list[Cycle]:
        """List recent cycles, newest first (all with ``limit=None``). Optionally
        filter by strategy or session."""
        where, params = _build_filter(session_id, strategy_name)
        params.append(-1 if limit is None else limit)  # SQLite: LIMIT -1 is unbounded
        params.append(offset)
        cursor = await self._conn.execute(
            f"SELECT * FROM cycles_full {where}ORDER BY started_at DESC LIMIT ? OFFSET ?",
            tuple(params),
        )
        rows = await cursor.fetchall()
        return [row_to_cycle(r) for r in rows]

    async def count_cycles(
        self,
        session_id: str | None = None,
        strategy_name: str | None = None,
    ) -> int:
        """Count cycles, optionally filtered by session or strategy."""
        where, params = _build_filter(session_id, strategy_name)
        return await self._count(
            f"SELECT COUNT(*) FROM cycles_full {where}",
            tuple(params),
        )

    async def get_cycle_number(self, session_id: str, cycle_id: str) -> int | None:
        """Get a cycle's 1-based ordinal number within its session.

        Returns None if the cycle doesn't exist or doesn't belong to the session.
        """
        # Anchoring the count on the target row itself makes a missing row
        # return no rows — one dispatch proves both existence and ordinal.
        cursor = await self._conn.execute(
            "SELECT (SELECT COUNT(*) FROM cycles_full "
            "        WHERE session_id = t.session_id AND started_at < t.started_at) + 1 "
            "FROM cycles_full t WHERE t.id = ? AND t.session_id = ?",
            (cycle_id, session_id),
        )
        row = await cursor.fetchone()
        return int(row[0]) if row is not None else None

    async def get_adjacent_cycle_ids(
        self, session_id: str, started_at: datetime
    ) -> tuple[str | None, str | None]:
        """The session's cycles started just before and just after *started_at*."""
        ts = _ts(started_at)
        cursor = await self._conn.execute(
            "SELECT (SELECT id FROM cycles_full WHERE session_id = ? AND started_at < ? "
            "        ORDER BY started_at DESC LIMIT 1), "
            "       (SELECT id FROM cycles_full WHERE session_id = ? AND started_at > ? "
            "        ORDER BY started_at LIMIT 1)",
            (session_id, ts, session_id, ts),
        )
        row = await cursor.fetchone()
        return (row[0], row[1]) if row else (None, None)

    async def get_trading_mode_at(self, session_id: str, at: datetime) -> TradingMode | None:
        """The trading mode the session's latest cycle started by *at* ran in;
        None when no cycle by then recorded one."""
        cursor = await self._conn.execute(
            "SELECT json_extract(config_snapshot, ?) AS mode FROM cycles_full "
            "WHERE session_id = ? AND started_at <= ? AND mode IS NOT NULL "
            "ORDER BY started_at DESC LIMIT 1",
            (f"$.{TRADING_MODE_SNAPSHOT_KEY}", session_id, _ts(at)),
        )
        row = await cursor.fetchone()
        return TradingMode(row["mode"]) if row is not None else None

    async def next_cycle_number(self, session_id: str) -> int:
        """The 1-based ordinal the session's next cycle row will take.

        Same space as ``get_cycle_id_by_number``: every attempt that wrote a
        row counts, whatever its status.
        """
        return await self.count_cycles(session_id=session_id) + 1

    async def get_cycle_id_by_number(
        self,
        session_id: str,
        cycle_number: int,
    ) -> str | None:
        """Resolve a 1-based cycle number to its UUID within a session.

        Cycle numbers count all cycles chronologically (1 = first),
        regardless of status.  Returns None if the cycle number is out of range.
        """
        cursor = await self._conn.execute(
            "SELECT id FROM cycles_full WHERE session_id = ? ORDER BY started_at LIMIT 1 OFFSET ?",
            (session_id, cycle_number - 1),
        )
        row = await cursor.fetchone()
        return row["id"] if row else None

    async def count_cycle_outcomes(
        self, session_id: str, after_cycle_id: str | None = None
    ) -> CycleBreakdown:
        """Per-outcome attempt counts — the whole session, or only cycles
        started after the given cycle."""
        ph, statuses = _in_clause(OUTCOME_CYCLE_STATUSES)
        query = (
            f"SELECT status, COUNT(*) AS n FROM cycles_full "
            f"WHERE session_id = ? AND status IN ({ph})"
        )
        params: list[object] = [session_id, *statuses]
        if after_cycle_id is not None:
            query += " AND started_at > (SELECT started_at FROM cycles_full WHERE id = ?)"
            params.append(after_cycle_id)
        cursor = await self._conn.execute(f"{query} GROUP BY status", params)
        return CycleBreakdown.from_counts(
            {row["status"]: row["n"] for row in await cursor.fetchall()}
        )

    async def get_order_recency(self, session_id: str) -> tuple[CycleBreakdown, datetime | None]:
        """Return ``(breakdown, idle_since)`` for a session.

        ``breakdown`` covers cycle attempts started after the session's last
        order submission — the whole session when it has never placed an
        order. ``idle_since`` is when the idle stretch began: the last order's
        timestamp, or the first finished cycle's start for a session with no
        orders. ``None`` with no finished cycles.
        """
        stats = await self.get_order_recency_bulk([session_id])
        return stats.get(session_id, (CycleBreakdown(), None))

    async def get_order_recency_bulk(
        self, session_ids: list[str]
    ) -> dict[str, tuple[CycleBreakdown, datetime | None]]:
        """Per-session ``(breakdown, idle_since)`` — see ``get_order_recency``.

        Sessions with no orders and no counted cycles are absent — callers
        default to ``(CycleBreakdown(), None)``.
        """
        if not session_ids:
            return {}
        ph_ids, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT session_id, MAX(created_at) AS t FROM orders "
            f"WHERE session_id IN ({ph_ids}) GROUP BY session_id",
            ids,
        )
        last_order = {row["session_id"]: row["t"] for row in await cursor.fetchall()}
        # All timestamps are _now_iso() UTC strings, so text comparison is valid;
        # '' (never ordered) admits every run. The per-session lower bound makes
        # each session a range seek on its run index.
        ph_status, statuses = _in_clause(OUTCOME_CYCLE_STATUSES)
        cursor = await self._conn.execute(
            f"SELECT cf.session_id, cf.status, COUNT(*) AS n, "
            f"  MIN(cf.started_at) AS first_at "
            f"FROM sessions s "
            f"INNER JOIN cycles_full cf ON cf.session_id = s.id AND cf.started_at > COALESCE("
            f"  (SELECT MAX(o.created_at) FROM orders o WHERE o.session_id = s.id), '') "
            f"WHERE s.id IN ({ph_ids}) AND cf.status IN ({ph_status}) "
            f"GROUP BY cf.session_id, cf.status",
            (*ids, *statuses),
        )
        counts: dict[str, dict[str, int]] = defaultdict(dict)
        first_finished: dict[str, str] = {}
        for row in await cursor.fetchall():
            sid = row["session_id"]
            counts[sid][row["status"]] = row["n"]
            if row["status"] in FINISHED_CYCLE_STATUSES:
                first = first_finished.get(sid)
                if first is None or row["first_at"] < first:
                    first_finished[sid] = row["first_at"]
        stats: dict[str, tuple[CycleBreakdown, datetime | None]] = {}
        for sid in session_ids:
            if sid not in counts and sid not in last_order:
                continue
            idle_iso = last_order.get(sid) or first_finished.get(sid)
            stats[sid] = (
                CycleBreakdown.from_counts(counts.get(sid, {})),
                _parse_dt(idle_iso) if idle_iso else None,
            )
        return stats

    async def get_cycle_number_map(
        self, session_id: str, cycle_ids: set[str] | None = None
    ) -> dict[str, int]:
        """Return ``{cycle_id: cycle_number}`` for cycles in a session.

        Cycle numbers count all cycles chronologically (1 = first),
        regardless of status.  When *cycle_ids* is provided, only includes
        entries for those IDs (but numbering is still based on the full
        chronological order).
        """
        return await _cycle_number_map(self._conn, session_id, cycle_ids)

    async def get_cycle_prompt(self, cycle_id: str) -> str | None:
        """Get the full prompt (system + user) that was sent to the agent for a cycle."""
        cursor = await self._conn.execute(
            "SELECT prompt FROM cycles_full WHERE id = ?", (cycle_id,)
        )
        row = await cursor.fetchone()
        return row["prompt"] if row else None

    async def get_cycle_history(
        self,
        session_id: str,
        limit: int = 5,
        offset: int = 0,
    ) -> tuple[list[CycleHistoryEntry], list[OmittedCycleEntry]]:
        """Get recent cycle summaries with orders for a session.

        Returns ``(entries, omitted)``. Entries carry cycle metadata, parsed
        structured output fields (summary, next_cycle_plan), and associated
        orders, most recent first; raw output text is excluded to keep
        responses compact.  Omitted names every cycle within the page's span
        that never finished, so the holes in the cycle-number sequence read as
        throttling rather than a gap in the record.
        """
        # Number across ALL cycles, then keep only the finished ones.
        ph, statuses = _in_clause(FINISHED_CYCLE_STATUSES)
        numbered = _numbered_cycles("id, started_at, ended_at, status, structured_output")
        cursor = await self._conn.execute(
            f"WITH numbered AS ({numbered}) "
            f"SELECT id, started_at, ended_at, status, structured_output, cycle_number "
            f"FROM numbered "
            f"WHERE status IN ({ph}) "
            f"ORDER BY started_at DESC LIMIT ? OFFSET ?",
            # One row past the page shows whether an older finished cycle remains.
            (session_id, *statuses, limit + 1, offset),
        )
        rows = list(await cursor.fetchall())
        has_older = len(rows) > limit
        rows = rows[:limit]
        # An empty first page still owes an account of the cycles that ran —
        # a session whose every cycle aborted is exactly when silence misleads.
        if not rows:
            omitted = [] if offset else await self._omitted_cycles(session_id)
            return [], omitted
        # The page holding the oldest finished cycle also owns the cycles before it.
        omitted = await self._omitted_cycles(
            session_id,
            since=rows[-1]["started_at"] if has_older else None,
            page_top=rows[0]["started_at"],
        )

        # Batch-fetch orders for all cycles in one query (avoids N+1)
        cycle_ids = [row["id"] for row in rows]
        orders_by_cycle: dict[str, list[OrderLog]] = defaultdict(list)
        ph, ids = _in_clause(cycle_ids)
        order_cursor = await self._conn.execute(
            f"SELECT * FROM orders WHERE cycle_id IN ({ph}) ORDER BY created_at",
            ids,
        )
        for tr in await order_cursor.fetchall():
            orders_by_cycle[tr["cycle_id"]].append(row_to_order(tr))

        result: list[CycleHistoryEntry] = []
        for row in rows:
            summary, next_cycle_plan = self._report_fields(row["structured_output"], row["id"])
            result.append(
                CycleHistoryEntry(
                    cycle_number=row["cycle_number"],
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                    status=row["status"],
                    summary=summary,
                    next_cycle_plan=next_cycle_plan,
                    orders=orders_by_cycle.get(row["id"], []),
                )
            )

        return result, omitted

    async def get_cycles_pending_memory(
        self, session_id: str, *, limit: int
    ) -> tuple[list[PendingMemoryCycle], int]:
        """Report-producing cycles started after the newest cycle captured in
        running memory.

        Returns ``(cycles, latest)``: the oldest *limit* pending cycles, oldest
        first, so a backlog drains in order instead of being skipped past; and
        the newest pending cycle's number (0 when none are pending). With no
        memory yet there is nothing to catch up on, so capture starts at the
        newest *limit* report cycles.
        """
        numbered = _numbered_cycles("id, started_at, structured_output")
        # Runs are sequential and each is attributed to the newest cycle it
        # captured, so the newest memory row marks the newest captured cycle.
        cursor = await self._conn.execute(
            f"WITH numbered AS ({numbered}) "
            f"SELECT id, cycle_number, structured_output, MAX(cycle_number) OVER () AS latest "
            f"FROM numbered "
            f"WHERE structured_output IS NOT NULL AND started_at > COALESCE(("
            f"  SELECT c.started_at FROM running_memory_history_full r "
            f"  JOIN cycles_full c ON c.id = r.cycle_id WHERE r.session_id = ? "
            f"  ORDER BY r.created_at DESC LIMIT 1"
            f"), ("
            f"  SELECT started_at FROM cycles_full "
            f"  WHERE session_id = ? AND structured_output IS NOT NULL "
            f"  ORDER BY started_at DESC LIMIT 1 OFFSET ?"
            f"), '') "
            f"ORDER BY started_at LIMIT ?",
            (session_id, session_id, session_id, limit, limit),
        )
        rows = list(await cursor.fetchall())
        cycles: list[PendingMemoryCycle] = []
        for row in rows:
            summary, plan = self._report_fields(row["structured_output"], row["id"])
            cycles.append(
                PendingMemoryCycle(
                    cycle_id=row["id"],
                    cycle_number=row["cycle_number"],
                    summary=summary,
                    next_cycle_plan=plan,
                )
            )
        return cycles, rows[0]["latest"] if rows else 0

    async def _omitted_cycles(
        self,
        session_id: str,
        *,
        since: str | None = None,
        page_top: str | None = None,
    ) -> list[OmittedCycleEntry]:
        """Number every cycle that never finished, within a page.

        A page owns the unfinished cycles from its oldest entry (*since*) up
        to the next finished cycle above *page_top*, so paging explains every
        cycle number exactly once.  Either bound defaults to open: the newest
        page has nothing finished above it, so it runs to the live cycle; the
        oldest page has nothing finished below it, so it runs to the session's
        first cycle; and a page with no entries at all spans the whole
        session.
        """
        ph, statuses = _in_clause(FINISHED_CYCLE_STATUSES)
        next_finished = None
        if page_top is not None:
            cursor = await self._conn.execute(
                f"SELECT started_at FROM cycles_full "
                f"WHERE session_id = ? AND status IN ({ph}) AND started_at > ? "
                f"ORDER BY started_at LIMIT 1",
                (session_id, *statuses, page_top),
            )
            row = await cursor.fetchone()
            next_finished = row["started_at"] if row else None

        cursor = await self._conn.execute(
            f"WITH numbered AS ({_numbered_cycles('started_at, status')}) "
            f"SELECT cycle_number, status FROM numbered "
            f"WHERE status NOT IN ({ph}) "
            f"AND (? IS NULL OR started_at >= ?) "
            f"AND (? IS NULL OR started_at < ?) "
            f"ORDER BY cycle_number DESC",
            (session_id, *statuses, since, since, next_finished, next_finished),
        )
        return [
            OmittedCycleEntry(cycle_number=row["cycle_number"], status=row["status"])
            for row in await cursor.fetchall()
        ]

    async def get_last_report_cycle(self, session_id: str) -> Cycle | None:
        """Get the newest cycle that produced a report — the agent's real previous cycle.

        Any status: a timed-out or cancelled cycle can carry a salvaged report
        the agent submitted before the kill — that's newer plan context than
        the prior completed cycle's, and resume should keep the same
        continuity the in-process loop does.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM cycles_full "
            "WHERE session_id = ? AND structured_output IS NOT NULL "
            "ORDER BY started_at DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return row_to_cycle(row) if row else None

    async def last_ran_at(self, session_id: str) -> datetime | None:
        """When the session's agent last ran: the end of its newest cycle that
        produced a report or made a tool call. None when it never has."""
        cursor = await self._conn.execute(
            "SELECT c.ended_at FROM cycles_full c WHERE c.session_id = ? "
            f"AND (c.structured_output IS NOT NULL OR {_AGENT_CALLED}) "
            "ORDER BY c.started_at DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return _parse_dt(row[0]) if row and row[0] else None

    async def unfinished_since_report(self, session_id: str) -> UnfinishedRows:
        """Every cycle after the session's last report, however many."""
        cursor = await self._conn.execute(
            "SELECT COUNT(*), MIN(started_at), SUM(acted), "
            "MAX(CASE WHEN acted THEN started_at END) FROM ("
            f"  SELECT c.started_at, {_AGENT_CALLED} AS acted FROM cycles_full c "
            "  WHERE c.session_id = ? AND c.started_at > COALESCE(("
            "    SELECT MAX(started_at) FROM cycles_full "
            "    WHERE session_id = ? AND structured_output IS NOT NULL), ''))",
            (session_id, session_id),
        )
        attempts, first, acted, latest = await cursor.fetchone() or (0, None, None, None)
        status = None
        if latest:
            cursor = await self._conn.execute(
                "SELECT status FROM cycles_full WHERE session_id = ? AND started_at = ?",
                (session_id, latest),
            )
            (status,) = await cursor.fetchone() or (None,)
        return UnfinishedRows(
            attempts=attempts,
            first_started_at=_parse_dt(first) if first else None,
            acted=acted or 0,
            latest_acted_at=_parse_dt(latest) if latest else None,
            latest_acted_status=CycleStatus(status) if status else None,
        )

    async def get_last_reports(self, session_ids: list[str]) -> dict[str, LastReport]:
        """Each session's newest report, the cycle :meth:`get_last_report_cycle` picks."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            "SELECT s.id AS session_id, cf.id AS cycle_id, cf.structured_output, cf.ended_at "
            "FROM sessions s INNER JOIN cycles_full cf ON cf.id = ("
            "  SELECT f.id FROM cycles_full f "
            "  WHERE f.session_id = s.id AND f.structured_output IS NOT NULL "
            "  ORDER BY f.started_at DESC LIMIT 1"
            f") WHERE s.id IN ({ph})",
            ids,
        )
        return {
            row["session_id"]: LastReport(
                row["cycle_id"],
                row["structured_output"],
                _parse_dt(row["ended_at"]) if row["ended_at"] else None,
            )
            for row in await cursor.fetchall()
        }

    async def get_last_cycle_info(
        self, session_ids: list[str]
    ) -> dict[str, tuple[datetime, CycleStatus]]:
        """Get the most recent ended cycle's end time and status per session in one query."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        # A session runs one cycle at a time, so its newest-started ended cycle is
        # also its last to end; ordering by start lets each session seek its run index.
        cursor = await self._conn.execute(
            f"SELECT s.id AS session_id, cf.ended_at, cf.status FROM sessions s "
            f"INNER JOIN cycles_full cf ON cf.id = ("
            f"  SELECT f.id FROM cycles_full f "
            f"  WHERE f.session_id = s.id AND f.ended_at IS NOT NULL "
            f"  ORDER BY f.started_at DESC LIMIT 1"
            f") WHERE s.id IN ({ph})",
            ids,
        )
        rows = await cursor.fetchall()
        info: dict[str, tuple[datetime, CycleStatus]] = {}
        for row in rows:
            ended, status = row["ended_at"], row["status"]
            if ended is not None and status is not None:
                info[row["session_id"]] = (_parse_dt(ended), CycleStatus(status))
        return info
