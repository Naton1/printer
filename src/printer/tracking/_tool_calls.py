"""Tool calls mixin — MCP tool call audit logging and queries."""

from collections.abc import Collection
from datetime import datetime

from printer.support.types import AgentRole
from printer.support.utils import generate_id
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_tool_call
from printer.tracking._helpers import _in_clause, _now_iso, _ts
from printer.tracking.models import (
    SubagentStrategyBreakdown,
    SubagentUsageStats,
    ToolCallRecord,
    ToolUsageStats,
)

# What counts as a real error: designed budget/deadline refusals are policy and
# benign errors are expected domain outcomes (e.g. "No position in X" from a
# position lookup while flat) — neither is a failure. One home so list filters
# and aggregate CASEs can't diverge.
_REAL_ERROR_PREDICATE = "error IS NOT NULL AND refused = 0 AND benign = 0"


def _all_tool_calls_where(
    *, tool_name: str | None, errors_only: bool, refused_only: bool = False
) -> tuple[str, tuple[object, ...]]:
    """Build WHERE clause for cross-session tool_calls queries.

    ``errors_only`` excludes designed refusals and benign errors — policy and
    expected domain outcomes, not failures; ``refused_only`` selects exactly
    the refusals instead.
    """
    conditions: list[str] = []
    params: list[object] = []
    if tool_name:
        conditions.append("tool_name = ?")
        params.append(tool_name)
    if errors_only:
        conditions.append(_REAL_ERROR_PREDICATE)
    if refused_only:
        conditions.append("refused = 1")
    where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
    return where, tuple(params)


class ToolCallsMixin(TrackingStoreBase):
    """Tool call audit logging and retrieval."""

    async def log_tool_call(
        self,
        cycle_id: str | None,
        tool_name: str,
        args_json: str,
        duration_ms: int,
        error: str | None = None,
        result_text: str | None = None,
        role: AgentRole = AgentRole.AGENT,
        run_id: str = "",
        subagent_name: str = "",
        refused: bool = False,
        benign: bool = False,
        from_script: bool = False,
    ) -> str:
        """Log an MCP tool call and return its ID.

        ``refused`` marks a designed budget/deadline refusal and ``benign`` a
        designed domain outcome delivered as an error (``BenignToolError``) —
        both visible in the audit trail but excluded from error-rate aggregates.
        ``from_script`` marks a call a workspace script made under the bearer.
        Once called, the row lands even if the caller is then cancelled —
        unless it joins the caller's own open transaction, whose outcome decides.
        """
        call_id = generate_id()
        now = _now_iso()

        await self._write_detached(
            "INSERT INTO tool_calls (id, cycle_id, timestamp, tool_name, args_json, "
            "duration_ms, error, result_text, role, run_id, subagent_name, refused, benign, "
            "from_script) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                call_id,
                cycle_id,
                now,
                tool_name,
                args_json,
                duration_ms,
                error,
                result_text,
                role,
                run_id,
                subagent_name,
                int(refused),
                int(benign),
                int(from_script),
            ),
        )
        return call_id

    async def get_tool_calls(
        self,
        cycle_id: str,
        *,
        role: AgentRole | None = None,
        run_id: str | None = None,
        tool_names: Collection[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ToolCallRecord]:
        """Get tool calls for a cycle, ordered by timestamp.

        When *limit* is None (default), returns all tool calls — existing
        callers are unchanged.  When set, applies LIMIT/OFFSET for pagination.
        When *role* is set, only returns tool calls with that role.
        When *run_id* is set, scopes to a specific sub-run (screen, dream, etc.).
        When *tool_names* is set, only returns calls to those tools.
        """
        sql = "SELECT * FROM tool_calls WHERE cycle_id = ?"
        params: list[object] = [cycle_id]
        if role is not None:
            sql += " AND role = ?"
            params.append(role)
        if tool_names:
            placeholders, values = _in_clause(tool_names)
            sql += f" AND tool_name IN ({placeholders})"
            params.extend(values)
        if run_id is not None:
            sql += " AND run_id = ?"
            params.append(run_id)
        sql += " ORDER BY timestamp"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        cursor = await self._conn.execute(sql, tuple(params))
        rows = await cursor.fetchall()
        return [row_to_tool_call(r) for r in rows]

    async def count_tool_calls(self, cycle_id: str, *, role: AgentRole | None = None) -> int:
        """Count tool calls in a cycle (for pagination metadata)."""
        sql = "SELECT COUNT(*) FROM tool_calls WHERE cycle_id = ?"
        params: list[object] = [cycle_id]
        if role is not None:
            sql += " AND role = ?"
            params.append(role)
        return await self._count(sql, tuple(params))

    async def count_tool_calls_by_cycles(
        self,
        cycle_ids: list[str],
        *,
        role: AgentRole | None = None,
    ) -> dict[str, int]:
        """Batch tool-call counts: ``cycle_id → count`` for the given cycles."""
        if not cycle_ids:
            return {}
        placeholders, values = _in_clause(cycle_ids)
        sql = f"SELECT cycle_id, COUNT(*) AS cnt FROM tool_calls WHERE cycle_id IN ({placeholders})"
        params: tuple[object, ...] = values
        if role is not None:
            sql += " AND role = ?"
            params = (*params, role)
        sql += " GROUP BY cycle_id"
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        return {r["cycle_id"]: r["cnt"] for r in rows}

    async def get_tool_calls_by_run(
        self,
        run_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ToolCallRecord]:
        """Get tool calls for a single agent run (any agent_type), ordered by timestamp."""
        sql = "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY timestamp"
        params: list[object] = [run_id]
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        cursor = await self._conn.execute(sql, tuple(params))
        rows = await cursor.fetchall()
        return [row_to_tool_call(r) for r in rows]

    async def count_tool_calls_by_run(self, run_id: str) -> int:
        """Count tool calls linked to a single agent run via run_id."""
        return await self._count(
            "SELECT COUNT(*) FROM tool_calls WHERE run_id = ?",
            (run_id,),
        )

    async def tool_call_succeeded(self, run_id: str, tool_name: str) -> bool:
        """True iff *tool_name* completed without error at least once in *run_id*
        (refused and cancelled calls carry an error too)."""
        cursor = await self._conn.execute(
            "SELECT 1 FROM tool_calls WHERE run_id = ? AND tool_name = ? AND error IS NULL LIMIT 1",
            (run_id, tool_name),
        )
        row = await cursor.fetchone()
        return row is not None

    async def get_tool_call_by_id(self, tool_call_id: str) -> ToolCallRecord | None:
        """Get a single tool call by its ID."""
        cursor = await self._conn.execute("SELECT * FROM tool_calls WHERE id = ?", (tool_call_id,))
        row = await cursor.fetchone()
        return row_to_tool_call(row) if row else None

    # ── Cross-session tool call queries ────────────────────────────────────

    async def get_tool_usage_stats(self, *, since: datetime | None = None) -> list[ToolUsageStats]:
        """Get aggregate usage stats for all tools, grouped by tool_name.

        If `since` is provided, only includes calls at or after that timestamp.
        """
        where = ""
        params: tuple[object, ...] = ()
        if since is not None:
            where = " WHERE timestamp >= ?"
            params = (_ts(since),)
        cursor = await self._conn.execute(
            "SELECT tool_name, "
            "COUNT(*) AS call_count, "
            f"SUM(CASE WHEN {_REAL_ERROR_PREDICATE} THEN 1 ELSE 0 END) AS error_count, "
            "SUM(CASE WHEN refused = 1 THEN 1 ELSE 0 END) AS refused_count, "
            "CAST(AVG(duration_ms) AS INTEGER) AS avg_duration_ms, "
            "MAX(timestamp) AS last_used "
            f"FROM tool_calls{where} GROUP BY tool_name",
            params,
        )
        rows = await cursor.fetchall()
        return [
            ToolUsageStats(
                tool_name=r["tool_name"],
                call_count=r["call_count"],
                error_count=r["error_count"],
                refused_count=r["refused_count"],
                avg_duration_ms=r["avg_duration_ms"],
                last_used=r["last_used"],
            )
            for r in rows
        ]

    async def get_subagent_usage_stats(
        self, *, since: datetime | None = None
    ) -> list[SubagentUsageStats]:
        """Get aggregate usage stats for all subagents, grouped by (subagent_name, role).

        The same subagent can be invoked by different agent roles (the main
        trading agent, the dreamer, the ops monitor, ...), so rows are keyed by
        ``(subagent_name, role)`` to keep those apart. Reports ``cycles_active``
        (distinct cycles in which the subagent did anything) as the honest
        invocation proxy — raw ``call_count`` overcounts when one invocation
        makes multiple tool calls.

        If `since` is provided, only includes calls at or after that timestamp.
        """
        extra_where = ""
        params: tuple[object, ...] = ()
        if since is not None:
            extra_where = " AND timestamp >= ?"
            params = (_ts(since),)
        cursor = await self._conn.execute(
            "SELECT subagent_name, role, "
            "COUNT(*) AS call_count, "
            "COUNT(DISTINCT cycle_id) AS cycles_active, "
            f"SUM(CASE WHEN {_REAL_ERROR_PREDICATE} THEN 1 ELSE 0 END) AS error_count, "
            "MAX(timestamp) AS last_used "
            f"FROM tool_calls WHERE subagent_name != ''{extra_where} "
            "GROUP BY subagent_name, role",
            params,
        )
        rows = await cursor.fetchall()
        return [
            SubagentUsageStats(
                subagent_name=r["subagent_name"],
                role=r["role"],
                call_count=r["call_count"],
                cycles_active=r["cycles_active"],
                error_count=r["error_count"],
                last_used=r["last_used"],
            )
            for r in rows
        ]

    async def get_subagent_strategy_breakdown(
        self, *, since: datetime | None = None
    ) -> list[SubagentStrategyBreakdown]:
        """Get subagent activity grouped by (subagent_name, role, strategy_name).

        Keyed by role as well as strategy so a subagent shared across roles
        (e.g. the dreamer and the main agent both using the researcher) is
        attributed to the role that actually ran it, not lumped under the
        strategy's main agent. Each row reports ``cycles_active`` (distinct
        cycles for that subagent/role/strategy tuple) within the optional window.

        Tool calls whose ``cycle_id`` doesn't match a real ``cycles`` row are
        excluded by the INNER JOIN — they still surface in
        :meth:`get_subagent_usage_stats` with an empty Strategies column.
        """
        extra_where = ""
        params: tuple[object, ...] = ()
        if since is not None:
            extra_where = " AND tc.timestamp >= ?"
            params = (_ts(since),)
        cursor = await self._conn.execute(
            "SELECT tc.subagent_name AS subagent_name, tc.role AS role, "
            "c.strategy_name AS strategy_name, "
            "COUNT(DISTINCT tc.cycle_id) AS cycles_active "
            "FROM tool_calls tc JOIN cycles c ON tc.cycle_id = c.id "
            f"WHERE tc.subagent_name != ''{extra_where} "
            "GROUP BY tc.subagent_name, tc.role, c.strategy_name",
            params,
        )
        rows = await cursor.fetchall()
        return [
            SubagentStrategyBreakdown(
                subagent_name=r["subagent_name"],
                role=r["role"],
                strategy_name=r["strategy_name"] or "",
                cycles_active=r["cycles_active"],
            )
            for r in rows
        ]

    async def get_all_tool_calls(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        tool_name: str | None = None,
        errors_only: bool = False,
        refused_only: bool = False,
    ) -> list[ToolCallRecord]:
        """Get tool calls across all sessions, most recent first."""
        where, params = _all_tool_calls_where(
            tool_name=tool_name, errors_only=errors_only, refused_only=refused_only
        )
        sql = f"SELECT * FROM tool_calls{where} ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        cursor = await self._conn.execute(sql, (*params, limit, offset))
        rows = await cursor.fetchall()
        return [row_to_tool_call(r) for r in rows]

    async def count_all_tool_calls(
        self,
        *,
        tool_name: str | None = None,
        errors_only: bool = False,
        refused_only: bool = False,
    ) -> int:
        """Count total tool calls across all sessions."""
        where, params = _all_tool_calls_where(
            tool_name=tool_name, errors_only=errors_only, refused_only=refused_only
        )
        return await self._count(f"SELECT COUNT(*) FROM tool_calls{where}", params)
