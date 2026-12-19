"""Snapshots mixin — portfolio snapshots, drawdown, and bulk snapshot queries."""

import json
from collections import defaultdict
from datetime import datetime
from decimal import Decimal

import structlog

from printer.support.utils import AGGREGATE_SESSION_ID, ZERO, generate_id
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_snapshot
from printer.tracking._helpers import (
    MAX_SNAPSHOTS_PER_SESSION,
    _build_filter,
    _in_clause,
    _now_iso,
    _opt_str,
    _parse_dt,
    _time_bounds,
    _ts,
)
from printer.tracking.metrics import drawdown_ratio
from printer.tracking.models import AggregateEquity, PortfolioSnapshot, SessionStatus

logger = structlog.get_logger()


# Peak cumulative P&L of one snapshot series (a session or the aggregate sentinel).
_PEAK_PNL_SQL = (
    "SELECT total_pnl FROM portfolio_snapshots WHERE session_id = ? "
    "ORDER BY CAST(total_pnl AS REAL) DESC LIMIT 1"
)


def _breaker_drawdown(series_id: str, peak_pnl: Decimal, pnl: Decimal, capital: Decimal) -> Decimal:
    """``drawdown_ratio`` for a breaker: an undefined ratio reads as 0 (no breach),
    logged so the fail-open is visible."""
    ratio = drawdown_ratio(peak_pnl, pnl, capital)
    if ratio is None:
        logger.warning(
            "drawdown_breaker_disabled_nonpositive_peak_equity",
            series_id=series_id,
            peak_equity=str(capital + peak_pnl),
        )
        return ZERO
    return ratio


class SnapshotsMixin(TrackingStoreBase):
    """Portfolio snapshot logging, retrieval, drawdown, and bulk queries."""

    async def log_portfolio_snapshot(
        self,
        cycle_id: str | None,
        equity: Decimal,
        buying_power: Decimal,
        total_pnl: Decimal,
        *,
        session_id: str,
        cash: Decimal | None = None,
        capital_allocation: Decimal | None = None,
        benchmark_symbol: str | None = None,
        benchmark_price: Decimal | None = None,
    ) -> str:
        """Log a portfolio snapshot and return its ID.

        ``cash`` defaults to ``buying_power`` when omitted — the right choice
        for prediction brokers (no margin) and for tests that don't distinguish.
        ``capital_allocation`` is the virtual allocation; ``None`` on the
        broker-fallback path where there's no virtual budget.
        ``benchmark_symbol`` / ``benchmark_price`` capture the buy-and-hold
        baseline (e.g. SPY) so dashboard alpha is computed from snapshot rows
        without re-fetching historical bars.  Both ``None`` when the strategy
        has no benchmark or the quote fetch failed.
        """
        snap_id = generate_id()
        now = _now_iso()
        cash_value = buying_power if cash is None else cash

        await self._write(
            "INSERT INTO portfolio_snapshots "
            "(id, cycle_id, session_id, timestamp, equity, buying_power, cash, total_pnl, "
            "capital_allocation, benchmark_symbol, benchmark_price) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                snap_id,
                cycle_id,
                session_id,
                now,
                str(equity),
                str(buying_power),
                str(cash_value),
                str(total_pnl),
                _opt_str(capital_allocation),
                benchmark_symbol,
                _opt_str(benchmark_price),
            ),
        )
        return snap_id

    async def get_portfolio_snapshots(
        self,
        cycle_id: str | None = None,
        session_id: str | None = None,
        limit: int | None = 100,
        since: datetime | None = None,
        until: datetime | None = None,
        offset: int = 0,
    ) -> list[PortfolioSnapshot]:
        """Get portfolio snapshots newest first, optionally filtered by cycle or session.

        Pass ``limit=None`` to return all matching rows; ``offset`` skips that
        many newer rows and applies only with a limit. ``since`` (inclusive) and
        ``until`` (exclusive) bound the timestamp window, matching
        ``get_pnl_window``'s half-open convention.
        """
        suffix = " LIMIT ? OFFSET ?" if limit is not None else ""
        where, params = _build_filter(
            session_id=session_id, cycle_id=cycle_id, since=since, until=until
        )
        if limit is not None:
            params += [limit, offset]
        cursor = await self._conn.execute(
            f"SELECT * FROM portfolio_snapshots {where}ORDER BY timestamp DESC{suffix}",
            tuple(params),
        )
        rows = await cursor.fetchall()
        return [row_to_snapshot(r) for r in rows]

    async def get_first_portfolio_snapshot(self, session_id: str) -> PortfolioSnapshot | None:
        """The session's earliest snapshot — the true P&L baseline.

        Windowed fetches cap at ``MAX_SNAPSHOTS_PER_SESSION`` newest rows, so
        long sessions lose their start; this is the uncapped anchor for
        session-cumulative deltas.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM portfolio_snapshots WHERE session_id = ? ORDER BY timestamp ASC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return row_to_snapshot(row) if row else None

    async def get_latest_portfolio_snapshots_bulk(
        self, session_ids: list[str], *, at_or_before: datetime | None = None
    ) -> dict[str, PortfolioSnapshot]:
        """Newest snapshot per session (at or before *at_or_before*, when given), in one
        query; sessions without one are absent."""
        # One index seek per session through (session_id, timestamp), so the cost
        # stays flat however long the histories grow. Driven by the id list, not
        # the sessions table: the aggregate sentinel has snapshots but no session.
        if not session_ids:
            return {}
        params: list[object] = [json.dumps(session_ids)]
        bound = ""
        if at_or_before is not None:
            bound = "AND timestamp <= ?"
            params.append(_ts(at_or_before))
        cursor = await self._conn.execute(
            f"""
            SELECT ps.* FROM json_each(?) ids
            INNER JOIN portfolio_snapshots ps ON ps.rowid = (
                SELECT rowid FROM portfolio_snapshots
                WHERE session_id = ids.value {bound}
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
            )
            """,
            params,
        )
        rows = await cursor.fetchall()
        return {row["session_id"]: row_to_snapshot(row) for row in rows}

    async def get_current_drawdown(self, session_id: str) -> Decimal:
        """Session drawdown ratio from its peak ``total_pnl`` (see ``drawdown_ratio``)."""
        # Division stays in Python for Decimal precision.
        cursor = await self._conn.execute(
            f"""
            SELECT peak.total_pnl AS peak_pnl, latest.total_pnl AS latest_pnl,
                   latest.equity AS latest_equity
            FROM ({_PEAK_PNL_SQL}) AS peak,
                 (SELECT total_pnl, equity FROM portfolio_snapshots
                  WHERE session_id = ?
                  ORDER BY timestamp DESC, rowid DESC
                  LIMIT 1) AS latest
            """,
            (session_id, session_id),
        )
        row = await cursor.fetchone()
        if row is None:
            return ZERO
        latest_pnl = Decimal(row["latest_pnl"])
        return _breaker_drawdown(
            session_id,
            Decimal(row["peak_pnl"]),
            latest_pnl,
            capital=Decimal(row["latest_equity"]) - latest_pnl,
        )

    async def get_account_drawdown(self) -> Decimal:
        """Account-wide drawdown: below the aggregate sentinel's peak ``total_pnl``,
        with the peak restated at today's live capital.

        Read at order time rather than stored on the sentinel, so a snapshot
        written mid-shutdown can't carry a shrunken base forward.
        """
        cursor = await self._conn.execute(_PEAK_PNL_SQL, (AGGREGATE_SESSION_ID,))
        peak = await cursor.fetchone()
        current = await self.get_aggregate_equity()
        if peak is None or current is None:
            return ZERO
        return _breaker_drawdown(
            AGGREGATE_SESSION_ID,
            Decimal(peak["total_pnl"]),
            current.total_pnl,
            current.live_capital,
        )

    async def get_aggregate_equity(self) -> AggregateEquity | None:
        """Sums over the latest snapshot of every non-deleted session.

        Excludes the aggregate sentinel itself; ``None`` when no individual
        session snapshots exist. ``total_pnl`` covers every session;
        ``live_capital`` counts only sessions still
        carrying risk: not stopped, mid-restart (``restart_requested`` covers a
        deploy's shutdown window), or stopped while holding positions.
        Deleting a session drops its contribution from the NEXT sentinel
        snapshot, so the aggregate history steps by that session's lifetime
        total_pnl on deletion day (delete_session logs the value for
        reconciliation).
        """
        # Seek each session's latest snapshot through the (session_id, timestamp)
        # index; this runs on every risk-checked order.
        cursor = await self._conn.execute(
            """
            SELECT ps.equity, ps.total_pnl,
                   (s.status != ? OR s.restart_requested = 1 OR EXISTS (
                       SELECT 1 FROM session_positions sp
                       WHERE sp.session_id = s.id AND CAST(sp.qty AS REAL) != 0
                   )) AS live
            FROM sessions s
            INNER JOIN portfolio_snapshots ps ON ps.rowid = (
                SELECT rowid FROM portfolio_snapshots
                WHERE session_id = s.id
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
            )
            WHERE s.id != ?
            """,
            (SessionStatus.STOPPED.value, AGGREGATE_SESSION_ID),
        )
        rows = await cursor.fetchall()
        if not rows:
            return None
        total_pnl = sum((Decimal(r["total_pnl"]) for r in rows), ZERO)
        live_capital = sum(
            (Decimal(r["equity"]) - Decimal(r["total_pnl"]) for r in rows if r["live"]), ZERO
        )
        return AggregateEquity(total_pnl=total_pnl, live_capital=live_capital)

    # ── Bulk snapshot queries ──────────────────────────────────────────────

    async def get_portfolio_snapshots_bulk(
        self,
        session_ids: list[str],
        limit_per_session: int = MAX_SNAPSHOTS_PER_SESSION,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, list[PortfolioSnapshot]]:
        """Get portfolio snapshots grouped by session_id in a single query.

        ``since`` (inclusive) and ``until`` (exclusive) bound the window; the
        per-session row cap then keeps the newest rows *within* it.
        """
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        clauses = [f"session_id IN ({ph})"]
        params: list[object] = list(ids)
        time_clauses, time_params = _time_bounds(since, until)
        clauses.extend(time_clauses)
        params.extend(time_params)
        params.append(limit_per_session)
        cursor = await self._conn.execute(
            f"""
            SELECT * FROM (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY session_id ORDER BY timestamp DESC
                       ) AS _rn
                FROM portfolio_snapshots
                WHERE {" AND ".join(clauses)}
            ) WHERE _rn <= ?
            ORDER BY timestamp DESC
            """,
            params,
        )
        rows = await cursor.fetchall()
        grouped: dict[str, list[PortfolioSnapshot]] = defaultdict(list)
        for row in rows:
            grouped[row["session_id"]].append(row_to_snapshot(row))
        return dict(grouped)

    async def get_baseline_pnl(
        self, session_ids: list[str], anchor: datetime
    ) -> dict[str, Decimal]:
        """Per-session baseline: ``total_pnl`` of the newest snapshot at/before ``anchor``.

        Sessions with no snapshot at/before ``anchor`` are absent from the result.
        """
        newest = await self.get_latest_portfolio_snapshots_bulk(session_ids, at_or_before=anchor)
        return {sid: snap.total_pnl for sid, snap in newest.items()}

    async def get_daily_closes(
        self, session_ids: list[str], days: list[tuple[datetime, datetime]]
    ) -> dict[str, tuple[Decimal | None, list[tuple[datetime, Decimal]]]]:
        """Each session's cumulative P&L at the close of each day.

        *days* are ascending ``[start, end)`` UTC spans. Maps every id in
        *session_ids* to ``(baseline, closes)``: baseline is the ``total_pnl`` of the
        newest snapshot at/before the first day's start (``None`` without one),
        closes the ascending ``(utc_ts, total_pnl)`` of each day's last snapshot, for
        the days that have one.
        """
        if not session_ids or not days:
            return {sid: (None, []) for sid in session_ids}
        baselines = await self.get_baseline_pnl(session_ids, days[0][0])
        # One index seek per session and day, however dense the snapshots.
        cursor = await self._conn.execute(
            """
            SELECT ps.session_id, ps.timestamp, ps.total_pnl
            FROM json_each(?) ids CROSS JOIN json_each(?) days
            INNER JOIN portfolio_snapshots ps ON ps.rowid = (
                SELECT rowid FROM portfolio_snapshots
                WHERE session_id = ids.value
                  AND timestamp >= json_extract(days.value, '$[0]')
                  AND timestamp < json_extract(days.value, '$[1]')
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
            )
            ORDER BY ps.session_id, ps.timestamp
            """,
            (json.dumps(session_ids), json.dumps([[_ts(lo), _ts(hi)] for lo, hi in days])),
        )
        closes: dict[str, list[tuple[datetime, Decimal]]] = defaultdict(list)
        for r in await cursor.fetchall():
            closes[r["session_id"]].append((_parse_dt(r["timestamp"]), Decimal(r["total_pnl"])))
        return {sid: (baselines.get(sid), closes.get(sid, [])) for sid in session_ids}

    async def get_portfolio_snapshots_by_cycles(
        self, cycle_ids: list[str]
    ) -> dict[str, list[PortfolioSnapshot]]:
        """Get portfolio snapshots grouped by cycle_id in a single query."""
        if not cycle_ids:
            return {}
        ph, ids = _in_clause(cycle_ids)
        cursor = await self._conn.execute(
            f"SELECT * FROM portfolio_snapshots WHERE cycle_id IN ({ph}) ORDER BY timestamp DESC",
            ids,
        )
        rows = await cursor.fetchall()
        grouped: dict[str, list[PortfolioSnapshot]] = defaultdict(list)
        for row in rows:
            grouped[row["cycle_id"]].append(row_to_snapshot(row))
        return dict(grouped)
