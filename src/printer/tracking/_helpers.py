"""Shared helpers for tracking store modules."""

from collections.abc import Iterable
from datetime import UTC, datetime
from decimal import Decimal

import aiosqlite

from printer.support.utils import ensure_utc
from printer.tracking.models import OperatorOutcome
from printer.trading.models import TERMINAL_ORDER_STATUSES
from printer.trading.prediction import contract_books, is_prediction_vbook_symbol

# Maximum portfolio snapshots returned per session. At a 15-minute snapshot
# interval, 2000 entries covers ~20 days of data.
MAX_SNAPSHOTS_PER_SESSION = 2000


def _ts(dt: datetime) -> str:
    """Serialize a datetime for a SQL time-bound parameter.

    Normalizes to UTC (raising on naive input) so the value compares
    lexicographically against the UTC-ISO timestamps the store writes.
    """
    return ensure_utc(dt).isoformat()


def _opt_str(value: Decimal | None) -> str | None:
    """A Decimal as the store writes it to a nullable column: ``str()``, or NULL."""
    return None if value is None else str(value)


def _now() -> datetime:
    """Current UTC time: the store's wall clock."""
    return datetime.now(UTC)


def _now_iso() -> str:
    """Current UTC time as an ISO string."""
    return _now().isoformat()


def outcome_columns(
    outcome: OperatorOutcome | None, note: str | None
) -> tuple[str | None, str | None, str | None]:
    """``(outcome, outcome_note, outcome_at)`` for an operator-outcome write; all None reopens."""
    if outcome is None:
        return None, None, None
    return outcome.value, note, _now_iso()


def terminal_at_assignment(status: str, now: str) -> tuple[str, tuple[bool, str]]:
    """SQL assignment + params for ``orders.terminal_at`` on a status write: the
    first terminal transition's time, kept through later writes; NULL while working."""
    return (
        "terminal_at = CASE WHEN ? THEN COALESCE(terminal_at, ?) END",
        (status in TERMINAL_ORDER_STATUSES, now),
    )


def _numbered_cycles(cols: str) -> str:
    """A session's cycles with their cycle number, projecting *cols*.

    The one definition of the numbering agents address by: every cycle
    chronologically, whatever its status, so the numbers match the
    orchestrator's counter. Binds ``session_id`` as its only parameter.
    """
    return (
        f"SELECT {cols}, ROW_NUMBER() OVER (ORDER BY started_at) AS cycle_number "
        f"FROM cycles_full WHERE session_id = ?"
    )


async def _cycle_number_map(
    conn: aiosqlite.Connection, session_id: str, cycle_ids: set[str] | None = None
) -> dict[str, int]:
    """``{cycle_id: cycle_number}`` for a session's cycles.

    When *cycle_ids* is provided, only those IDs are returned (numbering is
    still based on the full chronological order).
    """
    if cycle_ids is not None and not cycle_ids:
        return {}
    numbered_sql = _numbered_cycles("id")
    if cycle_ids is not None:
        ph, ids = _in_clause(cycle_ids)
        cursor = await conn.execute(
            f"SELECT id, cycle_number FROM ({numbered_sql}) WHERE id IN ({ph})",
            [session_id, *ids],
        )
    else:
        cursor = await conn.execute(numbered_sql, (session_id,))
    rows = await cursor.fetchall()
    return {row["id"]: row["cycle_number"] for row in rows}


def _parse_dt(iso_str: str) -> datetime:
    """Parse an ISO datetime string and ensure it's UTC."""
    return ensure_utc(iso_str)


def _time_bounds(
    since: datetime | None = None, until: datetime | None = None
) -> tuple[list[str], list[object]]:
    """Predicates and params for a half-open ``[since, until)`` timestamp window."""
    clauses: list[str] = []
    params: list[object] = []
    for op, bound in ((">=", since), ("<", until)):
        if bound is not None:
            clauses.append(f"timestamp {op} ?")
            params.append(_ts(bound))
    return clauses, params


def _build_filter(
    session_id: str | None = None,
    strategy_name: str | None = None,
    cycle_id: str | None = None,
    agent_types: list[str] | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> tuple[str, list[object]]:
    """Build optional WHERE clause for common filters.

    ``since``/``until`` bound a ``timestamp`` column, so they only apply to tables
    that have one — unlike the id filters, which every caller's table shares.
    """
    clauses: list[str] = []
    params: list[object] = []
    if cycle_id:
        clauses.append("cycle_id = ?")
        params.append(cycle_id)
    if session_id:
        clauses.append("session_id = ?")
        params.append(session_id)
    if strategy_name:
        clauses.append("strategy_name = ?")
        params.append(strategy_name)
    if agent_types:
        ph, values = _in_clause(agent_types)
        clauses.append(f"agent_type IN ({ph})")
        params.extend(values)
    time_clauses, time_params = _time_bounds(since, until)
    clauses.extend(time_clauses)
    params.extend(time_params)
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    return where, params


def _in_clause(items: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Build a SQL IN clause with placeholders."""
    tup = tuple(items)
    return ",".join("?" for _ in tup), tup


def symbol_filter(symbols: list[str]) -> tuple[str, tuple[str, ...]]:
    """SQL condition (with params) selecting rows where ``symbol_covers(s, row)`` for any ``s``."""
    conditions: list[str] = []
    params: list[str] = []
    for symbol in symbols:
        if is_prediction_vbook_symbol(symbol):
            conditions.append("symbol = ?")
            params.append(symbol)
        else:
            ph, exact = _in_clause((symbol, *contract_books(symbol)))
            # Exactly the strings starting "<symbol>-": '.' is the character after '-'.
            conditions.append(f"symbol IN ({ph}) OR (symbol >= ? AND symbol < ?)")
            params.extend((*exact, f"{symbol}-", f"{symbol}."))
    return f"({' OR '.join(conditions)})", tuple(params)
