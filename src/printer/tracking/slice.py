"""A session's database as it stood at one instant, extracted from a copy of a larger one.

Replaying an agent run needs the state its tools and prompt gather read at the
time: rows written later are left out, and rows updated in place afterward
(order fills, run results, watcher outcomes, note rewrites, message
acknowledgements) are rebuilt or rewound to their value at that instant; the
search index is filled from the rows that remain. Every table has a rule in
:data:`SLICE_TABLES`, :data:`REBUILT_TABLES`, :data:`DERIVED_TABLES` or
:data:`DROPPED_TABLES`, so a new table can't be sliced by accident.
"""

import asyncio
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, fields
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from printer.core.ledger_check import ReplayedPosition, load_session_journals, replay_session
from printer.support.utils import ZERO
from printer.tracking._dreams import _review_search_text
from printer.tracking._helpers import _opt_str, _ts
from printer.tracking._notes import _note_index_text
from printer.tracking._runs import _BUDGET_COLUMNS, TokenMetrics
from printer.tracking.models import SCRIPT_STATE_KEY_PREFIX, HistorySource
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderStatus

# Rows copied as they are, by table: the WHERE clause over the source table
# ``s``. ``:sid`` is the session, ``:t`` the instant (ISO, UTC).
# ``slice_runs`` holds the session's runs started by the instant, with ``done``
# set for those that also finished by it; ``slice_event_cycles`` the cycles
# whose events and tool calls are kept.
SLICE_TABLES: dict[str, str] = {
    "sessions": "s.id = :sid",
    "agent_runs": "s.id IN (SELECT id FROM slice_runs)",
    "cycles": "s.id IN (SELECT id FROM slice_runs)",
    "cycle_events": (
        "s.timestamp <= :t AND s.run_id IN (SELECT id FROM slice_runs "
        "WHERE cycle_id IN (SELECT id FROM slice_event_cycles))"
    ),
    "tool_calls": (
        "s.timestamp <= :t AND s.cycle_id IN (SELECT id FROM slice_event_cycles) "
        "AND (s.run_id = '' OR s.run_id IN (SELECT id FROM slice_runs))"
    ),
    # Written when their run finishes.
    "dream_screens": "s.id IN (SELECT id FROM slice_runs WHERE done)",
    "running_memory_history": "s.id IN (SELECT id FROM slice_runs WHERE done)",
    "watcher_checks": "s.id IN (SELECT id FROM slice_runs WHERE done)",
    # Written when their run starts, completed in place (rewound below).
    "dreams": "s.id IN (SELECT id FROM slice_runs)",
    "watchers": "s.session_id = :sid AND s.created_at <= :t",
    "notes_history": "s.session_id = :sid AND s.superseded_at <= :t",
    "operator_messages": "s.session_id = :sid AND s.created_at <= :t",
    "order_versions": "s.session_id = :sid AND s.superseded_at <= :t",
    "fill_events": "s.session_id = :sid AND s.timestamp <= :t",
    "settlements": "s.session_id = :sid AND s.settled_at <= :t",
    "position_adjustments": "s.session_id = :sid AND s.adjusted_at <= :t",
    "fee_corrections": "s.session_id = :sid AND s.corrected_at <= :t",
    "income_credits": "s.session_id = :sid AND s.credited_at <= :t",
    "portfolio_snapshots": "s.session_id = :sid AND s.timestamp <= :t",
    "agent_feedback": "s.session_id = :sid AND s.created_at <= :t",
    "session_lifecycle_events": "s.session_id = :sid AND s.created_at <= :t",
}

# Rebuilt as of the instant from their history: notes and orders from their
# versions; positions as they are when untouched since, else from the ledger
# journals.
REBUILT_TABLES = frozenset({"notes", "orders", "session_positions"})

# The search index the app maintains from other tables: filled from the slice's own rows.
DERIVED_TABLES = frozenset(
    {
        "history_search",
        "history_search_config",
        "history_search_content",
        "history_search_data",
        "history_search_docsize",
        "history_search_idx",
        "history_search_ref",
    }
)

# Not session state.
DROPPED_TABLES = frozenset(
    {
        "credential_state",
        "ops_runs",
        "ops_findings",
        "income_activities",
        "instance_state",
        # A slice carries no result later than its instant.
        "prediction_markets",
        "sim_orders",
        "sim_fills",
        "sim_taken",
    }
)

# When a row was written or changed; none may be later than the instant.
RECORD_TIME_COLUMNS: dict[str, tuple[str, ...]] = {
    "sessions": ("started_at", "ended_at"),
    "agent_runs": ("started_at", "ended_at", "created_at"),
    "cycle_events": ("timestamp",),
    "tool_calls": ("timestamp",),
    "dreams": ("delivered_at",),
    "watchers": ("created_at", "triggered_at", "expired_at"),
    "notes": ("created_at", "updated_at"),
    "notes_history": ("updated_at", "superseded_at"),
    "operator_messages": ("created_at",),
    "orders": ("created_at", "updated_at", "filled_at", "terminal_at"),
    "order_versions": ("created_at", "updated_at", "filled_at", "terminal_at", "superseded_at"),
    "fill_events": ("timestamp",),
    "settlements": ("settled_at",),
    "position_adjustments": ("adjusted_at",),
    "fee_corrections": ("corrected_at",),
    "income_credits": ("credited_at",),
    "portfolio_snapshots": ("timestamp",),
    "agent_feedback": ("created_at", "outcome_at"),
    "session_lifecycle_events": ("created_at",),
    "session_positions": ("updated_at", "opened_at"),
}

# Times in the future of when they were written: schedules and deadlines.
SCHEDULE_COLUMNS: dict[str, tuple[str, ...]] = {
    "sessions": ("next_wake_at",),
    "cycles": ("next_wake_at",),
    "orders": ("expires_at",),
    "order_versions": ("expires_at",),
}

# What a run writes when it finishes.
_RUN_RESULT_COLUMNS = (
    "ended_at",
    "duration_ms",
    "result_json",
    "error",
    *(field.name for field in fields(TokenMetrics)),
    *_BUDGET_COLUMNS,
)

# Applied after copying, in order: undo what happened in place after the instant.
_REWINDS = (
    # The replay target itself can't be stopped-and-resumed from a slice.
    """UPDATE main.sessions SET status = 'stopped', restart_requested = 0, ended_at = NULL,
         next_wake_at = NULL, rate_limited_since = NULL, failing_since = NULL,
         failing_reason = NULL,
         cycle_count = (SELECT COUNT(*) FROM main.agent_runs WHERE agent_type = 'agent')""",
    f"""UPDATE main.agent_runs SET status = 'running',
         {", ".join(f"{column} = NULL" for column in _RUN_RESULT_COLUMNS)}
       WHERE id IN (SELECT id FROM slice_runs WHERE NOT done)""",
    # Prompts only for the transcript window: nothing a role reads uses older
    # ones, and they are most of a slice's size.
    """UPDATE main.agent_runs SET prompt = NULL
       WHERE id NOT IN (SELECT id FROM slice_event_cycles)""",
    """UPDATE main.cycles SET structured_output = NULL, error = '', next_wake_at = NULL
       WHERE id IN (SELECT id FROM slice_runs WHERE NOT done)""",
    """UPDATE main.dreams SET assessment = NULL, learnings_json = NULL, error = NULL
       WHERE id IN (SELECT id FROM slice_runs WHERE NOT done)""",
    """UPDATE main.dreams SET delivered_at = NULL, delivered_cycle_id = NULL
       WHERE delivered_at > :t""",
    """UPDATE main.watchers SET status = 'active', triggered_at = NULL, trigger_details = NULL
       WHERE triggered_at > :t""",
    """UPDATE main.watchers SET status = 'active', expired_at = NULL WHERE expired_at > :t""",
    """UPDATE main.watchers SET triggers_json = '[]', optimizer_run_id = NULL
       WHERE optimizer_run_id IS NOT NULL
         AND optimizer_run_id NOT IN (SELECT id FROM slice_runs WHERE done)""",
    """UPDATE main.agent_feedback SET outcome = NULL, outcome_note = NULL, outcome_at = NULL
       WHERE outcome_at > :t""",
    """UPDATE main.operator_messages SET acknowledged_cycle_id = NULL
       WHERE acknowledged_cycle_id IS NOT NULL
         AND acknowledged_cycle_id NOT IN (SELECT id FROM slice_runs WHERE done)""",
    """UPDATE main.portfolio_snapshots SET cycle_id = NULL
       WHERE cycle_id IS NOT NULL AND cycle_id NOT IN (SELECT id FROM main.cycles)""",
)

_NOTES_AT = """
INSERT INTO main.notes (session_id, key, content, created_at, updated_at)
SELECT v.session_id, v.key, v.content,
       (SELECT MIN(w.updated_at) FROM versions w WHERE w.key = v.key), v.updated_at
FROM versions v
WHERE v.updated_at <= :t AND (v.superseded_at IS NULL OR v.superseded_at > :t)
"""

# Each order placed by the instant, as the state it held then: its archived
# versions and current row, in write order, each valid from when it was
# written (the prior state's supersession, or its own updated_at when later)
# until it was superseded. An order with no state recorded at the instant
# (placed before the order journal, or rewritten by code that predates it)
# takes its first recorded state after it, flagged for the heuristic rewind.
_ORDER_STATES_AT = """
CREATE TEMP TABLE order_states_at AS
WITH states AS (
    SELECT order_id, id AS version_id, created_at, updated_at, superseded_at AS until
    FROM src.order_versions WHERE session_id = :sid
    UNION ALL
    SELECT order_id, NULL, created_at, updated_at, NULL
    FROM src.orders WHERE session_id = :sid
),
spans AS (
    SELECT *, MAX(COALESCE(LAG(until) OVER (
        PARTITION BY order_id ORDER BY until IS NULL, until, version_id
    ), updated_at), updated_at) AS since
    FROM states
),
candidates AS (
    SELECT order_id, version_id, since > :t AS unrecorded,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY since > :t, since) AS pick
    FROM spans
    WHERE created_at <= :t AND (since > :t OR until IS NULL OR until > :t)
)
SELECT order_id, version_id, unrecorded FROM candidates WHERE pick = 1
"""
_UNRECORDED = "order_id IN (SELECT order_id FROM order_states_at WHERE unrecorded)"


@dataclass(frozen=True, slots=True)
class SliceSpec:
    """Which session, at which instant, and how much transcript to keep."""

    session_id: str
    as_of: datetime
    # A run of that session to leave out, typically the one being replayed.
    exclude_run_id: str | None
    # The most recent cycles (by start, up to the instant) whose events, tool
    # calls and prompts are kept; 0 keeps none.
    event_cycles: int


async def build_session_slice(source: Path, dest: Path, spec: SliceSpec) -> int:
    """Write the slice of *source* described by *spec* to *dest*, a new store.

    Returns how many of its orders had no state recorded at the instant and
    were rewound by heuristic instead (see ``_rewind_orders``).
    """
    if dest.exists():
        msg = f"{dest} already exists"
        raise FileExistsError(msg)
    async with await TrackingStore.create(db_path=dest):
        pass
    unrecorded = await asyncio.to_thread(_copy_and_rewind, source, dest, spec)
    async with await TrackingStore.create(db_path=dest) as store:
        positions = replay_session(await load_session_journals(store, spec.session_id), spec.as_of)
    await asyncio.to_thread(_write_positions_and_check, dest, spec, positions)
    return unrecorded


def _columns(conn: sqlite3.Connection, schema: str, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA {schema}.table_info('{table}')")]


def _copy(
    conn: sqlite3.Connection,
    table: str,
    where: str,
    params: dict[str, object],
    source: str | None = None,
) -> None:
    """Copy the matching rows of source table *source* (default *table*) into
    *table*, over the columns both share."""
    source = source or table
    source_columns = set(_columns(conn, "src", source))
    columns = ", ".join(c for c in _columns(conn, "main", table) if c in source_columns)
    conn.execute(
        f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM src.{source} s WHERE {where}",
        params,
    )


def _copy_and_rewind(source: Path, dest: Path, spec: SliceSpec) -> int:
    instant = _ts(spec.as_of)
    params = {
        "sid": spec.session_id,
        "t": instant,
        "exclude": spec.exclude_run_id or "",
        "n": spec.event_cycles,
    }
    # URI mode, so the source attaches read-only.
    conn = sqlite3.connect(f"file:{dest}", uri=True)
    try:
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{source}?mode=ro",))
        conn.execute(
            """CREATE TEMP TABLE slice_runs AS
               SELECT id, cycle_id, agent_type, started_at,
                      (ended_at IS NOT NULL AND ended_at <= :t) AS done
               FROM src.agent_runs
               WHERE session_id = :sid AND started_at <= :t AND id != :exclude""",
            params,
        )
        conn.execute(
            """CREATE TEMP TABLE slice_event_cycles AS
               SELECT id FROM slice_runs WHERE agent_type = 'agent'
               ORDER BY started_at DESC LIMIT :n""",
            params,
        )
        for table, where in SLICE_TABLES.items():
            _copy(conn, table, where, params)
        # Every ledger write stamps updated_at, so these rows are exact; the
        # replay fills in the rest.
        _copy(conn, "session_positions", "s.session_id = :sid AND s.updated_at <= :t", params)
        unrecorded = _orders_at(conn, params)
        conn.execute(
            """CREATE TEMP TABLE versions AS
               SELECT session_id, key, content, updated_at, superseded_at
               FROM src.notes_history WHERE session_id = :sid
               UNION ALL
               SELECT session_id, key, content, updated_at, NULL
               FROM src.notes WHERE session_id = :sid""",
            params,
        )
        conn.execute(_NOTES_AT, params)
        for statement in _REWINDS:
            conn.execute(statement, params)
        _rewind_orders(conn, instant)
        _index_history(conn)
        conn.commit()
        # Reclaims what the rewinds cleared.
        conn.execute("VACUUM")
    finally:
        conn.close()
    return unrecorded


def _orders_at(conn: sqlite3.Connection, params: dict[str, object]) -> int:
    """Copy each order in the state it held at the instant; returns how many
    had none recorded and were copied in their next state for the rewind."""
    conn.execute(_ORDER_STATES_AT, params)
    _copy(
        conn,
        "orders",
        "s.id IN (SELECT version_id FROM order_states_at)",
        params,
        source="order_versions",
    )
    _copy(
        conn,
        "orders",
        "s.session_id = :sid AND s.order_id IN "
        "(SELECT order_id FROM order_states_at WHERE version_id IS NULL)",
        params,
    )
    (unrecorded,) = conn.execute("SELECT COUNT(*) FROM order_states_at WHERE unrecorded").fetchone()
    return int(unrecorded)


def _rewind_orders(conn: sqlite3.Connection, instant: str) -> None:
    """Orders with no state recorded at the instant, rewound by heuristic.

    Each was copied in its next recorded state, so it changed after the
    instant: a working order gets its status from the fills it had by then
    (which open status the broker showed isn't known), a terminal one its
    transition time as its last change.
    """
    fills: dict[str, list[tuple[Decimal, Decimal, str]]] = defaultdict(list)
    for order_id, qty, price, at in conn.execute(
        "SELECT order_id, fill_qty, fill_price, timestamp FROM main.fill_events ORDER BY timestamp"
    ):
        fills[order_id].append((Decimal(qty), Decimal(price), at))
    working = conn.execute(
        f"SELECT order_id, created_at FROM main.orders WHERE {_UNRECORDED} "
        "AND (terminal_at IS NULL OR terminal_at > ?)",
        (instant,),
    ).fetchall()
    for order_id, created_at in working:
        order_fills = fills.get(order_id, [])
        filled = sum((q for q, _, _ in order_fills), ZERO)
        average = sum((q * p for q, p, _ in order_fills), ZERO) / filled if filled else None
        last_fill = order_fills[-1][2] if order_fills else None
        conn.execute(
            """UPDATE main.orders SET status = ?, filled_qty = ?, filled_avg_price = ?,
                 filled_at = ?, terminal_at = NULL, updated_at = ?, replacement_fill_checked = 1,
                 total_fees = CASE WHEN ? THEN total_fees ELSE '0' END
               WHERE order_id = ?""",
            (
                OrderStatus.PARTIALLY_FILLED if filled else OrderStatus.ACCEPTED,
                str(filled),
                _opt_str(average),
                last_fill,
                last_fill or created_at,
                bool(order_fills),
                order_id,
            ),
        )
    # A terminal order's last change is its transition; later bookkeeping bumps are rewound.
    conn.execute(
        f"UPDATE main.orders SET updated_at = terminal_at WHERE {_UNRECORDED} "
        "AND terminal_at IS NOT NULL"
    )


def _report_text(structured_output: str | None) -> str:
    """A cycle report's searchable text: its summary and plan."""
    try:
        report = json.loads(structured_output or "null")
    except json.JSONDecodeError:
        return ""
    if not isinstance(report, dict):
        return ""
    return "\n\n".join(p for p in (report.get("summary"), report.get("next_cycle_plan")) if p)


def _index_history(conn: sqlite3.Connection) -> None:
    """Fill the search index with what the app's write sites would hold for the
    slice's rows: notes and their archived versions, cycle reports,
    running-memory revisions and reviews."""

    def of_runs(table: str, columns: str) -> sqlite3.Cursor:
        # Each row with its run's id, session and start, as the write sites date it.
        return conn.execute(
            f"SELECT {columns}, x.id, r.session_id, coalesce(r.started_at, r.created_at) "
            f"FROM main.{table} x JOIN main.agent_runs r ON r.id = x.id"
        )

    documents: list[tuple[str, str, HistorySource, str, str]] = []
    for source, table in (
        (HistorySource.NOTE, "notes"),
        (HistorySource.NOTE_HISTORY, "notes_history"),
    ):
        documents += [
            (_note_index_text(key, content), session_id, source, key, updated_at)
            for session_id, key, content, updated_at in conn.execute(
                f"SELECT session_id, key, content, updated_at FROM main.{table}"
            )
            if not key.startswith(SCRIPT_STATE_KEY_PREFIX)
        ]
    documents += [
        (_report_text(output), session_id, HistorySource.CYCLE_REPORT, run_id, started)
        for output, run_id, session_id, started in of_runs("cycles", "x.structured_output")
    ]
    documents += [
        (content, session_id, HistorySource.RUNNING_MEMORY, run_id, started)
        for content, run_id, session_id, started in of_runs("running_memory_history", "x.content")
    ]
    documents += [
        (_review_search_text(assessment, learnings), session_id, HistorySource.REVIEW, run_id, at)
        for assessment, learnings, run_id, session_id, at in of_runs(
            "dreams", "x.assessment, x.learnings_json"
        )
    ]
    conn.executemany(
        "INSERT INTO main.history_search (content, session_id, source, ref, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        [document for document in documents if document[0]],
    )
    # Archived note versions are append-only and carry no ref row.
    conn.execute(
        "INSERT INTO main.history_search_ref (session_id, source, ref, fts_rowid) "
        "SELECT session_id, source, ref, rowid FROM main.history_search WHERE source != ?",
        (HistorySource.NOTE_HISTORY,),
    )


def _write_positions_and_check(
    dest: Path, spec: SliceSpec, positions: dict[str, ReplayedPosition]
) -> None:
    instant = _ts(spec.as_of)
    conn = sqlite3.connect(dest)
    try:
        conn.executemany(
            "INSERT OR IGNORE INTO session_positions (session_id, symbol, qty, avg_entry_price, "
            "realized_pnl, updated_at, opened_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    spec.session_id,
                    symbol,
                    str(p.qty),
                    str(p.avg_entry_price),
                    str(p.realized_pnl),
                    _ts(p.updated_at),
                    _ts(p.opened_at) if p.opened_at else None,
                )
                for symbol, p in positions.items()
            ],
        )
        conn.commit()
        late = [
            f"{table}.{column}"
            for table, columns in RECORD_TIME_COLUMNS.items()
            for column in columns
            if conn.execute(
                f"SELECT 1 FROM {table} WHERE {column} > ? LIMIT 1", (instant,)
            ).fetchone()
        ]
    finally:
        conn.close()
    if late:
        msg = f"Slice at {instant} still holds later rows in: {', '.join(late)}"
        raise ValueError(msg)
