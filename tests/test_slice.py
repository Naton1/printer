"""The as-of session slice: rows later than the instant left out, in-place changes rewound."""

import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from printer.tracking.models import AgentRunStatus, CycleStatus
from printer.tracking.slice import (
    DERIVED_TABLES,
    DROPPED_TABLES,
    REBUILT_TABLES,
    RECORD_TIME_COLUMNS,
    SCHEDULE_COLUMNS,
    SLICE_TABLES,
    SliceSpec,
    build_session_slice,
)
from printer.tracking.store import TrackingStore
from tests.cycle_fixtures import NOW, SESSION_ID
from tests.helpers import complete_seeded_dream, create_test_cycle, seed_dream, store_clock
from tests.role_fixtures import build_role_session

T = datetime(2026, 9, 23, 15, 0, tzinfo=UTC)


def _at(hours: float) -> str:
    return (T + timedelta(hours=hours)).isoformat()


async def _tables(path: Path) -> dict[str, list[str]]:
    async with await TrackingStore.create(db_path=path):
        pass
    conn = sqlite3.connect(path)
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {n: [c[1] for c in conn.execute(f"PRAGMA table_info('{n}')")] for n in names}
    finally:
        conn.close()


class TestPolicyCoversTheSchema:
    async def test_every_table_has_a_rule(self, tmp_path: Path) -> None:
        tables = set(await _tables(tmp_path / "t.db"))
        ruled = set(SLICE_TABLES) | REBUILT_TABLES | DERIVED_TABLES | DROPPED_TABLES
        assert tables == ruled, (
            f"unruled: {sorted(tables - ruled)}; stale: {sorted(ruled - tables)}"
        )

    async def test_every_time_column_is_a_record_time_or_a_schedule(self, tmp_path: Path) -> None:
        tables = await _tables(tmp_path / "t.db")
        undeclared = [
            f"{table}.{column}"
            for table in set(SLICE_TABLES) | REBUILT_TABLES
            for column in tables[table]
            if (column.endswith("_at") or column == "timestamp")
            and column not in RECORD_TIME_COLUMNS.get(table, ())
            and column not in SCHEDULE_COLUMNS.get(table, ())
        ]
        assert not undeclared, undeclared


def _run(
    conn: sqlite3.Connection,
    run_id: str,
    kind: str,
    start: float,
    end: float | None,
    *,
    session: str = "s1",
    cycle: str | None = None,
    status: str = "completed",
) -> None:
    conn.execute(
        "INSERT INTO agent_runs (id, agent_type, session_id, cycle_id, started_at, ended_at, "
        "status, prompt, created_at, result_json) VALUES (?, ?, ?, ?, ?, ?, ?, 'p', ?, ?)",
        (
            run_id,
            kind,
            session,
            cycle or run_id,
            _at(start),
            _at(end) if end is not None else None,
            status,
            _at(start),
            '{"x": 1}' if end is not None else None,
        ),
    )


def _order(
    conn: sqlite3.Connection,
    order_id: str,
    symbol: str,
    status: str,
    qty: str,
    *,
    terminal: float | None,
    updated: float,
    superseded: float | None = None,
) -> None:
    """An order placed at -5h in one state; archived in order_versions when *superseded*."""
    table, stamp = (
        ("order_versions", "superseded_at, ") if superseded is not None else ("orders", "")
    )
    conn.execute(
        f"INSERT INTO {table} ({stamp}order_id, client_order_id, session_id, strategy_name, "
        "symbol, side, qty, filled_qty, status, created_at, updated_at, total_fees, terminal_at) "
        f"VALUES ({'?, ' if stamp else ''}?, ?, 's1', 'st', ?, 'buy', ?, ?, ?, ?, ?, '0.05', ?)",
        (
            *((_at(superseded),) if superseded is not None else ()),
            order_id,
            f"c-{order_id}",
            symbol,
            qty,
            qty,
            status,
            _at(-5),
            _at(updated),
            _at(terminal) if terminal is not None else None,
        ),
    )


def _fill(
    conn: sqlite3.Connection,
    order_id: str,
    symbol: str,
    qty: str,
    price: str,
    at: float,
    side: str = "buy",
) -> None:
    conn.execute(
        "INSERT INTO fill_events (id, session_id, order_id, symbol, side, fill_qty, fill_price, "
        "total_filled_qty, total_qty, order_type, timestamp) "
        "VALUES (?, 's1', ?, ?, ?, ?, ?, ?, ?, 'limit', ?)",
        (f"f-{order_id}-{at}", order_id, symbol, side, qty, price, qty, qty, _at(at)),
    )


async def _source(path: Path) -> None:
    async with await TrackingStore.create(db_path=path):
        pass
    conn = sqlite3.connect(path)
    for sid in ("s1", "s2"):
        conn.execute(
            "INSERT INTO sessions (id, strategy_name, harness, model, started_at, status, "
            "cycle_count, next_wake_at, restart_requested) "
            "VALUES (?, 'st', 'h', 'm', ?, 'sleeping', 9, ?, 1)",
            (sid, _at(-72), _at(5)),
        )
    _run(conn, "c1", "agent", -2, -1)
    conn.execute(
        "INSERT INTO cycles (id, harness, model, agent_role, structured_output) "
        "VALUES ('c1', 'h', 'm', 'agent', '{\"summary\": \"s\"}')"
    )
    _run(conn, "c2", "agent", 3, 4)
    conn.execute(
        "INSERT INTO cycles (id, harness, model, agent_role) VALUES ('c2', 'h', 'm', 'agent')"
    )
    _run(conn, "m0", "light_dreamer", -3, -2.5, cycle="c1")
    conn.execute(
        "INSERT INTO running_memory_history (id, cycle_number, content) VALUES ('m0', 1, 'old')"
    )
    _run(conn, "ld1", "light_dreamer", -0.1, 1, cycle="c1")
    conn.execute(
        "UPDATE agent_runs SET budget_call_limit = 400, budget_delegate_char_limit = 9, "
        "cost_usd = '0.5' WHERE id = 'ld1'"
    )
    conn.execute(
        "INSERT INTO running_memory_history (id, cycle_number, content) VALUES ('ld1', 1, 'new')"
    )
    _run(conn, "scr1", "dreamer_screen", 0, 0.1, cycle="c1")
    _run(conn, "other", "agent", -1, -0.5, session="s2")
    for run_id, seq, at in (("c1", 0, -1.5), ("c2", 0, 3.5)):
        conn.execute(
            "INSERT INTO cycle_events (run_id, seq, event_type, timestamp, content) "
            "VALUES (?, ?, 'text', ?, 'x')",
            (run_id, seq, _at(at)),
        )
    # Filled after the instant; partly filled before it; filled before with a later bump.
    _order(conn, "late", "NVDA", "filled", "3", terminal=2, updated=2)
    _fill(conn, "late", "NVDA", "3", "10", 2)
    _order(conn, "part", "MSFT", "filled", "2", terminal=2, updated=2)
    _fill(conn, "part", "MSFT", "1", "50", -1)
    _fill(conn, "part", "MSFT", "1", "60", 2)
    _order(conn, "done", "AAPL", "filled", "2", terminal=-1, updated=6)
    _fill(conn, "done", "AAPL", "2", "100", -1)
    # Dividends on AAPL credited before the instant and after it.
    for credit_id, amount, at in (("i-seen", "0.5", -0.5), ("i-late", "0.25", 2)):
        conn.execute(
            "INSERT INTO income_credits (id, activity_id, session_id, symbol, qty, amount, "
            "credited_at) VALUES (?, ?, 's1', 'AAPL', '2', ?, ?)",
            (credit_id, f"a-{credit_id}", amount, _at(at)),
        )
    # Journaled order histories (the orders above predate the journal): held
    # from -1h and canceled at +1h; and one rewritten unrecorded between its
    # -2h and +3h states.
    _order(conn, "exact", "AMD", "accepted", "4", terminal=None, updated=-5, superseded=-1)
    _order(conn, "exact", "AMD", "held", "4", terminal=None, updated=-1, superseded=1)
    _order(conn, "exact", "AMD", "canceled", "4", terminal=1, updated=1)
    _order(conn, "gap", "AMD", "accepted", "4", terminal=None, updated=-5, superseded=-2)
    _order(conn, "gap", "AMD", "new", "4", terminal=None, updated=3, superseded=4)
    _order(conn, "gap", "AMD", "canceled", "4", terminal=4, updated=4)
    # Notes: rewritten after, deleted after, created after.
    conn.execute(
        "INSERT INTO notes (session_id, key, content, created_at, updated_at) "
        "VALUES ('s1', 'plan', 'v2', ?, ?)",
        (_at(-10), _at(1)),
    )
    conn.execute(
        "INSERT INTO notes (session_id, key, content, created_at, updated_at) "
        "VALUES ('s1', 'fresh', 'x', ?, ?)",
        (_at(1), _at(1)),
    )
    for key, content, reason in (("plan", "v1", "overwrite"), ("gone", "g", "delete")):
        conn.execute(
            "INSERT INTO notes_history (id, session_id, key, content, updated_at, superseded_at, "
            "reason) VALUES (?, 's1', ?, ?, ?, ?, ?)",
            (f"h-{key}", key, content, _at(-10), _at(1), reason),
        )
    for fb_id, outcome_at in (("fb-late", _at(2)), ("fb-seen", _at(-1))):
        conn.execute(
            "INSERT INTO agent_feedback (id, session_id, strategy_name, category, message, "
            "created_at, outcome, outcome_note, outcome_at) "
            "VALUES (?, 's1', 'st', 'issue', 'm', ?, 'resolved', 'fixed', ?)",
            (fb_id, _at(-3), outcome_at),
        )
    for msg_id, ack in (("m-late", "c2"), ("m-seen", "c1")):
        conn.execute(
            "INSERT INTO operator_messages (id, session_id, message, created_at, "
            "acknowledged_cycle_id) VALUES (?, 's1', 'hi', ?, ?)",
            (msg_id, _at(-3), ack),
        )
    _run(conn, "d1", "dreamer", -6, -5, cycle="c1")
    conn.execute(
        "INSERT INTO dreams (id, assessment, delivered_at, delivered_cycle_id) "
        "VALUES ('d1', 'a', ?, 'c2')",
        (_at(3),),
    )
    conn.execute(
        "INSERT INTO watchers (id, session_id, cycle_id, prompt, symbols_json, poll_seconds, "
        "status, created_at, triggered_at) VALUES ('w1', 's1', 'c1', 'p', '[]', 60, 'triggered', "
        "?, ?)",
        (_at(-1), _at(2)),
    )
    # Optimized by a run still going at the instant.
    _run(conn, "opt1", "optimizer", -0.5, 0.5, cycle="c1")
    conn.execute(
        "INSERT INTO watchers (id, session_id, cycle_id, prompt, symbols_json, poll_seconds, "
        "status, created_at, triggers_json, optimizer_run_id) "
        "VALUES ('w2', 's1', 'c1', 'p', '[]', 60, 'active', ?, '[{\"symbol\": \"NVDA\"}]', "
        "'opt1')",
        (_at(-0.5),),
    )
    # Closed before the instant; its in-base buy fee left the journal replay short of flat.
    _fill(conn, "btc", "BTC/USD", "1", "60000", -4)
    _fill(conn, "btc-sell", "BTC/USD", "0.9975", "61000", -3, side="sell")
    conn.execute(
        "INSERT INTO session_positions (session_id, symbol, qty, avg_entry_price, realized_pnl, "
        "updated_at, opened_at) VALUES ('s1', 'BTC/USD', '0', '60150.38', '847.50', ?, ?)",
        (_at(-3), _at(-4)),
    )
    conn.commit()
    conn.close()


class TestBuildSessionSlice:
    @pytest.fixture
    async def sliced(self, tmp_path: Path) -> AsyncIterator[sqlite3.Connection]:
        source, dest = tmp_path / "src.db", tmp_path / "slice.db"
        await _source(source)
        await build_session_slice(
            source, dest, SliceSpec("s1", T, exclude_run_id="scr1", event_cycles=5)
        )
        conn = sqlite3.connect(dest)
        conn.row_factory = sqlite3.Row
        yield conn
        conn.close()

    def _one(self, conn: sqlite3.Connection, sql: str) -> sqlite3.Row:
        row = conn.execute(sql).fetchone()
        assert row is not None
        return row

    async def test_only_this_session_up_to_the_instant(self, sliced: sqlite3.Connection) -> None:
        runs = {r["id"]: r["status"] for r in sliced.execute("SELECT id, status FROM agent_runs")}
        assert runs == {
            "c1": "completed",
            "m0": "completed",
            "ld1": "running",
            "d1": "completed",
            "opt1": "running",
        }
        session = self._one(sliced, "SELECT * FROM sessions")
        assert (session["id"], session["status"], session["restart_requested"]) == (
            "s1",
            "stopped",
            0,
        )
        assert session["cycle_count"] == 1 and session["next_wake_at"] is None
        assert [r[0] for r in sliced.execute("SELECT run_id FROM cycle_events")] == ["c1"]

    async def test_results_from_runs_still_running_are_absent(
        self, sliced: sqlite3.Connection
    ) -> None:
        memory = [r[0] for r in sliced.execute("SELECT content FROM running_memory_history")]
        assert memory == ["old"]
        ld1 = self._one(sliced, "SELECT * FROM agent_runs WHERE id = 'ld1'")
        assert ld1["ended_at"] is None and ld1["result_json"] is None
        assert ld1["cost_usd"] is None and ld1["budget_call_limit"] is None
        assert ld1["budget_delegate_char_limit"] is None

    async def test_prompts_only_for_the_transcript_window(self, sliced: sqlite3.Connection) -> None:
        prompts = dict(sliced.execute("SELECT id, prompt FROM agent_runs").fetchall())
        assert prompts == {"c1": "p", "m0": None, "ld1": None, "d1": None, "opt1": None}

    async def test_orders_as_they_stood(self, sliced: sqlite3.Connection) -> None:
        orders = {r["order_id"]: dict(r) for r in sliced.execute("SELECT * FROM orders")}
        late, part, done = orders["late"], orders["part"], orders["done"]
        assert (late["status"], late["filled_qty"], late["terminal_at"]) == ("accepted", "0", None)
        assert late["total_fees"] == "0"
        assert (part["status"], part["filled_qty"], part["filled_avg_price"]) == (
            "partially_filled",
            "1",
            "50",
        )
        assert done["status"] == "filled" and done["updated_at"] == _at(-1)

    async def test_positions_as_they_stood(self, sliced: sqlite3.Connection) -> None:
        positions = {
            r["symbol"]: (r["qty"], r["realized_pnl"])
            for r in sliced.execute("SELECT * FROM session_positions")
        }
        # Replayed where the ledger changed after the instant, kept where it didn't.
        assert positions == {
            "AAPL": ("2", "0.45"),
            "MSFT": ("1", "-0.05"),
            "BTC/USD": ("0", "847.50"),
        }

    async def test_income_credits_up_to_the_instant(self, sliced: sqlite3.Connection) -> None:
        assert [r[0] for r in sliced.execute("SELECT id FROM income_credits")] == ["i-seen"]

    async def test_notes_messages_reviews_watchers_rewound(
        self, sliced: sqlite3.Connection
    ) -> None:
        notes = {r["key"]: r["content"] for r in sliced.execute("SELECT key, content FROM notes")}
        assert notes == {"plan": "v1", "gone": "g"}
        acks = dict(
            sliced.execute("SELECT id, acknowledged_cycle_id FROM operator_messages").fetchall()
        )
        assert acks == {"m-late": None, "m-seen": "c1"}
        outcomes = {
            r["id"]: tuple(r)[1:]
            for r in sliced.execute("SELECT id, outcome, outcome_note FROM agent_feedback")
        }
        assert outcomes == {"fb-late": (None, None), "fb-seen": ("resolved", "fixed")}
        dream = self._one(sliced, "SELECT delivered_at, delivered_cycle_id FROM dreams")
        assert tuple(dream) == (None, None)
        watcher = self._one(sliced, "SELECT status, triggered_at FROM watchers WHERE id = 'w1'")
        assert tuple(watcher) == ("active", None)
        optimized = self._one(
            sliced, "SELECT triggers_json, optimizer_run_id FROM watchers WHERE id = 'w2'"
        )
        assert tuple(optimized) == ("[]", None)

    async def test_order_histories_rebuild_exactly_where_recorded(
        self, sliced: sqlite3.Connection
    ) -> None:
        orders = {r["order_id"]: dict(r) for r in sliced.execute("SELECT * FROM orders")}
        exact, gap = orders["exact"], orders["gap"]
        assert (exact["status"], exact["updated_at"], exact["terminal_at"]) == (
            "held",
            _at(-1),
            None,
        )
        # Unrecorded at the instant: its next state, rewound to working.
        assert (gap["status"], gap["updated_at"], gap["terminal_at"]) == (
            "accepted",
            _at(-5),
            None,
        )

    async def test_refuses_to_overwrite(self, tmp_path: Path) -> None:
        (tmp_path / "slice.db").write_text("")
        with pytest.raises(FileExistsError):
            await build_session_slice(
                tmp_path / "src.db", tmp_path / "slice.db", SliceSpec("s1", T, None, 0)
            )


def _indexed(path: Path) -> list[tuple[str, ...]]:
    """The search index's documents, and which of them can be replaced."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT h.content, h.session_id, h.source, h.ref, h.created_at, r.fts_rowid IS NULL "
            "FROM history_search h LEFT JOIN history_search_ref r ON r.fts_rowid = h.rowid "
            "ORDER BY h.source, h.ref, h.created_at"
        ).fetchall()
    finally:
        conn.close()


class TestSearchIndex:
    @pytest.fixture
    async def source(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """The role fixture session, plus what an index must leave out: script
        state, a cycle and a review that failed, and a cycle and a review under
        way at NOW that finish an hour later, when a note is also rewritten and
        another deleted."""
        path = tmp_path / "src.db"
        await build_role_session(path, monkeypatch)
        async with await TrackingStore.create(db_path=path) as store:
            with store_clock(NOW - timedelta(minutes=10)):
                await store.save_note(SESSION_ID, "__script:state", '{"zugzwang": 1}')
                failed = await create_test_cycle(store, SESSION_ID)
                await store.complete_cycle(failed, CycleStatus.FAILED, error="boom")
                lost = await seed_dream(store, SESSION_ID, failed)
                await complete_seeded_dream(
                    store, lost, status=AgentRunStatus.FAILED, duration_ms=1, error="timed out"
                )
                running = await create_test_cycle(store, SESSION_ID)
                review = await seed_dream(store, SESSION_ID, running)
            with store_clock(NOW + timedelta(hours=1)):
                await store.complete_cycle(
                    running,
                    CycleStatus.COMPLETED,
                    structured_output=json.dumps({"summary": "Passed on the zugzwang setup."}),
                )
                await complete_seeded_dream(
                    store,
                    review,
                    status=AgentRunStatus.COMPLETED,
                    duration_ms=1,
                    assessment="The zugzwang pass was sound.",
                )
                await store.save_note(SESSION_ID, "RULES", "Trade FOMC days at half size.")
                await store.delete_note(SESSION_ID, "NVDA_THESIS")
        return path

    async def test_a_slice_indexes_what_the_write_sites_indexed(
        self, source: Path, tmp_path: Path
    ) -> None:
        dest = tmp_path / "slice.db"
        await build_session_slice(
            source, dest, SliceSpec(SESSION_ID, NOW + timedelta(hours=2), None, event_cycles=0)
        )

        indexed = _indexed(dest)
        assert indexed == _indexed(source)
        assert {row[2] for row in indexed} == {
            "note",
            "note_history",
            "cycle_report",
            "running_memory",
            "review",
        }

    async def test_a_slice_searches_its_history_as_of_the_instant(
        self, source: Path, tmp_path: Path
    ) -> None:
        dest = tmp_path / "slice.db"
        await build_session_slice(source, dest, SliceSpec(SESSION_ID, NOW, None, event_cycles=0))

        async with await TrackingStore.create(db_path=dest) as store:
            rules = await store.search_history(SESSION_ID, '"FOMC"')
            later = await store.search_history(SESSION_ID, '"half"')
            unfinished = await store.search_history(SESSION_ID, '"zugzwang"')
        # The note as it read then, not its later rewrite or the version that archived.
        assert [(h["source"], h["ref"]) for h in rules["hits"]] == [
            ("note", "RULES"),
            ("cycle_report", rules["hits"][1]["ref"]),
        ]
        assert later["hits"] == []
        # Nor the report and the review that were still to be written.
        assert unfinished["hits"] == []


class TestOrderStates:
    """Each order as the state recorded valid at the instant, or rewound by
    heuristic — and counted — where none was."""

    @pytest.fixture
    async def source(self, tmp_path: Path) -> Path:
        path = tmp_path / "src.db"
        await _source(path)
        return path

    async def _slice(self, source: Path, hours: float) -> tuple[int, dict[str, str]]:
        dest = source.with_name(f"slice{hours}.db")
        unrecorded = await build_session_slice(
            source, dest, SliceSpec("s1", T + timedelta(hours=hours), None, 0)
        )
        conn = sqlite3.connect(dest)
        try:
            statuses = dict(conn.execute("SELECT order_id, status FROM orders").fetchall())
        finally:
            conn.close()
        return unrecorded, statuses

    async def test_only_orders_without_a_recorded_state_are_counted(self, source: Path) -> None:
        # late, part, done (no journal) and gap, at its unrecorded stretch.
        unrecorded, statuses = await self._slice(source, 0)
        assert unrecorded == 4 and statuses["exact"] == "held"

    async def test_a_state_is_valid_from_its_supersession_of_the_last(self, source: Path) -> None:
        unrecorded, statuses = await self._slice(source, 3.5)
        assert (unrecorded, statuses["gap"], statuses["exact"]) == (1, "new", "canceled")
        unrecorded, statuses = await self._slice(source, -2)
        assert (unrecorded, statuses["gap"], statuses["exact"]) == (4, "accepted", "accepted")

    async def test_every_order_exact_once_all_are_recorded(self, source: Path) -> None:
        unrecorded, statuses = await self._slice(source, 7)
        assert unrecorded == 0
        assert (statuses["exact"], statuses["gap"], statuses["done"]) == (
            "canceled",
            "canceled",
            "filled",
        )
