"""Tests for the database migration system."""

import sqlite3
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import aiosqlite
import pytest
import structlog.testing

from printer.support.types import AgentRole
from printer.support.utils import ZERO
from printer.tracking.migrate import (
    MigrationError,
    SchemaVersionError,
    apply_migrations,
    latest_version,
    user_version,
)
from printer.tracking.migrations import Migration, get_migrations
from printer.tracking.models import FeeCorrection
from printer.tracking.store import TrackingStore


def _connect(tmp: str) -> aiosqlite.Connection:
    return aiosqlite.connect(str(Path(tmp) / "test.db"))


class TestApplyMigrations:
    async def test_fresh_database_applies_all(self) -> None:
        """A brand new database gets all migrations applied."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                applied = await apply_migrations(conn)
                assert applied >= 1
                version = await user_version(conn)
                assert version == len(get_migrations())
                # Verify core tables exist
                async with conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ) as cursor:
                    tables = {row[0] for row in await cursor.fetchall()}
                for table in (
                    "sessions",
                    "cycles",
                    "tool_calls",
                    "cycle_events",
                    "portfolio_snapshots",
                    "notes",
                    "watchers",
                    "watcher_checks",
                    "session_positions",
                    "orders",
                    "running_memory_history",
                    "dream_screens",
                ):
                    assert table in tables

    @pytest.mark.parametrize("start", [0, 40], ids=["fresh", "upgrade"])
    async def test_one_info_summary_names_the_versions(
        self, monkeypatch: pytest.MonkeyPatch, start: int
    ) -> None:
        """A first boot or an upgrade gets one info line, not one per migration."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                if start:
                    head = get_migrations()[:start]
                    monkeypatch.setattr("printer.tracking.migrate.get_migrations", lambda: head)
                    await apply_migrations(conn)
                    monkeypatch.undo()
                with structlog.testing.capture_logs() as logs:
                    await apply_migrations(conn)
        [summary] = [e for e in logs if e["log_level"] != "debug"]
        assert summary["event"] == "migrations_complete"
        assert (summary["applied"], summary["from_version"], summary["version"]) == (
            latest_version() - start,
            start,
            latest_version(),
        )

    async def test_idempotent_on_current_version(self) -> None:
        """Running migrations on an up-to-date DB does nothing."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)
                v1 = await user_version(conn)

                applied = await apply_migrations(conn)
                assert applied == 0
                assert await user_version(conn) == v1

    async def test_tracking_store_integration(self) -> None:
        """TrackingStore.create() applies migrations and works normally."""
        with TemporaryDirectory() as tmp:
            from printer.tracking.store import TrackingStore

            async with await TrackingStore.create(db_path=Path(tmp) / "test.db") as store:
                cycle_id = await store.create_cycle(
                    harness="noop",
                    model="test",
                    agent_role=AgentRole.AGENT,
                )
                assert len(cycle_id) == 12

    async def test_sequence_gap_raises(self) -> None:
        """A gap in migration versions raises ValueError."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                # Monkey-patch get_migrations to return a gap
                import printer.tracking.migrate as mod

                original = mod.get_migrations

                def _bad_migrations() -> list[Migration]:
                    return [Migration(version=2, description="skipped v1", sql="")]

                mod.get_migrations = _bad_migrations  # type: ignore[assignment]
                try:
                    with pytest.raises(ValueError, match="sequence gap"):
                        await apply_migrations(conn)
                finally:
                    mod.get_migrations = original  # type: ignore[assignment]

    async def test_failed_migration_raises_error(self) -> None:
        """A migration with invalid SQL raises MigrationError."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                original = mod.get_migrations

                def _bad_sql() -> list[Migration]:
                    return [Migration(version=1, description="bad", sql="INVALID SQL HERE;")]

                mod.get_migrations = _bad_sql  # type: ignore[assignment]
                try:
                    with pytest.raises(MigrationError, match="bad"):
                        await apply_migrations(conn)
                    # Version should still be 0
                    assert await user_version(conn) == 0
                finally:
                    mod.get_migrations = original  # type: ignore[assignment]

    async def test_partial_multi_statement_migration_rolls_back(self) -> None:
        """A multi-statement migration failing midway rolls back fully."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                original = mod.get_migrations

                def _partial() -> list[Migration]:
                    # First statement succeeds, second is invalid — the whole
                    # migration must roll back as one unit.
                    return [
                        Migration(
                            version=1,
                            description="partial",
                            sql="CREATE TABLE t_atomic (id INTEGER);\nINVALID SQL HERE;",
                        )
                    ]

                mod.get_migrations = _partial  # type: ignore[assignment]
                try:
                    with pytest.raises(MigrationError, match="partial"):
                        await apply_migrations(conn)
                    # The first statement must have rolled back.
                    async with conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='t_atomic'"
                    ) as cursor:
                        assert await cursor.fetchone() is None
                    assert await user_version(conn) == 0
                finally:
                    mod.get_migrations = original  # type: ignore[assignment]


class TestDegradedBackfill:
    """m0070 — reclassify salvaged cycles from 'failed' to 'degraded'."""

    async def _run(self, rows: list[tuple[str, str, str | None, str | None]]) -> dict[str, str]:
        """Seed (id, status, structured_output, error) and return id → status after m0070."""
        with TemporaryDirectory() as tmp:
            conn = await _connect(tmp)
            try:
                await apply_migrations(conn)
                for cid, status, output, error in rows:
                    await conn.execute(
                        "INSERT INTO agent_runs (id, agent_type, status, created_at) "
                        "VALUES (?, 'agent', ?, '2026-01-01')",
                        (cid, status),
                    )
                    await conn.execute(
                        "INSERT INTO cycles "
                        "(id, harness, model, agent_role, structured_output, error) "
                        "VALUES (?, 'claude_agent_sdk', 'claude-opus-5', 'agent', ?, ?)",
                        (cid, output, error),
                    )
                await conn.commit()
                m = next(m for m in get_migrations() if m.version == 70)
                for stmt in m.sql.split(";"):
                    if stmt.strip():
                        await conn.execute(stmt)
                async with conn.execute("SELECT id, status FROM agent_runs") as cur:
                    return {r[0]: r[1] for r in await cur.fetchall()}
            finally:
                await conn.close()

    async def test_flips_only_salvaged_failures(self) -> None:
        got = await self._run(
            [
                ("salvaged", "failed", '{"summary":"s"}', "Agent timed out"),
                ("no_report", "failed", None, "boom"),
                ("clean", "completed", '{"summary":"s"}', None),
                # The cancel path writes FAILED directly, bypassing the status
                # ladder — flipping these would leave history disagreeing with
                # every row written from now on.
                ("cancelled", "failed", '{"summary":"s"}', "Cycle cancelled"),
                ("interrupted", "failed", '{"summary":"s"}', "Interrupted by system restart"),
            ]
        )
        assert got == {
            "salvaged": "degraded",
            "no_report": "failed",
            "clean": "completed",
            "cancelled": "failed",
            "interrupted": "failed",
        }


class TestMigrationRegistry:
    def test_migrations_are_contiguous(self) -> None:
        """All registered migrations form a contiguous sequence."""
        migrations = get_migrations()
        for i, m in enumerate(migrations):
            assert m.version == i + 1, f"Expected version {i + 1}, got {m.version}"

    def test_migrations_have_sql(self) -> None:
        """Every migration has non-empty SQL."""
        for m in get_migrations():
            assert m.sql.strip(), f"Migration {m.version} has empty SQL"

    def test_all_migration_files_discovered(self) -> None:
        """Every m*.py file on disk is included in get_migrations()."""
        import re

        import printer.tracking.migrations as _migrations_pkg

        migrations_dir = Path(_migrations_pkg.__file__).parent
        pattern = re.compile(r"^m(\d{4})_.+\.py$")
        file_versions = {
            int(m.group(1)) for f in migrations_dir.iterdir() if (m := pattern.match(f.name))
        }
        registered_versions = {m.version for m in get_migrations()}
        assert file_versions == registered_versions


class TestMigration0044And0045SnapshotCashRename:
    """m0044 renames the old ``cash`` → ``buying_power``; m0045 re-adds ``cash``
    and backfills it from ``buying_power`` so pre-migration rows keep a
    meaningful value rather than defaulting to 0."""

    async def test_rename_and_backfill_preserves_old_cash_value(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre_rename = [m for m in all_migrations if m.version <= 43]
                final = [m for m in all_migrations if m.version <= 45]

                mod.get_migrations = lambda: pre_rename  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    # Insert a row using the pre-m0044 schema (cash meant buying_power).
                    await conn.execute(
                        "INSERT INTO portfolio_snapshots "
                        "(id, cycle_id, session_id, timestamp, equity, cash, total_pnl) "
                        "VALUES ('snap1', NULL, 'sess1', '2026-01-01T00:00:00+00:00', "
                        "'1500', '1000', '50')"
                    )
                    await conn.commit()

                    mod.get_migrations = lambda: final  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute(
                    "SELECT buying_power, cash FROM portfolio_snapshots WHERE id = 'snap1'"
                )
                row = await cursor.fetchone()
                assert row is not None
                buying_power, cash = row
                assert buying_power == "1000", "m0044 should rename the old column in place"
                assert cash == "1000", "m0045 should backfill cash from buying_power"

    async def test_fresh_schema_has_both_columns(self) -> None:
        """After all migrations, portfolio_snapshots has both columns."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)

                cursor = await conn.execute("PRAGMA table_info(portfolio_snapshots)")
                columns = {row[1] for row in await cursor.fetchall()}
                assert "buying_power" in columns
                assert "cash" in columns


class TestMigration0063RateLimitedBackfill:
    """m0063 reclassifies historical rate-limit cycle aborts from ``failed``
    to ``rate_limited`` by matching the harness error phrasings."""

    async def test_backfills_rate_limit_phrasings_only(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre_backfill = [m for m in all_migrations if m.version <= 62]

                mod.get_migrations = lambda: pre_backfill  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    rows = [
                        (
                            "cyc_sdk",
                            "failed",
                            (
                                "Agent run aborted: Anthropic API returned an error "
                                "(rate_limit) mid-stream"
                            ),
                        ),
                        ("cyc_tui", "failed", "rate limit during cycle"),
                        ("cyc_real", "failed", "harness error"),
                        ("cyc_ok", "completed", None),
                    ]
                    for cycle_id, status, error in rows:
                        await conn.execute(
                            "INSERT INTO cycles (id, harness, model, agent_role, error) "
                            "VALUES (?, 'claude_agent_sdk', 'opus', 'agent', ?)",
                            (cycle_id, error),
                        )
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, "
                            "ended_at, status, created_at) "
                            "VALUES (?, 'agent', 'sess1', '2026-07-09T19:00:00+00:00', "
                            "'2026-07-09T19:00:05+00:00', ?, '2026-07-09T19:00:00+00:00')",
                            (cycle_id, status),
                        )
                    # Dream watermarks recorded under the old counting: one dream
                    # predates the rate-limited cycles, one postdates them.
                    dreams = [
                        ("dream_early", "2026-07-09T18:00:00+00:00", 10),
                        ("dream_late", "2026-07-09T20:00:00+00:00", 10),
                    ]
                    for dream_id, started_at, watermark in dreams:
                        await conn.execute(
                            "INSERT INTO dreams (id, cycle_count_at_dream) VALUES (?, ?)",
                            (dream_id, watermark),
                        )
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, status, created_at) "
                            "VALUES (?, 'dreamer', 'sess1', ?, 'completed', ?)",
                            (dream_id, started_at, started_at),
                        )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                # The backfill apply includes m0063 but stops before m0074 drops
                # the watermark column these assertions read.
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 73]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute("SELECT id, status FROM cycles_full")
                statuses = {row[0]: row[1] for row in await cursor.fetchall()}
                assert statuses == {
                    "cyc_sdk": "rate_limited",
                    "cyc_tui": "rate_limited",
                    "cyc_real": "failed",
                    "cyc_ok": "completed",
                }

                # Watermark true-up: only the dream that postdates the two
                # reclassified cycles drops by 2.
                cursor = await conn.execute("SELECT id, cycle_count_at_dream FROM dreams")
                watermarks = {row[0]: row[1] for row in await cursor.fetchall()}
                assert watermarks == {"dream_early": 10, "dream_late": 8}


class TestMigration0065CodexUsageLimitBackfill:
    """m0065 reclassifies custom_openai usage-limit aborts from ``failed`` to
    ``rate_limited``, scoped to the Codex friendly-message phrasing so it can't
    touch Claude rows m0063 already handled."""

    async def test_backfills_custom_openai_usage_limits_only(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre_backfill = [m for m in all_migrations if m.version <= 64]

                mod.get_migrations = lambda: pre_backfill  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    rows = [
                        (
                            "cyc_codex1",
                            "custom_openai",
                            "failed",
                            "Hit API usage limit (plus plan). Try again in ~318 min.",
                        ),
                        (
                            "cyc_codex2",
                            "custom_openai",
                            "failed",
                            "Hit API usage limit (plus plan). Try again in ~91 min.",
                        ),
                        ("cyc_codex_other", "custom_openai", "failed", "some other error"),
                        # A usage-limit phrasing on a different harness must stay put.
                        (
                            "cyc_claude",
                            "claude_agent_sdk",
                            "failed",
                            "Hit API usage limit (plus plan). Try again in ~5 min.",
                        ),
                        # Already rate_limited before this migration (never counted in the
                        # watermark) — the trueup must NOT subtract it a second time.
                        (
                            "cyc_preexisting_rl",
                            "custom_openai",
                            "rate_limited",
                            "Hit API usage limit (plus plan). Try again in ~50 min.",
                        ),
                        ("cyc_ok", "custom_openai", "completed", None),
                    ]
                    for cycle_id, harness, status, error in rows:
                        await conn.execute(
                            "INSERT INTO cycles (id, harness, model, agent_role, error) "
                            "VALUES (?, ?, 'gpt-5.1', 'agent', ?)",
                            (cycle_id, harness, error),
                        )
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, "
                            "ended_at, status, created_at) "
                            "VALUES (?, 'agent', 'sess1', '2026-07-09T19:00:00+00:00', "
                            "'2026-07-09T19:00:05+00:00', ?, '2026-07-09T19:00:00+00:00')",
                            (cycle_id, status),
                        )
                    # One dream predates the reclassified cycles, one postdates them.
                    dreams = [
                        ("dream_early", "2026-07-09T18:00:00+00:00", 10),
                        ("dream_late", "2026-07-09T20:00:00+00:00", 10),
                    ]
                    for dream_id, started_at, watermark in dreams:
                        await conn.execute(
                            "INSERT INTO dreams (id, cycle_count_at_dream) VALUES (?, ?)",
                            (dream_id, watermark),
                        )
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, status, created_at) "
                            "VALUES (?, 'dreamer', 'sess1', ?, 'completed', ?)",
                            (dream_id, started_at, started_at),
                        )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                # The backfill apply includes m0065 but stops before m0074 drops
                # the watermark column these assertions read.
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 73]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute("SELECT id, status FROM cycles_full")
                statuses = {row[0]: row[1] for row in await cursor.fetchall()}
                assert statuses == {
                    "cyc_codex1": "rate_limited",
                    "cyc_codex2": "rate_limited",
                    "cyc_codex_other": "failed",
                    "cyc_claude": "failed",
                    "cyc_preexisting_rl": "rate_limited",
                    "cyc_ok": "completed",
                }

                # dream_late drops by 2 (the two newly-flipped cycles) — NOT by 3: the
                # already-rate_limited row was never in the watermark, so counting only
                # pre-flip 'failed' rows keeps the trueup from double-subtracting it.
                cursor = await conn.execute("SELECT id, cycle_count_at_dream FROM dreams")
                watermarks = {row[0]: row[1] for row in await cursor.fetchall()}
                assert watermarks == {"dream_early": 10, "dream_late": 8}


class TestMigration0074DropDreamWatermark:
    async def test_column_gone_from_table_and_view(self) -> None:
        """m0074 drops the write-only watermark and rebuilds dreams_full without it."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)
                cursor = await conn.execute("SELECT name FROM pragma_table_info('dreams')")
                columns = {row[0] for row in await cursor.fetchall()}
                assert "cycle_count_at_dream" not in columns
                cursor = await conn.execute("SELECT name FROM pragma_table_info('dreams_full')")
                view_columns = {row[0] for row in await cursor.fetchall()}
                assert "cycle_count_at_dream" not in view_columns
                assert "assessment" in view_columns


class TestMigration0005BracketAndReplace:
    async def test_adds_bracket_columns(self) -> None:
        """m0005 should add parent_order_id and order_class columns (now in orders table)."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)

                # After m0010, vbook_orders is renamed to orders
                cursor = await conn.execute("PRAGMA table_info(orders)")
                columns = {row[1] for row in await cursor.fetchall()}
                assert "parent_order_id" in columns
                assert "order_class" in columns

    async def test_parent_order_id_index_exists(self) -> None:
        """m0005 index is replaced by m0010's idx_orders_parent."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_orders_parent'"
                )
                row = await cursor.fetchone()
                assert row is not None

    async def test_order_class_defaults_to_simple(self) -> None:
        """order_class column should default to 'simple'."""
        with TemporaryDirectory() as tmp:
            from printer.tracking.store import TrackingStore

            async with await TrackingStore.create(db_path=Path(tmp) / "test.db") as store:
                # Insert an order without specifying order_class
                await store.record_session_order(
                    order_id="test-ord-1",
                    client_order_id="ptr-test-1",
                    session_id="test-session",
                    strategy_name="test-strat",
                    symbol="AAPL",
                    side="buy",
                    qty=Decimal("10"),
                )
                row = await store.get_session_order("test-ord-1")
                assert row is not None
                assert row.order_class == "simple"


class TestMigration0060DropBlockSeq:
    """m0060 compacts chunked cycle_events rows then drops ``block_seq``."""

    async def test_chunked_rows_compact_and_column_drops(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre = [m for m in all_migrations if m.version <= 59]
                final = [m for m in all_migrations if m.version <= 60]

                mod.get_migrations = lambda: pre  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    # Three chunks of one logical block, plus a separate single-row block.
                    await conn.executescript(
                        """
                        INSERT INTO cycle_events
                            (run_id, seq, event_type, block_seq, timestamp, content)
                        VALUES
                            ('r1', 0, 'thinking', 0, '2026-01-01T00:00:00+00:00', 'AAA'),
                            ('r1', 1, 'thinking', 0, '2026-01-01T00:00:01+00:00', 'BBB'),
                            ('r1', 2, 'thinking', 0, '2026-01-01T00:00:02+00:00', 'CCC'),
                            ('r1', 3, 'text',     1, '2026-01-01T00:00:03+00:00', 'solo');
                        """
                    )
                    await conn.commit()

                    mod.get_migrations = lambda: final  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                # The three thinking chunks collapsed into one row with concatenated content.
                cursor = await conn.execute(
                    "SELECT seq, content FROM cycle_events WHERE run_id='r1' ORDER BY seq"
                )
                rows = await cursor.fetchall()
                assert [(r[0], r[1]) for r in rows] == [(0, "AAABBBCCC"), (3, "solo")]

                # block_seq column is gone.
                cursor = await conn.execute("PRAGMA table_info(cycle_events)")
                columns = {row[1] for row in await cursor.fetchall()}
                assert "block_seq" not in columns

                # Supporting index is gone.
                cursor = await conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='index' AND name='idx_cycle_events_block'"
                )
                assert await cursor.fetchone() is None

    async def test_fresh_schema_has_no_block_seq(self) -> None:
        """All migrations applied → cycle_events has no block_seq column."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)
                cursor = await conn.execute("PRAGMA table_info(cycle_events)")
                columns = {row[1] for row in await cursor.fetchall()}
                assert "block_seq" not in columns
                assert "seq" in columns


class TestMigration0069WatcherCheckStatus:
    """m0069 trues up watcher-check rows whose ``agent_runs.status`` stayed ``ok``
    despite the check recording an error, then exposes ``status`` on the view."""

    async def test_backfills_only_errored_checks(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                pre_backfill = [m for m in get_migrations() if m.version <= 68]
                mod.get_migrations = lambda: pre_backfill  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    # (id, agent_runs.status, watcher_checks.error, triggered)
                    rows = [
                        ("chk_stale_err", "ok", "Agent run aborted (rate_limit)", 0),
                        ("chk_stale_timeout", "ok", "timeout", 0),
                        ("chk_clean", "ok", None, 0),
                        ("chk_empty_err", "ok", "", 0),
                        ("chk_trig", "triggered", None, 1),
                        ("chk_already", "error", "boom", 0),
                        # A check abandoned mid-shutdown is a benign interruption.
                        ("chk_cancelled", "cancelled", "shutting down", 0),
                    ]
                    for check_id, status, error, triggered in rows:
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, status, created_at) "
                            "VALUES (?, 'watcher', 'sess1', '2026-04-01T00:00:00+00:00', ?, "
                            "'2026-04-01T00:00:00+00:00')",
                            (check_id, status),
                        )
                        await conn.execute(
                            "INSERT INTO watcher_checks "
                            "(id, watcher_id, check_number, triggered, summary, reason, error) "
                            "VALUES (?, 'w1', 1, ?, '', '', ?)",
                            (check_id, triggered, error),
                        )
                    # A non-watcher run the backfill must not touch.
                    await conn.execute(
                        "INSERT INTO agent_runs "
                        "(id, agent_type, session_id, started_at, status, created_at) "
                        "VALUES ('cyc1', 'agent', 'sess1', '2026-04-01T00:00:00+00:00', 'ok', "
                        "'2026-04-01T00:00:00+00:00')"
                    )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute("SELECT id, status FROM agent_runs")
                statuses = {row[0]: row[1] for row in await cursor.fetchall()}
                assert statuses == {
                    "chk_stale_err": "error",
                    "chk_stale_timeout": "error",
                    "chk_clean": "ok",
                    "chk_empty_err": "ok",
                    "chk_trig": "triggered",
                    "chk_already": "error",
                    "chk_cancelled": "cancelled",
                    "cyc1": "ok",
                }

    async def test_view_exposes_status(self) -> None:
        """All migrations applied → watcher_checks_full carries status."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)
                cursor = await conn.execute("PRAGMA table_info(watcher_checks_full)")
                columns = {row[1] for row in await cursor.fetchall()}
                assert "status" in columns
                # The message still rides along — status says failed, error says why.
                assert "error" in columns


class TestMigration0071HistorySearchBackfill:
    """m0071 creates notes_history + the history_search FTS5 table and
    backfills the index from notes, cycles, running memory, and dreams."""

    async def test_backfills_all_sources(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                pre = [m for m in get_migrations() if m.version <= 70]
                mod.get_migrations = lambda: pre  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    ts = "2026-08-01T00:00:00+00:00"
                    await conn.execute(
                        "INSERT INTO notes (session_id, key, content, created_at, updated_at) "
                        "VALUES ('s1', 'k1', 'gold breakout thesis', ?, ?)",
                        (ts, ts),
                    )
                    # Scripted state and empty notes stay out of the index.
                    await conn.execute(
                        "INSERT INTO notes (session_id, key, content, created_at, updated_at) "
                        "VALUES ('s1', '__script:state', 'gold machine state', ?, ?)",
                        (ts, ts),
                    )
                    runs = [
                        ("cyc-ok", "agent", "s1"),
                        ("cyc-bad-json", "agent", "s1"),
                        ("cyc-null", "agent", "s1"),
                        ("cyc-no-sess", "agent", None),
                        ("rmh-1", "light_dream", "s1"),
                        ("dream-1", "dream", "s1"),
                        ("dream-err", "dream", "s1"),
                    ]
                    for run_id, agent_type, session_id in runs:
                        await conn.execute(
                            "INSERT INTO agent_runs "
                            "(id, agent_type, session_id, started_at, status, created_at) "
                            "VALUES (?, ?, ?, ?, 'completed', ?)",
                            (run_id, agent_type, session_id, ts, ts),
                        )
                    cycles = [
                        (
                            "cyc-ok",
                            '{"summary": "Bought gold miners", "next_cycle_plan": "Watch GDX"}',
                        ),
                        ("cyc-bad-json", "{not json"),
                        ("cyc-null", None),
                        ("cyc-no-sess", '{"summary": "gold orphan", "next_cycle_plan": ""}'),
                    ]
                    for cycle_id, output in cycles:
                        await conn.execute(
                            "INSERT INTO cycles (id, harness, model, "
                            "agent_role, structured_output) "
                            "VALUES (?, 'noop', 'm', 'agent', ?)",
                            (cycle_id, output),
                        )
                    await conn.execute(
                        "INSERT INTO running_memory_history (id, cycle_number, content) "
                        "VALUES ('rmh-1', 1, 'gold squeeze mechanics learned')"
                    )
                    await conn.execute(
                        "INSERT INTO dreams (id, assessment, learnings_json) VALUES "
                        "('dream-1', 'Sized gold entries too big', "
                        '\'[{"insight": "Cap gold adds at 5%", "evidence": "AUDITONLY c3"}]\')'
                    )
                    # Failed dream — nothing indexable.
                    await conn.execute(
                        "INSERT INTO dreams (id, assessment, learnings_json, error) "
                        "VALUES ('dream-err', NULL, NULL, 'boom')"
                    )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT source, ref, session_id FROM history_search ORDER BY source, ref"
                )
                rows = [(r[0], r[1], r[2]) for r in await cursor.fetchall()]
                assert rows == [
                    ("cycle_report", "cyc-ok", "s1"),
                    ("note", "k1", "s1"),
                    ("review", "dream-1", "s1"),
                    ("running_memory", "rmh-1", "s1"),
                ]
                # Replaceable sources get identity→rowid mappings for seek-based
                # replaces; append-only note_history rows never do.
                cursor = await conn.execute(
                    "SELECT hsr.source, hsr.ref FROM history_search_ref hsr "
                    "JOIN history_search hs ON hs.rowid = hsr.fts_rowid "
                    "AND hs.source = hsr.source AND hs.ref = hsr.ref "
                    "ORDER BY hsr.source"
                )
                assert [(r[0], r[1]) for r in await cursor.fetchall()] == [
                    ("cycle_report", "cyc-ok"),
                    ("note", "k1"),
                    ("review", "dream-1"),
                    ("running_memory", "rmh-1"),
                ]
                # FTS works and evidence text never entered the index.
                cursor = await conn.execute(
                    "SELECT count(*) FROM history_search WHERE history_search MATCH '\"gold\"'"
                )
                assert (await cursor.fetchone())[0] == 4
                for absent in ("AUDITONLY", "machine"):
                    cursor = await conn.execute(
                        "SELECT count(*) FROM history_search WHERE history_search MATCH ?",
                        (f'"{absent}"',),
                    )
                    assert (await cursor.fetchone())[0] == 0


class TestMigration0072NotesReconstruction:
    """m0072 rebuilds notes_history from save_note/delete_note audit rows."""

    async def test_reconstructs_superseded_versions(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                pre = [m for m in get_migrations() if m.version <= 71]
                mod.get_migrations = lambda: pre  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    ts = "2026-08-01T00:00:00+00:00"
                    await conn.execute(
                        "INSERT INTO agent_runs "
                        "(id, agent_type, session_id, started_at, status, created_at) "
                        "VALUES ('cyc1', 'agent', 's1', ?, 'completed', ?)",
                        (ts, ts),
                    )

                    def call(
                        tid: str,
                        t: str,
                        tool: str,
                        args: str,
                        *,
                        result: str | None = None,
                        error: str | None = None,
                        run_id: str = "cyc1",
                        cycle_id: str | None = "cyc1",
                    ) -> tuple[object, ...]:
                        return (tid, cycle_id, t, tool, args, 1, error, result, "agent", run_id, "")

                    calls = [
                        # k1: v1 -> v2 -> no-op v2 re-save. Expect one archive row (v1).
                        call(
                            "t1",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "k1", "content": "v1 thesis"}',
                        ),
                        call(
                            "t2",
                            "2026-08-01T02:00:00+00:00",
                            "save_note",
                            '{"key": "k1", "content": "v2 thesis"}',
                        ),
                        call(
                            "t3",
                            "2026-08-01T03:00:00+00:00",
                            "save_note",
                            '{"key": "k1", "content": "v2 thesis"}',
                        ),
                        # k2: saved then deleted. Expect one archive row, reason delete.
                        # Session resolved via the cycle_id fallback (empty run_id).
                        call(
                            "t4",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "k2", "content": "deleted thesis"}',
                            run_id="",
                        ),
                        call(
                            "t5",
                            "2026-08-01T02:00:00+00:00",
                            "delete_note",
                            '{"key": "k2"}',
                            result='{"status": "deleted", "key": "k2"}',
                        ),
                        # Errored save: invisible to reconstruction.
                        call(
                            "t6",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "k3", "content": "err"}',
                            error="boom",
                        ),
                        # Orphan: no run/cycle attribution.
                        call(
                            "t7",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "k4", "content": "orphan"}',
                            run_id="",
                            cycle_id=None,
                        ),
                        # not_found delete supersedes nothing.
                        call(
                            "t8",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "k5", "content": "kept"}',
                        ),
                        call(
                            "t9",
                            "2026-08-01T02:00:00+00:00",
                            "delete_note",
                            '{"key": "k5"}',
                            result='{"status": "not_found", "key": "k5"}',
                        ),
                        # Scripted state churn stays out.
                        call(
                            "t10",
                            "2026-08-01T01:00:00+00:00",
                            "save_note",
                            '{"key": "__script:s", "content": "a"}',
                        ),
                        call(
                            "t11",
                            "2026-08-01T02:00:00+00:00",
                            "save_note",
                            '{"key": "__script:s", "content": "b"}',
                        ),
                    ]
                    for c in calls:
                        await conn.execute(
                            "INSERT INTO tool_calls (id, cycle_id, "
                            "timestamp, tool_name, args_json, "
                            "duration_ms, error, result_text, role, run_id, subagent_name) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            c,
                        )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT session_id, key, content, updated_at, superseded_at, reason "
                    "FROM notes_history ORDER BY key"
                )
                rows = [tuple(r) for r in await cursor.fetchall()]
                assert rows == [
                    (
                        "s1",
                        "k1",
                        "v1 thesis",
                        "2026-08-01T01:00:00+00:00",
                        "2026-08-01T02:00:00+00:00",
                        "overwrite",
                    ),
                    (
                        "s1",
                        "k2",
                        "deleted thesis",
                        "2026-08-01T01:00:00+00:00",
                        "2026-08-01T02:00:00+00:00",
                        "delete",
                    ),
                ]
                # Mirrored into the search index as note_history.
                cursor = await conn.execute(
                    "SELECT ref FROM history_search WHERE source = 'note_history' ORDER BY ref"
                )
                assert [r[0] for r in await cursor.fetchall()] == ["k1", "k2"]


class TestMigration0076RefusedBackfill:
    """m0076 marks designed refusals by prose prefix AND duration_ms = 0.

    The prefix is the discriminator; duration_ms = 0 alone must never match —
    risk rejections also write duration_ms = 0 with a populated error.
    """

    async def test_backfills_refusal_prose_only(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre_backfill = [m for m in all_migrations if m.version <= 75]

                mod.get_migrations = lambda: pre_backfill  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    rows = [
                        (
                            "tc_budget",
                            0,
                            (
                                "Research capacity for this run is spent — further gathering, "
                                "including web search, won't change the outcome."
                            ),
                        ),
                        (
                            "tc_delegate",
                            0,
                            (
                                "Your share of this run's research capacity is spent. Report "
                                "what you have."
                            ),
                        ),
                        ("tc_deadline", 0, "Your review time budget is nearly spent."),
                        # Risk rejection: duration 0 but different prose — must stay an error.
                        ("tc_risk", 0, "Risk check failed: Cannot sell 3.0 MSFT"),
                        # Real tool failure with runtime — must stay an error.
                        ("tc_error", 1200, "Failed to fetch webpage: HTTP 403"),
                        # Old refusal prose from before the last rewrite — accepted miss.
                        ("tc_old_prose", 0, "Tool budget exhausted for this run."),
                        ("tc_ok", 150, None),
                    ]
                    for call_id, duration, error in rows:
                        await conn.execute(
                            "INSERT INTO tool_calls "
                            "(id, timestamp, tool_name, args_json, duration_ms, error, "
                            "role, run_id, subagent_name) "
                            "VALUES (?, '2026-08-10T12:00:00+00:00', 'get_stock_bars', "
                            "'{}', ?, ?, 'agent', '', '')",
                            (call_id, duration, error),
                        )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT id FROM tool_calls WHERE refused = 1 ORDER BY id"
                )
                refused = [r[0] for r in await cursor.fetchall()]
                assert refused == ["tc_budget", "tc_deadline", "tc_delegate"]


class TestMigration0079BenignBackfill:
    async def test_backfills_benign_flat_position_lookups_only(self) -> None:
        """m0079 marks historical 'No position in X' rows benign for the getter
        tools only — close_position writes the same prose and that IS a real
        error (closing a position that doesn't exist)."""
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                pre_backfill = [m for m in all_migrations if m.version <= 78]

                mod.get_migrations = lambda: pre_backfill  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    rows = [
                        ("tc_flat_stock", "get_stock_position", "No position in PYPL"),
                        ("tc_flat_pred", "get_prediction_position", "No position in KXBTC"),
                        # Same prose from the close path — must stay a real error.
                        ("tc_close_flat", "close_position", "No position in PYPL"),
                        # Getter with a genuine failure — must stay a real error.
                        ("tc_real", "get_stock_position", "Failed to reach broker"),
                        ("tc_ok", "get_stock_position", None),
                    ]
                    for call_id, tool, error in rows:
                        await conn.execute(
                            "INSERT INTO tool_calls "
                            "(id, timestamp, tool_name, args_json, duration_ms, error, "
                            "role, run_id, subagent_name) "
                            "VALUES (?, '2026-09-01T12:00:00+00:00', ?, '{}', 50, ?, "
                            "'agent', '', '')",
                            (call_id, tool, error),
                        )
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT id FROM tool_calls WHERE benign = 1 ORDER BY id"
                )
                benign = [r[0] for r in await cursor.fetchall()]
                assert benign == ["tc_flat_pred", "tc_flat_stock"]


class TestMigration0083DelegateLimitBackfill:
    async def test_backfills_the_075_delegate_ceiling_where_a_limit_was_set(self) -> None:
        """Every budgeted row before m0083 ran at the 0.75 share; rows with no
        limit stay NULL, and dreams_full exposes the new columns."""
        import printer.tracking.migrate as mod

        with TemporaryDirectory() as tmp:
            conn = await _connect(tmp)
            try:
                pre = [m for m in get_migrations() if m.version <= 82]
                mod.get_migrations = lambda: pre  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    for run_id, agent_type, call_limit, char_limit in [
                        ("cycle", "agent", 400, None),
                        ("dream", "dreamer", None, 1_000_000),
                        ("light", "light_dreamer", None, None),
                    ]:
                        await conn.execute(
                            "INSERT INTO agent_runs (id, agent_type, status, started_at, "
                            "created_at, budget_call_limit, budget_char_limit) "
                            "VALUES (?, ?, 'completed', '2026-09-20T00:00:00', "
                            "'2026-09-20T00:00:00', ?, ?)",
                            (run_id, agent_type, call_limit, char_limit),
                        )
                    await conn.execute("INSERT INTO dreams (id) VALUES ('dream')")
                    await conn.commit()
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT id, budget_delegate_call_limit, budget_delegate_char_limit "
                    "FROM agent_runs ORDER BY id"
                )
                assert [tuple(row) for row in await cursor.fetchall()] == [
                    ("cycle", 300, None),
                    ("dream", None, 750_000),
                    ("light", None, None),
                ]
                cursor = await conn.execute("SELECT budget_delegate_char_limit FROM dreams_full")
                assert [row[0] for row in await cursor.fetchall()] == [750_000]
            finally:
                await conn.close()


class TestMigration0086OrdersFilledAt:
    """m0086 adds orders.filled_at and backfills it from the fill journal."""

    async def test_backfills_latest_fill_and_leaves_unfilled_null(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 85]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    for oid in ("o-filled", "o-open"):
                        await conn.execute(
                            "INSERT INTO orders (order_id, client_order_id, session_id, "
                            "strategy_name, symbol, side, qty, status, created_at, updated_at) "
                            "VALUES (?, ?, 's1', 'st', 'AAPL', 'buy', '2', 'filled', "
                            "'2026-01-05T14:00:00+00:00', '2026-01-05T14:00:00+00:00')",
                            (oid, f"cli-{oid}"),
                        )
                    for fid, ts in (
                        ("f1", "2026-01-05T14:01:00+00:00"),
                        ("f2", "2026-01-05T14:03:00+00:00"),
                    ):
                        await conn.execute(
                            "INSERT INTO fill_events (id, session_id, order_id, symbol, side, "
                            "fill_qty, fill_price, total_filled_qty, total_qty, order_type, "
                            "limit_price, timestamp) VALUES (?, 's1', 'o-filled', 'AAPL', 'buy', "
                            "'1', '100', '1', '2', 'limit', '100', ?)",
                            (fid, ts),
                        )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute(
                    "SELECT order_id, filled_at FROM orders ORDER BY order_id"
                )
                assert [tuple(r) for r in await cursor.fetchall()] == [
                    ("o-filled", "2026-01-05T14:03:00+00:00"),
                    ("o-open", None),
                ]


class TestMigration0088OrdersTerminalAt:
    """m0088 adds orders.terminal_at, backfilled from the best timestamp history holds."""

    async def test_backfill_by_status(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 87]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    for oid, status, filled_at in (
                        ("o-filled", "filled", "2026-01-05T14:03:00+00:00"),
                        ("o-canceled", "canceled", "2026-01-05T14:02:00+00:00"),
                        ("o-open", "accepted", None),
                    ):
                        await conn.execute(
                            "INSERT INTO orders (order_id, client_order_id, session_id, "
                            "strategy_name, symbol, side, qty, status, created_at, updated_at, "
                            "filled_at) VALUES (?, ?, 's1', 'st', 'AAPL', 'buy', '2', ?, "
                            "'2026-01-05T14:00:00+00:00', '2026-01-06T09:00:00+00:00', ?)",
                            (oid, f"cli-{oid}", status, filled_at),
                        )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute(
                    "SELECT order_id, terminal_at FROM orders ORDER BY order_id"
                )
                assert [tuple(r) for r in await cursor.fetchall()] == [
                    # A partly filled order canceled later ends at its last write.
                    ("o-canceled", "2026-01-06T09:00:00+00:00"),
                    ("o-filled", "2026-01-05T14:03:00+00:00"),
                    ("o-open", None),
                ]


class TestMigration0090AgentRunsModel:
    """m0090 records each run's harness, model and effort, backfilling main-agent runs."""

    async def test_backfills_main_agent_runs_from_their_cycles(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 89]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    for run_id, agent_type in (
                        ("c-new", "agent"),
                        ("c-old", "agent"),
                        ("c-bad", "agent"),
                        ("ld", "light_dreamer"),
                    ):
                        await conn.execute(
                            "INSERT INTO agent_runs (id, agent_type, "
                            "status, started_at, created_at) "
                            "VALUES (?, ?, 'completed', '2026-09-20T00:00:00', "
                            "'2026-09-20T00:00:00')",
                            (run_id, agent_type),
                        )
                    for cycle_id, snapshot in (
                        ("c-new", '{"effort": "xhigh"}'),
                        ("c-old", "{}"),
                        ("c-bad", "not json"),
                    ):
                        await conn.execute(
                            "INSERT INTO cycles (id, harness, model, agent_role, config_snapshot) "
                            "VALUES (?, 'claude_agent_sdk', 'claude-opus-5-5', 'agent', ?)",
                            (cycle_id, snapshot),
                        )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute(
                    "SELECT id, harness, model, effort FROM agent_runs ORDER BY id"
                )
                assert [tuple(r) for r in await cursor.fetchall()] == [
                    ("c-bad", "claude_agent_sdk", "claude-opus-5-5", None),
                    ("c-new", "claude_agent_sdk", "claude-opus-5-5", "xhigh"),
                    ("c-old", "claude_agent_sdk", "claude-opus-5-5", None),
                    ("ld", None, None, None),
                ]


class TestMigrationCredentialRefusal:
    """credential_state gains the open refusal; existing cap streaks carry over as
    not refused (a past refusal can't be inferred from the streak)."""

    async def test_applies_on_the_previous_head_with_nulls(self) -> None:
        refusal = next(
            m
            for m in get_migrations()
            if m.description == "credential_state.refused_since and refusal_error"
        )
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [  # type: ignore[assignment]
                    m for m in all_migrations if m.version < refusal.version
                ]
                try:
                    await apply_migrations(conn)
                    await conn.execute(
                        "INSERT INTO credential_state "
                        "(fingerprint, label, consecutive_caps, updated_at) "
                        "VALUES ('0123456789abcdef', 'a', 175, '2026-11-02T23:51:00+00:00')"
                    )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute(
                    "SELECT consecutive_caps, refused_since, refusal_error FROM credential_state"
                )
                assert [tuple(r) for r in await cursor.fetchall()] == [(175, None, None)]


class TestReadOnlyOpen:
    async def test_a_current_database_reads_and_refuses_writes(self, tmp_path: Path) -> None:
        db = tmp_path / "current.db"
        async with await TrackingStore.create(db_path=db) as store:
            await store.create_session("s1", "example-stock-trader", "claude_agent_sdk", "m")

        async with await TrackingStore.open_read_only(db) as store:
            assert await store.get_session("s1") is not None
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                await store.save_note("s1", "PLAN", "Hold.")

    async def test_a_database_behind_the_schema_is_refused_untouched(self, tmp_path: Path) -> None:
        db = tmp_path / "behind.db"
        async with aiosqlite.connect(db) as conn:
            await conn.execute(f"PRAGMA user_version = {latest_version() - 1}")

        with pytest.raises(SchemaVersionError) as refused:
            await TrackingStore.open_read_only(db)

        assert (refused.value.found, refused.value.expected) == (
            latest_version() - 1,
            latest_version(),
        )
        async with aiosqlite.connect(db) as conn:
            assert await user_version(conn) == latest_version() - 1


class TestMigration0091OrderAndFeeJournals:
    """m0091 adds the order-version and fee journals as DDL only: existing
    rows are untouched, and fills written the pre-m0091 way journal NULL fees."""

    _FILL_INSERT = (
        "INSERT INTO fill_events (id, session_id, order_id, symbol, side, fill_qty, fill_price, "
        "total_filled_qty, total_qty, order_type, limit_price, timestamp) "
        "VALUES (?, 's1', 'o1', 'AAPL', 'buy', '1', '100', '1', '2', 'limit', '100', ?)"
    )

    async def test_existing_rows_untouched_and_old_writes_journal_nothing(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 90]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    await conn.execute(
                        "INSERT INTO orders (order_id, client_order_id, session_id, "
                        "strategy_name, symbol, side, qty, status, created_at, updated_at, "
                        "total_fees) VALUES ('o1', 'c1', 's1', 'st', 'AAPL', 'buy', '2', "
                        "'filled', '2026-09-01T14:00:00+00:00', '2026-09-01T14:02:00+00:00', "
                        "'0.02')"
                    )
                    await conn.execute(self._FILL_INSERT, ("f1", "2026-09-01T14:01:00+00:00"))
                    await conn.commit()
                    cursor = await conn.execute("SELECT * FROM orders")
                    columns = ", ".join(d[0] for d in cursor.description)
                    before = [tuple(r) for r in await cursor.fetchall()]
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                # An image from before the journals, writing on the migrated file.
                await conn.execute(self._FILL_INSERT, ("f2", "2026-09-01T14:02:00+00:00"))
                await conn.commit()

                # Later migrations may add columns; the row's own stay untouched.
                cursor = await conn.execute(f"SELECT {columns} FROM orders")
                assert [tuple(r) for r in await cursor.fetchall()] == before
                cursor = await conn.execute("SELECT id, fee, fee_in_base FROM fill_events")
                assert sorted(tuple(r) for r in await cursor.fetchall()) == [
                    ("f1", None, None),
                    ("f2", None, None),
                ]
                for table in ("order_versions", "fee_corrections"):
                    cursor = await conn.execute(f"SELECT COUNT(*) FROM {table}")
                    assert (await cursor.fetchone()) == (0,)


class TestMigration0096OvernightBenchmarkPrices:
    """m0096 drops stock benchmark prices from the overnight feed's hours, in ET on both
    sides of the 2026-11-01 clock change, and nothing else."""

    @pytest.mark.parametrize(
        ("symbol", "timestamp", "dropped"),
        [
            # Daylight time: the feed ran 00:00-07:59Z.
            ("QQQ", "2026-10-30T23:59:59.000000+00:00", False),
            ("QQQ", "2026-10-31T00:00:00.000000+00:00", True),
            ("SPY", "2026-10-31T07:59:59.000000+00:00", True),
            ("SPY", "2026-10-31T08:00:00.000000+00:00", False),
            ("SPY", "2026-10-31T08:30:00.000000+00:00", False),
            # The night of the change: 1:59am EDT, then 1:00am EST, then 4:00am EST.
            ("QQQ", "2026-11-01T05:59:59.000000+00:00", True),
            ("QQQ", "2026-11-01T06:00:00.000000+00:00", True),
            ("QQQ", "2026-11-01T08:59:59.000000+00:00", True),
            ("QQQ", "2026-11-01T09:00:00.000000+00:00", False),
            # Standard time: the feed ran 01:00-08:59Z.
            ("SPY", "2026-11-03T00:30:00.000000+00:00", False),
            ("SPY", "2026-11-03T00:59:59.000000+00:00", False),
            ("SPY", "2026-11-03T01:00:00.000000+00:00", True),
            ("QQQ", "2026-11-03T08:59:59.000000+00:00", True),
            ("QQQ", "2026-11-03T09:00:00.000000+00:00", False),
            # Crypto trades around the clock.
            ("BTC/USD", "2026-10-31T02:00:00.000000+00:00", False),
            ("BTC/USD", "2026-11-03T02:00:00.000000+00:00", False),
        ],
    )
    async def test_drops_only_stock_prices_in_overnight_hours(
        self, symbol: str, timestamp: str, dropped: bool
    ) -> None:
        with TemporaryDirectory() as tmp:
            conn = await _connect(tmp)
            try:
                await apply_migrations(conn)
                await conn.execute(
                    "INSERT INTO portfolio_snapshots (id, session_id, timestamp, equity, "
                    "buying_power, total_pnl, benchmark_symbol, benchmark_price) "
                    "VALUES ('p', 's', ?, '1000', '500', '7', ?, '726.00')",
                    (timestamp, symbol),
                )
                m = next(m for m in get_migrations() if m.version == 96)
                await conn.executescript(m.sql)
                async with conn.execute(
                    "SELECT equity, buying_power, total_pnl, benchmark_symbol, benchmark_price "
                    "FROM portfolio_snapshots"
                ) as cur:
                    row = await cur.fetchone()
                price = None if dropped else "726.00"
                assert row == ("1000", "500", "7", symbol, price)
            finally:
                await conn.close()


class TestMigration0098FeedbackOutcome:
    """m0098 adds the operator outcome to agent_feedback and closes the untriaged old rows."""

    async def _migrate(self, conn: aiosqlite.Connection, rows: dict[str, str]) -> None:
        import printer.tracking.migrate as mod

        all_migrations = list(get_migrations())
        mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 97]  # type: ignore[assignment]
        try:
            await apply_migrations(conn)
            await conn.executemany(
                "INSERT INTO agent_feedback (id, session_id, strategy_name, category, message, "
                "created_at) VALUES (?, 's1', 'st', 'issue', 'm', ?)",
                list(rows.items()),
            )
            await conn.commit()
            mod.get_migrations = get_migrations  # type: ignore[assignment]
            await apply_migrations(conn)
        finally:
            mod.get_migrations = get_migrations  # type: ignore[assignment]

    async def test_closes_old_rows_and_leaves_the_rest_open(self) -> None:
        from printer.support.utils import ensure_utc

        rows = {
            "old000000001": "2026-08-01T00:00:00+00:00",
            "new000000001": "2026-09-20T00:00:00+00:00",
        }
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await self._migrate(conn, rows)
                cursor = await conn.execute(
                    "SELECT id, outcome, outcome_note, outcome_at FROM agent_feedback"
                )
                got = {r[0]: tuple(r[1:]) for r in await cursor.fetchall()}

        assert got["old000000001"][:2] == (
            "dismissed",
            "not triaged: filed before feedback outcomes existed",
        )
        assert got["new000000001"] == (None, None, None)
        # Stamped at migration time, in the store's own UTC ISO form.
        for outcome, _, at in got.values():
            assert (at is None) == (outcome is None)
            assert at is None or ensure_utc(at).microsecond % 1000 == 0


class TestMigration0099IncomeJournal:
    """m0099 adds the dividend income journal as DDL only: existing rows are
    untouched, nothing is backfilled, and each payment and credit is unique."""

    async def test_existing_rows_untouched_and_journal_keys_unique(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 98]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    await conn.execute(
                        "INSERT INTO session_positions (session_id, symbol, qty, "
                        "avg_entry_price, realized_pnl, updated_at) "
                        "VALUES ('s1', 'ACME', '2', '300', '1.5', '2026-11-01T14:00:00+00:00')"
                    )
                    await conn.commit()
                    cursor = await conn.execute("SELECT * FROM session_positions")
                    before = [tuple(r) for r in await cursor.fetchall()]
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute("SELECT * FROM session_positions")
                assert [tuple(r) for r in await cursor.fetchall()] == before
                for table in ("income_activities", "income_credits"):
                    cursor = await conn.execute(f"SELECT COUNT(*) FROM {table}")
                    assert (await cursor.fetchone()) == (0,)

                header = (
                    "INSERT INTO income_activities (activity_id, activity_type, pay_date, "
                    "net_amount, status, description, processed_at) "
                    "VALUES ('a1', 'DIV', '2026-12-04', '1.25', 'unowned', 'd', 'now')"
                )
                await conn.execute(header)
                with pytest.raises(sqlite3.IntegrityError):
                    await conn.execute(header)
                credit = (
                    "INSERT INTO income_credits (id, activity_id, session_id, symbol, qty, "
                    "amount, credited_at) VALUES (?, 'a1', 's1', 'ACME', '2', '0.85', 'now')"
                )
                await conn.execute(credit, ("c1",))
                with pytest.raises(sqlite3.IntegrityError):
                    await conn.execute(credit, ("c2",))


class TestMigration0100OrphanedOpsToolCalls:
    """m0100 deletes the ops monitor's tool calls whose run is gone, and nothing else."""

    async def test_deletes_only_ops_calls_without_a_run(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                await apply_migrations(conn)
                await conn.execute(
                    "INSERT INTO agent_runs (id, agent_type, status, created_at) "
                    "VALUES ('live-ops', 'ops_monitor', 'completed', 'now'), "
                    "('hook-run', 'hook', 'completed', 'now')"
                )
                calls = [
                    ("orphan", "ops_monitor", "deleted-ops"),
                    ("orphan-2", "ops_monitor", "deleted-ops"),
                    ("live", "ops_monitor", "live-ops"),
                    ("hook", "hook", "hook-run"),
                    ("watcher", "watcher", "deleted-watcher-check"),
                    ("agent", "agent", ""),
                ]
                await conn.executemany(
                    "INSERT INTO tool_calls (id, timestamp, tool_name, duration_ms, role, run_id) "
                    "VALUES (?, 'now', 'query_database', 1, ?, ?)",
                    calls,
                )
                m = next(m for m in get_migrations() if m.version == 100)
                for _ in range(2):  # idempotent
                    await conn.executescript(m.sql)
                    async with conn.execute("SELECT id FROM tool_calls ORDER BY id") as cur:
                        assert [row[0] for row in await cur.fetchall()] == [
                            "agent",
                            "hook",
                            "live",
                            "watcher",
                        ]


class TestMigration0101RiskPrice:
    """m0101 adds orders.risk_price, mirrored in order_versions, as DDL only."""

    async def test_adds_risk_price_to_orders_and_versions_null_on_existing_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 100]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    await conn.execute(
                        "INSERT INTO orders (order_id, client_order_id, session_id, "
                        "strategy_name, symbol, side, qty, status, created_at, updated_at, "
                        "order_type) VALUES ('o1', 'c1', 's1', 'st', 'AAPL', 'buy', '2', "
                        "'accepted', '2026-12-01T14:00:00+00:00', "
                        "'2026-12-01T14:00:00+00:00', 'market')"
                    )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                for table in ("orders", "order_versions"):
                    cursor = await conn.execute(f"PRAGMA table_info({table})")
                    assert "risk_price" in {row[1] for row in await cursor.fetchall()}, table
                cursor = await conn.execute("SELECT order_id, risk_price FROM orders")
                assert [tuple(r) for r in await cursor.fetchall()] == [("o1", None)]


class TestMigration0102AgentRunsBilled:
    """m0102 adds agent_runs.billed as DDL only: earlier runs read as estimates."""

    async def test_adds_billed_null_on_existing_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                all_migrations = list(get_migrations())
                mod.get_migrations = lambda: [m for m in all_migrations if m.version <= 101]  # type: ignore[assignment]
                try:
                    await apply_migrations(conn)
                    await conn.execute(
                        "INSERT INTO agent_runs (id, agent_type, status, created_at, cost_usd) "
                        "VALUES ('r1', 'agent', 'completed', '2026-12-14T00:00:00+00:00', '1.5')"
                    )
                    await conn.commit()
                    mod.get_migrations = get_migrations  # type: ignore[assignment]
                    await apply_migrations(conn)
                finally:
                    mod.get_migrations = get_migrations  # type: ignore[assignment]

                cursor = await conn.execute("SELECT id, cost_usd, billed FROM agent_runs")
                assert [tuple(r) for r in await cursor.fetchall()] == [("r1", "1.5", None)]


class TestMigration0104InstanceTradingMode:
    """m0104 records the trading mode of the database's latest cycle that recorded one,
    and nothing without such a cycle, for the first boot to claim."""

    @pytest.mark.parametrize(
        ("cycles", "expected"),
        [
            pytest.param([], [], id="no cycles"),
            pytest.param(
                [
                    ("2026-03-01T14:00:00+00:00", '{"trading_mode": "live"}'),
                    ("2026-12-15T14:00:00+00:00", '{"trading_mode": "live"}'),
                ],
                ["live"],
                id="live only",
            ),
            pytest.param(
                [
                    ("2026-06-01T14:00:00+00:00", '{"trading_mode": "live"}'),
                    ("2026-09-01T14:00:00+00:00", '{"trading_mode": "paper"}'),
                    ("2026-03-01T14:00:00+00:00", '{"trading_mode": "live"}'),
                ],
                ["paper"],
                id="both modes: the latest start wins",
            ),
            pytest.param(
                [
                    ("2026-01-01T14:00:00+00:00", '{"trading_mode": "paper"}'),
                    ("2026-06-01T14:00:00+00:00", '{"trading_mode": "live"}'),
                    ("2026-09-01T14:00:00+00:00", "{}"),
                    ("2026-10-01T14:00:00+00:00", "not json"),
                ],
                ["live"],
                id="cycles without a readable mode are skipped",
            ),
        ],
    )
    async def test_backfills_the_latest_recorded_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
        cycles: list[tuple[str, str]],
        expected: list[str],
    ) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                head = get_migrations()[:103]
                monkeypatch.setattr("printer.tracking.migrate.get_migrations", lambda: head)
                await apply_migrations(conn)
                for n, (started_at, snapshot) in enumerate(cycles):
                    await conn.execute(
                        "INSERT INTO agent_runs (id, agent_type, status, started_at, created_at) "
                        "VALUES (?, 'agent', 'completed', ?, ?)",
                        (f"c{n}", started_at, started_at),
                    )
                    await conn.execute(
                        "INSERT INTO cycles (id, harness, model, agent_role, config_snapshot) "
                        "VALUES (?, 'claude_agent_sdk', 'claude-opus-5-5', 'agent', ?)",
                        (f"c{n}", snapshot),
                    )
                await conn.commit()
                monkeypatch.undo()
                await apply_migrations(conn)

                cursor = await conn.execute("SELECT trading_mode FROM instance_state")
                assert [r[0] for r in await cursor.fetchall()] == expected


class TestMigration0105SettlementSource:
    """m0105 adds settlements.source and settlements.note as DDL only."""

    async def test_adds_both_null_on_existing_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                head = get_migrations()[:104]
                monkeypatch.setattr("printer.tracking.migrate.get_migrations", lambda: head)
                await apply_migrations(conn)
                await conn.execute(
                    "INSERT INTO settlements (id, session_id, symbol, qty, avg_entry_price, "
                    "settlement_price, pnl, market_result, settled_at) VALUES ('s1', 'x', "
                    "'KX-1:yes', '10', '0.4', '1', '6', 'yes', '2026-12-01T14:00:00+00:00')"
                )
                await conn.commit()
                monkeypatch.undo()
                await apply_migrations(conn)

                cursor = await conn.execute("SELECT id, source, note FROM settlements")
                assert [tuple(r) for r in await cursor.fetchall()] == [("s1", None, None)]


class TestMigration0106SessionsFailingReason:
    """m0106 adds sessions.failing_reason as DDL only: earlier sessions read NULL."""

    async def test_adds_failing_reason_null_on_existing_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with TemporaryDirectory() as tmp:
            async with _connect(tmp) as conn:
                import printer.tracking.migrate as mod

                earlier = [m for m in get_migrations() if m.version <= 105]
                monkeypatch.setattr(mod, "get_migrations", lambda: earlier)
                await apply_migrations(conn)
                await conn.execute(
                    "INSERT INTO sessions (id, strategy_name, harness, model, started_at, "
                    "status, failing_since) VALUES ('s1', 'example', 'noop', '', "
                    "'2026-12-18T00:00:00+00:00', 'running', '2026-12-18T01:00:00+00:00')"
                )
                await conn.commit()
                monkeypatch.undo()
                await apply_migrations(conn)

                cursor = await conn.execute(
                    "SELECT id, failing_since, failing_reason FROM sessions"
                )
                assert [tuple(r) for r in await cursor.fetchall()] == [
                    ("s1", "2026-12-18T01:00:00+00:00", None)
                ]


class TestMigration0107CoinFeeCorrections:
    """m0107 adds fee_corrections' coin columns as DDL only: a correction from
    before reads with them NULL and moves no coin. It also indexes both journals
    by order."""

    async def test_an_earlier_correction_reads_as_a_dollar_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = tmp_path / "earlier.db"
        async with aiosqlite.connect(db) as conn:
            import printer.tracking.migrate as mod

            earlier = [m for m in get_migrations() if m.version <= 106]
            monkeypatch.setattr(mod, "get_migrations", lambda: earlier)
            await apply_migrations(conn)
            await conn.execute(
                "INSERT INTO fee_corrections (id, session_id, order_id, symbol, fees_before, "
                "fees_after, corrected_at) VALUES ('c1', 's1', 'o1', 'BTC/USD', '2.50', "
                "'1.50', '2026-12-01T14:00:00+00:00')"
            )
            await conn.commit()
            monkeypatch.undo()

        async with await TrackingStore.create(db_path=db) as store:
            [correction] = await store.get_fee_corrections_for_replay("s1")
            cursor = await store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' "
                "AND tbl_name IN ('fill_events', 'fee_corrections')"
            )
            indexes = {row[0] for row in await cursor.fetchall()}

        assert correction == FeeCorrection.model_validate(
            {
                "id": "c1",
                "session_id": "s1",
                "order_id": "o1",
                "symbol": "BTC/USD",
                "fees_before": "2.50",
                "fees_after": "1.50",
                "corrected_at": "2026-12-01T14:00:00+00:00",
            }
        )
        assert correction.coin_delta == ZERO
        assert {"idx_fill_events_session_order", "idx_fee_corrections_session_order"} <= indexes


class TestMigration0109YesProbability:
    """m0109 adds the recorded probability and its source to both order tables, and an
    empty prediction_markets, as DDL only."""

    async def test_an_earlier_order_reads_with_none_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db = tmp_path / "earlier.db"
        async with aiosqlite.connect(db) as conn:
            import printer.tracking.migrate as mod

            earlier = [m for m in get_migrations() if m.version <= 108]
            monkeypatch.setattr(mod, "get_migrations", lambda: earlier)
            await apply_migrations(conn)
            await conn.execute(
                "INSERT INTO orders (order_id, client_order_id, session_id, strategy_name, "
                "symbol, side, qty, status, created_at, updated_at, order_type, limit_price) "
                "VALUES ('o1', 'c1', 's1', 'st', 'KXEXAMPLE-26-A:yes', 'buy', '2', 'resting', "
                "'2026-12-01T14:00:00+00:00', '2026-12-01T14:00:00+00:00', 'limit', '0.40')"
            )
            await conn.commit()
            monkeypatch.undo()

        async with await TrackingStore.create(db_path=db) as store:
            [order] = await store.get_session_orders("s1")
            assert (order.yes_probability, order.yes_probability_source) == (None, None)
            assert not await store.has_forecasts("s1")
            assert await store._count("SELECT COUNT(*) FROM prediction_markets") == 0
