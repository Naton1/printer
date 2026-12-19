"""Lightweight async database migration runner using PRAGMA user_version."""

import contextlib

import aiosqlite
import structlog

from printer.tracking.migrations import get_migrations

logger = structlog.get_logger()


class MigrationError(Exception):
    """Raised when a migration fails."""

    def __init__(self, version: int, description: str, cause: Exception) -> None:
        self.version = version
        self.description = description
        super().__init__(f"Migration {version:04d} ({description}) failed: {cause}")


class SchemaVersionError(Exception):
    """A database opened as it is isn't at the schema this code reads."""

    def __init__(self, found: int, expected: int) -> None:
        self.found = found
        self.expected = expected
        super().__init__(f"Database is at schema version {found}; this code reads {expected}")


async def user_version(conn: aiosqlite.Connection) -> int:
    """Read the current PRAGMA user_version."""
    async with conn.execute("PRAGMA user_version") as cursor:
        row = await cursor.fetchone()
        return int(row[0]) if row else 0


def latest_version() -> int:
    """The schema version the migrations bring a database to."""
    return get_migrations()[-1].version


async def apply_migrations(conn: aiosqlite.Connection) -> int:
    """Apply all pending migrations to the database.

    Returns the number of migrations applied. Raises MigrationError on failure,
    leaving the database at the last successfully applied version.
    """
    log = logger.bind(component="migrator")
    current_version = await user_version(conn)
    migrations = get_migrations()

    # Validate contiguous sequence starting at 1
    for i, m in enumerate(migrations):
        expected = i + 1
        if m.version != expected:
            msg = f"Migration sequence gap: expected version {expected}, got {m.version}"
            raise ValueError(msg)

    pending = [m for m in migrations if m.version > current_version]

    if not pending:
        log.debug("no_pending_migrations", current_version=current_version)
        return 0

    applied = 0
    for m in pending:
        log.debug("applying_migration", version=m.version, description=m.description)
        try:
            # Wrap each migration in an explicit transaction so a mid-script
            # failure rolls back instead of leaving a partially-applied schema
            # with an unbumped user_version. SQLite DDL is transactional, and
            # executescript COMMITs any pending transaction before running the
            # BEGIN/COMMIT we supply. None of our migrations use VACUUM or
            # journal_mode changes (the only statements that can't run in a tx).
            full_sql = f"BEGIN;\n{m.sql}\nPRAGMA user_version = {m.version};\nCOMMIT;"
            await conn.executescript(full_sql)
            applied += 1
        except Exception as exc:
            # best-effort: there may be no active transaction if BEGIN itself failed
            with contextlib.suppress(Exception):
                await conn.execute("ROLLBACK")
            raise MigrationError(m.version, m.description, exc) from exc

    final_version = await user_version(conn)
    log.info(
        "migrations_complete",
        applied=applied,
        from_version=current_version,
        version=final_version,
    )
    return applied
