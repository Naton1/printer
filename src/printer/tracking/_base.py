"""Base class for TrackingStore — connection management and transactions."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

import aiosqlite
import structlog

from printer.support.paths import DB_PATH

logger = structlog.get_logger()

DEFAULT_DB_PATH = DB_PATH

# Bounds close(); well inside the container's stop grace period.
_DETACHED_DRAIN_SECONDS = 2.0


class TrackingStoreBase:
    """Async SQLite-backed storage — base with connection and transaction management.

    Subclass mixins access ``_conn``, ``_log``, and ``_transaction()`` via
    normal attribute lookup.  Because the final ``TrackingStore`` inherits from
    this base *and* all mixins, the attributes are always available at runtime.
    Mypy sees the types declared here when it resolves the MRO.

    All writes funnel through ``_transaction()`` (directly, or via the
    ``_write``/``_writemany`` one-statement wrappers).  It is the single write
    path: one shared connection means writes must be serialized, and ``BEGIN
    IMMEDIATE`` makes a write started by one task unable to interleave into a
    transaction another task already has open.  Reads go straight to ``_conn``.
    """

    _conn: aiosqlite.Connection
    _log: structlog.stdlib.BoundLogger
    _write_lock: asyncio.Lock

    def __init__(self, conn: aiosqlite.Connection, *, build_sha: str = "") -> None:
        self._conn = conn
        # Stamped on every agent run so it can be tied back to the code that ran it.
        self._build_sha = build_sha or None
        self._log = logger.bind(component="tracking_store")
        self._write_lock = asyncio.Lock()
        # The task that currently holds an open transaction (see _transaction).
        self._tx_owner: asyncio.Task[object] | None = None
        self._detached_writes: set[asyncio.Task[aiosqlite.Cursor]] = set()

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[None]:
        """Serialized, nesting-aware write transaction — the single write path.

        The outermost entry acquires ``_write_lock`` and issues ``BEGIN
        IMMEDIATE``; a nested entry from the same task (a write helper invoked
        inside an already-open transaction) just joins it.  ``COMMIT`` (or
        ``ROLLBACK`` on error) runs only when the outermost block exits, so
        everything written inside is atomic and a write from another task can't
        interleave (it blocks on the lock until release).

        Reentrancy is keyed on the owning task's identity, so writes inside a
        transaction must run sequentially in that same task. Do not spawn
        concurrent writes from within an open transaction (``asyncio.gather`` /
        ``create_task`` of a ``_write``): the child task isn't the owner and
        would block on ``_write_lock`` — already held by the suspended parent —
        forever.
        """
        task = asyncio.current_task()
        if task is not None and self._tx_owner is task:
            # Already inside this task's transaction — join it.
            yield
            return

        async with self._write_lock:
            self._tx_owner = task
            # BEGIN is inside the try so the except covers a cancel that lands on
            # it: aiosqlite runs the queued BEGIN even when its await was
            # cancelled, so the tx can open with no COMMIT/ROLLBACK. The except's
            # ROLLBACK, enqueued right after it (FIFO), closes it — otherwise the
            # leaked-open tx breaks every future BEGIN until restart.
            try:
                await self._conn.execute("BEGIN IMMEDIATE")
                yield
                await self._conn.execute("COMMIT")
            except BaseException:
                # suppress() so a ROLLBACK failure can't mask the original error.
                with contextlib.suppress(Exception):
                    await self._conn.execute("ROLLBACK")
                raise
            finally:
                self._tx_owner = None

    async def _write(self, sql: str, params: tuple[object, ...] = ()) -> aiosqlite.Cursor:
        """Run a single-statement write inside a (possibly nested) transaction.

        Use for any standalone INSERT/UPDATE/DELETE; reads go straight to
        ``_conn``.  Safe to call from inside an open ``_transaction()`` — the
        statement joins that transaction rather than starting its own.
        """
        async with self._transaction():
            return await self._conn.execute(sql, params)

    async def _writemany(self, sql: str, seq: Iterable[tuple[object, ...]]) -> None:
        """Run a single-statement batch write, like :meth:`_write`."""
        async with self._transaction():
            await self._conn.executemany(sql, seq)

    async def _write_detached(self, sql: str, params: tuple[object, ...] = ()) -> None:
        """Run a :meth:`_write` that lands even if the caller is cancelled once
        it's called; ``close()`` waits for it. Inside the caller's own open
        transaction it joins that transaction instead."""
        if self._tx_owner is asyncio.current_task():
            # A detached write would deadlock on the lock this task holds.
            await self._write(sql, params)
            return
        task = asyncio.create_task(self._write(sql, params))
        self._detached_writes.add(task)
        task.add_done_callback(self._detached_writes.discard)
        await asyncio.shield(task)

    async def _count(self, sql: str, params: tuple[object, ...] = ()) -> int:
        """Execute a COUNT query and return the scalar result."""
        cursor = await self._conn.execute(sql, params)
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def _exists(self, sql: str, params: tuple[object, ...] = ()) -> bool:
        """Execute a query and return whether any row exists."""
        cursor = await self._conn.execute(sql, params)
        return await cursor.fetchone() is not None

    async def _row_by_id_prefix(self, table: str, id_prefix: str) -> aiosqlite.Row | None:
        """The *table* row whose ``id`` is *id_prefix*, else the one row whose
        ``id`` starts with it; None when no row or several match."""
        cursor = await self._conn.execute(f"SELECT * FROM {table} WHERE id = ?", (id_prefix,))
        row = await cursor.fetchone()
        if row is not None:
            return row
        # substr, not LIKE: the input must not act as a wildcard pattern.
        cursor = await self._conn.execute(
            f"SELECT * FROM {table} WHERE substr(id, 1, ?) = ? LIMIT 2",
            (len(id_prefix), id_prefix),
        )
        rows = list(await cursor.fetchall())
        return rows[0] if len(rows) == 1 else None

    async def ping(self) -> bool:
        """Verify the database connection is alive."""
        await self._conn.execute("SELECT 1")
        return True

    async def close(self) -> None:
        if self._detached_writes:
            _, pending = await asyncio.wait(self._detached_writes, timeout=_DETACHED_DRAIN_SECONDS)
            for task in pending:
                task.cancel()
            if pending:
                self._log.warning("detached_writes_abandoned", count=len(pending))
        await self._conn.close()

    async def __aexit__(self, *args: object) -> None:
        await self.close()
