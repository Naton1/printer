"""Async SQLite storage for cycles, orders, tool call audits, and live output.

This module composes domain-specific mixins into a single ``TrackingStore``
class.  All public API remains on ``TrackingStore`` — consumers import it
from here exactly as before.
"""

import functools
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite

from printer.tracking._base import DEFAULT_DB_PATH, TrackingStoreBase
from printer.tracking._credentials import CredentialsMixin
from printer.tracking._cycles import CyclesMixin
from printer.tracking._dreams import DreamsMixin
from printer.tracking._events import EventsMixin
from printer.tracking._feedback import FeedbackMixin
from printer.tracking._forecasts import ForecastsMixin
from printer.tracking._helpers import MAX_SNAPSHOTS_PER_SESSION as MAX_SNAPSHOTS_PER_SESSION
from printer.tracking._instance import InstanceMixin
from printer.tracking._messages import MessagesMixin
from printer.tracking._notes import NotesMixin
from printer.tracking._ops import OpsMixin
from printer.tracking._orders import OrdersMixin, OrderVersionsMixin
from printer.tracking._positions import PositionsMixin
from printer.tracking._runs import RunsMixin
from printer.tracking._search import SearchMixin
from printer.tracking._sessions import SessionsMixin
from printer.tracking._sim_exchange import SimExchangeMixin
from printer.tracking._snapshots import SnapshotsMixin
from printer.tracking._tool_calls import ToolCallsMixin
from printer.tracking._watchers import WatchersMixin

if TYPE_CHECKING:
    from printer.core.virtual_book import VirtualBook


class TrackingStore(
    SessionsMixin,
    CyclesMixin,
    OrdersMixin,
    ToolCallsMixin,
    EventsMixin,
    SnapshotsMixin,
    NotesMixin,
    MessagesMixin,
    FeedbackMixin,
    WatchersMixin,
    DreamsMixin,
    PositionsMixin,
    OpsMixin,
    CredentialsMixin,
    InstanceMixin,
    SimExchangeMixin,
    ForecastsMixin,
    # Already bases of other mixins (Runs under Sessions/Cycles/Ops/Watchers/
    # Dreams, Search under Notes/Cycles/Dreams/Sessions, OrderVersions under
    # Orders/Positions) — named here so the composition is visible rather than
    # implied by the diamond.
    RunsMixin,
    SearchMixin,
    OrderVersionsMixin,
    TrackingStoreBase,
):
    """Async SQLite-backed storage for cycle tracking.

    Composed from domain-specific mixins. Each mixin handles one area
    (sessions, cycles, orders, etc.) while sharing the connection and
    transaction infrastructure from ``TrackingStoreBase``.
    """

    @functools.cached_property
    def virtual_book(self) -> VirtualBook:
        """Single shared VirtualBook instance for this store.

        The lazy import is load-bearing: virtual_book imports this module at
        runtime, so a module-level import here would be a genuine cycle.
        """
        from printer.core.virtual_book import VirtualBook

        return VirtualBook(self)

    @classmethod
    async def create(cls, db_path: Path = DEFAULT_DB_PATH, *, build_sha: str = "") -> TrackingStore:
        """Create and initialize a TrackingStore with async SQLite."""
        from printer.tracking.migrate import apply_migrations

        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(db_path), timeout=5.0, isolation_level=None)
        # Its thread isn't a daemon: left open, it keeps a process that failed here alive.
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA wal_autocheckpoint=1000")
            # The DB is orders of magnitude larger than SQLite's 2MB default cache;
            # both caps are fixed regardless of DB growth.
            await conn.execute("PRAGMA cache_size=-65536")  # 64MB page cache
            await conn.execute("PRAGMA mmap_size=268435456")  # 256MB, file-backed
            await apply_migrations(conn)
            await conn.execute("PRAGMA foreign_keys = ON")
            store = cls(conn, build_sha=build_sha)
            await store._bind_order_archive()
        except BaseException:
            await conn.close()
            raise
        return store

    @classmethod
    async def open_read_only(cls, db_path: Path) -> TrackingStore:
        """Open an existing database for reading only: nothing is migrated or
        written, and a write fails.

        Raises SchemaVersionError unless the file is at the latest schema
        version, which every read here assumes.
        """
        from printer.tracking.migrate import SchemaVersionError, latest_version, user_version

        conn = await aiosqlite.connect(
            f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0, isolation_level=None
        )
        conn.row_factory = aiosqlite.Row
        found, expected = await user_version(conn), latest_version()
        if found != expected:
            await conn.close()
            raise SchemaVersionError(found, expected)
        return cls(conn)

    async def __aenter__(self) -> TrackingStore:
        return self
