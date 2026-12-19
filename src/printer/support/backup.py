"""SQLite backup primitives.

Online backup via the stdlib ``sqlite3.Connection.backup()`` API — safe with
concurrent writers. Backups are gzip-compressed; the DB is mostly text, so
snapshots typically shrink several-fold. Used both by a background loop in the
manager and by a one-shot CLI (``printer backup-db``), which a lock file in the
backup dir serialises across processes.

Retention keeps the *N* most recently modified backup files regardless of
how long the loop was paused — saner behaviour after process restarts than
mtime-based age cutoffs.
"""

from __future__ import annotations

import fcntl
import gzip
import os
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)

KEEP_LAST = 7
_BACKUP_SUBDIR = "backups"
_BACKUP_PREFIX = "printer-"
_BACKUP_SUFFIX = ".db"
_COMPRESSED_SUFFIX = ".db.gz"
_PARTIAL_SUFFIX = ".part"
# Dotfile, so no backup glob matches it.
_LOCK_NAME = ".lock"
# Finished compressed backups; a partial file never matches.
COMPRESSED_BACKUP_GLOB = f"{_BACKUP_PREFIX}*{_COMPRESSED_SUFFIX}"


def default_backup_dir(db_path: Path) -> Path:
    """Backups live next to the source DB at ``<db_dir>/backups/``."""
    return db_path.parent / _BACKUP_SUBDIR


def backup_db(src: Path, dest: Path) -> None:
    """Online-backup *src* SQLite database to *dest*. Creates parent dirs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(src)
    try:
        dest_conn = sqlite3.connect(dest)
        try:
            src_conn.backup(dest_conn)
        finally:
            dest_conn.close()
    finally:
        src_conn.close()


@contextmanager
def _backup_lock(backup_dir: Path) -> Iterator[None]:
    """Hold the backup dir's exclusive lock, blocking until it's free."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    # Read-only: flock needs no write access, so a lock file another user created still works.
    fd = os.open(backup_dir / _LOCK_NAME, os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _delete_partials(backup_dir: Path) -> int:
    """Delete partial files; the caller holds the backup lock, so no live run owns them.

    The glob also takes SQLite's ``.part-journal`` side file.
    """
    orphans = list(backup_dir.glob(f"{_BACKUP_PREFIX}*{_PARTIAL_SUFFIX}*"))
    for orphan in orphans:
        orphan.unlink()
    return len(orphans)


def sweep_partial_backups(backup_dir: Path) -> int:
    """Delete the partial files killed backup runs left behind; returns how many.

    Takes the backup lock, so a backup in progress in another process keeps its own.
    """
    with _backup_lock(backup_dir):
        return _delete_partials(backup_dir)


def prune_old_backups(backup_dir: Path, keep_last: int) -> int:
    """Delete oldest ``printer-*.db[.gz]`` files in *backup_dir* until ``keep_last`` remain.

    Returns the number of backups removed. Newest-first ordering is by mtime.
    The caller must hold the backup lock: partials are deleted first and never
    counted. ``Path.glob`` on a missing directory yields nothing, so callers don't
    need to check for existence first.
    """
    _delete_partials(backup_dir)
    files = sorted(
        (
            p
            for p in backup_dir.glob(f"{_BACKUP_PREFIX}*")
            if p.name.endswith((_BACKUP_SUFFIX, _COMPRESSED_SUFFIX))
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    to_remove = files[keep_last:]
    for path in to_remove:
        path.unlink()
    return len(to_remove)


def make_backup_filename(now: datetime | None = None) -> str:
    """Compose a compressed-backup filename with a UTC timestamp suffix."""
    ts = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{_BACKUP_PREFIX}{ts}{_COMPRESSED_SUFFIX}"


def run_backup(
    db_path: Path, backup_dir: Path | None = None, keep_last: int | None = KEEP_LAST
) -> Path:
    """Perform one compressed backup under the backup lock, then prune to the newest
    ``keep_last`` (``None`` prunes nothing). Returns the path.

    Backs up to an uncompressed temp file first (sqlite3.backup needs a real
    database file), gzip-streams it into place, then removes the temp. Both
    intermediates carry the partial suffix, so a run killed midway leaves files
    the sweep deletes and retention never counts.
    """
    target_dir = backup_dir or default_backup_dir(db_path)
    with _backup_lock(target_dir):
        # Named once the lock is held, so a run that waited out another is stamped
        # when it actually ran.
        dest = target_dir / make_backup_filename()
        tmp = dest.with_suffix(_PARTIAL_SUFFIX)  # printer-<ts>.db.part
        # Compressed under a name the backup glob doesn't match, then renamed, so a
        # reader never sees a half-written .db.gz.
        partial = dest.with_name(dest.name + _PARTIAL_SUFFIX)
        try:
            backup_db(db_path, tmp)
            # Level 6 ≈ max ratio on text-heavy data at a fraction of level 9's CPU.
            with tmp.open("rb") as raw, gzip.open(partial, "wb", compresslevel=6) as gz:
                shutil.copyfileobj(raw, gz)
            partial.replace(dest)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        finally:
            tmp.unlink(missing_ok=True)
        pruned = 0 if keep_last is None else prune_old_backups(target_dir, keep_last)
    logger.info(
        "db_backup_completed",
        source=str(db_path),
        dest=str(dest),
        size_bytes=dest.stat().st_size,
        pruned=pruned,
    )
    return dest
