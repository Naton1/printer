"""Tests for the SQLite online-backup primitives."""

from __future__ import annotations

import fcntl
import gzip
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import pytest

import printer.support.backup as backup_mod
from printer.support.backup import (
    KEEP_LAST,
    _backup_lock,
    backup_db,
    default_backup_dir,
    make_backup_filename,
    prune_old_backups,
    run_backup,
    sweep_partial_backups,
)


def _seed_db(path: Path) -> None:
    """Create a small SQLite DB with one row of data."""
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE thing (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO thing (name) VALUES ('alpha')")
        conn.commit()
    finally:
        conn.close()


def _read_one(path: Path) -> str:
    conn = sqlite3.connect(path)
    try:
        cur = conn.execute("SELECT name FROM thing WHERE id = 1")
        row = cur.fetchone()
        assert row is not None
        return str(row[0])
    finally:
        conn.close()


def _read_one_compressed(path: Path, tmp_path: Path) -> str:
    """Decompress a .db.gz backup and read its seeded row."""
    restored = tmp_path / "restored.db"
    with gzip.open(path, "rb") as gz, restored.open("wb") as out:
        shutil.copyfileobj(gz, out)
    return _read_one(restored)


def test_backup_creates_valid_db_with_same_data(tmp_path: Path) -> None:
    src = tmp_path / "printer.db"
    _seed_db(src)
    dest = tmp_path / "out" / "snap.db"

    backup_db(src, dest)

    assert dest.exists()
    assert _read_one(dest) == "alpha"


def test_backup_works_while_source_has_open_connection(tmp_path: Path) -> None:
    """Online backup must not require the source to be closed."""
    src = tmp_path / "printer.db"
    _seed_db(src)
    dest = tmp_path / "snap.db"

    open_conn = sqlite3.connect(src)
    try:
        backup_db(src, dest)
    finally:
        open_conn.close()

    assert _read_one(dest) == "alpha"


def test_prune_keeps_only_n_most_recent(tmp_path: Path) -> None:
    """When backup count exceeds keep_last, oldest files are removed."""
    backups = tmp_path / "backups"
    backups.mkdir()
    # Create 5 files with deliberately stale mtimes so newest-first ordering is unambiguous.
    paths: list[Path] = []
    for i in range(5):
        p = backups / f"printer-2026010{i}T000000Z.db"
        p.write_bytes(b"x")
        os.utime(p, (time.time() - (5 - i) * 100, time.time() - (5 - i) * 100))
        paths.append(p)

    removed = prune_old_backups(backups, keep_last=2)

    assert removed == 3
    remaining = sorted(p.name for p in backups.iterdir())
    # Newest two: printer-20260103 and printer-20260104.
    assert remaining == ["printer-20260103T000000Z.db", "printer-20260104T000000Z.db"]


def test_prune_no_op_when_under_limit(tmp_path: Path) -> None:
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "printer-20260101T000000Z.db").write_bytes(b"x")

    removed = prune_old_backups(backups, keep_last=KEEP_LAST)

    assert removed == 0
    assert len(list(backups.iterdir())) == 1


def test_prune_handles_missing_dir(tmp_path: Path) -> None:
    """Pruning a non-existent dir is a no-op, not an error."""
    assert prune_old_backups(tmp_path / "does-not-exist", keep_last=7) == 0


def test_prune_ignores_unrelated_files(tmp_path: Path) -> None:
    """Only printer-*.db files are pruned; other files in the dir survive."""
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "printer-20260101T000000Z.db").write_bytes(b"x")
    (backups / "README.md").write_bytes(b"docs")
    (backups / "other.db").write_bytes(b"x")

    prune_old_backups(backups, keep_last=0)

    names = sorted(p.name for p in backups.iterdir())
    assert names == ["README.md", "other.db"]


def test_run_backup_creates_compressed_restorable_file(tmp_path: Path) -> None:
    src = tmp_path / "printer.db"
    _seed_db(src)
    backups = tmp_path / "backups"

    dest = run_backup(src, backups)

    assert dest.parent == backups
    assert dest.name.startswith("printer-")
    assert dest.name.endswith(".db.gz")
    assert _read_one_compressed(dest, tmp_path) == "alpha"
    # The uncompressed temp file is cleaned up — only the .gz remains.
    assert [p.name for p in backups.glob("printer-*")] == [dest.name]


def test_run_backup_temp_is_a_part_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run killed mid-copy must leave a partial, never a file retention counts as a backup."""
    src = tmp_path / "printer.db"
    _seed_db(src)
    temps: list[Path] = []

    def recording_backup_db(source: Path, dest: Path) -> None:
        temps.append(dest)
        backup_db(source, dest)

    monkeypatch.setattr(backup_mod, "backup_db", recording_backup_db)
    run_backup(src, tmp_path / "backups")

    (temp,) = temps
    assert re.fullmatch(r"printer-\d{8}T\d{6}Z\.db\.part", temp.name)


def test_run_backup_defaults_to_sibling_dir(tmp_path: Path) -> None:
    """Without explicit dir, run_backup uses default_backup_dir = <db_dir>/backups."""
    src = tmp_path / "printer.db"
    _seed_db(src)

    dest = run_backup(src)

    assert dest.parent == default_backup_dir(src) == tmp_path / "backups"


def test_backup_failure_propagates(tmp_path: Path) -> None:
    """A bad source path raises sqlite3.OperationalError so the caller can react."""
    bogus = tmp_path / "nonexistent" / "does-not-exist.db"
    with pytest.raises(sqlite3.OperationalError):
        backup_db(bogus, tmp_path / "out.db")


def test_run_backup_source_failure_leaves_no_artifacts(tmp_path: Path) -> None:
    """A failed backup must not leave partial files that masquerade as backups."""
    bogus = tmp_path / "nonexistent" / "does-not-exist.db"
    backups = tmp_path / "backups"

    with pytest.raises(sqlite3.OperationalError):
        run_backup(bogus, backups)

    assert list(backups.glob("printer-*")) == []


def test_run_backup_compression_failure_removes_partial_gz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure mid-compression removes the truncated .gz and the temp file."""
    src = tmp_path / "printer.db"
    _seed_db(src)
    backups = tmp_path / "backups"

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(backup_mod.shutil, "copyfileobj", boom)

    with pytest.raises(OSError, match="disk full"):
        run_backup(src, backups)

    assert list(backups.glob("printer-*")) == []


def test_prune_deletes_partials_a_killed_run_left(tmp_path: Path) -> None:
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "printer-20260101T000000Z.db.gz").write_bytes(b"x")
    (backups / "printer-20260102T000000Z.db.gz.part").write_bytes(b"half")

    assert prune_old_backups(backups, keep_last=KEEP_LAST) == 0

    assert [p.name for p in backups.iterdir()] == ["printer-20260101T000000Z.db.gz"]


def test_run_backup_holds_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another process's sweep or prune can't touch a run's temp: the copy runs under the lock."""
    src = tmp_path / "printer.db"
    _seed_db(src)
    backups = tmp_path / "backups"
    backups.mkdir()
    held: list[bool] = []

    def probing_backup_db(source: Path, dest: Path) -> None:
        with (backups / ".lock").open("a") as other:  # its own fd, as another process would have
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
                fcntl.flock(other, fcntl.LOCK_UN)
        backup_db(source, dest)

    monkeypatch.setattr(backup_mod, "backup_db", probing_backup_db)
    run_backup(src, backups)

    assert held == [True]


def test_partials_are_swept_and_never_counted(tmp_path: Path) -> None:
    backups = tmp_path / "backups"
    backups.mkdir()
    for day in range(1, 13):
        (backups / f"printer-202601{day:02d}T000000Z.db.gz").write_bytes(b"x")
    (backups / "printer-20260113T000000Z.db.part").write_bytes(b"half a copy")
    (backups / "printer-20260113T000000Z.db.part-journal").write_bytes(b"j")

    assert prune_old_backups(backups, keep_last=12) == 0

    remaining = sorted(p.name for p in backups.iterdir())
    assert len(remaining) == 12
    assert all(name.endswith(".db.gz") for name in remaining)


def test_sweep_partial_backups_takes_the_lock(tmp_path: Path) -> None:
    """The start-of-loop sweep waits out a backup another process is running."""
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "printer-20260113T000000Z.db.part").write_bytes(b"in progress")
    swept: list[int] = []
    with _backup_lock(backups):
        sweeper = threading.Thread(target=lambda: swept.append(sweep_partial_backups(backups)))
        sweeper.start()
        sweeper.join(timeout=0.2)
        assert swept == []
    sweeper.join(timeout=5)
    assert swept == [1]
    assert list(backups.glob("printer-*")) == []


def test_backup_lock_serialises_runs(tmp_path: Path) -> None:
    """A second holder (its own fd, as another process would have) blocks until release."""
    backups = tmp_path / "backups"
    acquired = threading.Event()

    def second_holder() -> None:
        with _backup_lock(backups):
            acquired.set()

    with _backup_lock(backups):
        holder = threading.Thread(target=second_holder)
        holder.start()
        assert not acquired.wait(timeout=0.2)
    assert acquired.wait(timeout=5)
    holder.join(timeout=5)


def test_make_backup_filename_format() -> None:
    """Filename uses UTC timestamp with the printer- prefix and .db.gz suffix."""
    name = make_backup_filename()
    assert name.startswith("printer-")
    assert name.endswith(".db.gz")
    # YYYYMMDDTHHMMSSZ between prefix and suffix
    stamp = name[len("printer-") : -len(".db.gz")]
    assert len(stamp) == 16
    assert stamp[8] == "T"
    assert stamp[-1] == "Z"


def test_prune_counts_compressed_and_legacy_together(tmp_path: Path) -> None:
    """Legacy .db and current .db.gz backups share one retention budget."""
    backups = tmp_path / "backups"
    backups.mkdir()
    names = [
        "printer-20260101T000000Z.db",
        "printer-20260102T000000Z.db",
        "printer-20260103T000000Z.db.gz",
        "printer-20260104T000000Z.db.gz",
    ]
    for i, n in enumerate(names):
        p = backups / n
        p.write_bytes(b"x")
        os.utime(p, (time.time() - (4 - i) * 100, time.time() - (4 - i) * 100))

    removed = prune_old_backups(backups, keep_last=2)

    assert removed == 2
    remaining = sorted(p.name for p in backups.iterdir())
    assert remaining == ["printer-20260103T000000Z.db.gz", "printer-20260104T000000Z.db.gz"]
