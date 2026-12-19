"""Tests for single-instance enforcement via filelock."""

from pathlib import Path

import pytest
from filelock import FileLock, Timeout


class TestInstanceLock:
    def test_acquire_and_release(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "printer.lock"
        lock = FileLock(lock_path, timeout=0)

        with lock:
            assert lock_path.exists()
            assert lock.is_locked

        assert not lock.is_locked

    def test_second_acquire_fails(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "printer.lock"
        first = FileLock(lock_path, timeout=0)
        second = FileLock(lock_path, timeout=0)

        with first, pytest.raises(Timeout):
            second.acquire()
