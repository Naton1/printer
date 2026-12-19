"""scripts/docker.py: the local container's database commands."""

import sqlite3
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import docker


class _Docker:
    """Answers the docker commands db push runs; the container's database records
    *mode*. Records every command."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.commands: list[list[str]] = []

    def run(self, args: Sequence[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(args))
        stdout = ""
        if args[:2] == ["docker", "inspect"]:
            stdout = "true\n"
        elif args[:2] == ["docker", "exec"] and "instance_state" in args[-1]:
            stdout = f"{self.mode}\n"
        return subprocess.CompletedProcess(list(args), 0, stdout, "")

    def copied(self) -> bool:
        return any(c[:2] == ["docker", "cp"] for c in self.commands)


@pytest.fixture
def local_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "printer.db"
    monkeypatch.setattr(docker, "LOCAL_DB", db)
    return db


def _record(db: Path, mode: str | None) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE instance_state (id INTEGER PRIMARY KEY, trading_mode TEXT)")
        if mode is not None:
            conn.execute("INSERT INTO instance_state VALUES (1, ?)", (mode,))
    conn.close()


class TestDbPush:
    def test_refuses_a_database_of_the_other_mode(
        self, local_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The copy would replace the container's live books with paper ones."""
        _record(local_db, "paper")
        fake = _Docker("live")
        monkeypatch.setattr(docker.subprocess, "run", fake.run)
        monkeypatch.setattr("builtins.input", lambda _: "y")

        assert docker.db_push() == 1

        assert not fake.copied()
        assert ["docker", "compose", "stop", "printer"] not in fake.commands
        out = capsys.readouterr().out
        assert f"{local_db} records paper trading" in out
        assert "the container's database records live trading" in out

    @pytest.mark.parametrize(("local", "container"), [("live", "live"), (None, "live")])
    def test_pushes_a_database_of_the_same_mode_or_none(
        self,
        local_db: Path,
        monkeypatch: pytest.MonkeyPatch,
        local: str | None,
        container: str,
    ) -> None:
        _record(local_db, local)
        fake = _Docker(container)
        monkeypatch.setattr(docker.subprocess, "run", fake.run)
        monkeypatch.setattr("builtins.input", lambda _: "y")

        assert docker.db_push() == 0

        assert fake.copied()

    def test_refuses_a_database_too_old_to_record_a_mode(
        self, local_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sqlite3.connect(local_db).close()
        fake = _Docker("live")
        monkeypatch.setattr(docker.subprocess, "run", fake.run)

        assert docker.db_push() == 1

        assert not fake.copied()
        assert "Start Printer on it once" in capsys.readouterr().out
