"""open_beneath and makedirs_beneath: server I/O on a tree an agent can write never
follows a symlink out of its root, even one swapped in after the resolve."""

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from printer.support import paths
from printer.support.paths import makedirs_beneath, open_beneath, seed_mcp_tools

_WRITE = os.O_WRONLY | os.O_CREAT | os.O_TRUNC


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A workspace with ``a/f.txt``; ``tmp_path/outside`` holds a twin it must never reach."""
    ws = tmp_path / "ws"
    (ws / "a").mkdir(parents=True)
    (ws / "a" / "f.txt").write_text("inside")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "f.txt").write_text("outside")
    return ws


def _read(fd: int) -> str:
    with os.fdopen(fd) as f:
        return f.read()


def _swap_after_resolve(monkeypatch: pytest.MonkeyPatch, swap: Callable[[], None]) -> None:
    """Run ``swap`` between the resolve and the walk, as a racing agent would."""
    resolve = paths._parts_beneath

    def resolve_then_swap(root: Path, path: Path) -> tuple[Path, tuple[str, ...]]:
        parts = resolve(root, path)
        swap()
        return parts

    monkeypatch.setattr(paths, "_parts_beneath", resolve_then_swap)


def test_reads_a_file_by_absolute_or_relative_path(root: Path) -> None:
    assert _read(open_beneath(root, root / "a" / "f.txt")) == "inside"
    assert _read(open_beneath(root, Path("a/f.txt"))) == "inside"


def test_the_fd_it_returns_blocks(root: Path) -> None:
    fd = open_beneath(root, root / "a" / "f.txt")
    try:
        assert os.get_blocking(fd)
    finally:
        os.close(fd)


def test_symlinks_that_stay_in_the_tree_keep_working(root: Path) -> None:
    (root / "dir_link").symlink_to(root / "a")
    (root / "file_link").symlink_to(root / "a" / "f.txt")
    assert _read(open_beneath(root, root / "dir_link" / "f.txt")) == "inside"
    assert _read(open_beneath(root, root / "file_link")) == "inside"


@pytest.mark.parametrize("target", ["link/f.txt", "file_link", "../outside/f.txt"])
def test_a_path_that_resolves_outside_is_refused(root: Path, target: str) -> None:
    (root / "link").symlink_to(root.parent / "outside")
    (root / "file_link").symlink_to(root.parent / "outside" / "f.txt")
    with pytest.raises(PermissionError, match="resolves outside"):
        open_beneath(root, root / target)


_UNDER_A: dict[str, Callable[[Path], object]] = {
    "read": lambda root: open_beneath(root, root / "a" / "f.txt"),
    "write": lambda root: open_beneath(root, root / "a" / "new.txt", _WRITE),
    "makedirs": lambda root: makedirs_beneath(root, root / "a" / "new.txt"),
}


@pytest.mark.parametrize("operation", _UNDER_A)
def test_a_directory_swapped_for_a_symlink_after_the_resolve_fails(
    root: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    def swap() -> None:
        (root / "a").rename(root / "a_real")
        (root / "a").symlink_to(root.parent / "outside")

    _swap_after_resolve(monkeypatch, swap)
    with pytest.raises(OSError) as raised:
        _UNDER_A[operation](root)
    assert raised.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert not (root.parent / "outside" / "new.txt").exists()


def test_a_file_swapped_for_a_symlink_after_the_resolve_fails(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def swap() -> None:
        (root / "a" / "f.txt").unlink()
        (root / "a" / "f.txt").symlink_to(root.parent / "outside" / "f.txt")

    _swap_after_resolve(monkeypatch, swap)
    with pytest.raises(OSError) as raised:
        open_beneath(root, root / "a" / "f.txt", _WRITE)
    assert raised.value.errno == errno.ELOOP
    assert (root.parent / "outside" / "f.txt").read_text() == "outside"


def test_a_fifo_is_refused_without_blocking(root: Path) -> None:
    os.mkfifo(root / "pipe")
    with pytest.raises(OSError, match="not a regular file"):
        open_beneath(root, root / "pipe")
    with pytest.raises(OSError) as raised:  # no reader: the write open fails at once
        open_beneath(root, root / "pipe", os.O_WRONLY)
    assert raised.value.errno == errno.ENXIO


@pytest.mark.parametrize("target", [".", "a"])
def test_the_root_and_directories_are_not_files(root: Path, target: str) -> None:
    with pytest.raises(OSError, match="not a regular file"):
        open_beneath(root, root / target)


def test_writes_create_the_file_with_its_mode(root: Path) -> None:
    fd = open_beneath(root, root / "a" / "new.txt", _WRITE, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("written")
    assert (root / "a" / "new.txt").read_text() == "written"
    assert (root / "a" / "new.txt").stat().st_mode & 0o777 == 0o600


def test_makedirs_beneath_creates_missing_dirs_and_keeps_existing_ones(root: Path) -> None:
    makedirs_beneath(root, root / "a" / "b" / "c")
    makedirs_beneath(root, root / "a" / "b" / "c")
    assert (root / "a" / "b" / "c").is_dir()


def test_makedirs_beneath_gives_new_dirs_the_mode(root: Path) -> None:
    makedirs_beneath(root, root / "new" / "nested", mode=0o700)
    assert {(root / p).stat().st_mode & 0o777 for p in ("new", "new/nested")} == {0o700}


def test_makedirs_beneath_refuses_a_path_outside(root: Path) -> None:
    with pytest.raises(PermissionError, match="resolves outside"):
        makedirs_beneath(root, root.parent / "elsewhere")


@pytest.mark.parametrize("plant", ["symlink", "fifo", "edited"])
def test_seed_mcp_tools_replaces_whatever_the_agent_left(root: Path, plant: str) -> None:
    """The server writes the helper into a dir the agent writes too: a symlink planted
    in its place is replaced, never written through."""
    target = root.parent / "outside" / "f.txt"
    helper = root / "mcp_tools.py"
    match plant:
        case "symlink":
            helper.symlink_to(target)
        case "fifo":
            os.mkfifo(helper)
        case "edited":
            helper.write_text("import os  # edited")
        case _:
            raise ValueError(plant)
    seed_mcp_tools(root)
    assert not helper.is_symlink()
    assert helper.read_text() == paths._MCP_TOOLS_PY
    assert target.read_text() == "outside"
    assert [p.name for p in root.iterdir() if p.name.startswith(".mcp_tools.")] == []


def test_rmtree_never_follows_a_symlink() -> None:
    """Cleanup of workspaces and codex run dirs, trees an agent writes, rests on this."""
    assert shutil.rmtree.avoids_symlink_attacks


def test_the_state_dir_is_created_owner_only_and_an_existing_one_keeps_its_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / ".printer"
    monkeypatch.setattr(paths, "PRINTER_DIR", state)

    paths.make_state_dir()
    assert state.stat().st_mode & 0o777 == 0o700

    state.chmod(0o755)
    paths.make_state_dir()
    assert state.stat().st_mode & 0o777 == 0o755
