"""Arm sources pinned as commits and checked out in worktrees, in a scratch repo."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from evals.checkouts import (
    REF_PREFIX,
    CheckoutError,
    checkout,
    git,
    resolve_commit,
    resolve_source,
    sync_environment,
    working_tree_id,
)
from tests.helpers import commit_files, init_git_repo


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    init_git_repo(
        root,
        monkeypatch,
        {"src/app.py": "VALUE = 1\n"},
    )
    return root


def test_a_commit_ish_resolves_to_its_commit(repo: Path) -> None:
    assert (
        resolve_source(repo, "HEAD") == resolve_commit("HEAD", repo) == resolve_source(repo, "main")
    )
    with pytest.raises(CheckoutError, match="Unknown commit"):
        resolve_source(repo, "no-such-ref")


def test_the_working_tree_snapshots_edits_and_untracked_files(repo: Path) -> None:
    head = resolve_commit("HEAD", repo)
    (repo / "src" / "app.py").write_text("VALUE = 2\n")
    (repo / "src" / "new.py").write_text("NEW = True\n")

    snapshot = resolve_source(repo, "worktree")

    assert git(repo, "rev-parse", f"{snapshot}^").strip() == head
    assert git(repo, "show", f"{snapshot}:src/app.py") == "VALUE = 2\n"
    assert git(repo, "show", f"{snapshot}:src/new.py") == "NEW = True\n"
    # The snapshot leaves the real index alone.
    assert git(repo, "status", "--porcelain") == " M src/app.py\n?? src/new.py\n"


def test_the_same_working_tree_snapshots_to_the_same_commit(repo: Path) -> None:
    (repo / "src" / "app.py").write_text("VALUE = 2\n")
    first = resolve_source(repo, "worktree")
    assert resolve_source(repo, "worktree") == first

    (repo / "src" / "app.py").write_text("VALUE = 3\n")
    assert resolve_source(repo, "worktree") != first


def test_the_working_tree_id_is_heads_tree_when_clean(repo: Path) -> None:
    assert working_tree_id(repo) == git(repo, "rev-parse", "HEAD^{tree}").strip()
    (repo / "src" / "app.py").write_text("VALUE = 2\n")
    assert working_tree_id(repo) != git(repo, "rev-parse", "HEAD^{tree}").strip()


def test_checkout_pins_the_commit_and_reuses_its_worktree(repo: Path, tmp_path: Path) -> None:
    head = resolve_commit("HEAD", repo)
    worktrees = tmp_path / "worktrees"

    first = checkout(repo, head, worktrees)
    again = checkout(repo, head, worktrees)

    assert first == again and first.path == worktrees / head
    assert (first.path / "src" / "app.py").read_text() == "VALUE = 1\n"
    assert git(repo, "rev-parse", f"{REF_PREFIX}/{head}").strip() == head


def test_a_worktree_with_local_changes_is_refused(repo: Path, tmp_path: Path) -> None:
    head = resolve_commit("HEAD", repo)
    checked_out = checkout(repo, head, tmp_path / "worktrees")
    (checked_out.path / "src" / "app.py").write_text("VALUE = 9\n")

    with pytest.raises(CheckoutError, match="local changes"):
        checkout(repo, head, tmp_path / "worktrees")


def test_a_worktree_moved_to_another_commit_is_refused(repo: Path, tmp_path: Path) -> None:
    first = resolve_commit("HEAD", repo)
    second = commit_files(repo, {"src/app.py": "VALUE = 2\n"})
    checked_out = checkout(repo, first, tmp_path / "worktrees")
    git(checked_out.path, "checkout", "-q", "--detach", second)

    with pytest.raises(CheckoutError, match="checked out at"):
        checkout(repo, first, tmp_path / "worktrees")


def test_an_arm_syncs_its_own_environment(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[dict[str, Any]] = []

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran.append({"args": args, **kwargs})
        return subprocess.CompletedProcess(args, 0 if len(ran) == 1 else 2, "", "lock mismatch")

    arm = checkout(repo, resolve_commit("HEAD", repo), tmp_path / "worktrees")
    monkeypatch.setattr("evals.checkouts.subprocess.run", run)
    monkeypatch.setenv("VIRTUAL_ENV", "/parent/.venv")

    sync_environment(arm)

    [call] = ran
    assert call["args"] == ["uv", "sync", "--frozen", "--quiet"]
    assert call["cwd"] == arm.path and "VIRTUAL_ENV" not in call["env"]
    assert arm.python == arm.path / ".venv" / "bin" / "python"
    with pytest.raises(CheckoutError, match=r"uv sync in .* failed: lock mismatch"):
        sync_environment(arm)
