"""Arm sources pinned as commits, each checked out in a worktree of its own
with the environment its commit locked.

A source is ``worktree`` (the working tree as it stands, untracked files
included) or any commit-ish.
"""

import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

WORKTREE_SOURCE = "worktree"
REF_PREFIX = "refs/printer-evals"

# Fixed identity and dates: the same tree on the same HEAD snapshots to the same commit.
_SNAPSHOT_ENV = {
    "GIT_AUTHOR_NAME": "printer-evals",
    "GIT_AUTHOR_EMAIL": "evals@printer.invalid",
    "GIT_AUTHOR_DATE": "@0 +0000",
    "GIT_COMMITTER_NAME": "printer-evals",
    "GIT_COMMITTER_EMAIL": "evals@printer.invalid",
    "GIT_COMMITTER_DATE": "@0 +0000",
}


class CheckoutError(ValueError):
    """An arm's commit can't run here; the message says why."""


class GitError(ValueError):
    """A git command failed."""

    def __init__(self, args: Sequence[str], returncode: int, stderr: str) -> None:
        self.returncode = returncode
        super().__init__(f"git {' '.join(args)} failed ({returncode}): {stderr.strip()}")


def git(repo: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    """Run git in *repo* (with *env* over this process's) and return its stdout."""
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env=None if env is None else {**os.environ, **env},
    )
    if result.returncode:
        raise GitError(args, result.returncode, result.stderr)
    return result.stdout


def resolve_commit(commit: str, repo: Path) -> str:
    """The full sha of *commit* in *repo*."""
    try:
        return git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    except GitError as e:
        msg = f"Unknown commit {commit}"
        raise CheckoutError(msg) from e


@dataclass(frozen=True, slots=True)
class Checkout:
    sha: str
    path: Path

    @property
    def python(self) -> Path:
        """The interpreter of the worktree's own environment."""
        return self.path / ".venv" / "bin" / "python"


def working_tree_id(repo: Path) -> str:
    """The tree of *repo*'s working tree, untracked (unignored) files included."""
    with tempfile.TemporaryDirectory() as tmp:
        index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git(repo, "read-tree", "HEAD", env=index)
        git(repo, "add", "-A", env=index)
        return git(repo, "write-tree", env=index).strip()


def resolve_source(repo: Path, source: str) -> str:
    """The commit an arm *source* names; ``worktree`` snapshots the working tree onto HEAD."""
    if source != WORKTREE_SOURCE:
        return resolve_commit(source, repo)
    tree, head = working_tree_id(repo), resolve_commit("HEAD", repo)
    message = "Eval snapshot of the working tree"
    return git(
        repo, "commit-tree", "--no-gpg-sign", tree, "-p", head, "-m", message, env=_SNAPSHOT_ENV
    ).strip()


def checkout(repo: Path, sha: str, worktrees: Path) -> Checkout:
    """Pin *sha* under ``refs/printer-evals/`` and check it out at ``worktrees/<sha>``."""
    git(repo, "update-ref", f"{REF_PREFIX}/{sha}", sha)
    path = worktrees / sha
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "add", "--detach", str(path), sha)
    elif (at := resolve_commit("HEAD", path)) != sha:
        msg = f"{path} is checked out at {at[:10]}, not {sha[:10]}"
        raise CheckoutError(msg)
    elif git(path, "status", "--porcelain"):
        msg = f"{path} has local changes; it would not run {sha[:10]}"
        raise CheckoutError(msg)
    return Checkout(sha=sha, path=path)


def sync_environment(checkout: Checkout) -> None:
    """Install the packages *checkout*'s commit locked into its own ``.venv``, so
    an arm runs on its own dependencies; a no-op once in sync."""
    # A parent run through ``uv run`` exports its own environment; the worktree has its own.
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    result = subprocess.run(
        ["uv", "sync", "--frozen", "--quiet"],
        cwd=checkout.path,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if result.returncode:
        msg = f"uv sync in {checkout.path} failed: {result.stderr.strip()}"
        raise CheckoutError(msg)
