"""Centralized path management for ~/.printer/ data directory and project root."""

import contextlib
import errno
import os
import stat
import tempfile
from collections.abc import Sequence
from pathlib import Path

# Project root — resolved from this file's location (src/printer/support/paths.py → repo root)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
# How the system works; the agents that study the system read it whole.
ARCHITECTURE_DOC = PROJECT_ROOT / "docs" / "architecture.md"
# The checkout directories agents' prompts point them to: the package, and docs/,
# docker/ and strategies/, which the design doc names. Not the checkout's root, which
# holds .env from source.
SOURCE_DIRS = (
    PACKAGE_DIR,
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "docker",
    PROJECT_ROOT / "strategies",
)

# CLI .env file — cwd-relative; the CLI expects to run from the project root
ENV_FILE = Path(".env")

PRINTER_DIR = Path.home() / ".printer"
DB_PATH = PRINTER_DIR / "printer.db"
LOCK_PATH = PRINTER_DIR / "printer.lock"
WORKSPACES_DIR = PRINTER_DIR / "workspaces"
AUTH_DIR = PRINTER_DIR / "auth"
DEBUG_DIR = PRINTER_DIR / "debug"
# Per-run CODEX_HOME dirs — codex 0.130+ refuses to lay down arg0 helper
# binaries under /tmp, so we anchor temp dirs here instead.
CODEX_RUNS_DIR = PRINTER_DIR / "codex-runs"
LOG_DIR = PRINTER_DIR / "logs"
LOG_PATH = LOG_DIR / "printer.log"
# In the container: the server's own temp files, and apart from them the Playwright
# driver's and server Chromium's, all those two may write.
SERVER_TMP_DIR = PRINTER_DIR / "tmp" / "server"
BROWSER_TMP_DIR = PRINTER_DIR / "tmp" / "browser"
# `printer demo`'s synthetic sessions, apart from any instance's state.
DEMO_DIR = Path.home() / ".printer-demo"
# Confined agents' per-session HOMEs (container only). Outside ~/.printer, so they
# live in the container layer and every deploy starts them fresh.
AGENT_HOMES_DIR = Path.home() / ".printer-homes"
# Unconfined, on a login Printer supplies, the Claude CLI keeps its config in this
# HOME's .claude rather than the user's own ~/.claude.
AGENT_CLAUDE_HOME = PRINTER_DIR / "claude-home"


def codex_auth_path() -> Path:
    """The codex CLI's auth.json, resolved per call since startup can set ``CODEX_HOME``."""
    return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"


def make_state_dir() -> None:
    """Create ``PRINTER_DIR`` owner-only if it's missing; an existing one keeps its mode."""
    PRINTER_DIR.mkdir(mode=0o700, exist_ok=True)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` (mode 0600) via a fresh same-directory temp file and
    ``os.replace``, which replaces a symlink at ``path`` rather than following it."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC


def _parts_beneath(root: Path, path: Path) -> tuple[Path, tuple[str, ...]]:
    """The resolved root and the components of resolved ``path`` beneath it."""
    real_root = root.resolve()
    try:
        return real_root, (root / path).resolve().relative_to(real_root).parts
    except ValueError:
        raise PermissionError(errno.EPERM, f"resolves outside {root}", str(path)) from None


def _open_dirs_beneath(
    real_root: Path, names: Sequence[str], *, create: bool, mode: int = 0o777
) -> int:
    """An fd of ``real_root/names…``, each name opened without following a symlink;
    with *create*, a missing one is made with *mode* (less the umask)."""
    fd = os.open(real_root, _DIR_FLAGS)
    try:
        for name in names:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, mode, dir_fd=fd)
            child = os.open(name, _DIR_FLAGS | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


def open_beneath(root: Path, path: Path, flags: int = os.O_RDONLY, mode: int = 0o644) -> int:
    """Open the regular file ``path`` (absolute, or relative to ``root``) in a tree an
    agent can write, never following a symlink out of ``root``; returns a blocking fd.

    Resolves first, so in-tree symlinks work, then reopens one component at a time from
    ``root``: a component swapped for a symlink since fails with ``ELOOP``/``ENOTDIR``.
    Raises ``OSError`` when ``path`` resolves outside ``root`` or isn't a regular file.
    """
    real_root, parts = _parts_beneath(root, path)
    if not parts:
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    dir_fd = _open_dirs_beneath(real_root, parts[:-1], create=False)
    try:
        fd = os.open(
            parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, mode, dir_fd=dir_fd
        )
    finally:
        os.close(dir_fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    os.set_blocking(fd, True)
    return fd


def read_beneath(root: Path, path: Path, max_bytes: int) -> bytes:
    """The bytes of the regular file ``path``, opened as ``open_beneath`` opens it;
    raises ``OSError`` (``EFBIG`` when it is over ``max_bytes``)."""
    with os.fdopen(open_beneath(root, path), "rb") as f:
        if os.fstat(f.fileno()).st_size > max_bytes:
            raise OSError(errno.EFBIG, f"over {max_bytes} bytes", str(path))
        return f.read()


def open_dir_beneath(root: Path, path: Path) -> int:
    """An fd of the directory ``path`` within ``root``, under ``open_beneath``'s rules."""
    real_root, parts = _parts_beneath(root, path)
    return _open_dirs_beneath(real_root, parts, create=False)


def makedirs_beneath(root: Path, path: Path, mode: int = 0o777) -> None:
    """``mkdir -p`` of ``path`` within ``root``, under the same rules as ``open_beneath``;
    the directories it makes get *mode*, less the umask."""
    real_root, parts = _parts_beneath(root, path)
    os.close(_open_dirs_beneath(real_root, parts, create=True, mode=mode))


def ensure_session_workspace(session_id: str) -> Path:
    """Return the workspace ``~/.printer/workspaces/{session_id}/``, creating it if needed.

    A workspace keeps subprocesses out of the project's CWD (and its CLAUDE.md).
    Callers pass either a session id (per-session workspaces that persist
    across cycles) or an ``agent_run.id`` (per-run ephemeral workspaces,
    reaped on crash by :meth:`reap_stale_sessions`). Created at ``0o700`` —
    these dirs hold credential copies (codex ``auth.json``) and MCP bearer
    tokens in subagent files. ``mkdir`` only sets mode on creation, so
    existing workspaces keep their prior permissions.
    """
    workspace = WORKSPACES_DIR / session_id
    workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
    return workspace


_MCP_TOOLS_PY = '''\
"""MCP client helper (fastmcp.client.Client) — compose tool calls from Python scripts.

Usage:
    from mcp_tools import connect
    import asyncio

    async def main():
        async with connect() as client:
            result = await client.call_tool("get_stock_snapshot", {"symbol": "SPY"})
            print(result.content[0].text)

    asyncio.run(main())
"""

import asyncio
import os
import sys
from typing import Any

from fastmcp.client import Client
from fastmcp.client.transports import StreamableHttpTransport


class ScriptClient(Client):
    """A Client that prints a one-line count of its failed tool calls to stderr
    when it closes, so a script\'s partial results don\'t pass for complete ones."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.failed = 0
        self.first_error = ""

    async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        try:
            result = await super().call_tool(*args, **kwargs)
        except (Exception, asyncio.CancelledError) as e:
            self._record_failure(str(e) or type(e).__name__)
            raise
        if result.is_error:
            self._record_failure(result.content[0].text if result.content else "error result")
        return result

    def _record_failure(self, error: str) -> None:
        self.failed += 1
        self.first_error = self.first_error or " ".join(error.split())

    async def __aexit__(self, *exc_info: Any) -> Any:
        if self.failed:
            print(
                f"mcp_tools: {self.failed} of {self.calls} tool calls failed "
                f"(first: {self.first_error[:200]})",
                file=sys.stderr,
            )
        return await super().__aexit__(*exc_info)


def connect() -> ScriptClient:
    """Create an MCP client using this cycle\'s credentials.

    Reads PRINTER_MCP_URL and PRINTER_MCP_TOKEN from the environment.
    Returns a Client — use as ``async with connect() as client:``.
    Use asyncio.gather() for parallel tool calls.
    """
    url = os.environ["PRINTER_MCP_URL"]
    token = os.environ["PRINTER_MCP_TOKEN"]
    # Marks the calls as a script\'s, so status notices go to your own tool calls.
    transport = StreamableHttpTransport(url, headers={"X-Printer-Caller": "script"}, auth=token)
    return ScriptClient(transport)
'''


SCRIPT_FAILURE_PREFIX = "mcp_tools: "
"""Starts the failed-call summary line the seeded client prints to stderr."""


def seed_mcp_tools(workspace: Path) -> None:
    """Write mcp_tools.py to the workspace, restoring the canonical content.

    Provides a ``connect()`` async context manager that wraps the MCP
    client boilerplate, reading connection details from env vars set by
    the agent harness (PRINTER_MCP_URL, PRINTER_MCP_TOKEN). Overwritten
    every cycle so an edited copy (any agent can write the shared
    workspace) can't persist as a confused-deputy vector — the parent runs
    this file under its own bearer.
    """
    path = workspace / "mcp_tools.py"
    canonical = _MCP_TOOLS_PY.encode()
    # Missing, or a symlink or FIFO in its place: replaced below.
    with contextlib.suppress(OSError):
        if read_beneath(workspace, path, len(canonical)) == canonical:
            return
    atomic_write_bytes(path, canonical)
