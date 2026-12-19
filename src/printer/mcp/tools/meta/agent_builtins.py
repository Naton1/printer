"""Built-in filesystem + shell tools for the custom harness."""

from __future__ import annotations

import asyncio
import errno
import itertools
import os
import re
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Annotated, Any, NamedTuple

from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.config import Settings, sanitized_env
from printer.mcp.auth import (
    CORE_TAG,
    CUSTOM_ONLY_TAG,
    LOCAL_EXEC,
    LOCAL_READ,
    UNRESTRICTED_ONLY_TAG,
    bearer_token_from_request,
    resolve_run_context_from_request,
    tool_spec,
)
from printer.mcp.state import SessionAuthError, UnifiedResources, get_lifespan_resources
from printer.support import paths
from printer.support.paths import (
    PROJECT_ROOT,
    ensure_session_workspace,
    makedirs_beneath,
    open_beneath,
    open_dir_beneath,
)
from printer.support.proc import POSIX, run_capped
from printer.support.sandbox import TMP_GUIDANCE, agent_spawn, file_reads
from printer.support.sandbox_denials import shows_tmp_denial
from printer.support.types import AgentRole

# ── Common output shapes ────────────────────────────────────────────────────


class BashResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False


class WriteStatus(BaseModel):
    path: str
    bytes_written: int
    created: bool


class EditStatus(BaseModel):
    path: str
    replacements: int


class GrepMatch(BaseModel):
    path: str
    line: int
    text: str


class GrepResult(BaseModel):
    matches: list[GrepMatch]
    truncated: bool


class GlobResult(BaseModel):
    paths: list[str]
    truncated: bool


# ── Helpers ─────────────────────────────────────────────────────────────────


_DEFAULT_BASH_TIMEOUT = 120.0
_MAX_BASH_TIMEOUT = 600.0
_MAX_BASH_OUTPUT_BYTES = 2 * 1024 * 1024
_MAX_FILE_BYTES = 10 * 1024 * 1024
_MAX_GREP_MATCHES = 250
_MAX_GREP_LINE_CHARS = 500
_GLOB_CHARS = frozenset("*?[")
_MAX_GLOB_RESULTS = 500
_UNRESTRICTED_CUSTOM_TAGS: frozenset[str] = frozenset({CUSTOM_ONLY_TAG, UNRESTRICTED_ONLY_TAG})
_CORE_CUSTOM_TAGS: frozenset[str] = frozenset({CUSTOM_ONLY_TAG, CORE_TAG})


def _format_bash_output(raw: bytes, *, capped: bool) -> str:
    if not capped:
        return raw.decode("utf-8", errors="replace")
    head = raw[:_MAX_BASH_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return f"{head}\n[output truncated at {_MAX_BASH_OUTPUT_BYTES} bytes — process killed]"


def _bash_env(ctx: Context) -> dict[str, str]:
    """Environment for the agent's shell.

    This tool is the custom harness's only shell, and it runs in the shared
    server process — which holds every broker/provider secret yet none of the
    per-cycle MCP vars. So strip the secrets (this shell is never a Claude
    agent's own process, so the Claude OAuth token goes too), then inject this
    request's MCP connection so workspace scripts (``mcp_tools.py``) can call
    back into the server. Mirrors ``McpConfig.env_vars()``.
    """
    env = sanitized_env()
    env["PRINTER_MCP_URL"] = get_lifespan_resources(ctx).mcp_http_url
    token = bearer_token_from_request()
    if token is not None:
        env["PRINTER_MCP_TOKEN"] = token
    return env


@dataclass(frozen=True, slots=True)
class _Caller:
    """The run calling a tool: its session, role and tool access (``unrestricted``), and
    the server's settings."""

    session_id: str | None
    role: AgentRole | None
    unrestricted: bool
    settings: Settings


def _caller(ctx: Context) -> _Caller:
    """The calling run, from its bearer's run context rather than a market's state, which
    a run that trades no market (the ops monitor) has none of."""
    # fastmcp types the lifespan's yield as a dict.
    lifespan: Any = ctx.lifespan_context
    if isinstance(lifespan, UnifiedResources):
        run = resolve_run_context_from_request(lifespan.registry)
        if run is None:
            raise SessionAuthError("Missing/invalid Authorization header or expired session token")
        return _Caller(run.session_id, run.role, run.unrestricted, lifespan.settings)
    # Tests hand the tools a state directly.
    return _Caller(lifespan.session_id, lifespan.role, lifespan.unrestricted, lifespan.settings)


def _resolve_workspace_path(state: _Caller, raw: str) -> tuple[Path, Path]:
    """``(workspace, path)``: *raw* resolved under the cycle workspace; rejects
    anything outside it."""
    if not state.session_id:
        raise ToolError("No session context — agent tools require a session")
    workspace = ensure_session_workspace(state.session_id)
    p = (workspace / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
    try:
        p.relative_to(workspace.resolve())
    except ValueError as e:
        raise ToolError(f"Path {raw!r} resolves outside workspace {workspace}") from e
    return workspace, p


def _read_roots(state: _Caller) -> tuple[Path, ...]:
    """The trees an absolute path reads in beyond the workspace; writes never route here.

    For the ops monitor, where a process of its role reads (``file_reads``), as the
    Claude CLI's read tools do for it; its database is ``query_database``'s. Otherwise
    the deployment's source tree when unrestricted, where bash already reads it, and
    restricted the source directories a restricted Claude run reads from source
    (``paths.SOURCE_DIRS``): the codebase subagent's advertised source access.
    """
    if state.role is AgentRole.OPS_MONITOR:
        if not state.session_id:
            raise ToolError("No session context")
        return file_reads(
            state.settings,
            AgentRole.OPS_MONITOR,
            session_id=state.session_id,
            run_workspace=ensure_session_workspace(state.session_id),
        )
    if state.unrestricted:
        return (PROJECT_ROOT,)
    return tuple(path for path in paths.SOURCE_DIRS if path.is_dir())


def _resolve_readonly_path(state: _Caller, raw: str) -> tuple[Path, Path]:
    """``(root, path)``: a workspace path, or an absolute one in a read root."""
    p = Path(raw)
    if p.is_absolute():
        resolved = p.resolve()
        for root in _read_roots(state):
            if resolved.is_relative_to(root.resolve()):
                return root.resolve(), resolved
    return _resolve_workspace_path(state, raw)


def _scan_root(state: _Caller, pattern: str) -> tuple[Path, str]:
    """``(root, relative_pattern)`` for a grep/glob scan.

    An absolute pattern in a read root scans there; everything else stays
    workspace-rooted with escape checks.
    """
    for root in _read_roots(state):
        for prefix in {str(root), str(root.resolve())}:
            if pattern == prefix or pattern.startswith(f"{prefix}/"):
                rel = pattern[len(prefix) :].lstrip("/") or "**/*"
                _reject_escape_glob(rel)
                return root.resolve(), rel
    _reject_escape_glob(pattern)
    if not state.session_id:
        raise ToolError("No session context")
    return ensure_session_workspace(state.session_id), pattern


def _open(root: Path, path: Path, flags: int = os.O_RDONLY) -> int:
    """An fd of the regular file ``path``, opened beneath ``root`` (an agent can swap a
    directory for a symlink there); a refusal is the agent's ``ToolError``."""
    try:
        return open_beneath(root, path, flags)
    except OSError as e:
        if isinstance(e, FileNotFoundError) or e.errno == errno.EINVAL:
            raise ToolError(f"Not a file or doesn't exist: {path}") from e
        raise ToolError(f"Cannot open {path}: {e.strerror}") from e


def _read_text(root: Path, path: Path, max_bytes: int = _MAX_FILE_BYTES) -> str:
    with os.fdopen(_open(root, path), "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size > max_bytes:
            raise ToolError(
                f"File {path} is {size} bytes (cap {max_bytes}) — too large to edit "
                f"in place. Rewrite it with write_file or transform it with bash."
            )
        raw = f.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ToolError(f"File {path} is not valid UTF-8 ({e})") from e


def _write_text(root: Path, path: Path, text: str) -> None:
    with os.fdopen(
        _open(root, path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC), "w", encoding="utf-8"
    ) as f:
        f.write(text)


def _read_lines_paged(root: Path, path: Path, line_offset: int, line_limit: int) -> tuple[str, int]:
    """Stream a file line-by-line, returning the numbered slice + total line count.

    Memory is O(line_limit) for the slice plus one line at a time. No file-size
    cap — paging is the point of this function, so a 1GB log file is fine to
    page through.
    """
    sliced: list[str] = []
    total = 0
    upper = line_offset + line_limit
    try:
        with os.fdopen(_open(root, path), "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                total = i + 1
                if line_offset <= i < upper:
                    sliced.append(line.rstrip("\n"))
    except UnicodeDecodeError as e:
        raise ToolError(f"File {path} is not valid UTF-8 ({e})") from e
    except OSError as e:
        raise ToolError(f"Cannot read {path}: {e}") from e
    numbered = "\n".join(f"{i + 1 + line_offset:>6}\t{line}" for i, line in enumerate(sliced))
    return numbered, total


def _format_read_result(numbered: str, total: int, line_offset: int, line_limit: int) -> str:
    """Append a one-line range/count summary to the numbered file text.

    The total line count is the one signal native ``cat -n`` output doesn't
    convey on a paged read, so it always appears in the trailing note.
    """
    if total == 0:
        return "[file: empty]"
    if line_offset >= total:
        note = f"[file: {total} lines total; offset {line_offset} past end]"
    else:
        end = min(line_offset + line_limit, total)
        if line_offset == 0 and end >= total:
            note = f"[file: {total} lines total]"
        else:
            note = f"[showing lines {line_offset + 1}-{end} of {total}]"
    return f"{numbered}\n{note}" if numbered else note


# ── Tools ───────────────────────────────────────────────────────────────────


@tool_spec(LOCAL_EXEC, tags=_UNRESTRICTED_CUSTOM_TAGS)
async def bash(
    command: Annotated[
        str,
        Field(description="Shell command to run.", max_length=10_000),
    ],
    ctx: Context,
    description: Annotated[
        str,
        Field(
            default="",
            description="Short label (3-5 words) shown in the trace.",
            max_length=200,
        ),
    ] = "",
    timeout_seconds: Annotated[
        float,
        Field(
            default=_DEFAULT_BASH_TIMEOUT,
            gt=0,
            le=_MAX_BASH_TIMEOUT,
            description=f"Per-command timeout (default {_DEFAULT_BASH_TIMEOUT}s, "
            f"cap {_MAX_BASH_TIMEOUT}s).",
        ),
    ] = _DEFAULT_BASH_TIMEOUT,
) -> BashResult:
    """Run a shell command; cwd is your workspace. Put temporary files in
    `${TMPDIR:-/tmp}`.

    Your workspace's mcp_tools.py calls your tools from Python — `async with
    connect() as client: r = await client.call_tool("get_stock_snapshot",
    {"symbol": "SPY"})` — for batching many calls (asyncio.gather), Decimal
    math, or analysis no single tool returns. Scripted calls run as you, with
    your same tool access.

    No stdin (avoid commands that prompt for input).
    """
    state = _caller(ctx)
    if not state.session_id:
        raise ToolError("No session context")
    workspace = ensure_session_workspace(state.session_id)
    # The ops monitor's shell has its own sandbox row, as under the Claude CLI.
    role = AgentRole.OPS_MONITOR if state.role is AgentRole.OPS_MONITOR else AgentRole.AGENT
    spawn = agent_spawn(
        get_lifespan_resources(ctx).settings,
        role,
        session_id=state.session_id,
        run_workspace=workspace,
    )
    argv, spawn_env = spawn.command(["/bin/sh", "-c", command])

    # POSIX: process group → killpg reaps backgrounded children; Windows: just kill the shell.
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(workspace),
        env={**_bash_env(ctx), **spawn_env},
        start_new_session=POSIX,
    )
    out = await run_capped(
        proc,
        timeout=timeout_seconds,
        stdout_cap=_MAX_BASH_OUTPUT_BYTES,
        stderr_cap=_MAX_BASH_OUTPUT_BYTES,
    )
    if out.timed_out:
        stderr_text = _format_bash_output(out.stderr, capped=out.stderr_over)
        return BashResult(
            stdout=_format_bash_output(out.stdout, capped=out.stdout_over),
            stderr=f"{stderr_text}\n[command timed out]" if stderr_text else "[command timed out]",
            exit_code=-1,
            timed_out=True,
        )
    stderr = _format_bash_output(out.stderr, capped=out.stderr_over)
    if shows_tmp_denial(stderr, command):
        stderr += f"\n{TMP_GUIDANCE}"
    return BashResult(
        stdout=_format_bash_output(out.stdout, capped=out.stdout_over),
        stderr=stderr,
        exit_code=proc.returncode if proc.returncode is not None else -1,
        timed_out=False,
    )


@tool_spec(LOCAL_READ, tags=_CORE_CUSTOM_TAGS)
async def read_file(
    path: Annotated[
        str,
        Field(
            description=(
                "File path relative to workspace, or absolute within the workspace or "
                "Printer's source."
            )
        ),
    ],
    ctx: Context,
    line_offset: Annotated[
        int,
        Field(default=0, ge=0, description="0-based line offset for paged reads."),
    ] = 0,
    line_limit: Annotated[
        int,
        Field(default=2000, gt=0, le=20000, description="Max lines to return."),
    ] = 2000,
) -> str:
    """Read a workspace file with ``cat -n``-style line numbers.

    Page through large files via ``line_offset`` / ``line_limit``. Ends with a
    one-line summary of the range shown and the file's total line count.
    """
    state = _caller(ctx)
    root, p = _resolve_readonly_path(state, path)
    numbered, total = await asyncio.to_thread(_read_lines_paged, root, p, line_offset, line_limit)
    return _format_read_result(numbered, total, line_offset, line_limit)


@tool_spec(LOCAL_EXEC, tags=_UNRESTRICTED_CUSTOM_TAGS)
async def write_file(
    path: Annotated[
        str,
        Field(description="File path relative to workspace."),
    ],
    content: Annotated[
        str,
        Field(
            description="Full file contents to write (overwrites existing).", max_length=2_000_000
        ),
    ],
    ctx: Context,
) -> WriteStatus:
    """Overwrite a workspace file, creating parent dirs."""
    state = _caller(ctx)
    root, p = _resolve_workspace_path(state, path)

    def _do_write() -> bool:
        created = not p.exists()
        try:
            makedirs_beneath(root, p.parent)
        except OSError as e:
            raise ToolError(f"Cannot create {p.parent}: {e.strerror}") from e
        _write_text(root, p, content)
        return created

    created = await asyncio.to_thread(_do_write)
    return WriteStatus(path=str(p), bytes_written=len(content.encode("utf-8")), created=created)


@tool_spec(LOCAL_EXEC, tags=_UNRESTRICTED_CUSTOM_TAGS)
async def edit_file(
    path: Annotated[str, Field(description="File path relative to workspace.")],
    old_string: Annotated[
        str,
        Field(
            description="Exact text to find. Must match exactly once unless replace_all=True.",
            max_length=200_000,
        ),
    ],
    new_string: Annotated[
        str,
        Field(description="Replacement text.", max_length=200_000),
    ],
    ctx: Context,
    replace_all: Annotated[
        bool,
        Field(default=False, description="Replace every occurrence (vs requiring unique match)."),
    ] = False,
) -> EditStatus:
    """Find-and-replace on a workspace file.

    By default ``old_string`` must match exactly once; pass
    ``replace_all=True`` to replace every occurrence.
    """
    state = _caller(ctx)
    if not old_string:
        raise ToolError("old_string must be non-empty")
    if old_string == new_string:
        raise ToolError("old_string and new_string are identical — nothing to replace")
    root, p = _resolve_workspace_path(state, path)
    text = await asyncio.to_thread(_read_text, root, p)
    occurrences = text.count(old_string)
    if occurrences == 0:
        raise ToolError(f"old_string not found in {p}")
    if not replace_all and occurrences > 1:
        raise ToolError(
            f"old_string matches {occurrences} times in {p}; "
            f"pass replace_all=True or expand the match"
        )
    new_text = text.replace(old_string, new_string)
    await asyncio.to_thread(_write_text, root, p, new_text)
    return EditStatus(path=str(p), replacements=occurrences if replace_all else 1)


@tool_spec(LOCAL_READ, tags=_CORE_CUSTOM_TAGS)
async def grep(
    pattern: Annotated[str, Field(description="Regular expression (Python re syntax).")],
    ctx: Context,
    file_glob: Annotated[
        str,
        Field(
            default="**/*",
            description=(
                "Glob restricting search. Use ``**/`` for recursive — bare ``*.py`` "
                "only matches the workspace root."
            ),
        ),
    ] = "**/*",
    case_insensitive: Annotated[bool, Field(default=False)] = False,
) -> GrepResult:
    """Search workspace files matching ``file_glob`` for lines matching ``pattern``.

    Returns up to 250 matches with file path and 1-based line number;
    individual matched lines longer than 500 chars are truncated.
    """
    state = _caller(ctx)
    root, file_glob = _scan_root(state, file_glob)
    flags = re.IGNORECASE if case_insensitive else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        raise ToolError(f"Invalid regex: {e}") from e

    matches: list[GrepMatch] = []
    truncated = False

    def _scan() -> None:
        nonlocal truncated
        for rel, dir_fd, name, _ in _matching_files(root, file_glob):
            try:
                # Stream line-by-line so a large file doesn't load into memory.
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
                with os.fdopen(fd, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, start=1):
                        line = line.rstrip("\n")
                        if regex.search(line):
                            if len(line) > _MAX_GREP_LINE_CHARS:
                                line = line[:_MAX_GREP_LINE_CHARS] + "…[line truncated]"
                            matches.append(GrepMatch(path=rel, line=i, text=line))
                            if len(matches) >= _MAX_GREP_MATCHES:
                                truncated = True
                                return
            except OSError:
                continue

    await asyncio.to_thread(_scan)
    return GrepResult(matches=matches, truncated=truncated)


@tool_spec(LOCAL_READ, tags=_CORE_CUSTOM_TAGS)
async def glob(
    pattern: Annotated[
        str,
        Field(description="Glob pattern (e.g. '**/*.py', 'src/**/*.json')."),
    ],
    ctx: Context,
) -> GlobResult:
    """List workspace files matching the glob, sorted by mtime (newest first).

    Returns files only — directories are excluded.
    """
    state = _caller(ctx)
    root, pattern = _scan_root(state, pattern)

    def _scan() -> tuple[list[str], bool]:
        found = sorted(_matching_files(root, pattern), key=lambda f: f.mtime, reverse=True)
        return [f.rel for f in found[:_MAX_GLOB_RESULTS]], len(found) > _MAX_GLOB_RESULTS

    matched, truncated = await asyncio.to_thread(_scan)
    return GlobResult(paths=matched, truncated=truncated)


class _Match(NamedTuple):
    rel: str  # relative to the walk's root
    dir_fd: int  # open until the next match
    name: str
    mtime: float


def _matching_files(root: Path, pattern: str) -> Iterator[_Match]:
    """Each regular file under ``root`` whose path matches the glob ``pattern``. Walked by
    directory fd from the pattern's literal leading dirs, no deeper than it can match,
    never following a symlink, so one an agent swaps in leads nowhere."""
    parts = PurePath(pattern).parts
    prefix = list(itertools.takewhile(lambda part: not _GLOB_CHARS & set(part), parts[:-1]))
    try:
        top = open_dir_beneath(root, root.joinpath(*prefix))
    except OSError:  # no such dir, or not within root
        return
    try:
        for dirpath, dirnames, names, dir_fd in os.fwalk(".", dir_fd=top, follow_symlinks=False):
            rel_dir = PurePath(*prefix, dirpath)
            dirnames.sort()
            if "**" not in parts and len(rel_dir.parts) >= len(parts) - 1:
                dirnames.clear()
            for name in sorted(names):
                rel = rel_dir / name
                if not rel.full_match(pattern):
                    continue
                try:
                    st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                except OSError:  # removed since the listing
                    continue
                if stat.S_ISREG(st.st_mode):
                    yield _Match(rel.as_posix(), dir_fd, name, st.st_mtime)
    finally:
        os.close(top)


def _reject_escape_glob(pattern: str) -> None:
    if not pattern or pattern.startswith(("/", "../")):
        raise ToolError(f"Glob {pattern!r} would escape the workspace")
    parts = pattern.replace("\\", "/").split("/")
    if any(p == ".." for p in parts):
        raise ToolError(f"Glob {pattern!r} contains '..' segment")


# ── Registration tuple ──────────────────────────────────────────────────────


AGENT_BUILTIN_TOOLS: tuple[Callable[..., Any], ...] = (
    bash,
    read_file,
    write_file,
    edit_file,
    grep,
    glob,
)
# The read tools, and the shell, by name.
READ_TOOL_NAMES: tuple[str, ...] = (read_file.__name__, grep.__name__, glob.__name__)
SHELL_TOOL_NAME = bash.__name__
