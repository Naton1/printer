"""Direct unit tests for the agent built-in MCP tools.

The tools read their caller from a ``ctx.lifespan_context`` that isn't a
``UnifiedResources`` as a state, verbatim. That lets most tests drive them with a
``SimpleNamespace`` state and a patched workspace dir, with no HTTP server in the
loop; the last ones go through the real HTTP path a run takes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

from printer.support import paths
from printer.support.sandbox import TMP_GUIDANCE, Spawn
from printer.support.types import AgentRole
from tests.helpers import make_settings


def _make_ctx(
    workspaces_dir: Path, *, unrestricted: bool = False, role: AgentRole = AgentRole.AGENT
) -> tuple[Any, Path]:
    """Return ``(ctx, workspace_for_session)``. ``ctx.lifespan_context`` is the state."""
    state = SimpleNamespace(
        session_id="test-session",
        unrestricted=unrestricted,
        role=role,
        # get_lifespan_resources(ctx) returns this same namespace in test mode;
        # bash reads mcp_http_url off it to inject PRINTER_MCP_URL, and settings for its spawn.
        mcp_http_url="http://127.0.0.1:8080/mcp/",
        settings=make_settings(),
    )
    ctx = SimpleNamespace(lifespan_context=state)
    workspace = workspaces_dir / state.session_id
    return ctx, workspace


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect ``ensure_session_workspace`` under ``tmp_path``.

    ``printer.support.paths.WORKSPACES_DIR`` is evaluated at import, so patching
    ``Path.home`` after the fact does nothing — patch the resolved constant
    directly.
    """
    monkeypatch.setattr("printer.support.paths.WORKSPACES_DIR", tmp_path / "workspaces")
    return tmp_path / "workspaces"


# ── bash ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_bash_runs_simple_command(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await bash(command="echo hello", ctx=ctx)
    assert result.exit_code == 0
    assert result.stdout.strip() == "hello"
    assert result.timed_out is False


@pytest.mark.asyncio
async def test_bash_runs_through_its_spawn(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Confined, the shell starts through the shim; a refusal comes back as its stderr."""
    from printer.mcp.tools.meta.agent_builtins import bash

    refused = Spawn(confined=True, rw=(home / "missing",))
    monkeypatch.setattr(
        "printer.mcp.tools.meta.agent_builtins.agent_spawn", lambda *_, **__: refused
    )
    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await bash(command="echo ran", ctx=ctx)
    assert result.exit_code == 126
    assert result.stdout == ""
    assert result.stderr.startswith("landlock: ")


@pytest.mark.asyncio
async def test_bash_points_a_tmp_denial_at_tmpdir(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    denied = "echo '/bin/sh: 1: cannot create /tmp/x.py: Permission denied' >&2"
    result = await bash(command=denied, ctx=ctx)
    assert result.stderr.splitlines()[-1] == TMP_GUIDANCE
    assert TMP_GUIDANCE not in (await bash(command="echo ok >&2", ctx=ctx)).stderr


@pytest.mark.asyncio
async def test_bash_timeout_kills_process_group(home: Path) -> None:
    """A short timeout returns timed_out=True; the new process-group kill
    means a backgrounded ``sleep & wait`` doesn't outlive the timeout."""
    from printer.mcp.tools.meta.agent_builtins import bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await bash(
        command="sleep 30 & wait",
        ctx=ctx,
        timeout_seconds=0.5,
    )
    assert result.timed_out is True
    assert result.exit_code == -1
    assert "[command timed out]" in result.stderr


@pytest.mark.asyncio
async def test_bash_timeout_keeps_partial_output(home: Path) -> None:
    """Output written before the timeout survives it, on both streams."""
    from printer.mcp.tools.meta.agent_builtins import bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await bash(
        command="echo partial-out; echo partial-err 1>&2; sleep 30",
        ctx=ctx,
        timeout_seconds=0.5,
    )
    assert result.timed_out is True
    assert "partial-out" in result.stdout
    # echo's own trailing newline is preserved; the marker follows on its own line.
    assert result.stderr == "partial-err\n\n[command timed out]"


@pytest.mark.asyncio
async def test_bash_injects_mcp_url(home: Path) -> None:
    """PRINTER_MCP_URL is injected from the request's lifespan resources so
    workspace scripts (mcp_tools.py) can call back into the server."""
    from printer.mcp.tools.meta.agent_builtins import bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await bash(command="printenv PRINTER_MCP_URL", ctx=ctx)
    assert result.exit_code == 0
    assert result.stdout.strip() == "http://127.0.0.1:8080/mcp/"


@pytest.mark.asyncio
async def test_bash_injects_mcp_token(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PRINTER_MCP_TOKEN is the current request's bearer (None outside HTTP)."""
    import printer.mcp.tools.meta.agent_builtins as ab

    monkeypatch.setattr(ab, "bearer_token_from_request", lambda: "tok-abc")
    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await ab.bash(command="printenv PRINTER_MCP_TOKEN", ctx=ctx)
    assert result.stdout.strip() == "tok-abc"


@pytest.mark.asyncio
async def test_bash_strips_secrets_but_keeps_host_env(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's shell runs in the server process; broker/provider secrets
    must be stripped (as the CLI harnesses do) while ordinary host vars pass."""
    from printer.mcp.tools.meta.agent_builtins import bash

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("PRINTER_TEST_KEEP", "keepme")
    ctx, _ = _make_ctx(home, unrestricted=True)

    stripped = await bash(command="printenv ANTHROPIC_API_KEY || echo MISSING", ctx=ctx)
    assert "sk-secret" not in stripped.stdout
    assert "MISSING" in stripped.stdout

    kept = await bash(command="printenv PRINTER_TEST_KEEP", ctx=ctx)
    assert kept.stdout.strip() == "keepme"
    path = await bash(command="printenv PATH", ctx=ctx)
    assert path.stdout.strip()


@pytest.mark.asyncio
async def test_bash_mcp_tools_connect_no_longer_keyerrors(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for the prod KeyError: a workspace script importing the
    seeded mcp_tools.py resolves the connection from the injected env."""
    import sys

    import printer.mcp.tools.meta.agent_builtins as ab
    from printer.support.paths import seed_mcp_tools

    monkeypatch.setattr(ab, "bearer_token_from_request", lambda: "tok-abc")
    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    seed_mcp_tools(ws)

    result = await ab.bash(
        command=(
            f"{sys.executable} -c 'from mcp_tools import connect; print(type(connect()).__name__)'"
        ),
        ctx=ctx,
    )
    assert result.exit_code == 0, result.stderr
    assert "Client" in result.stdout


@pytest.mark.asyncio
async def test_bash_caps_oversized_stdout_and_kills(home: Path) -> None:
    """Memory-bounded reads: a process that emits >cap bytes is killed and the
    stdout is capped at the limit with a 'process killed' marker."""
    import sys

    from printer.mcp.tools.meta.agent_builtins import _MAX_BASH_OUTPUT_BYTES, bash

    ctx, _ = _make_ctx(home, unrestricted=True)
    extra_bytes = _MAX_BASH_OUTPUT_BYTES + 500_000
    result = await bash(
        command=(
            f"{sys.executable} -c \"import sys; sys.stdout.buffer.write(b'x' * {extra_bytes})\""
        ),
        ctx=ctx,
        timeout_seconds=10.0,
    )
    assert result.timed_out is False
    assert len(result.stdout.encode()) <= _MAX_BASH_OUTPUT_BYTES + 200
    assert "process killed" in result.stdout


# ── read_file ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_read_file_returns_numbered_lines(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "a.txt").write_text("alpha\nbeta\ngamma\n")
    result = await read_file(path="a.txt", ctx=ctx)
    assert "     1\talpha" in result
    assert "     3\tgamma" in result
    assert result.rstrip().endswith("[file: 3 lines total]")


@pytest.mark.asyncio
async def test_read_file_paging_offset_and_limit(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "big.txt").write_text("\n".join(f"L{i}" for i in range(10)))
    result = await read_file(path="big.txt", ctx=ctx, line_offset=5, line_limit=2)
    # 0-based offset → file lines 6 and 7 displayed with their original numbers.
    assert "     6\tL5" in result
    assert "     7\tL6" in result
    assert "L7" not in result
    assert "[showing lines 6-7 of 10]" in result


@pytest.mark.asyncio
async def test_read_file_missing_raises(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, _ = _make_ctx(home)
    with pytest.raises(ToolError, match="doesn't exist"):
        await read_file(path="ghost.txt", ctx=ctx)


@pytest.mark.asyncio
async def test_read_file_rejects_workspace_escape(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, _ = _make_ctx(home)
    with pytest.raises(ToolError, match="outside workspace"):
        await read_file(path="../../etc/passwd", ctx=ctx)


@pytest.mark.asyncio
async def test_read_file_rejects_symlink_escape(home: Path, tmp_path: Path) -> None:
    """A symlink inside the workspace pointing OUT must be rejected on resolve."""
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("nope")
    (ws / "link").symlink_to(outside)
    with pytest.raises(ToolError, match="outside workspace"):
        await read_file(path="link/secret.txt", ctx=ctx)


@pytest.mark.asyncio
async def test_read_file_pages_through_large_files(home: Path) -> None:
    """Files bigger than the old 10MB cap must still be readable via paging."""
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    big = ws / "big.log"
    # ~12 MB — over the prior 10 MB byte cap, but normal lines paged easily.
    line = "x" * 1023 + "\n"
    with big.open("w", encoding="utf-8") as f:
        for _ in range(12_000):
            f.write(line)
    result = await read_file(path="big.log", ctx=ctx, line_offset=10, line_limit=5)
    assert "[showing lines 11-15 of 12000]" in result
    # Lines 11-15 (1-based on the wire), tab-separated.
    assert "    11\t" in result
    assert "    15\t" in result
    assert "    16\t" not in result


@pytest.mark.asyncio
async def test_read_file_empty_file(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "empty.txt").write_text("")
    result = await read_file(path="empty.txt", ctx=ctx)
    assert result == "[file: empty]"


@pytest.mark.asyncio
async def test_read_file_offset_past_end(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import read_file

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "three.txt").write_text("a\nb\nc\n")
    result = await read_file(path="three.txt", ctx=ctx, line_offset=50)
    assert result == "[file: 3 lines total; offset 50 past end]"


def test_format_read_result_branches() -> None:
    from printer.mcp.tools.meta.agent_builtins import _format_read_result

    # Full file shown from the start → total count.
    assert _format_read_result("     1\ta", 1, 0, 2000) == "     1\ta\n[file: 1 lines total]"
    # A window that doesn't reach the end → range note.
    assert _format_read_result("    11\tx", 50, 10, 5) == "    11\tx\n[showing lines 11-15 of 50]"
    # Empty file → no body, just the marker.
    assert _format_read_result("", 0, 0, 2000) == "[file: empty]"
    # Offset past the end → no body, past-end marker.
    assert _format_read_result("", 3, 50, 2000) == "[file: 3 lines total; offset 50 past end]"


# ── write_file ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_write_file_creates_with_parents(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import write_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    result = await write_file(path="sub/dir/note.md", content="hi", ctx=ctx)
    assert result.created is True
    assert result.bytes_written == 2
    assert (ws / "sub" / "dir" / "note.md").read_text() == "hi"


@pytest.mark.asyncio
async def test_write_file_overwrites_existing(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import write_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "f.txt").write_text("old")
    result = await write_file(path="f.txt", content="new", ctx=ctx)
    assert result.created is False
    assert (ws / "f.txt").read_text() == "new"


# ── edit_file ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_edit_file_rejects_empty_old_string(home: Path) -> None:
    """Without this guard, ``replace_all=True`` would insert ``new_string``
    between every character (Python ``str.replace`` semantics)."""
    from printer.mcp.tools.meta.agent_builtins import edit_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "f.txt").write_text("hello")
    with pytest.raises(ToolError, match="non-empty"):
        await edit_file(path="f.txt", old_string="", new_string="X", ctx=ctx)


@pytest.mark.asyncio
async def test_edit_file_rejects_identical_strings(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import edit_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "f.txt").write_text("hello")
    with pytest.raises(ToolError, match="identical"):
        await edit_file(path="f.txt", old_string="hello", new_string="hello", ctx=ctx)


@pytest.mark.asyncio
async def test_edit_file_single_match(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import edit_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "f.txt").write_text("alpha\nbeta\n")
    result = await edit_file(path="f.txt", old_string="beta", new_string="BETA", ctx=ctx)
    assert result.replacements == 1
    assert (ws / "f.txt").read_text() == "alpha\nBETA\n"


@pytest.mark.asyncio
async def test_edit_file_multi_match_requires_replace_all(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import edit_file

    ctx, ws = _make_ctx(home, unrestricted=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "f.txt").write_text("ab ab ab")
    with pytest.raises(ToolError, match="3 times"):
        await edit_file(path="f.txt", old_string="ab", new_string="XY", ctx=ctx)
    result = await edit_file(
        path="f.txt", old_string="ab", new_string="XY", ctx=ctx, replace_all=True
    )
    assert result.replacements == 3
    assert (ws / "f.txt").read_text() == "XY XY XY"


# ── grep ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_grep_finds_matches_with_line_numbers(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import grep

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "a.py").write_text("def foo():\n    return 1\n\ndef bar():\n    return 2\n")
    (ws / "sub").mkdir()
    (ws / "sub" / "b.py").write_text("def baz(): ...\n")  # bare *.py: the root only
    result = await grep(pattern=r"^def ", ctx=ctx, file_glob="*.py")
    assert result.truncated is False
    assert {(m.path, m.line) for m in result.matches} == {("a.py", 1), ("a.py", 4)}


@pytest.mark.asyncio
async def test_grep_truncates_long_match_lines(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import _MAX_GREP_LINE_CHARS, grep

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "huge.txt").write_text("MATCH" + "X" * 5000)
    result = await grep(pattern="MATCH", ctx=ctx, file_glob="*.txt")
    assert len(result.matches) == 1
    assert result.matches[0].text.endswith("[line truncated]")
    assert len(result.matches[0].text) < _MAX_GREP_LINE_CHARS + 50


@pytest.mark.asyncio
async def test_grep_invalid_regex_raises(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import grep

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "a.txt").write_text("hi")
    with pytest.raises(ToolError, match="Invalid regex"):
        await grep(pattern="[unclosed", ctx=ctx)


# ── glob ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_glob_sorts_by_mtime_newest_first(home: Path) -> None:
    import os

    from printer.mcp.tools.meta.agent_builtins import glob

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    older = ws / "old.txt"
    newer = ws / "new.txt"
    older.write_text("o")
    newer.write_text("n")
    # Force older to be older.
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    result = await glob(pattern="*.txt", ctx=ctx)
    assert result.paths == ["new.txt", "old.txt"]


@pytest.mark.asyncio
async def test_grep_and_glob_never_follow_a_symlink(home: Path, tmp_path: Path) -> None:
    """A symlinked file or directory, in-tree or out, is neither listed nor searched."""
    from printer.mcp.tools.meta.agent_builtins import glob, grep

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True)
    (ws / "real.txt").write_text("needle")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("needle")
    (ws / "out").symlink_to(tmp_path / "outside")
    (ws / "link.txt").symlink_to(ws / "real.txt")
    assert (await glob(pattern="**/*", ctx=ctx)).paths == ["real.txt"]
    assert (await glob(pattern="out/*.txt", ctx=ctx)).paths == []
    assert [m.path for m in (await grep(pattern="needle", ctx=ctx)).matches] == ["real.txt"]


def _swap_after_resolve(monkeypatch: pytest.MonkeyPatch, swap: Any) -> None:
    """Run ``swap`` between a file tool's resolve and its no-follow open."""
    resolve = paths._parts_beneath

    def resolve_then_swap(root: Path, path: Path) -> tuple[Path, tuple[str, ...]]:
        parts = resolve(root, path)
        swap()
        return parts

    monkeypatch.setattr(paths, "_parts_beneath", resolve_then_swap)


@pytest.mark.parametrize("tool", ["read_file", "write_file", "edit_file"])
@pytest.mark.asyncio
async def test_a_dir_swapped_for_a_symlink_fails_the_file_tool(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """The race the open beneath closes: the tool errors, and nothing outside changes."""
    from printer.mcp.tools.meta import agent_builtins

    ctx, ws = _make_ctx(home, unrestricted=True)
    (ws / "a").mkdir(parents=True)
    (ws / "a" / "f.txt").write_text("inside")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "f.txt").write_text("outside")

    def swap() -> None:
        (ws / "a").rename(ws / "a_real")
        (ws / "a").symlink_to(tmp_path / "outside")

    _swap_after_resolve(monkeypatch, swap)
    calls = {
        "read_file": lambda: agent_builtins.read_file(path="a/f.txt", ctx=ctx),
        "write_file": lambda: agent_builtins.write_file(path="a/f.txt", content="x", ctx=ctx),
        "edit_file": lambda: agent_builtins.edit_file(
            path="a/f.txt", old_string="inside", new_string="x", ctx=ctx
        ),
    }
    with pytest.raises(ToolError, match=r"Cannot (open|create)"):
        await calls[tool]()
    assert (tmp_path / "outside" / "f.txt").read_text() == "outside"


@pytest.mark.asyncio
async def test_glob_excludes_directories(home: Path) -> None:
    """``glob`` returns files only — directories are excluded."""
    from printer.mcp.tools.meta.agent_builtins import glob

    ctx, ws = _make_ctx(home)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "subdir").mkdir()
    (ws / "subdir" / "file.txt").write_text("x")
    (ws / "top.txt").write_text("y")
    result = await glob(pattern="**/*", ctx=ctx)
    assert "subdir" not in result.paths
    assert "top.txt" in result.paths
    assert "subdir/file.txt" in result.paths


# ── source-tree read access (unrestricted only) ─────────────────────────────


@pytest.mark.asyncio
async def test_read_file_source_tree_when_unrestricted(home: Path) -> None:
    """Absolute paths under the deployment's source tree read on unrestricted
    deployments — the codebase subagent's advertised source access was
    unreachable through the MCP builtins."""
    from printer.mcp.tools.meta.agent_builtins import read_file
    from printer.support.paths import PROJECT_ROOT

    target = PROJECT_ROOT / "src" / "printer" / "support" / "paths.py"
    ctx, _ = _make_ctx(home, unrestricted=True)
    out = await read_file(path=str(target), ctx=ctx)
    assert "PROJECT_ROOT" in out


@pytest.mark.asyncio
async def test_restricted_reads_the_source_directories_not_the_checkout_root(home: Path) -> None:
    """Restricted, the package, docs/, docker/ and strategies/ read, as a restricted
    Claude run's do from source; the checkout's root, which holds .env, doesn't."""
    from printer.mcp.tools.meta.agent_builtins import read_file
    from printer.support.paths import PROJECT_ROOT

    ctx, _ = _make_ctx(home, unrestricted=False)
    source = PROJECT_ROOT / "src" / "printer" / "support" / "paths.py"
    assert "PROJECT_ROOT" in await read_file(path=str(source), ctx=ctx)
    with pytest.raises(ToolError, match="outside workspace"):
        await read_file(path=str(PROJECT_ROOT / "pyproject.toml"), ctx=ctx)


@pytest.mark.asyncio
async def test_write_tools_never_reach_source_tree(home: Path) -> None:
    """The source escape hatch is read-only — writes stay workspace-scoped
    even on unrestricted deployments."""
    from printer.mcp.tools.meta.agent_builtins import write_file
    from printer.support.paths import PROJECT_ROOT

    target = PROJECT_ROOT / "src" / "printer" / "support" / "paths.py"
    ctx, _ = _make_ctx(home, unrestricted=True)
    with pytest.raises(ToolError, match="outside workspace"):
        await write_file(path=str(target), content="clobbered", ctx=ctx)


@pytest.mark.asyncio
async def test_glob_source_tree_when_unrestricted(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import glob
    from printer.support.paths import PROJECT_ROOT

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await glob(pattern=f"{PROJECT_ROOT}/src/printer/support/pa*.py", ctx=ctx)
    assert any(p.endswith("paths.py") for p in result.paths)


@pytest.mark.asyncio
async def test_restricted_glob_stays_out_of_the_checkout_root(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import glob
    from printer.support.paths import PROJECT_ROOT

    ctx, _ = _make_ctx(home, unrestricted=False)
    found = await glob(pattern=f"{PROJECT_ROOT}/src/printer/support/pa*.py", ctx=ctx)
    assert any(p.endswith("paths.py") for p in found.paths)
    with pytest.raises(ToolError, match="escape the workspace"):
        await glob(pattern=f"{PROJECT_ROOT}/*.toml", ctx=ctx)


@pytest.mark.asyncio
async def test_grep_source_tree_when_unrestricted(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import grep
    from printer.support.paths import PROJECT_ROOT

    ctx, _ = _make_ctx(home, unrestricted=True)
    result = await grep(
        pattern="PROJECT_ROOT = ",
        ctx=ctx,
        file_glob=f"{PROJECT_ROOT}/src/printer/support/paths.py",
    )
    assert any("PROJECT_ROOT" in m.text for m in result.matches)


@pytest.mark.asyncio
async def test_grep_absolute_outside_source_still_rejected(home: Path) -> None:
    from printer.mcp.tools.meta.agent_builtins import grep

    ctx, _ = _make_ctx(home, unrestricted=True)
    with pytest.raises(ToolError, match="escape the workspace"):
        await grep(pattern="root", ctx=ctx, file_glob="/etc/*")


# ── the ops monitor's reach: what a run of its role reads ────────────────────


@pytest.fixture
def layout(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A checkout and a user's HOME as from source: readable source, docs and logs, and
    canaries the ops monitor must not read."""
    checkout = tmp_path / "checkout"
    package = checkout / "src" / "printer"
    package.mkdir(parents=True)
    (package / "mod.py").write_text("SOURCE-OK\n")
    docs = checkout / "docs"
    docs.mkdir()
    (docs / "architecture.md").write_text("DOCS-OK\n")
    for name in ("docker", "strategies"):
        (checkout / name).mkdir()
    (checkout / ".env").write_text("CANARY-DOTENV\n")
    user = tmp_path / "user"
    (user / ".ssh").mkdir(parents=True)
    (user / ".ssh" / "id_ed25519").write_text("CANARY-SSH\n")
    state = user / ".printer"
    logs = state / "logs"
    logs.mkdir(parents=True)
    (logs / "printer.log").write_text("LOG-OK reconcile_failed\n")
    (state / "printer.db").write_text("CANARY-DB\n")
    (state / "auth").mkdir()
    (state / "auth" / "openai.json").write_text("CANARY-AUTH\n")
    other = home / "other-session"
    other.mkdir(parents=True)
    (other / "notes.txt").write_text("CANARY-WORKSPACE\n")
    (docs / "link.env").symlink_to(checkout / ".env")
    (docs / "keys").symlink_to(user / ".ssh")
    monkeypatch.setattr("printer.support.paths.PROJECT_ROOT", checkout)
    monkeypatch.setattr(
        "printer.support.paths.SOURCE_DIRS",
        (package, docs, checkout / "docker", checkout / "strategies"),
    )
    monkeypatch.setattr("printer.support.paths.LOG_DIR", logs)
    monkeypatch.setattr("printer.support.paths.DB_PATH", state / "printer.db")
    return SimpleNamespace(
        checkout=checkout, package=package, docs=docs, user=user, state=state, logs=logs
    )


def _canaries(layout: SimpleNamespace) -> list[str]:
    """Each canary, by every way of naming it."""
    return [
        str(layout.checkout / ".env"),
        f"{layout.package}/../../.env",
        str(layout.docs / "link.env"),
        str(layout.docs / "keys" / "id_ed25519"),
        str(layout.user / ".ssh" / "id_ed25519"),
        str(layout.state / "printer.db"),
        str(layout.state / "auth" / "openai.json"),
        "../other-session/notes.txt",
    ]


@pytest.mark.asyncio
async def test_from_source_the_ops_monitor_reads_only_what_its_runs_read(
    home: Path, layout: SimpleNamespace
) -> None:
    """The roots a run of its role reads from source (``file_reads``): its workspace,
    the package, docs/, docker/, strategies/ and the logs. Never the checkout's root
    with its .env, HOME, Printer's state, or another session's workspace."""
    from printer.mcp.tools.meta.agent_builtins import glob, grep, read_file

    ops, _ = _make_ctx(home, role=AgentRole.OPS_MONITOR)
    assert "SOURCE-OK" in await read_file(path=str(layout.package / "mod.py"), ctx=ops)
    assert "DOCS-OK" in await read_file(path=str(layout.docs / "architecture.md"), ctx=ops)
    assert "LOG-OK" in await read_file(path=str(layout.logs / "printer.log"), ctx=ops)
    found = await grep(pattern="reconcile_failed", ctx=ops, file_glob=f"{layout.logs}/*.log")
    assert [m.path for m in found.matches] == ["printer.log"]
    for path in _canaries(layout):
        with pytest.raises(ToolError) as refused:
            await read_file(path=path, ctx=ops)
        assert "CANARY" not in str(refused.value)
    for pattern in (
        f"{layout.checkout}/*",
        f"{layout.docs}/../.env",
        f"{layout.state}/**/*",
        f"{layout.user}/.ssh/*",
        f"{home}/**/*",
    ):
        with pytest.raises(ToolError):
            await grep(pattern="CANARY", ctx=ops, file_glob=pattern)
        with pytest.raises(ToolError):
            await glob(pattern=pattern, ctx=ops)
    # A symlink inside a root leads nowhere.
    walked = await grep(pattern="CANARY", ctx=ops, file_glob=f"{layout.docs}/**/*")
    assert walked.matches == []
    assert "link.env" not in (await glob(pattern=f"{layout.docs}/**/*", ctx=ops)).paths


@pytest.mark.asyncio
async def test_in_the_container_the_ops_monitor_reads_what_its_row_does(
    home: Path, layout: SimpleNamespace
) -> None:
    """Confined, its row's reads (Printer's install, the logs, every workspace), as the
    Claude CLI's read tools under that row; Landlock reaches no further."""
    from printer.mcp.tools.meta.agent_builtins import read_file

    ops, _ = _make_ctx(home, role=AgentRole.OPS_MONITOR)
    ops.lifespan_context.settings.enable_agent_sandbox()
    assert "LOG-OK" in await read_file(path=str(layout.logs / "printer.log"), ctx=ops)
    other = "../other-session/notes.txt"
    assert "CANARY-WORKSPACE" in await read_file(path=str(home / other[3:]), ctx=ops)
    assert "SOURCE-OK" in await read_file(path=str(layout.package / "mod.py"), ctx=ops)
    for path in (layout.user / ".ssh" / "id_ed25519", layout.state / "auth" / "openai.json"):
        with pytest.raises(ToolError):
            await read_file(path=str(path), ctx=ops)


@pytest.mark.parametrize("subagent", ["", "codebase"], ids=["agent", "codebase-subagent"])
@pytest.mark.asyncio
async def test_from_source_a_restricted_run_reads_the_source_and_no_canary(
    home: Path, layout: SimpleNamespace, subagent: str
) -> None:
    """A restricted custom_openai agent, and its codebase subagent, read the package,
    docs/, docker/ and strategies/ as a restricted Claude run does from source; never
    the checkout's root with its .env, HOME, Printer's state, the logs, or another
    session's workspace."""
    from printer.mcp.tools.meta.agent_builtins import glob, grep, read_file

    agent, _ = _make_ctx(home)
    agent.lifespan_context.subagent_name = subagent
    assert "SOURCE-OK" in await read_file(path=str(layout.package / "mod.py"), ctx=agent)
    assert "DOCS-OK" in await read_file(path=str(layout.docs / "architecture.md"), ctx=agent)
    found = await grep(pattern="SOURCE-OK", ctx=agent, file_glob=f"{layout.package}/**/*.py")
    assert [m.path for m in found.matches] == ["mod.py"]
    for path in [*_canaries(layout), str(layout.logs / "printer.log")]:
        with pytest.raises(ToolError) as refused:
            await read_file(path=path, ctx=agent)
        assert "CANARY" not in str(refused.value)
    for pattern in (
        f"{layout.checkout}/*",
        f"{layout.docs}/../.env",
        f"{layout.state}/**/*",
        f"{layout.user}/.ssh/*",
        f"{home}/**/*",
    ):
        with pytest.raises(ToolError):
            await grep(pattern="CANARY", ctx=agent, file_glob=pattern)
        with pytest.raises(ToolError):
            await glob(pattern=pattern, ctx=agent)
    walked = await grep(pattern="CANARY", ctx=agent, file_glob=f"{layout.docs}/**/*")
    assert walked.matches == []
    assert "link.env" not in (await glob(pattern=f"{layout.docs}/**/*", ctx=agent)).paths


@pytest.mark.asyncio
async def test_another_role_reads_only_its_workspace(home: Path, layout: SimpleNamespace) -> None:
    from printer.mcp.tools.meta.agent_builtins import grep, read_file

    agent, _ = _make_ctx(home)
    with pytest.raises(ToolError, match="outside workspace"):
        await read_file(path=str(layout.logs / "printer.log"), ctx=agent)
    with pytest.raises(ToolError, match="escape the workspace"):
        await grep(pattern="LOG-OK", ctx=agent, file_glob=f"{layout.logs}/*.log")


@pytest.mark.asyncio
async def test_the_ops_monitor_writes_nothing_outside_its_workspace(
    home: Path, layout: SimpleNamespace
) -> None:
    from printer.mcp.tools.meta.agent_builtins import write_file

    ops, _ = _make_ctx(home, unrestricted=True, role=AgentRole.OPS_MONITOR)
    with pytest.raises(ToolError, match="outside workspace"):
        await write_file(path=str(layout.logs / "printer.log"), content="clobbered", ctx=ops)


@pytest.mark.asyncio
async def test_the_ops_monitor_s_shell_runs_under_its_row(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its sandbox row, as the Claude CLI's shell has: logs, the database and every
    workspace to read, its own workspace and HOME to write."""
    from printer.mcp.tools.meta import agent_builtins
    from printer.support import sandbox

    spawned: list[tuple[AgentRole, Path | None]] = []

    def spy(settings: Any, role: AgentRole, **kwargs: Any) -> Spawn:
        spawned.append((role, kwargs.get("run_workspace")))
        return sandbox.agent_spawn(settings, role, **kwargs)

    monkeypatch.setattr(agent_builtins, "agent_spawn", spy)
    ops, workspace = _make_ctx(home, unrestricted=True, role=AgentRole.OPS_MONITOR)
    assert (await agent_builtins.bash(command="echo hi", ctx=ops)).stdout == "hi\n"
    agent, _ = _make_ctx(home, unrestricted=True)
    await agent_builtins.bash(command="true", ctx=agent)
    assert spawned == [(AgentRole.OPS_MONITOR, workspace), (AgentRole.AGENT, workspace)]


# ── through the MCP HTTP path, as a run calls them ───────────────────────────


def _text(result: Any) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content)


@pytest.mark.parametrize("caller", ["ops_monitor", "ops_investigator"])
@pytest.mark.asyncio
async def test_over_http_the_ops_monitor_on_custom_openai_reads_and_runs_its_shell(
    home: Path, layout: SimpleNamespace, caller: str
) -> None:
    """Its context names no market: its file tools and shell work over the bearer a
    run holds, for it and for its subagent, and refuse every canary."""
    from printer.agents.background.ops_monitor import (
        OpsReport,
        _create_ops_harness,
        ops_run_context,
    )
    from printer.agents.subagents.effective import get_effective_subagents
    from printer.mcp.run_context import resolve_subagent_contexts
    from printer.support.types import AgentHarnessType
    from tests.agent_fakes import FakeOpenAIAuth
    from tests.golden_suite import bound_role_context
    from tests.helpers import (
        loopback_socket,
        mcp_client_roundtrip,
        production_mcp,
        running_mcp_server,
    )

    settings = make_settings()
    agent = _create_ops_harness(
        settings, AgentHarnessType.CUSTOM_OPENAI, openai_auth=FakeOpenAIAuth()
    )
    parent = bound_role_context(ops_run_context(agent, shell=True), OpsReport)
    async with production_mcp() as (mcp, registry, _store):
        tokens = {"ops_monitor": registry.register(parent, settings)}
        subagents, _ = resolve_subagent_contexts(
            registry,
            parent,
            get_effective_subagents(settings, role=AgentRole.OPS_MONITOR),
            settings=settings,
        )
        tokens |= {spec.name: spec.mcp_token for spec in subagents}

        async def calls(client: Any) -> None:
            async def read(path: str) -> Any:
                return await client.call_tool("read_file", {"path": path}, raise_on_error=False)

            for path, text in [
                (layout.package / "mod.py", "SOURCE-OK"),
                (layout.docs / "architecture.md", "DOCS-OK"),
                (layout.logs / "printer.log", "LOG-OK"),
            ]:
                result = await read(str(path))
                assert not result.is_error, _text(result)
                assert text in _text(result)
            found = await client.call_tool(
                "grep",
                {"pattern": "reconcile_failed", "file_glob": f"{layout.logs}/*.log"},
                raise_on_error=False,
            )
            assert "printer.log" in _text(found), _text(found)
            shell = await client.call_tool(
                "bash", {"command": "echo shell-ok"}, raise_on_error=False
            )
            assert "shell-ok" in _text(shell), _text(shell)
            for path in _canaries(layout):
                refused = await read(path)
                assert refused.is_error, path
                assert "CANARY" not in _text(refused)
            for pattern in (f"{layout.checkout}/*", f"{layout.state}/**/*"):
                for tool, args in (
                    ("grep", {"pattern": "CANARY", "file_glob": pattern}),
                    ("glob", {"pattern": pattern}),
                ):
                    refused = await client.call_tool(tool, args, raise_on_error=False)
                    assert refused.is_error, (tool, pattern)
                    assert "CANARY" not in _text(refused)

        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            await mcp_client_roundtrip(port, tokens[caller], calls)
