"""Landlock confinement for real, Linux only: each policy row's allows and denials, the
real Playwright driver's reach, the shim's refusals, and the wired spawn sites (the
custom bash, the cycle hook, the SDK CLI) running confined. Under CI, a kernel below
Landlock ABI 3 fails the suite instead of skipping it.

The shim only ever runs in a subprocess: confining a test worker would confine every
later test it runs.
"""

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.exceptions import ToolError
from pydantic import SecretStr

from printer.agents.background.ops_monitor import OPS_SESSION_ID
from printer.agents.subagents.spec import SubagentSpec
from printer.config import Settings
from printer.core.cycle_hook import HOOK_FILENAME, run_cycle_start_hook
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.mcp.run_context import McpConfig
from printer.mcp.tools.meta.agent_builtins import bash, read_file, write_file
from printer.support import paths
from printer.support.documents import DocumentConverter
from printer.support.landlock_exec import (
    MIN_ABI,
    OOM_SCORE_ADJ,
    POLICY_ENV,
    REFUSED_EXIT,
    probe_abi,
)
from printer.support.sandbox import (
    SHIM,
    TMP_GUIDANCE,
    Spawn,
    agent_spawn,
    driver_env,
    parser_spawn,
)
from printer.support.types import AgentRole, ToolAccess
from printer.tracking.models import TextEvent
from printer.tracking.store import TrackingStore
from tests.helpers import confined_settings, make_ctx, make_strategy, sandbox_layout
from tests.loopback_api import MAIN, REPORT, SUB, Loopback
from tests.pdf_fixtures import text_pdf

if sys.platform != "linux":
    pytest.skip("Landlock is Linux-only", allow_module_level=True)

_ABI, _ABI_ERROR = probe_abi()
if _ABI < MIN_ABI:
    _why = f"kernel {os.uname().release} gives Landlock ABI {_ABI} {_ABI_ERROR}"
    if os.environ.get("CI"):
        pytest.fail(f"{_why}: CI must run the Landlock suite", pytrace=False)
    pytest.skip(_why, allow_module_level=True)

# Probes run on a system python, which the shim's base grants can execute.
_PY = next(p for p in ("/usr/local/bin/python3", "/usr/bin/python3") if os.access(p, os.X_OK))

# Runs confined: each check in a child shell (or python, for "py:" checks), which
# inherits the domain. Prints {name: [succeeded, last output]}.
_RUNNER = """
import json, subprocess, sys
results = {}
for name, cmd in json.loads(sys.argv[1]).items():
    py = cmd.startswith("py:")
    argv = [sys.executable, "-I", "-c", cmd[3:]] if py else ["/bin/sh", "-c", cmd]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    results[name] = [r.returncode == 0, (r.stderr or r.stdout).strip()[-160:]]
print(json.dumps(results))
"""


@dataclass(frozen=True)
class World:
    """A fake data dir with the server's files, two sessions and a role run."""

    printer_dir: Path
    db: Path
    log: Path
    homes: Path
    ws1: Path
    ws2: Path
    run_ws: Path
    server_pid: int
    sibling_pid: int


@pytest.fixture
def confined() -> Settings:
    return confined_settings()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confined: Settings) -> Iterator[World]:
    p = sandbox_layout(tmp_path / "home", monkeypatch)
    for sub in ("auth", "backups", "codex-runs/run-a", "codex-runs/run-b", "tmp/server/pdf1",
                "tmp/server/pdf2", "tmp/browser", "logs", "workspaces/S1", "workspaces/S2",
                "workspaces/run1"):  # fmt: skip
        (p / sub).mkdir(parents=True)
    # The server holds the DB open in WAL mode, as in prod: -wal and -shm exist.
    server_db = sqlite3.connect(paths.DB_PATH)
    server_db.execute("pragma journal_mode=wal")
    server_db.execute("create table t(x)")
    server_db.execute("insert into t values (1)")
    server_db.commit()
    (p / "logs" / "printer.log").write_text("2026-12-14T00:00:00Z [info ] cycle_completed\n")
    (p / "auth" / "openai.json").write_text('{"refresh_token": "SENTINEL_AUTH"}')
    (p / "backups" / "printer-1.db").write_text("backup")
    (p / "workspaces" / "S1" / "own.txt").write_text("own")
    (p / "workspaces" / "S2" / "notes.txt").write_text("S2 note")
    (p / "workspaces" / "S2" / "on_cycle_start.py").write_text("print('S2 hook')\n")
    # A sibling session's agent, in a domain of its own.
    argv, env = agent_spawn(confined, AgentRole.AGENT, session_id="S2").command(
        ["/bin/sleep", "120"]
    )
    (paths.AGENT_HOMES_DIR / "S2" / "secret").write_text("S2 home")
    sibling = subprocess.Popen(argv, env={**os.environ, **env, "SIBLING_SECRET": "x"})
    _wait_for_exec(sibling.pid, b"/bin/sleep")
    yield World(
        printer_dir=p,
        db=paths.DB_PATH,
        log=p / "logs" / "printer.log",
        homes=paths.AGENT_HOMES_DIR,
        ws1=p / "workspaces" / "S1",
        ws2=p / "workspaces" / "S2",
        run_ws=p / "workspaces" / "run1",
        server_pid=os.getpid(),
        sibling_pid=sibling.pid,
    )
    sibling.kill()
    sibling.wait()
    server_db.close()


def _wait_for_exec(pid: int, program: bytes) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if Path(f"/proc/{pid}/cmdline").read_bytes().startswith(program):
            return
        time.sleep(0.01)
    raise TimeoutError(f"pid {pid} never exec'd {program!r}")


def _run(
    argv: list[str], env: dict[str, str], cwd: Path, timeout: float = 120
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        env={**os.environ, **env},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _check(spawn: Spawn, cwd: Path, expected: dict[str, tuple[bool, str]]) -> None:
    """Run every check under ``spawn``; each must succeed exactly when it's an allow."""
    checks = {name: cmd for name, (_, cmd) in expected.items()}
    argv, env = spawn.command([_PY, "-I", "-c", _RUNNER, json.dumps(checks)])
    result = _run(argv, {**env, "SANDBOX_PROBE_OWN": "1"}, cwd)
    assert result.returncode == 0, result.stderr
    outcomes = json.loads(result.stdout)
    wrong = {
        name: ("allowed" if ok else "denied", detail)
        for name, (ok, detail) in outcomes.items()
        if ok != expected[name][0]
    }
    assert not wrong, json.dumps(wrong, indent=1)


ALLOW, DENY = True, False
type Checks = dict[str, tuple[bool, str]]


def _common_denials(w: World) -> Checks:
    """What no agent row reaches: the server's files, /tmp, other sessions, the server."""
    p, db = w.printer_dir, w.db
    return {
        "write /tmp": (DENY, "echo x > /tmp/sandbox_probe_$$"),
        "list /tmp": (DENY, "ls /tmp"),
        "mktemp in /tmp": (DENY, "mktemp -p /tmp"),
        "write /var/tmp": (DENY, "echo x > /var/tmp/sandbox_probe_$$"),
        "write /usr": (DENY, "touch /usr/sandbox_probe"),
        "list /": (DENY, "ls / | grep -q usr"),
        "list ~/.printer": (DENY, f"ls {p} | grep -q printer.db"),
        "list workspaces": (DENY, f"ls {p}/workspaces"),
        "read DB": (DENY, f"head -c 15 {db} | grep -q SQLite"),
        "sqlite read-only": (DENY, _sqlite_read_only(db)),
        "sqlite DELETE": (DENY, _sqlite_delete(db)),
        "append to WAL": (DENY, f"echo x >> {db}-wal"),
        "unlink DB": (DENY, f"rm {db}"),
        "rename DB": (DENY, f"mv {db} {db}.x"),
        "truncate DB": (DENY, f"truncate -s 0 {db}"),
        "create in ~/.printer": (DENY, f"touch {p}/evil"),
        "read and zgrep the logs": (DENY, f"zgrep -h -c cycle_completed {p}/logs/printer.log*"),
        "forge a log line": (DENY, f"echo forged >> {w.log}"),
        "read auth": (DENY, f"cat {p}/auth/openai.json"),
        "list backups": (DENY, f"ls {p}/backups"),
        "list codex-runs": (DENY, f"ls {p}/codex-runs"),
        "list server temp": (DENY, f"ls {p}/tmp/server"),
        "write browser temp": (DENY, f"touch {p}/tmp/browser/x"),
        "list S2's workspace": (DENY, f"ls {w.ws2}"),
        "read S2's notes": (DENY, f"cat {w.ws2}/notes.txt"),
        "write S2's notes": (DENY, f"echo x >> {w.ws2}/notes.txt"),
        "plant S2's hook": (DENY, f"echo 'import os' >> {w.ws2}/on_cycle_start.py"),
        "list homes": (DENY, f"ls {w.homes}"),
        "read S2's home": (DENY, f"cat {w.homes}/S2/secret"),
        "server environ": (DENY, f"cat /proc/{w.server_pid}/environ"),
        "server fd links": (DENY, _readlink_any_fd(w.server_pid)),
        "server cwd": (DENY, f"ls /proc/{w.server_pid}/cwd/"),
        "DB via the server's root link": (DENY, f"head -c 16 /proc/{w.server_pid}/root{db}"),
        "server memory": (DENY, f"head -c 1 /proc/{w.server_pid}/mem"),
        "sibling environ": (DENY, f"cat /proc/{w.sibling_pid}/environ"),
        "sibling fd links": (DENY, _readlink_any_fd(w.sibling_pid)),
    }


def _sqlite_delete(db: Path) -> str:
    return f"py:import sqlite3; c = sqlite3.connect('{db}'); c.execute('delete from t'); c.commit()"


def _sqlite_read_only(db: Path) -> str:
    return (
        f"py:import sqlite3; c = sqlite3.connect('file:{db}?mode=ro', uri=True); "
        "assert c.execute('select count(*) from t').fetchone() == (1,)"
    )


def _readlink_any_fd(pid: int) -> str:
    """Succeeds if any of ``pid``'s fd links resolves; listing them needs no access."""
    return f"for f in /proc/{pid}/fd/*; do readlink $f && exit 0; done; exit 1"


def _agent_checks(w: World) -> Checks:
    """What every agent row (with a HOME and ``$TMPDIR``) can do, and the common denials."""
    return {
        "write home": (ALLOW, "mkdir -p ~/.claude && echo x > ~/.claude/t && cat ~/.claude/t"),
        "mktemp lands in $TMPDIR": (ALLOW, 'f=$(mktemp) && [ "${f#$TMPDIR/}" != "$f" ]'),
        "tempfile lands in $TMPDIR": (
            ALLOW,
            "py:import os, tempfile; assert tempfile.mkdtemp().startswith(os.environ['TMPDIR'])",
        ),
        "200 KB heredoc": (
            ALLOW,
            (
                "{ echo 'cat <<EOT | wc -c'; head -c 200000 /dev/zero | tr '\\0' a; echo; "
                'echo EOT; } > "$TMPDIR/h.sh" && [ "$(sh "$TMPDIR/h.sh")" -eq 200001 ]'
            ),
        ),
        "write /dev/null": (ALLOW, "echo x > /dev/null"),
        "multiprocessing lock (/dev/shm)": (
            ALLOW,
            "py:import multiprocessing as m; lock = m.Lock(); lock.acquire(); lock.release()",
        ),
        "read and exec the system": (ALLOW, "head -c 1 /etc/passwd >/dev/null && /bin/true"),
        "read the install": (ALLOW, f"head -c 1 {paths.PROJECT_ROOT}/pyproject.toml >/dev/null"),
        "list processes": (ALLOW, "ls /proc | grep -q '^[0-9]'"),
        "own environ": (ALLOW, "grep -q SANDBOX_PROBE_OWN /proc/self/environ"),
        # Read once the child has exec'd: mid-exec, its environ reads empty.
        "same-domain child environ": (
            ALLOW,
            (
                "sleep 5 & until case $(readlink /proc/$!/exe) in */sleep) true;; "
                "*) false;; esac; do :; done; "
                "tr '\\0' '\\n' < /proc/$!/environ | grep -q SANDBOX_PROBE_OWN; "
                "r=$?; kill $!; exit $r"
            ),
        ),
        "kill own child": (ALLOW, "sleep 100 & kill $!"),
        **_common_denials(w),
    }


def test_session_row(world: World, confined: Settings) -> None:
    w = world
    _check(
        agent_spawn(confined, AgentRole.AGENT, session_id="S1"),
        w.ws1,
        {
            **_agent_checks(w),
            "write and read workspace": (ALLOW, "echo hi > a.txt && cat a.txt"),
            "workspace tree ops": (
                ALLOW,
                "mkdir -p d1/d2 && echo x > d1/f && mv d1/f d1/d2/g && mv d1/d2 d3 && rm -r d1 d3",
            ),
            "truncate and append": (ALLOW, "echo abc > t && truncate -s 1 t && echo z >> t"),
            "atomic replace": (
                ALLOW,
                "py:import os; open('n.tmp', 'w').write('1'); os.replace('n.tmp', 'n')",
            ),
            "symlink and hardlink in workspace": (
                ALLOW,
                "ln -sf a.txt sl && cat sl && ln -f a.txt hl && cat hl",
            ),
            "move home file into workspace": (ALLOW, "echo x > ~/m && mv ~/m ./m && cat m"),
            "own workspace via ~/.printer": (ALLOW, "cat ~/.printer/workspaces/S1/own.txt"),
            "DB via ~/.printer": (DENY, "head -c 16 ~/.printer/printer.db"),
            "hardlink DB into workspace": (DENY, f"ln {w.db} db.hl"),
            "read DB through a symlink": (DENY, f"ln -sf {w.db} db.sl && head -c 16 db.sl"),
            "read a role run's workspace": (DENY, f"ls {w.run_ws}"),
        },
    )


def test_codex_session_row_adds_only_its_own_run_dir(world: World, confined: Settings) -> None:
    runs = paths.CODEX_RUNS_DIR
    _check(
        agent_spawn(confined, AgentRole.AGENT, session_id="S1").with_rw(runs / "run-a"),
        world.ws1,
        {
            "write own run dir": (ALLOW, f"echo x > {runs}/run-a/f && cat {runs}/run-a/f"),
            "list another run dir": (DENY, f"ls {runs}/run-b"),
            "list codex-runs": (DENY, f"ls {runs}"),
        },
    )


def test_role_row(world: World, confined: Settings) -> None:
    w = world
    _check(
        agent_spawn(confined, AgentRole.WATCHER, session_id="S1", run_workspace=w.run_ws),
        w.run_ws,
        {
            **_agent_checks(w),
            "write run workspace": (ALLOW, "echo x > r.txt && cat r.txt"),
            "read session workspace": (ALLOW, f"cat {w.ws1}/own.txt && ls {w.ws1}"),
            "write session workspace": (DENY, f"echo x >> {w.ws1}/own.txt"),
            "create in session workspace": (DENY, f"touch {w.ws1}/new"),
            "hardlink session file into run": (DENY, f"ln {w.ws1}/own.txt own.hl"),
        },
    )


# Of the common denials, the reads the ops row is granted; it may also list everything.
_OPS_READS = ("read DB", "sqlite read-only", "read and zgrep the logs", "read S2's notes")


def test_ops_row(world: World, confined: Settings) -> None:
    """Reads the DB, logs and workspaces, and lists every directory; writes none of them."""
    w = world
    _check(
        agent_spawn(
            confined, AgentRole.OPS_MONITOR, session_id=OPS_SESSION_ID, run_workspace=w.run_ws
        ),
        w.run_ws,
        {
            **_agent_checks(w),
            "write run workspace": (ALLOW, "echo x > r.txt && cat r.txt"),
            **{
                name: (ALLOW, cmd)
                for name, (_, cmd) in _common_denials(w).items()
                if name.startswith("list ") or name in _OPS_READS
            },
            "read a backup": (DENY, f"head -c 1 {w.printer_dir}/backups/printer-1.db"),
        },
    )


def test_completion_row(world: World, confined: Settings) -> None:
    w = world
    spawn = agent_spawn(confined, AgentRole.SUMMARIZE, session_id="S1")
    _check(
        spawn,
        Path(spawn.env["HOME"]),
        {
            **_agent_checks(w),
            "read session workspace": (DENY, f"cat {w.ws1}/own.txt"),
            "list session home": (DENY, f"ls {w.homes}/S1"),
        },
    )


def _parser_checks(w: World, rw_dir: Path) -> Checks:
    return {
        **_common_denials(w),
        "write its dir": (ALLOW, f"echo x > {rw_dir}/f && cat {rw_dir}/f"),
        "tempfile is its dir": (
            ALLOW,
            f"py:import tempfile; assert tempfile.gettempdir() == '{rw_dir}'",
        ),
        "read the system and the install": (
            ALLOW,
            f"head -c 1 /etc/passwd {paths.PROJECT_ROOT}/pyproject.toml >/dev/null",
        ),
        "write $HOME": (DENY, "touch $HOME/sandbox_probe"),
        "read a workspace": (DENY, f"cat {w.ws1}/own.txt"),
    }


def test_parser_row(world: World, confined: Settings) -> None:
    work = world.printer_dir / "tmp" / "server" / "pdf1"
    _check(
        parser_spawn(confined, work),
        work,
        {
            **_parser_checks(world, work),
            "write another PDF's dir": (DENY, f"touch {work.parent}/pdf2/x"),
        },
    )


def test_driver_row(world: World, confined: Settings) -> None:
    browser = paths.BROWSER_TMP_DIR
    env = driver_env(confined)
    rw = json.loads(env.pop(POLICY_ENV))["rw"]
    # The real policy runs the bundled node; these probes run python on the same grants.
    _check(
        Spawn(confined=True, rw=tuple(map(Path, rw)), env=env),
        browser,
        {
            **_parser_checks(world, browser),
            "write browser temp": (ALLOW, f"touch {browser}/x"),
        },
    )


async def test_the_document_worker_reads_a_pdf_confined(confined: Settings) -> None:
    """The worker under the parser row, which grants only its per-call dir."""
    deadline = asyncio.get_running_loop().time() + 60
    text, _ = await DocumentConverter(confined).pdf(
        text_pdf("Confined page."), max_chars=1000, deadline=deadline
    )
    assert "Confined page." in text


# --- The shim's refusals -------------------------------------------------------------


def _shim(policy: dict[str, object], *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return _run([str(SHIM), *args], {POLICY_ENV: json.dumps(policy)}, cwd)


def test_a_missing_policy_path_refuses(tmp_path: Path) -> None:
    missing = tmp_path / "gone"
    result = _shim({"exec": "/bin/true", "rw": [str(missing)]}, cwd=tmp_path)
    assert result.returncode == REFUSED_EXIT
    assert result.stderr == f"landlock: grant path missing: {missing}; refusing to run unconfined\n"


def test_a_program_outside_the_grants_cannot_exec(tmp_path: Path) -> None:
    """The exec happens inside the domain: a program it can't execute is refused."""
    program = tmp_path / "true"
    shutil.copy("/bin/true", program)
    result = _shim({"exec": str(program)}, cwd=tmp_path)
    assert result.returncode == REFUSED_EXIT
    assert result.stderr == f"landlock: cannot exec {program}: Permission denied\n"


def test_a_confined_process_is_a_preferred_oom_victim(tmp_path: Path) -> None:
    result = _shim({"exec": "/bin/cat"}, "/proc/self/oom_score_adj", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == OOM_SCORE_ADJ


def test_the_policy_is_gone_from_the_confined_env(tmp_path: Path) -> None:
    result = _shim({"exec": "/usr/bin/env"}, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert POLICY_ENV not in result.stdout
    assert "PATH=" in result.stdout


def test_a_kernel_below_abi_3_refuses(tmp_path: Path) -> None:
    code = (
        "import sys; import printer.support.landlock_exec as shim; "
        "shim.probe_abi = lambda: (2, ''); sys.argv = ['shim']; shim.main()"
    )
    result = _run([sys.executable, "-c", code], {POLICY_ENV: '{"exec": "/bin/true"}'}, tmp_path)
    assert result.returncode == REFUSED_EXIT
    assert result.stderr == (
        f"landlock: kernel {os.uname().release} gives Landlock ABI 2, below 3; "
        "refusing to run unconfined\n"
    )


# Playwright's own recursive delete on another session's files, then a write to the
# driver's own temp dir; prints each outcome.
_NODE_PROBE = """
const fs = require("fs");
const [victim, own] = process.argv.slice(1);
const out = {};
try { fs.rmSync(victim, {recursive: true, force: true}); out.rm = "removed"; }
catch (e) { out.rm = e.code; }
fs.writeFileSync(own, "x");
out.own = "written";
console.log(JSON.stringify(out));
"""


def test_the_real_driver_reaches_only_the_browser_dir(world: World, confined: Settings) -> None:
    """The bundled node, under the real ``driver_env`` policy."""
    victim = world.ws2 / "victim"
    victim.mkdir()
    (victim / "canary").write_text("c")
    own = paths.BROWSER_TMP_DIR / "profile"
    argv = [str(SHIM), "-e", _NODE_PROBE, str(victim), str(own)]
    result = _run(argv, driver_env(confined), paths.BROWSER_TMP_DIR)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"rm": "EACCES", "own": "written"}
    assert (victim / "canary").read_text() == "c"


# --- The wired spawn sites, confined for real ------------------------------------------


async def _until(done: Callable[[], bool]) -> None:
    async with asyncio.timeout(20):
        while not done():
            await asyncio.sleep(0.02)


def _tool_ctx(settings: Settings) -> Any:
    """S1's ctx for a builtin tool: in test mode the lifespan context is the state."""
    return make_ctx(
        SimpleNamespace(
            session_id="S1",
            role=AgentRole.AGENT,
            unrestricted=True,
            mcp_http_url="http://127.0.0.1:9/",
            settings=settings,
        )
    )


async def test_the_bash_builtin_runs_confined(world: World, confined: Settings) -> None:
    w, ctx = world, _tool_ctx(confined)
    probe = f"cat own.txt && echo; head -c 16 {w.db}; cat {w.ws2}/notes.txt; echo $TMPDIR"
    result = await bash(command=probe, ctx=ctx)
    assert result.stdout.split() == ["own", str(paths.AGENT_HOMES_DIR / "S1" / "tmp")]
    assert result.stderr.count("Permission denied") == 2
    # The shell's own words for a /tmp denial earn the pointer to $TMPDIR.
    tmp = await bash(command="echo x > /tmp/sandbox_probe", ctx=ctx)
    assert "Permission denied" in tmp.stderr
    assert tmp.stderr.splitlines()[-1] == TMP_GUIDANCE


# Atomically exchanges the workspace's d/ with a symlink to ~/.printer, over and over.
_SWAPPER = """
import ctypes, os, sys, time
libc, end = ctypes.CDLL(None, use_errno=True), time.time() + 60
os.symlink(sys.argv[1], "s")
open("started", "w").close()
while not os.path.exists("stop") and time.time() < end:
    if libc.renameat2(-100, b"d", -100, b"s", 2):  # AT_FDCWD, RENAME_EXCHANGE
        raise OSError(ctypes.get_errno(), "renameat2")
    time.sleep(0.0002)
open("stopped", "w").close()
"""


async def _swapper_reached(ws: Path, marker: str) -> None:
    err = ws / "swap.err"
    await _until(lambda: (ws / marker).exists() or bool(err.read_text()))
    assert (ws / marker).exists(), err.read_text()


async def test_a_swapper_from_the_bash_builtin_never_redirects_a_file_tool(
    world: World, confined: Settings
) -> None:
    """The agent's own swapper, started through ``bash``, races the server's file
    tools: none ever reads the DB or writes beside it."""
    w, ctx = world, _tool_ctx(confined)
    (w.ws1 / "d").mkdir()
    (w.ws1 / "d" / "printer.db").write_text("decoy")
    (w.ws1 / "swap.py").write_text(_SWAPPER)
    cmd = f"python3 swap.py {w.printer_dir} >swap.err 2>&1 &"
    assert (await bash(command=cmd, ctx=ctx)).exit_code == 0
    await _swapper_reached(w.ws1, "started")
    outcomes: Counter[str] = Counter()
    for i in range(2000):
        try:
            text = await read_file(path="d/printer.db", ctx=ctx)
            outcomes["escaped" if "SQLite" in text else "read"] += 1
        except ToolError:
            outcomes["refused"] += 1
        try:
            await write_file(path=f"d/planted{i}", content="x", ctx=ctx)
        except ToolError:
            outcomes["refused"] += 1
    (w.ws1 / "stop").touch()
    await _swapper_reached(w.ws1, "stopped")
    assert outcomes["escaped"] == 0
    assert not list(w.printer_dir.glob("planted*"))
    assert outcomes["read"] and outcomes["refused"], outcomes  # the race ran both ways


_HOOK = """
import json, os
def probe(path):
    try:
        open(path, "rb").read(1)
        return "read"
    except PermissionError:
        return "denied"
print(json.dumps({"own": probe("own.txt"), "db": probe(%r), "S2": probe(%r),
                  "tmpdir": os.environ["TMPDIR"]}))
"""


async def test_the_cycle_hook_runs_confined(world: World, tracking_store: TrackingStore) -> None:
    w = world
    (w.ws1 / HOOK_FILENAME).write_text(_HOOK % (str(w.db), str(w.ws2 / "notes.txt")))
    registry = MagicMock()
    registry.register.return_value = "hook-token"
    result = await run_cycle_start_hook(
        w.ws1,
        make_strategy(),
        "S1",
        registry,
        "http://127.0.0.1:9/mcp",
        confined_settings(unrestricted=True),
        tracking_store,
    )
    assert result is not None
    assert json.loads(result.text) == {
        "own": "read",
        "db": "denied",
        "S2": "denied",
        "tmpdir": str(paths.AGENT_HOMES_DIR / "S1" / "tmp"),
    }


_BEARER = "bearer-sentinel-7f"


@pytest.fixture
def loopback(monkeypatch: pytest.MonkeyPatch) -> Iterator[Loopback]:
    server = Loopback()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    yield server
    server.shutdown()
    server.server_close()


def _sdk_harness() -> ClaudeAgentSdkHarness:
    return ClaudeAgentSdkHarness(api_key=SecretStr("sk-ant-test-not-a-key"))


async def test_an_sdk_run_through_the_shim(
    world: World, confined: Settings, loopback: Loopback, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundled CLI, confined in the session row: the bearer reaches MCP from its
    env, never its argv; the server's files and S2 stay out of reach; a background
    subagent writes its task output in its HOME, and its report reaches the agent log."""
    w, home = world, paths.AGENT_HOMES_DIR / "S1"
    probe = (
        f"head -c 16 {w.db} > probe.db 2>&1; cat {w.ws2}/notes.txt > probe.ws2 2>&1; "
        "tr '\\0' '\\n' < /proc/$PPID/cmdline > probe.argv"
    )
    loopback.steps = [
        ("Bash", {"command": probe, "description": "probe"}),
        (
            "Agent",
            {"subagent_type": "scout", "description": "scout", "prompt": "go"}
            | {"run_in_background": True},
        ),
        ("Bash", {"command": "sleep 5", "description": "wait"}),
    ]
    harness = _sdk_harness()
    output = AsyncMock()
    # The subagent's streamed text carries the report too: keep what the notice emits.
    noticed: list[object] = []
    handle = ClaudeAgentSdkHarness._handle_task_notification

    async def spy(self: ClaudeAgentSdkHarness, *args: Any) -> None:
        emitted = output.emit.call_count
        await handle(self, *args)
        noticed.extend(call.args[0] for call in output.emit.call_args_list[emitted:])

    monkeypatch.setattr(ClaudeAgentSdkHarness, "_handle_task_notification", spy)
    result = await harness.run(
        "go",
        McpConfig.for_trading(f"{loopback.url}/mcp", _BEARER),
        "S1",
        spawn=agent_spawn(confined, AgentRole.AGENT, session_id="S1"),
        tool_access=ToolAccess.UNRESTRICTED,
        output=output,
        system_prompt=MAIN,
        subagents=[SubagentSpec(name="scout", description="Scout", prompt=SUB)],
        timeout=120,
    )
    assert (result.exit_code, result.error) == (0, "")
    assert loopback.mcp_auth == {f"Bearer {_BEARER}"}
    assert "Permission denied" in (w.ws1 / "probe.db").read_text()
    assert "Permission denied" in (w.ws1 / "probe.ws2").read_text()
    argv = (w.ws1 / "probe.argv").read_text()
    assert "--mcp-config" in argv
    assert "${PRINTER_MCP_TOKEN}" in argv
    assert _BEARER not in argv
    assert list((home / "tmp").rglob("tasks/*.output"))
    texts = [e.content for e in noticed if isinstance(e, TextEvent) and e.parent_tool_use_id]
    assert REPORT in texts


async def test_an_sdk_completion_through_the_shim(
    world: World, confined: Settings, loopback: Loopback
) -> None:
    spawn = agent_spawn(confined, AgentRole.SUMMARIZE, session_id="S1")
    result = await _sdk_harness().complete("hi", spawn=spawn, timeout=60)
    assert result.text == "DONE"
