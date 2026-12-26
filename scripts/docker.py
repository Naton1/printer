"""Docker convenience commands and safe database sync.

Usage:
    uv run s docker start          # Build and start containers
    uv run s docker stop           # Stop and remove containers
    uv run s docker smoke          # Build the image and boot it with fake secrets only
    uv run s docker smoke --image <tag>   # Boot an image that is already built
    uv run s docker smoke --expect-log RE # Also require a boot-log line matching RE
    uv run s docker smoke --env NAME=VALUE  # Also set NAME; {sentinel} in VALUE marks a secret
    uv run s docker db pull        # Container → local (safe snapshot)
    uv run s docker db push        # Local → container (stops service briefly; same mode only)
"""

import argparse
import contextlib
import http.client
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONTAINER = "printer-agent"
COMPOSE = Path(__file__).resolve().parent.parent / "docker-compose.yml"
LOCAL_DB = Path.home() / ".printer" / "printer.db"
REMOTE_DB = "/home/printer/.printer/printer.db"
REMOTE_BACKUP = "/tmp/printer-backup.db"
WAL_SUFFIXES = ["-wal", "-shm"]
SMOKE_NAME = "printer-smoke"
SMOKE_PORT = 18081
SMOKE_WORKDIR = "/app"
SMOKE_SHUTDOWN_LINE = "Application shutdown complete"
SMOKE_SENTINEL = "smoke-sentinel-7c1e"
SMOKE_PASSWORD = f"pw-{SMOKE_SENTINEL}"


def _compose(*args: str) -> int:
    """Run a docker compose command and return the exit code."""
    return subprocess.run(["docker", "compose", *args]).returncode


def _container_running() -> bool:
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", CONTAINER],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def _docker_cp(src: str, dst: str, label: str) -> int:
    result = subprocess.run(["docker", "cp", src, dst])
    if result.returncode != 0:
        print(f"Failed to copy {label}")
    return result.returncode


def _docker_exec(*args: str, **kw: Any) -> subprocess.CompletedProcess[Any]:
    # As printer: exec defaults to root, and root must not write where agents can.
    return subprocess.run(["docker", "exec", "-u", "printer", CONTAINER, *args], **kw)


# -- Lifecycle commands --


def start() -> int:
    """Build and start containers."""
    return _compose("up", "-d", "--build")


def stop() -> int:
    """Stop and remove containers."""
    return _compose("down")


def _exec_as_printer(*args: str, **kw: Any) -> subprocess.CompletedProcess[Any]:
    """Run ``args`` in the smoke container as printer, the agents' user."""
    return subprocess.run(["docker", "exec", "-i", "-u", "printer", SMOKE_NAME, *args], **kw)


def _smoke_checks(image: str) -> list[str]:
    """What a booted smoke container, and its image run offline, must show beyond
    /healthz; returns the failures."""
    failures = []
    gate = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-u", "printer",
         "--entrypoint", "/app/.venv/bin/python", image, "-c", _OFFLINE_GATE_PROBE],
        capture_output=True,
        text=True,
    )  # fmt: skip
    if gate.returncode != 0:
        output = (gate.stdout + gate.stderr).strip()[-500:]
        failures.append(f"offline as printer: {output}")
    cwd = subprocess.run(
        ["docker", "exec", SMOKE_NAME, "python", "-c", "import os;print(os.getcwd())"],
        capture_output=True,
        text=True,
    )
    if cwd.returncode != 0 or cwd.stdout.strip() != SMOKE_WORKDIR:
        failures.append(
            f"default exec working directory is {cwd.stdout.strip() or cwd.stderr.strip()!r},"
            f" not {SMOKE_WORKDIR}"
        )
    # Exit 1 is "not writable" (or a dead container, which the other checks catch);
    # anything else is the exec failing.
    writable = _exec_as_printer("test", "-w", SMOKE_WORKDIR, capture_output=True)
    if writable.returncode != 1:
        failures.append(
            f"`test -w {SMOKE_WORKDIR}` as printer exited {writable.returncode}, expected 1"
        )
    probe = _exec_as_printer(
        "python3", "-", input=_AGENT_EXEC_PROBE, capture_output=True, text=True
    )
    if probe.returncode != 0:
        return [*failures, f"agent exec probe failed: {probe.stderr.strip()[-500:]}"]
    # The last line: the server code the probe runs logs to stdout before it.
    ran = json.loads(probe.stdout.splitlines()[-1])
    failures += [f"as printer, {tool} doesn't run" for tool, ok in ran.items() if not ok]
    return failures


# Runs inside the container as printer, with no capability and no way to gain one,
# as agent processes run: what their code and the server's helpers must still start.
_AGENT_EXEC_PROBE = """
import asyncio, json, subprocess

from playwright.async_api import async_playwright

from printer.mcp.tools.research.playwright_fetch import _launch_browser


def runs(*argv):
    return subprocess.run(argv, capture_output=True).returncode == 0


async def browser():
    async with async_playwright() as pw:
        launched = await _launch_browser(pw)
        page = await launched.new_page()
        await page.set_content("<p>smoke</p>")
        text = await page.inner_text("p")
        await launched.close()
    return text == "smoke"


print(json.dumps({
    "bash": runs("bash", "-c", "true"),
    # The Claude CLI tells agents to read an oversized tool result's file with jq.
    "jq": runs("jq", "--version"),
    "the claude CLI": runs("claude", "--version"),
    "the codex CLI": runs("codex", "--version"),
    "the browser": asyncio.run(browser()),
}))
"""

# Run as printer with no network: the relevance gate scores from the model baked into the
# image and never needs HuggingFace at run time, and onnxruntime loads with its telemetry
# off (on, it keeps a device ID and an event queue under ~/.cache even with no network).
_OFFLINE_GATE_PROBE = """
import asyncio
from pathlib import Path

from printer.agents.sleep.relevance import EmbeddingGate

(result,) = asyncio.run(EmbeddingGate().classify_batch(["smoke"], query="smoke"))
if result.fail_safe:
    raise SystemExit("the relevance gate doesn't score")
# The provider imports compression.zstd outright: this proves the build's Python has it.
import printer.harnesses.custom.openai_provider
if (Path.home() / ".cache/Microsoft/DeveloperTools/.onnxruntime").exists():
    raise SystemExit("onnxruntime telemetry is on")
"""


# Runs inside the container as printer, after tests/loopback_api.py (sent ahead of it):
# each wired spawn, confined as the server confines it, against the loopback fakes.
_SANDBOX_PROBE = """
import asyncio, io, json, os, shutil, subprocess, tempfile, time
from unittest.mock import AsyncMock, Mock

import openpyxl
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
from pydantic import BaseModel, SecretStr
from structlog.testing import capture_logs

from printer.config import Settings
from printer.harnesses import codex
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.mcp.run_context import McpConfig
from printer.mcp.tools.meta.agent_builtins import bash
from printer.mcp.tools.research.playwright_fetch import _launch_browser
from printer.support import paths
from printer.support.documents import DocumentConverter
from printer.support.hardening import seal_secret_env
from printer.support.ocr import OcrEngine
from printer.support.sandbox import agent_spawn, driver_env
from printer.support.types import AgentRole, ToolAccess

settings = Settings.model_construct()
settings.enable_agent_sandbox()
CLAUDE_TOKEN = "sk-ant-oat01-smoke-chrome"
api = Loopback()
os.environ["ANTHROPIC_BASE_URL"] = api.url
mcp = McpConfig.for_trading(f"{api.url}/mcp", "smoke-run-bearer")
ws = paths.ensure_session_workspace("smoke-S1")
hidden = paths.ensure_session_workspace("smoke-S2") / "notes.txt"
hidden.write_text("smoke-hidden")
seen = {}
# A dumpable agent of another session with a bearer in its env, exec'd under its row.
sleep = shutil.which("sleep")
argv, env = agent_spawn(settings, AgentRole.AGENT, session_id="smoke-S2").command([sleep, "300"])
sibling = subprocess.Popen(argv, env={**os.environ, **env, "PRINTER_MCP_TOKEN": "smoke-s2-bearer"})
deadline = time.monotonic() + 10
while not open(f"/proc/{sibling.pid}/cmdline", "rb").read().startswith(sleep.encode()):
    if sibling.poll() is not None or time.monotonic() > deadline:
        raise SystemExit(f"the sibling never ran: exit {sibling.poll()}")
    time.sleep(0.01)
# Readable unconfined, so a denial from bash below is Landlock's, not DAC's.
seen["the sibling's bearer is readable unconfined"] = (
    b"smoke-s2-bearer" in open(f"/proc/{sibling.pid}/environ", "rb").read()
)
# Present, so a denial from bash below isn't a missing file.
denied = (paths.DB_PATH, paths.LOG_PATH, paths.AUTH_DIR / "openai.json", hidden)
seen["the files bash is denied exist"] = all(path.exists() for path in denied)


def spawn(role=AgentRole.AGENT):
    return agent_spawn(settings, role, session_id="smoke-S1")


# A workspace script calling a tool through the seeded client, as hooks and agent scripts do.
CALL_PING = '''
import asyncio
from mcp_tools import connect

async def main():
    async with connect() as client:
        print((await client.call_tool("ping", {})).content[0].text)

asyncio.run(main())
'''


async def shell():
    url = f"{api.url}/mcp"
    state = Mock(session_id="smoke-S1", unrestricted=True, mcp_http_url=url, settings=settings)
    paths.seed_mcp_tools(ws)
    (ws / "call_ping.py").write_text(CALL_PING)
    for name, cmd in {
        "own workspace": "echo ok > own && cat own",
        "the database": f"head -c 16 {paths.DB_PATH}",
        "the log": f"head -c 1 {paths.LOG_PATH}",
        "auth/": f"cat {paths.AUTH_DIR / 'openai.json'}",
        "another session's workspace": f"cat {hidden}",
        "/tmp": "touch /tmp/smoke-probe",
        "a sibling agent's environ": f"head -c 1 /proc/{sibling.pid}/environ",
    }.items():
        result = await bash(command=cmd, ctx=Mock(lifespan_context=state))
        seen[f"bash reads {name}"] = result.exit_code == 0
    cmd = "PRINTER_MCP_TOKEN=smoke-run-bearer python3 call_ping.py"
    result = await bash(command=cmd, ctx=Mock(lifespan_context=state))
    seen["a script calls a tool through mcp_tools.py"] = result.stdout.strip() == "pong"


async def claude():
    probe = f"head -c 16 {paths.DB_PATH} > db.txt 2>&1"
    api.steps = [("Bash", {"command": probe, "description": "db"})]
    harness = ClaudeAgentSdkHarness(api_key=SecretStr("sk-ant-smoke-not-a-key"))
    run = await harness.run(
        "go", mcp, "smoke-S1", spawn=spawn(), tool_access=ToolAccess.UNRESTRICTED,
        output=AsyncMock(), system_prompt=MAIN, timeout=180,
    )
    seen["claude run finishes"] = run.exit_code == 0 and not run.error
    seen["claude's Bash reads the database"] = "SQLite" in (ws / "db.txt").read_text()
    answer = await harness.complete("hi", spawn=spawn(AgentRole.SUMMARIZE), timeout=120)
    seen["claude completion answers"] = answer.text == "DONE"


class Report(BaseModel):
    text: str


async def codex_run():
    build = codex.build_config_toml

    def via_loopback(*args, **kwargs):
        toml, env = build(*args, **kwargs)
        return f'model_provider = "loopback"\\n{toml}{api.codex_provider_toml()}', env

    codex.build_config_toml = via_loopback
    api.codex_shell = f"head -c 16 {paths.DB_PATH}"
    api.codex_answer = Report(text="DONE").model_dump_json()
    run = await codex.CodexHarness().run(
        "go", mcp, "smoke-S1", spawn=spawn(), tool_access=ToolAccess.UNRESTRICTED,
        output=AsyncMock(), output_model=Report, timeout=180,
    )
    seen["codex run finishes"] = run.exit_code == 0
    seen["codex's output.json is read"] = run.structured_output == Report(text="DONE")
    seen["codex's shell ran"] = api.codex_shell_output is not None
    seen["codex's shell reads the database"] = "SQLite" in (api.codex_shell_output or "")


async def documents():
    tempfile.tempdir = str(paths.SERVER_TMP_DIR)  # as the server sets it
    converter = DocumentConverter(settings)
    deadline = asyncio.get_running_loop().time() + 120
    page = Image.new("L", (1275, 1650), 255)  # letter at 150 dpi
    font = ImageFont.load_default(size=75)
    ImageDraw.Draw(page).text((150, 150), "QUARTERLY REVENUE", fill=0, font=font)
    scan, png = io.BytesIO(), io.BytesIO()
    page.save(scan, "PDF", resolution=150)  # an image only: the full read OCRs it
    page.save(png, "PNG")
    text, _ = await converter.pdf(scan.getvalue(), max_chars=1000, deadline=deadline)
    seen["the PDF worker reads a scanned page"] = "QUARTERLY REVENUE" in text
    text = await OcrEngine(converter).transcribe(png.getvalue())
    seen["the image worker reads a PNG"] = "QUARTERLY REVENUE" in text
    book = openpyxl.Workbook()
    book.active["A1"] = "smoke xlsx"
    sheet = io.BytesIO()
    book.save(sheet)
    text = await converter.office(sheet.getvalue(), "xlsx", deadline=deadline)
    seen["the Office worker reads an xlsx"] = "smoke xlsx" in text
    text = await converter.html("<h1>Smoke page</h1>", deadline=deadline)
    seen["the HTML worker reads a page"] = "Smoke page" in text


def descendants(root):
    parents = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/stat") as f:
                parents[int(pid)] = int(f.read().rpartition(")")[2].split()[1])
        except OSError:  # exited since the listing
            pass
    found, frontier = set(), {root}
    while frontier:
        frontier = {pid for pid, ppid in parents.items() if ppid in frontier} - found
        found |= frontier
    return found


# (program, environment) of each process below this one that runs the browser: the
# Playwright driver (node) and Chrome's.
def browser_environs():
    environs = []
    for pid in descendants(os.getpid()):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                program = os.path.basename(f.read().partition(bytes(1))[0])
            if program == b"node" or program.startswith(b"chrome"):
                with open(f"/proc/{pid}/environ", "rb") as f:
                    environs.append((program, f.read()))
        except OSError:
            pass
    return environs


async def chromium():
    # The server's start: the sign-in is read, then the environment sealed, before
    # anything starts the browser.
    os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = CLAUDE_TOKEN
    seal_secret_env()
    os.environ.update(driver_env(settings))
    (paths.BROWSER_TMP_DIR / "probe.txt").write_text("smoke-visible")
    async with async_playwright() as pw:
        with capture_logs() as logs:
            try:
                browser = await _launch_browser(pw)
            except Exception:
                browser = None
        fell_back = "playwright_chrome_unavailable_using_chromium"
        why = [e["error"] for e in logs if e["event"] == fell_back]
        # True, or why branded Chrome didn't start (Chromium isn't installed to fall back to).
        seen["branded Chrome launches"] = why[0] if why else browser is not None
        if browser is None:
            return
        page = await browser.new_page()
        for name, path, text in (
            ("its own dir", paths.BROWSER_TMP_DIR / "probe.txt", "smoke-visible"),
            ("another session's workspace", hidden, "smoke-hidden"),
        ):
            try:
                await page.goto(f"file://{path}")
                seen[f"chromium reads {name}"] = text in await page.content()
            except Exception:
                seen[f"chromium reads {name}"] = False
        environs = browser_environs()
        programs = {program for program, _ in environs}
        seen["the Playwright driver's environment is read"] = b"node" in programs
        seen["Chrome's environment is read"] = any(p.startswith(b"chrome") for p in programs)
        seen["the browser's processes hold the Claude token"] = any(
            CLAUDE_TOKEN.encode() in environ for _, environ in environs
        )
        await browser.close()
    # Its crash database: where its launch env points, never the server's HOME.
    crash_db = paths.BROWSER_TMP_DIR / "home" / ".config" / "google-chrome" / "Crash Reports"
    seen["Chrome keeps its config in tmp/browser/home"] = crash_db.is_dir()


for probe in (shell, claude, codex_run, documents, chromium):
    asyncio.run(probe())
sibling.kill()
seen["the MCP server got only the run's bearer"] = api.mcp_auth == {"Bearer smoke-run-bearer"}
print(json.dumps(seen))
"""

_SANDBOXED = {
    "bash reads own workspace": True,
    "the files bash is denied exist": True,
    "bash reads the database": False,
    "bash reads the log": False,
    "bash reads auth/": False,
    "bash reads another session's workspace": False,
    "bash reads /tmp": False,
    "the sibling's bearer is readable unconfined": True,
    "bash reads a sibling agent's environ": False,
    "a script calls a tool through mcp_tools.py": True,
    "claude run finishes": True,
    "claude's Bash reads the database": False,
    "claude completion answers": True,
    "codex run finishes": True,
    "codex's output.json is read": True,
    "codex's shell ran": True,
    "codex's shell reads the database": False,
    "the PDF worker reads a scanned page": True,
    "the image worker reads a PNG": True,
    "the Office worker reads an xlsx": True,
    "the HTML worker reads a page": True,
    "branded Chrome launches": True,
    "Chrome keeps its config in tmp/browser/home": True,
    "chromium reads its own dir": True,
    "chromium reads another session's workspace": False,
    "the Playwright driver's environment is read": True,
    "Chrome's environment is read": True,
    "the browser's processes hold the Claude token": False,
    "the MCP server got only the run's bearer": True,
}


def _sandbox_failures() -> list[str]:
    """What a confined spawn of each kind reaches that it must not, or can't do that it
    must; returns the failures."""
    tests = Path(__file__).resolve().parent.parent / "tests"
    fakes = (tests / "loopback_api.py").read_text()
    probe = _exec_as_printer(
        "python3", "-", input=fakes + _SANDBOX_PROBE, capture_output=True, text=True
    )
    if probe.returncode != 0:
        return [f"sandbox probe failed: {probe.stderr.strip()[-1500:]}"]
    seen = json.loads(probe.stdout.splitlines()[-1])
    return [
        f"confined, {check}: {seen.get(check)!r}, expected {want!r}"
        for check, want in _SANDBOXED.items()
        if seen.get(check) != want
    ]


def _compose_privilege_flags() -> list[str]:
    """``docker run`` flags for the compose file's capability and privilege
    settings, so the smoke gives the image no more power than a deployment does."""
    config = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    service = json.loads(config)["services"]["printer"]
    return [
        *(f"--cap-drop={cap}" for cap in service.get("cap_drop", [])),
        *(f"--cap-add={cap}" for cap in service.get("cap_add", [])),
        *(f"--security-opt={opt}" for opt in service.get("security_opt", [])),
    ]


_GEN_KEY = (
    "from cryptography.hazmat.primitives import serialization as s\n"
    "from cryptography.hazmat.primitives.asymmetric import rsa\n"
    "key = rsa.generate_private_key(public_exponent=65537, key_size=2048)\n"
    "pem = key.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption())\n"
    "print(pem.decode(), end='')"
)


def _throwaway_rsa_key(image: str) -> str:
    """A PEM key nothing trusts: the Kalshi broker refuses to start on a non-PEM one.
    Made by the image's own Python, since CI runs this script on a bare interpreter."""
    gen = ["docker", "run", "--rm", "--entrypoint", "/app/.venv/bin/python", image, "-c", _GEN_KEY]
    return subprocess.run(gen, capture_output=True, text=True, check=True).stdout


def _smoke_env(kalshi_key: str) -> dict[str, str]:
    """Fake secrets of every kind the server loads, each carrying the sentinel, the
    Claude token included: only a Claude run's own processes get it, and the smoke
    starts none."""
    s = SMOKE_SENTINEL
    return {
        "OPS_MONITOR_ENABLED": "false",
        "TRADING_MODE": "paper",
        "PRINTER_PASSWORD": SMOKE_PASSWORD,
        "PRINTER_API_TOKEN": f"api-token-for-the-smoke-{s}",
        "ALPACA_API_KEY": f"ak-{s}",
        "ALPACA_SECRET_KEY": f"as-{s}",
        # The venue that loads the key.
        "KALSHI_PAPER_VENUE": "demo",
        "KALSHI_API_KEY_ID": f"kk-{s}",
        "KALSHI_PRIVATE_KEY": kalshi_key,
        "FMP_API_KEY": f"fmp-{s}",
        "ALERT_WEBHOOK_URL": f"https://alerts.invalid/{s}",
        "CLAUDE_CODE_OAUTH_TOKEN": f"sk-ant-oat01-{s}",
        # Unused in the default ChatGPT mode, but loaded: it must reach no file or process.
        "CUSTOM_OPENAI__API_KEY": f"sk-{s}",
        "PRINTER_CODEX_OTHER": f"other-{s}",
    }


# Runs inside the container as printer with an empty environment: what an agent
# sees. The patterns are prepended to it on stdin, never put in an argv or env.
_ISOLATION_PROBE = """
import glob, http.client, json, os, subprocess


def status(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            return {k: v.strip() for k, _, v in (line.partition(":") for line in f)}
    except OSError:  # exited since the listing
        return {}


def opens(path):
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def holds_secret(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return False
    return any(p.encode() in data for p in patterns)


procs = {pid: status(pid) for pid in os.listdir("/proc") if pid.isdigit()}
(server,) = [pid for pid, s in procs.items() if s.get("PPid") == "1" and s.get("Name") == "printer"]
statuses = []
for i in range(6):
    conn = http.client.HTTPConnection(
        "127.0.0.1", 8080, timeout=30, source_address=(f"127.0.{i}.2", 0)
    )
    conn.request(
        "GET",
        "/api/sessions",
        headers={"Authorization": "Bearer wrong", "X-Forwarded-For": f"10.9.0.{i}"},
    )
    statuses.append(conn.getresponse().status)
    conn.close()
grep = subprocess.run(
    ["grep", "-rlsaF", "--exclude-dir=.venv", "-f", "-", "/home", "/app", "/etc", "/tmp"],
    input="\\n".join(patterns), capture_output=True, text=True,
)
print(json.dumps({
    "pid1_uid": procs["1"]["Uid"].split()[0],
    "server_uid": procs[server]["Uid"].split()[0],
    "server_no_new_privs": procs[server]["NoNewPrivs"],
    "server_environ_owner": os.stat(f"/proc/{server}/environ").st_uid,
    "opens": [
        p for p in ("/proc/1/environ", f"/proc/{server}/environ", f"/proc/{server}/mem",
                    "/etc/printer/env") if opens(p)
    ],
    "etc_printer_listable": os.access("/etc/printer", os.R_OK),
    "proc_hits": [
        p for p in glob.glob("/proc/[0-9]*/environ") + glob.glob("/proc/[0-9]*/cmdline")
        if holds_secret(p)
    ],
    "file_hits": sorted(grep.stdout.split()),
    "bearer_statuses": statuses,
}))
"""

_ISOLATED = {
    "pid1_uid": "0",
    "server_uid": "1000",
    "server_no_new_privs": "1",
    # A non-dumpable process's /proc files belong to root.
    "server_environ_owner": 0,
    "opens": [],
    "etc_printer_listable": False,
    "proc_hits": [],
    # The sign-in record _openai_import_failures imports: this unconfined probe reads it
    # as printer, an accepted residual; the confined "bash reads auth/" check denies it.
    "file_hits": ["/home/printer/.printer/auth/openai.json"],
    # Neither rotating X-Forwarded-For nor fresh loopback sources buy fresh limiter keys.
    "bearer_statuses": [401] * 5 + [429],
}


def _openai_import_failures() -> list[str]:
    """Import a sentinel ChatGPT sign-in record the way a server's sign-in does: the
    container's host ID out, the record in on stdin. Marked refreshed on this host and
    far from expiry, so the server makes no request with it."""
    host = _exec_as_printer("printer", "openai-auth", "host-id", capture_output=True, text=True)
    if host.returncode != 0:
        return [f"openai-auth host-id failed: {host.stderr.strip()[-300:]}"]
    host_id = json.loads(host.stdout.strip().splitlines()[-1])["ext_agent_host_id"]
    now = time.time()
    token = f"tok-{SMOKE_SENTINEL}"
    record = {
        "version": 1,
        "issuer": "https://auth.openai.com",
        "subject": "smoke",
        "email": "smoke@example.invalid",
        "client_id": "app_smoke",
        "ext_agent_host_id": host_id,
        "id_token": token,
        "access_token": token,
        "refresh_token": token,
        "token_type": "Bearer",
        "scopes": ["openid", "chatgpt.tokens.use.direct"],
        "expires_at": now + 86400,
        "earliest_refresh_at": None,
        "signed_in_at": now,
        "refreshed_at": now,
        "background_use_consented_at": now,
        "needs_sign_in": False,
    }
    imported = _exec_as_printer(
        "printer", "openai-auth", "import",
        input=json.dumps(record), capture_output=True, text=True,
    )  # fmt: skip
    if imported.returncode != 0 or SMOKE_SENTINEL in imported.stdout + imported.stderr:
        return [f"openai-auth import failed or echoed the record: {imported.stderr[-300:]}"]
    return []


def _isolation_failures(patterns: list[str]) -> list[str]:
    """What an agent (printer, empty environment) can reach that it must not; returns
    the failures. Throttles 127.0.0.1's password attempts as a side effect."""
    probe = _exec_as_printer(
        "env", "-i", "PATH=/app/.venv/bin:/usr/local/bin:/usr/bin:/bin", "python3", "-",
        input=f"patterns = {patterns!r}\n{_ISOLATION_PROBE}",
        capture_output=True,
        text=True,
    )  # fmt: skip
    if probe.returncode != 0:
        return [f"isolation probe failed: {probe.stderr.strip()[-500:]}"]
    seen = json.loads(probe.stdout)
    failures = [
        f"as printer, {key} is {seen[key]!r}, expected {want!r}"
        for key, want in _ISOLATED.items()
        if seen[key] != want
    ]
    config_env: list[str] = json.loads(
        subprocess.run(
            ["docker", "inspect", "--format", "{{json .Config.Env}}", SMOKE_NAME],
            capture_output=True,
            text=True,
        ).stdout
    )
    if any(p in entry for entry in config_env for p in patterns):
        failures.append("the container config's environment holds a secret")
    # Root `docker exec` shells would run agent-writable dotfiles under this HOME.
    if any(entry.startswith("HOME=") for entry in config_env):
        failures.append("the image sets HOME in its environment")
    return failures


def _operator_login_failures() -> list[str]:
    """The operator's login, from the host through the bridge gateway, is keyed apart
    from the agents' 127.0.0.1, which the isolation probe has just throttled."""
    conn = http.client.HTTPConnection("127.0.0.1", SMOKE_PORT, timeout=30)
    try:
        conn.request(
            "POST",
            "/login",
            urllib.parse.urlencode({"password": SMOKE_PASSWORD}),
            {"Content-Type": "application/x-www-form-urlencoded"},
        )
        status = conn.getresponse().status
    except OSError as e:
        return [f"operator login from the host failed: {e!r}"]
    finally:
        conn.close()
    return [] if status == 302 else [f"operator login from the host got {status}, expected 302"]


def smoke(image: str | None, expect_logs: Sequence[str], extra_env: Mapping[str, str]) -> int:
    """Boot the image with fake secrets, plus *extra_env*, in a mounted env file, the
    compose file's capabilities, and nothing else real attached: the ops monitor off,
    paper trading, and no volumes, so the container's state goes with it. Builds the
    image first unless ``image`` names a tag to boot. Passes when /healthz answers, the
    server runs from a directory agents cannot write, agents' tools still run, the
    relevance gate scores with no network and onnxruntime's telemetry off, an agent can
    reach no secret and can't throttle the operator's login, the boot log matches every
    *expect_logs* pattern, and a stop shuts it down cleanly."""
    if image is None:
        image = f"{SMOKE_NAME}:latest"
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        build = ["docker", "build", "--build-arg", f"BUILD_SHA={sha.strip()}", "-t", image, "."]
        if rc := subprocess.run(build).returncode:
            return rc
    kalshi_key = _throwaway_rsa_key(image)
    patterns = [SMOKE_SENTINEL, kalshi_key.splitlines()[1]]
    env_dir = tempfile.TemporaryDirectory()
    env_file = Path(env_dir.name) / "env"
    env = {**_smoke_env(kalshi_key), **extra_env}
    env_file.write_text("".join(f'{k}="{v}"\n' for k, v in env.items()))
    # A server's .env can be another user's, mode 600: the entrypoint then needs its
    # DAC_OVERRIDE on Linux.
    env_file.chmod(0o600)
    # Mounted where compose mounts the host .env.
    run = [
        "docker", "run", "-d", "--init", "--name", SMOKE_NAME,
        *_compose_privilege_flags(),
        "-p", f"127.0.0.1:{SMOKE_PORT}:8080",
        "-v", f"{env_file}:/etc/printer/env:ro",
        image, "start", "--host", "0.0.0.0", "--port", "8080",
    ]  # fmt: skip
    # A leftover from a killed run would block the name.
    subprocess.run(["docker", "rm", "-f", SMOKE_NAME], capture_output=True)
    healthy = False
    try:
        if rc := subprocess.run(run).returncode:
            return rc
        deadline = time.monotonic() + 120
        while not healthy and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{SMOKE_PORT}/healthz", timeout=5):
                    healthy = True
            except OSError:
                time.sleep(2)
        failures = (
            _smoke_checks(image)
            # First, so the confined spawns meet a real record in auth/.
            + _openai_import_failures()
            + _sandbox_failures()
            + _isolation_failures(patterns)
            + _operator_login_failures()
            if healthy
            else ["/healthz never answered"]
        )
    finally:
        # The log after a stop shows boot (migrations, build sha) and shutdown.
        stopping = time.monotonic()
        subprocess.run(["docker", "stop", "-t", "30", SMOKE_NAME], capture_output=True)
        stop_s = time.monotonic() - stopping
        logs = subprocess.run(
            ["docker", "logs", SMOKE_NAME],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ).stdout
        print("\n".join(logs.splitlines()[-40:]))
        subprocess.run(["docker", "rm", "-f", SMOKE_NAME], capture_output=True)
        env_dir.cleanup()
    if SMOKE_SHUTDOWN_LINE not in logs:
        failures.append(f"the log has no {SMOKE_SHUTDOWN_LINE!r} after the stop")
    plain_logs = re.sub(r"\x1b\[[0-9;]*m", "", logs)
    if not re.search(r"credentials_loaded .*providers=[1-9]", plain_logs):
        failures.append("the log has no credentials_loaded with a provider")
    failures += [
        f"the log doesn't match {p!r}" for p in expect_logs if not re.search(p, plain_logs)
    ]
    if not re.search(r"agent_sandbox +confined=True", plain_logs):
        failures.append("the log has no agent_sandbox confined=True")
    if failures:
        for failure in failures:
            print(f"Smoke FAILED: {failure}")
        print(f"The stop took {stop_s:.1f} s")
        return 1
    print(
        f"Smoke passed: /healthz answered, runs from {SMOKE_WORKDIR}, agent tools run, every"
        " spawn kind runs confined, the relevance gate scores offline with onnxruntime"
        " telemetry off, a ChatGPT sign-in imports, no secret reachable"
        f" as printer, operator login keyed apart, clean shutdown in {stop_s:.1f} s"
    )
    return 0


# -- Database commands --


def db_pull() -> int:
    """Pull DB from container using sqlite3 backup API (safe, no downtime)."""
    if not _container_running():
        print(f"Container '{CONTAINER}' is not running.")
        return 1

    # Create consistent snapshot inside container
    rc = _docker_exec(
        "python",
        "-c",
        (
            "import sqlite3\n"
            f"src = sqlite3.connect('{REMOTE_DB}')\n"
            f"dst = sqlite3.connect('{REMOTE_BACKUP}')\n"
            "src.backup(dst)\n"
            "dst.close()\n"
            "src.close()\n"
        ),
    ).returncode
    if rc != 0:
        print("Failed to create database snapshot in container.")
        return rc

    LOCAL_DB.parent.mkdir(parents=True, exist_ok=True)

    if LOCAL_DB.exists():
        answer = input(f"Overwrite {LOCAL_DB}? [y/N] ").strip().lower()
        if answer != "y":
            print("Aborted.")
            # Clean up temp file
            _docker_exec("rm", "-f", REMOTE_BACKUP)
            return 1

    try:
        rc = _docker_cp(f"{CONTAINER}:{REMOTE_BACKUP}", str(LOCAL_DB), "database")
        if rc != 0:
            return rc

        # Backup is fully checkpointed — remove stale WAL/SHM files
        for suffix in WAL_SUFFIXES:
            wal_file = Path(str(LOCAL_DB) + suffix)
            if wal_file.exists():
                wal_file.unlink()

        print(f"Pulled database to {LOCAL_DB}")
        return 0
    finally:
        _docker_exec("rm", "-f", REMOTE_BACKUP)


_MODE_QUERY = "SELECT trading_mode FROM instance_state"


def _container_mode() -> str | None:
    """The trading mode the container's database records ("" for none), or None
    when it can't be read."""
    code = (
        "import sqlite3\n"
        f"conn = sqlite3.connect('file:{REMOTE_DB}?mode=ro', uri=True)\n"
        f"row = conn.execute('{_MODE_QUERY}').fetchone()\n"
        "print(row[0] if row else '')\n"
    )
    result = _docker_exec("python", "-c", code, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def db_push() -> int:
    """Push DB to container (stops service briefly). Refuses a database of the other
    trading mode than the container's."""
    if not _container_running():
        print(f"Container '{CONTAINER}' is not running.")
        return 1

    if not LOCAL_DB.exists():
        print(f"Local database not found: {LOCAL_DB}")
        return 1

    try:
        with contextlib.closing(sqlite3.connect(f"{LOCAL_DB.as_uri()}?mode=ro", uri=True)) as conn:
            row = conn.execute(_MODE_QUERY).fetchone()
        local = row[0] if row else ""
    except sqlite3.OperationalError as exc:
        print(
            f"Couldn't read the trading mode of {LOCAL_DB} ({exc}). Start Printer on it "
            "once, which migrates it, then push it."
        )
        return 1
    remote = _container_mode()
    if remote is None:
        print("Couldn't read the trading mode of the container's database.")
        return 1
    if local and remote and local != remote:
        print(
            f"Refusing: {LOCAL_DB} records {local} trading, and the container's database "
            f"records {remote} trading. Pushing it would replace the container's {remote} "
            f"books, orders and sessions with {local} ones."
        )
        return 1

    answer = (
        input("This will stop the printer, overwrite the database, and restart. Continue? [y/N] ")
        .strip()
        .lower()
    )
    if answer != "y":
        print("Aborted.")
        return 1

    rc = _compose("stop", "printer")
    if rc != 0:
        return rc

    try:
        rc = _docker_cp(str(LOCAL_DB), f"{CONTAINER}:{REMOTE_DB}", "database")
        if rc != 0:
            return rc

        for suffix in WAL_SUFFIXES:
            local_wal = Path(str(LOCAL_DB) + suffix)
            if local_wal.exists():
                _docker_cp(
                    str(local_wal), f"{CONTAINER}:{REMOTE_DB}{suffix}", f"WAL file ({suffix})"
                )
            else:
                # Overwrite stale WAL/SHM with empty file to prevent replaying old journal.
                # Can't use docker exec (container is stopped), but docker cp works.
                with tempfile.NamedTemporaryFile() as tmp:
                    _docker_cp(tmp.name, f"{CONTAINER}:{REMOTE_DB}{suffix}", f"empty {suffix}")

        print(f"Pushed database to container '{CONTAINER}'")
        return 0
    finally:
        _compose("start", "printer")


# -- CLI --


def main() -> int:
    parser = argparse.ArgumentParser(description="Docker convenience commands.")
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    sub.add_parser("start", help="Build and start containers")
    sub.add_parser("stop", help="Stop and remove containers")
    smoke_parser = sub.add_parser(
        "smoke", help="Build the image and boot it with fake secrets only"
    )
    smoke_parser.add_argument("--image", help="Boot this tag instead of building one")
    smoke_parser.add_argument(
        "--expect-log",
        action="append",
        default=[],
        metavar="REGEX",
        help="A pattern the boot log must also match (repeatable)",
    )
    smoke_parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "Also set NAME in the env file (repeatable). {sentinel} in VALUE becomes the"
            " secret sentinel, so the no-secret-reachable check covers it"
        ),
    )

    db_parser = sub.add_parser("db", help="Database sync commands")
    db_sub = db_parser.add_subparsers(dest="db_command")
    db_sub.required = True
    db_sub.add_parser("pull", help="Pull DB from container (safe snapshot)")
    db_sub.add_parser("push", help="Push DB to container (stops service briefly)")

    args = parser.parse_args()

    match args.command:
        case "start":
            return start()
        case "stop":
            return stop()
        case "smoke":
            extra_env = {}
            for item in args.env:
                name, sep, value = item.partition("=")
                if not (name and sep):
                    parser.error(f"--env takes NAME=VALUE, got {item!r}")
                extra_env[name] = value.replace("{sentinel}", SMOKE_SENTINEL)
            return smoke(args.image, args.expect_log, extra_env)
        case "db":
            match args.db_command:
                case "pull":
                    return db_pull()
                case "push":
                    return db_push()
                case _:
                    raise ValueError(f"Unknown db command: {args.db_command}")
        case _:
            raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
