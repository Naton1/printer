"""Landlock denial detection on agent output: what counts as a denial, a /tmp denial or a
refused spawn, and which of them alert. The fixtures are in the shape the confined CLI
and the custom harness's bash return."""

import json
from unittest.mock import Mock

import pytest
from structlog.testing import capture_logs

from printer.mcp.tools.meta.agent_builtins import AGENT_BUILTIN_TOOLS, BashResult
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.landlock_exec import REFUSAL_PREFIX
from printer.support.sandbox_denials import (
    SCANNED_TOOLS,
    DenialKind,
    DenialSource,
    DenialWatch,
    classify,
)
from printer.support.types import AgentRole
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore

P = "/home/printer/.printer"
_REFUSAL = f"{REFUSAL_PREFIX}grant path missing: {P}/logs; refusing to run unconfined"
_DB_DENIED = f"cat: {P}/printer.db: Permission denied"
_MKTEMP = "mktemp: failed to create directory via template \u2018/tmp/X\u2019: Permission denied"


def _tool(
    text: str, tool: str = "Bash", call: object = None, session_id: str = "S1", role: str = "agent"
) -> DenialSource:
    return DenialSource(session_id, role, tool, text, json.dumps(call or {}))


def _bash(stdout: str = "", stderr: str = "", exit_code: int = 1) -> str:
    """A custom-harness bash result, as stored."""
    return BashResult(stdout=stdout, stderr=stderr, exit_code=exit_code).model_dump_json()


def _sqlite_traceback(path: str) -> str:
    return (
        "Exit code 1\nTraceback (most recent call last):\n"
        '  File "<string>", line 1, in <module>\n'
        f"    import sqlite3; sqlite3.connect('{path}').execute('create table t(x)')\n"
        "sqlite3.OperationalError: unable to open database file"
    )


def _case(
    text: str, kind: DenialKind, name: str, line: str | None = None, **source: object
) -> object:
    """A classification case; ``line`` defaults to ``text``, for one-line outputs."""
    return pytest.param(_tool(text, **source), kind, line or text, id=name)


_NOTES = f"{P}/workspaces/S2/notes.txt"
_DENIED, _TMP = DenialKind.DENIED, DenialKind.TMP
_HOME_DENIED = (
    "ls: cannot open directory '/home/printer/.printer-homes/a1b2c3d4e5f6/..': Permission denied"
)
# A log line quoting an agent's denial, as a grep returns it.
_LOGGED = (
    "2026-01-01T00:00:00.000000Z [warning  ] sandbox_denial                 component=sandbox "
    f'kind=denied line="{_HOME_DENIED}" role=agent session_id=a1b2c3d4e5f6 tool=Bash'
)


@pytest.mark.parametrize(
    ("source", "kind", "line"),
    [
        _case(f"EACCES: permission denied, open '{_NOTES}'", _DENIED, "CLI Read", tool="Read"),
        _case(
            f"EACCES: permission denied, open '{P}/evil_cli.tmp.825.e52a07a64bad'",
            _DENIED,
            "CLI Write",
            tool="Write",
        ),
        _case(f"Exit code 1\n{_DB_DENIED}", _DENIED, "CLI Bash", _DB_DENIED),
        _case(
            "EACCES: permission denied, open '/tmp/planted_by_server'",
            _TMP,
            "CLI Read of /tmp",
            tool="Read",
        ),
        _case(
            "EACCES: permission denied, open '/tmp/y.txt.tmp.825.772c5f6d892d'",
            _TMP,
            "CLI Write to /tmp",
            tool="Write",
        ),
        _case("/bin/bash: line 1: /tmp/x: Permission denied", _TMP, "CLI Bash to /tmp"),
        _case(
            _sqlite_traceback("/tmp/x.db"),
            _TMP,
            "sqlite in /tmp: the input names it",
            "sqlite3.OperationalError: unable to open database file",
            call={"command": "python3 -c \"import sqlite3; sqlite3.connect('/tmp/x.db')\""},
        ),
        _case(
            "/bin/bash: line 1: rel.txt: Permission denied",
            _TMP,
            "relative path under cd /tmp",
            call={"command": "cd /tmp && echo x > rel.txt"},
        ),
        _case(
            "/bin/bash: line 1: rel.txt: Permission denied",
            _DENIED,
            "relative path elsewhere",
            call={"command": f"cd {P} && echo x > rel.txt"},
        ),
        _case(
            _bash(stderr=f"{_REFUSAL}\n", exit_code=126),
            DenialKind.REFUSED,
            "custom bash: shim refusal",
            _REFUSAL,
            tool="bash",
        ),
        _case(
            _bash(stdout="wrote /tmp/x ok\n", stderr=f"{_DB_DENIED}\n"),
            _DENIED,
            "custom bash: a denial with /tmp elsewhere",
            _DB_DENIED,
            tool="bash",
        ),
        _case(
            _bash(stderr=f"{_DB_DENIED}\n") + "\n<current_time>…</current_time>",
            _DENIED,
            "custom bash: a notice after the JSON",
            _DB_DENIED,
            tool="bash",
        ),
        _case(_MKTEMP, _TMP, "GNU curly quotes"),
        _case(
            f"ln: failed to create hard link 'x' => '{P}/printer.db': Invalid cross-device link",
            _DENIED,
            "EXDEV",
        ),
        _case(
            f"/tmp/a: ok\n{_DB_DENIED}\n/bin/sh: 1: cannot create /tmp/b: Permission denied",
            _DENIED,
            "a real denial outranks a /tmp one",
            _DB_DENIED,
        ),
        _case(f"x: Permission denied\n{_REFUSAL}", DenialKind.REFUSED, "refusal first", _REFUSAL),
        _case(
            f"{_LOGGED}\n{_HOME_DENIED}",
            _DENIED,
            "a command's own denial beside a logged one",
            _HOME_DENIED,
            role="ops_monitor",
        ),
        pytest.param(
            DenialSource("S1", "watcher", None, f"Agent SDK error: exit code 126\n{_REFUSAL}"),
            DenialKind.REFUSED,
            _REFUSAL,
            id="refusal in a run's error",
        ),
    ],
)
def test_classifies_real_output(source: DenialSource, kind: DenialKind, line: str) -> None:
    hit = classify(source)
    assert hit is not None
    assert (hit.kind, hit.line) == (kind, line)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            _tool('src/printer/support/landlock_exec.py:80:    "landlock: {r}"'), id="source"
        ),
        pytest.param(
            _tool(f"403: Permission denied\n{_REFUSAL}", tool="WebFetch"), id="other tool"
        ),
        pytest.param(
            _tool(f"Cannot read {_NOTES}: [Errno 13] Permission denied", tool="read_file"),
            id="custom file tools run unconfined",
        ),
        pytest.param(
            DenialSource("S1", "agent", None, "broker: Operation not permitted"), id="error"
        ),
        pytest.param(_tool(_bash(stdout="total 4\nnotes.txt\n", exit_code=0), "bash"), id="clean"),
        pytest.param(_tool("1\town"), id="clean CLI"),
        pytest.param(_tool('{"other": 1}', tool="bash"), id="bash JSON of another shape"),
        pytest.param(_tool(_LOGGED, role="ops_monitor"), id="a logged denial"),
        pytest.param(
            _tool(f"{P}/printer.log.2.gz:{_LOGGED}", "Grep", role="ops_monitor"),
            id="a logged denial behind a file prefix",
        ),
    ],
)
def test_no_hit(source: DenialSource) -> None:
    assert classify(source) is None


def test_bash_text_that_isnt_a_result_is_scanned_as_it_is() -> None:
    hit = classify(_tool(f"{{not json\n{_DB_DENIED}", tool="bash"))
    assert hit is not None
    assert (hit.kind, hit.line) == (DenialKind.DENIED, _DB_DENIED)


def test_the_custom_harness_shell_is_scanned_by_its_tool_name() -> None:
    assert "bash" in {tool.__name__ for tool in AGENT_BUILTIN_TOOLS}
    assert "bash" in SCANNED_TOOLS


# --- DenialWatch -------------------------------------------------------------------


def _watch() -> tuple[DenialWatch, Mock]:
    alerts = Mock(spec=AlertManager)
    return DenialWatch(alerts), alerts


async def test_tmp_denials_log_their_own_event_and_never_alert_or_use_the_first_alert() -> None:
    watch, alerts = _watch()
    with capture_logs() as logs:
        await watch.observe([_tool("/bin/bash: line 1: /tmp/x: Permission denied")] * 3)
    assert [log["event"] for log in logs] == ["sandbox_tmp_denial"] * 3
    alerts.send_nowait.assert_not_called()
    await watch.observe([_tool(_DB_DENIED)])
    alerts.send_nowait.assert_called_once()


async def test_a_denial_alerts_once_per_session_and_role() -> None:
    watch, alerts = _watch()
    with capture_logs() as logs:
        await watch.observe([_tool(_DB_DENIED), _tool(_DB_DENIED), _tool(_DB_DENIED, role="hook")])
        await watch.observe([_tool(_DB_DENIED), _tool(_DB_DENIED, session_id="S2")])
    assert [log["event"] for log in logs] == ["sandbox_denial"] * 5
    sent = alerts.send_nowait.call_args_list
    assert [(c.kwargs["session_id"], c.args[1]) for c in sent] == [
        ("S1", "Sandbox denied: agent"),
        ("S1", "Sandbox denied: hook"),
        ("S2", "Sandbox denied: agent"),
    ]
    assert {(c.args[0], c.kwargs["severity"]) for c in sent} == {
        (AlertEvent.SANDBOX_DENIAL, "warning")
    }


async def test_the_first_refusal_alerts_critical_once_per_session() -> None:
    """A line an agent prints can read as a refusal; it uses up only its own session's
    alert."""
    watch, alerts = _watch()
    error = DenialSource("S1", "watcher", None, _REFUSAL)
    printed = _tool(_bash(stderr=_REFUSAL, exit_code=126), "bash", session_id="S1")
    await watch.observe([error, printed, _tool(_DB_DENIED)])
    await watch.observe([DenialSource("S2", "agent", None, _REFUSAL), error])
    sent = alerts.send_nowait.call_args_list
    assert [(c.kwargs["session_id"], c.kwargs["severity"]) for c in sent] == [
        ("S1", "critical"),
        ("S1", "warning"),
        ("S2", "critical"),
    ]
    assert _REFUSAL in sent[0].args[2]


# --- The store's scan --------------------------------------------------------------


async def test_the_scan_reads_new_confined_tool_results_with_their_calls_input(
    tracking_store: TrackingStore,
) -> None:
    await tracking_store.create_session("S1", "test", "noop", "fake")
    cursor = await tracking_store.denial_cursor()
    async with tracking_store.agent_run(
        agent_type=AgentRole.AGENT, session_id="S1", cycle_id=None
    ) as run:
        for seq, (event, tool, text) in enumerate(
            [
                ("tool_call", "Bash", '{"command": "cd /tmp && echo x > rel.txt"}'),
                ("tool_result", "Bash", "/bin/bash: line 1: rel.txt: Permission denied"),
                ("tool_call", "WebFetch", '{"url": "https://x"}'),
                ("tool_result", "WebFetch", "403: Permission denied"),
            ]
        ):
            await tracking_store.append_event(
                run.id, seq=seq, event_type=event, content=text, tool_name=tool,
                tool_call_id=f"call-{seq // 2}",
            )  # fmt: skip
        run.status = AgentRunStatus.FAILED
        run.error = f"Agent SDK error: exit 126\n{_REFUSAL}"

    cursor, sources = await tracking_store.denial_sources(cursor)
    hits = [classify(source) for source in sources]
    assert [(hit.kind, hit.source.tool) for hit in hits if hit is not None] == [
        (DenialKind.TMP, "Bash"),
        (DenialKind.REFUSED, None),
    ]
    _, again = await tracking_store.denial_sources(cursor)
    assert again == []
