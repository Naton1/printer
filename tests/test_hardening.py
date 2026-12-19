"""Startup hardening: no secret stays where an agent (same uid as the server) can read it."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from printer.support import hardening
from printer.support.hardening import ENV_FD_VAR, harden_process

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="prctl and /proc are Linux-only")

# Runs harden_process() in a fresh interpreter: making the test process itself
# non-dumpable would close its own /proc files to every later test.
_HARDENED_CHILD = """
import ctypes, json, os, stat, sys
from printer.support.hardening import harden_process
from printer.support.proc_memory import open_clear_refs, reset_peak_rss

clear_refs_fd = open_clear_refs()
handed_over = harden_process()
try:
    pipe_open = stat.S_ISFIFO(os.fstat(int(sys.argv[1])).st_mode)
except OSError:
    pipe_open = False
print(json.dumps({
    "handed_over": handed_over,
    "secret": os.environ.get("ALPACA_SECRET_KEY"),
    "fd_var_left": "PRINTER_ENV_FD" in os.environ,
    "pipe_open": pipe_open,
    "dumpable": ctypes.CDLL(None).prctl(3, 0, 0, 0, 0),
    "peak_reset": reset_peak_rss(clear_refs_fd),
}))
"""


def _handoff_pipe(values: dict[str, str]) -> int:
    """The read end of a pipe holding ``values``, as the entrypoint hands it over."""
    r, w = os.pipe()
    os.write(w, json.dumps(values).encode())
    os.close(w)
    return r


@linux_only
def test_handoff_lands_on_the_heap_and_the_process_turns_non_dumpable() -> None:
    r = _handoff_pipe({"ALPACA_SECRET_KEY": "sentinel"})
    try:
        child = subprocess.run(
            [sys.executable, "-c", _HARDENED_CHILD, str(r)],
            env={**os.environ, ENV_FD_VAR: str(r)},
            pass_fds=(r,),
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        os.close(r)
    assert json.loads(child.stdout) == {
        "handed_over": True,
        "secret": "sentinel",
        "fd_var_left": False,
        "pipe_open": False,
        "dumpable": 0,
        # Through the fd opened before harden_process: the path is closed after it.
        "peak_reset": True,
    }


@linux_only
def test_a_failed_prctl_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_FD_VAR, str(_handoff_pipe({})))
    failing_libc = SimpleNamespace(prctl=lambda *_: -1)
    monkeypatch.setattr(hardening.ctypes, "CDLL", lambda *_, **__: failing_libc)
    with pytest.raises(OSError, match="PR_SET_DUMPABLE"):
        harden_process()


def test_without_a_handoff_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_FD_VAR, raising=False)
    before = dict(os.environ)
    assert harden_process() is False
    assert dict(os.environ) == before
