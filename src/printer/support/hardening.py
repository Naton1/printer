"""Startup hardening for the server process: keep secrets out of every agent's reach.

Agents run as the server's uid, so anything in a child's environment, or in the
server's own readable ``/proc`` files, is theirs to read.
"""

from __future__ import annotations

import ctypes
import json
import os

from printer.config import sanitize_agent_env

# Set by the container entrypoint (docker/entrypoint.py): the env file's inherited pipe.
ENV_FD_VAR = "PRINTER_ENV_FD"
_PR_SET_DUMPABLE = 4


def harden_process() -> bool:
    """Take the container entrypoint's env handoff and make this process non-dumpable;
    without a handoff, change nothing. Returns whether the handoff happened, which
    only the container's entrypoint makes.

    Loads the handed-over values into ``os.environ`` (heap only) and closes the
    pipe. Non-dumpable makes the process's memory and ``/proc`` files unreadable
    to every other process of its uid, the process itself included.
    """
    fd = os.environ.pop(ENV_FD_VAR, None)
    if fd is None:
        return False
    with os.fdopen(int(fd), "rb") as pipe:
        os.environ.update(json.load(pipe))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_DUMPABLE, 0) failed")
    return True


def seal_secret_env() -> None:
    """Remove every secret from ``os.environ``, so no child process inherits one, and
    withhold what kind of account Printer trades.

    Both then live only in what was loaded before the seal: a secret read from the
    environment afterwards is missing, and a ``Settings`` built from it fails to load.
    """
    sanitize_agent_env(os.environ)
