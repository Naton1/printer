#!/usr/bin/env -S python3 -I
"""Confine this process with Landlock, then exec the real program in its place.

Takes its policy from ``PRINTER_LANDLOCK`` (JSON: absolute ``exec``, plus ``rw``, ``ro``
and ``list`` path lists), removes it from the env, and execs ``[exec, *argv[1:]]``.
Nothing runs unconfined: every failure prints a ``landlock:`` line and exits 126.
Stdlib only: it runs before anything is confined.
"""

import contextlib
import ctypes
import errno
import json
import os
import stat
import struct
import sys

# Spares importing typing on every spawn: 3.14 leaves annotations unevaluated.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import NoReturn

POLICY_ENV = "PRINTER_LANDLOCK"
# Starts every line the shim writes; the denial detector matches it.
REFUSAL_PREFIX = "landlock: "
REFUSED_EXIT = 126
MIN_ABI = 3
# Confined processes, and all they start, die before the server when memory runs out.
OOM_SCORE_ADJ = 500

# Read-only for every policy; one the image lacks is skipped. The install itself
# (source and venv) comes in each policy's ro list.
_SYSTEM_RO = ("/usr", "/etc", "/opt", "/var", "/run", "/srv", "/sys", "/proc")

# The Landlock syscalls share one number on every architecture.
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
if sys.platform == "linux":
    _O_PATH = os.O_PATH
else:
    _O_PATH = 0

_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR, _TRUNCATE = 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 14
# Every filesystem right up to ABI 3, enforced alike on every kernel from ABI 3 up
# (ABI 4 adds only network rights).
_HANDLED = (1 << 15) - 1
# A rule on a file may hold only these; the rest apply to directories.
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE
_ACCESS = {"rw": _HANDLED, "ro": _EXECUTE | _READ_FILE | _READ_DIR, "list": _READ_DIR}
_DEV = _READ_FILE | _WRITE_FILE | _READ_DIR | _TRUNCATE

_LIBC = ctypes.CDLL(None, use_errno=True)

type _Rule = tuple[int, str, bool]  # access, path, whether a missing path refuses


def probe_abi() -> tuple[int, str]:
    """The kernel's Landlock ABI, or 0 and the errno name when the syscall fails."""
    try:
        return _syscall(
            _CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION)
        ), ""
    except OSError as e:
        return 0, errno.errorcode.get(e.errno or 0, "unknown")


def _refuse(reason: str) -> NoReturn:
    sys.stderr.write(f"{REFUSAL_PREFIX}{reason}; refusing to run unconfined\n")
    sys.exit(REFUSED_EXIT)


def _is_abs(path: object) -> bool:
    return isinstance(path, str) and os.path.isabs(path)


def _parse(raw: str) -> tuple[str, list[_Rule]]:
    """The program to exec and the policy's rules; refuses a malformed policy."""
    try:
        policy = json.loads(raw)
        program, grants = policy["exec"], {kind: policy.get(kind, []) for kind in _ACCESS}
        if not _is_abs(program) or not all(
            isinstance(paths, list) and all(map(_is_abs, paths)) for paths in grants.values()
        ):
            raise ValueError
    except ValueError, TypeError, KeyError, RecursionError:
        _refuse(f"malformed {POLICY_ENV}")
    return program, [
        (_ACCESS[kind], path, True) for kind, paths in grants.items() for path in paths
    ]


def _syscall(number: int, *args: object) -> int:
    result = int(_LIBC.syscall(ctypes.c_long(number), *args))
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


def _restrict(rules: list[_Rule]) -> None:
    """Confine this process to ``rules`` plus the system base, for good."""
    base: list[_Rule] = [(_ACCESS["ro"], path, False) for path in _SYSTEM_RO]
    base += [(_DEV, "/dev", False), (_HANDLED, "/dev/shm", False)]
    attr = ctypes.create_string_buffer(struct.pack("=Q", _HANDLED), 8)
    ruleset = _syscall(_CREATE_RULESET, attr, ctypes.c_size_t(8), ctypes.c_uint32(0))
    for access, path, required in base + rules:
        try:
            fd = os.open(path, _O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            if required:
                _refuse(f"grant path missing: {path}")
            continue
        try:
            allowed = access if stat.S_ISDIR(os.fstat(fd).st_mode) else access & _FILE_RIGHTS
            # struct landlock_path_beneath_attr is packed: u64 rights, s32 fd.
            rule = ctypes.create_string_buffer(struct.pack("=Qi", allowed, fd), 12)
            _syscall(
                _ADD_RULE,
                ctypes.c_int(ruleset),
                ctypes.c_int(_RULE_PATH_BENEATH),
                rule,
                ctypes.c_uint32(0),
            )
        finally:
            os.close(fd)
    if _LIBC.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    _syscall(_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    os.close(ruleset)


def main() -> None:
    raw = os.environ.pop(POLICY_ENV, None)
    if raw is None:
        _refuse(f"no {POLICY_ENV} policy")
    program, rules = _parse(raw)
    if sys.platform != "linux":
        _refuse(f"Landlock needs Linux, not {sys.platform}")
    abi, err = probe_abi()
    if abi < MIN_ABI:
        cause = f" ({err})" if err else ""
        _refuse(f"kernel {os.uname().release} gives Landlock ABI {abi}{cause}, below {MIN_ABI}")
    # Raising its own score needs no privilege (it can't write /proc once confined); a
    # process already above it fails to lower it, and keeps its own.
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
        f.write(str(OOM_SCORE_ADJ))
    try:
        _restrict(rules)
    except OSError as e:
        _refuse(f"cannot confine: {e}")
    try:
        os.execv(program, [program, *sys.argv[1:]])
    except OSError as e:
        sys.stderr.write(f"{REFUSAL_PREFIX}cannot exec {program}: {e.strerror}\n")
        sys.exit(REFUSED_EXIT)


if __name__ == "__main__":
    main()
