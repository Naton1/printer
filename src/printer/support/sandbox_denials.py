"""Find Landlock denials and refusals in agent output, log each, and alert on those that
matter. Where the kernel keeps no Landlock log, a missing grant shows only as an error in a
tool result, and a refused spawn as the shim's ``landlock:`` line. ``/tmp`` denials are
expected while agents move to ``$TMPDIR``: logged apart, never alerted.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum

import structlog

from printer.support.alerts import AlertEvent, AlertManager
from printer.support.landlock_exec import REFUSAL_PREFIX
from printer.support.text import truncate

logger = structlog.get_logger()

# The tools that run confined: the CLI's exec and file tools, and the custom harness's
# bash (its file tools run in the unconfined server).
SCANNED_TOOLS = frozenset({"Bash", "Monitor", "Read", "Write", "Edit", "Glob", "Grep", "bash"})

# Anchored at line start: the shim writes a line of its own, while source or docs an
# agent reads mention it mid-line.
_REFUSAL = re.compile(f"^{re.escape(REFUSAL_PREFIX)}.*$", re.MULTILINE)
# Shells and Python spell a denial out; Node (the CLI's Read and Write) names the errno.
_DENIAL = re.compile(
    r"^.*(?:(?i:permission denied|operation not permitted|read-only file system"
    r"|cross-device link|unable to open database file)|\bE(?:ACCES|PERM|XDEV|ROFS)\b).*$",
    re.MULTILINE,
)
# A Printer log record, as a grep of the log quotes it (after any "file:line:" prefix):
# a denial it holds happened in another run, often one this module already logged.
_LOG_RECORD = re.compile(
    r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z \[(?:debug|info|warning|error|critical) *\] "
)
_PROGRAM = re.compile(r"^\S+: ")  # a diagnostic's "cat: " or "/bin/sh: " prefix
_PATH = re.compile(r"(?<![\w.~/-])/[^\s'\"\u2018\u2019:,]+")
_TMP = re.compile(r"/(?:var/)?tmp(?![\w.-])")
_LINE_CHARS = 300


class DenialKind(StrEnum):
    TMP = "tmp"
    DENIED = "denied"
    REFUSED = "refused"


@dataclass(frozen=True)
class DenialSource:
    """Agent output to check: a tool result (``tool`` set, ``call_input`` its call's
    arguments) or a run's error text."""

    session_id: str | None
    role: str
    tool: str | None
    text: str
    call_input: str = ""


@dataclass(frozen=True)
class Denial:
    kind: DenialKind
    source: DenialSource
    line: str


def classify(source: DenialSource) -> Denial | None:
    """The most serious hit in ``source``: a refusal, then a denial, then a ``/tmp``
    denial. Error text counts only refusals; tool results only from ``SCANNED_TOOLS``."""
    if source.tool is not None and source.tool not in SCANNED_TOOLS:
        return None
    output = _output(source)
    if refusal := _REFUSAL.search(output):
        return Denial(DenialKind.REFUSED, source, truncate(refusal.group(), _LINE_CHARS))
    lines = list(_denial_lines(output))
    if source.tool is None or not lines:
        return None
    input_tmp = _names_tmp_path(source.call_input)
    denied = [line for line in lines if not _names_tmp(line, input_tmp)]
    kind = DenialKind.DENIED if denied else DenialKind.TMP
    return Denial(kind, source, truncate((denied or lines)[0], _LINE_CHARS))


def _output(source: DenialSource) -> str:
    """The custom harness stores a ``bash`` result as JSON (a notice may follow it); text
    that isn't one is scanned as it is."""
    if source.tool == "bash" and source.text.startswith("{"):
        try:
            result, _ = json.JSONDecoder().raw_decode(source.text)
            return f"{result['stdout']}\n{result['stderr']}"
        except ValueError, KeyError, TypeError:
            pass
    return source.text


def refusal_lines(stderr: Iterable[str]) -> list[str]:
    """The shim's lines among a spawn's stderr lines: why a confined spawn never ran."""
    return [line.rstrip() for line in stderr if line.startswith(REFUSAL_PREFIX)]


def shows_tmp_denial(output: str, call_input: str) -> bool:
    """Whether ``output`` holds a denial of ``/tmp``, attributed as ``classify`` does."""
    input_tmp = _names_tmp_path(call_input)
    return any(_names_tmp(line, input_tmp) for line in _denial_lines(output))


def _denial_lines(output: str) -> Iterator[str]:
    lines = (match.group().strip() for match in _DENIAL.finditer(output))
    return (line for line in lines if not _LOG_RECORD.search(line))


def _names_tmp_path(text: str) -> bool:
    return any(_TMP.match(path) for path in _PATH.findall(text))


def _names_tmp(line: str, input_tmp: bool) -> bool:
    """Whether a denial is of ``/tmp``: by every path the line names, or, when it names
    none (``rel.txt: Permission denied``), by whether the call's input names ``/tmp``."""
    if named := _PATH.findall(_PROGRAM.sub("", line, count=1)):
        return all(_TMP.match(path) for path in named)
    return input_tmp


class DenialWatch:
    """Logs every hit. Alerts on the first denial per (session, role) and on the first
    refusal per session, which is critical: a refused spawn never runs."""

    def __init__(self, alerts: AlertManager) -> None:
        self._alerts = alerts
        # (session, role) per denial alert sent, (session, None) per refusal alert.
        self._alerted: set[tuple[str | None, str | None]] = set()
        self._log = logger.bind(component="sandbox")

    async def observe(self, sources: Sequence[DenialSource]) -> None:
        # Classifying megabytes of output is CPU work: off the event loop.
        hits = await asyncio.to_thread(lambda: list(filter(None, map(classify, sources))))
        for hit in hits:
            source = hit.source
            event = "sandbox_tmp_denial" if hit.kind is DenialKind.TMP else "sandbox_denial"
            self._log.warning(
                event,
                kind=hit.kind,
                session_id=source.session_id,
                role=source.role,
                tool=source.tool,
                line=hit.line,
            )
            if hit.kind is DenialKind.TMP:
                continue
            refused = hit.kind is DenialKind.REFUSED
            key = (source.session_id, None if refused else source.role)
            if key in self._alerted:
                continue
            self._alerted.add(key)
            self._alerts.send_nowait(
                AlertEvent.SANDBOX_DENIAL,
                f"Sandbox {hit.kind}: {source.role}",
                f"{source.role} in session {source.session_id}, {source.tool or 'spawn'}:\n"
                f"{hit.line}\nA refusal stops every spawn it covers; a denial means a grant "
                "the role needs may be missing.",
                severity="critical" if refused else "warning",
                session_id=source.session_id,
                skip_cooldown=True,
            )
