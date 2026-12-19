"""Log file reader — parses structlog ConsoleRenderer output and supports tailing."""

from __future__ import annotations

import html as html_mod
import re
from dataclasses import dataclass, replace
from pathlib import Path

# Matches: "2026-03-03T02:38:51.783958Z [info     ] event_name   key=value ..."
_LINE_RE = re.compile(
    r"^(?P<timestamp>\S+)\s+"
    r"\[(?P<level>\w+)\s*\]\s+"
    r"(?P<rest>.*)$"
)

# Matches key=value or key='value with spaces'
_KV_RE = re.compile(r"(?<=\s)(\w+)=(?:'([^']*)'|(\S+))")

LEVEL_ORDER: dict[str, int] = {
    "debug": 0,
    "info": 1,
    "warning": 2,
    "error": 3,
    "critical": 4,
}

_LEVEL_BADGES: dict[str, str] = {
    "debug": "DBG",
    "info": "INF",
    "warning": "WRN",
    "error": "ERR",
    "critical": "CRT",
}


@dataclass(frozen=True, slots=True)
class LogEntry:
    """A single parsed log line."""

    raw: str
    timestamp: str
    level: str
    event: str
    strategy: str | None
    component: str | None
    key_values: tuple[tuple[str, str], ...]
    parsed: bool = True

    @property
    def level_num(self) -> int:
        return LEVEL_ORDER.get(self.level, 1)


def _parse_key_values(rest: str) -> tuple[tuple[str, str], ...]:
    """Extract key=value pairs from the rest of a structlog line."""
    pairs: list[tuple[str, str]] = []
    for m in _KV_RE.finditer(rest):
        key = m.group(1)
        value = m.group(2) if m.group(2) is not None else m.group(3)
        pairs.append((key, value))
    return tuple(pairs)


def parse_line(line: str) -> LogEntry:
    """Parse a single structlog ConsoleRenderer line."""
    line = line.rstrip()
    m = _LINE_RE.match(line)
    if not m:
        # A continuation of the record above (a traceback, a value's later lines),
        # which _carry_record gives that record's fields; it names no event itself.
        return LogEntry(
            raw=line,
            timestamp="",
            level="info",
            event="",
            strategy=None,
            component=None,
            key_values=(),
            parsed=False,
        )
    rest = m.group("rest")
    # Event is everything before the first key=value pair
    first_kv = _KV_RE.search(rest)
    event = rest[: first_kv.start()].strip() if first_kv else rest.strip()
    if not event:
        event_parts = rest.split()
        event = event_parts[0] if event_parts else rest
    key_values = _parse_key_values(rest)
    kv_dict = dict(key_values)
    return LogEntry(
        raw=line,
        timestamp=m.group("timestamp"),
        level=m.group("level").strip(),
        event=event,
        strategy=kv_dict.get("strategy"),
        component=kv_dict.get("component"),
        key_values=key_values,
    )


def render_log_html(entry: LogEntry) -> str:
    """Render a LogEntry as structured HTML."""
    css_class = f"log-{entry.level}"

    raw_attr = html_mod.escape(entry.raw, quote=True)
    copy_btn = '<span class="log-copy" onclick="copyLogLine(this)">&#x2398;</span>'

    # Unparsed lines (tracebacks, etc.) — render as raw text
    if not entry.parsed:
        escaped = html_mod.escape(entry.raw)
        return (
            f'<div class="log-line log-raw {css_class}" data-raw="{raw_attr}">'
            f"{escaped}{copy_btn}</div>"
        )

    # Timestamp: show MM/DD HH:MM:SS, full ISO in title
    ts = entry.timestamp
    time_short = html_mod.escape(f"{ts[5:7]}/{ts[8:10]} {ts[11:19]}")
    ts_escaped = html_mod.escape(entry.timestamp)
    ts_html = f'<span class="log-ts" title="{ts_escaped}">{time_short}</span>'

    # Level badge
    badge_text = _LEVEL_BADGES.get(entry.level, entry.level.upper()[:3])
    badge_html = f'<span class="log-badge log-badge-{entry.level}">{badge_text}</span>'

    # Event name
    event_escaped = html_mod.escape(entry.event)
    event_html = f'<span class="log-event">{event_escaped}</span>'

    # Key=value pairs
    kv_parts: list[str] = []
    for key, value in entry.key_values:
        k_esc = html_mod.escape(key)
        v_esc = html_mod.escape(value)
        kv_parts.append(
            f'<span class="log-kv">'
            f'<span class="log-key">{k_esc}</span>'
            f'=<span class="log-val">{v_esc}</span>'
            f"</span>"
        )
    kv_html = " ".join(kv_parts)

    inner = f"{ts_html} {badge_html} {event_html}"
    if kv_html:
        inner += f" {kv_html}"

    return f'<div class="log-line {css_class}" data-raw="{raw_attr}">{inner} {copy_btn}</div>'


def _carry_record(entries: list[LogEntry], prev: LogEntry | None = None) -> list[LogEntry]:
    """Give unparsed lines (tracebacks, a value's later lines) the record they continue:
    the preceding parsed line's level, event, strategy and component. A filter then
    keeps or drops a record whole, and no line of a traceback (or of the HTML error
    page one can end in) reads as an event of its own. *prev* is the record carried
    in from an earlier read."""
    out: list[LogEntry] = []
    for entry in entries:
        if entry.parsed:
            prev = entry
        elif prev is not None:
            entry = replace(
                entry,
                level=prev.level,
                event=prev.event,
                strategy=prev.strategy,
                component=prev.component,
            )
        out.append(entry)
    return out


def read_tail(path: Path, max_lines: int = 2000) -> tuple[list[LogEntry], int]:
    """Read the last *max_lines* lines from the log file.

    Returns ``(entries, file_byte_position)`` where *file_byte_position* is the
    byte offset at the end of the file, used to resume tailing via
    :func:`read_new_lines`.
    """
    try:
        f = open(path, "rb")  # noqa: SIM115
    except FileNotFoundError:
        return [], 0
    with f:
        f.seek(0, 2)
        file_size = f.tell()
        if file_size == 0:
            return [], 0

        chunk_size = 8192
        lines: list[bytes] = []
        position = file_size

        while position > 0 and len(lines) <= max_lines:
            read_size = min(chunk_size, position)
            position -= read_size
            f.seek(position)
            chunk = f.read(read_size)
            chunk_lines = chunk.split(b"\n")

            if lines:
                # Merge partial line from previous chunk
                chunk_lines[-1] += lines[0]
                lines = chunk_lines + lines[1:]
            else:
                lines = chunk_lines

    text_lines = [line.decode("utf-8", errors="replace") for line in lines if line]
    text_lines = text_lines[-max_lines:]
    return _carry_record([parse_line(line) for line in text_lines]), file_size


def matches_filter(
    entry: LogEntry,
    min_level: int,
    strategy: str,
    component: str = "",
    event: str = "",
) -> bool:
    """Check if a log entry passes level, strategy, component, and event filters."""
    if entry.level_num < min_level:
        return False
    if strategy and entry.strategy != strategy:
        return False
    if component and entry.component != component:
        return False
    return not (event and entry.event != event)


# Maximum bytes to read in a single read_new_lines call (1 MB).
_MAX_READ_BYTES = 1_048_576


def read_new_lines(
    path: Path, after_position: int, prev: LogEntry | None = None
) -> tuple[list[LogEntry], int]:
    """Read lines appended after *after_position* bytes.

    Returns ``(new_entries, new_position)``.  Handles file truncation
    (e.g. log rotation) by resetting to the current end of file.
    Caps reads at 1 MB to prevent unbounded memory usage on reconnect.
    *prev* seeds the record carry for unparsed lines (a traceback split across
    calls); pass the last returned entry to thread it.
    """
    try:
        f = open(path, "rb")  # noqa: SIM115
    except FileNotFoundError:
        return [], after_position
    with f:
        f.seek(0, 2)
        current_size = f.tell()

        if current_size <= after_position:
            return [], current_size

        # Cap how far back we read to avoid loading huge log files into memory
        effective_start = max(after_position, current_size - _MAX_READ_BYTES)
        f.seek(effective_start)
        new_data = f.read()

    raw_lines = new_data.decode("utf-8", errors="replace").split("\n")
    entries = [parse_line(line) for line in raw_lines if line.strip()]
    return _carry_record(entries, prev), current_size
