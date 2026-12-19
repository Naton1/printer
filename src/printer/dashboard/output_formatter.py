"""Stateful formatter that converts typed agent events into styled HTML.

Two rendering modes:

**Static** (completed cycles) — nested ``<details>``/``<pre>`` elements::

    html = format_events(event_rows)

**Streaming** (SSE) — flat, self-contained ``<div>`` elements that can be
appended via ``insertAdjacentHTML('beforeend')``::

    fmt = OutputFormatter(streaming=True)
    for event_type, content in events:
        html += fmt.format_event(event_type, content)
    html += fmt.close()
"""

import html
import re
from enum import Enum, auto

from printer.tracking.models import EventBlock, EventType

# ── Section types ────────────────────────────────────────────────────────────


class _Section(Enum):
    PLAIN = auto()
    THINKING = auto()
    TOOL_CALL = auto()
    TOOL_RESULT = auto()
    TOOL_ERROR = auto()
    RUN_SUMMARY = auto()
    CYCLE_ERROR = auto()
    COMPACTION = auto()
    NOTICE = auto()


_EVENT_TO_SECTION: dict[str, _Section] = {
    EventType.THINKING: _Section.THINKING,
    EventType.TEXT: _Section.PLAIN,
    EventType.TOOL_CALL: _Section.TOOL_CALL,
    EventType.TOOL_RESULT: _Section.TOOL_RESULT,
    EventType.TOOL_ERROR: _Section.TOOL_ERROR,
    EventType.SUMMARY: _Section.RUN_SUMMARY,
    EventType.ERROR: _Section.CYCLE_ERROR,
    EventType.COMPACTION: _Section.COMPACTION,
    EventType.NOTICE: _Section.NOTICE,
}

# Sections where a distinct tool_call_id starts a new visual unit. A run of these
# (parallel calls, or back-to-back results from different tools) must emit one
# marker per call — not collapse under the first one's marker.
_TOOL_SECTIONS: frozenset[_Section] = frozenset(
    {_Section.TOOL_CALL, _Section.TOOL_RESULT, _Section.TOOL_ERROR}
)


# ── Static-mode HTML fragments ──────────────────────────────────────────────


def _ts_span(ts: str) -> str:
    """Return an HTML timestamp span, or empty string if no timestamp."""
    if not ts:
        return ""
    # Format ISO timestamps to HH:MM:SS for display
    if "T" in ts:
        ts = ts.split("T")[1][:8]
    return f' <span class="out-ts">{ts}</span>'


def _id_badge(tool_call_id: str) -> str:
    """Return a short monospace ID badge for matching calls to results."""
    if not tool_call_id:
        return ""
    short = tool_call_id[-4:]
    return f' <code class="out-id">{html.escape(short)}</code>'


def _open_thinking(ts: str = "") -> str:
    return (
        '<details class="out-thinking">'
        f"<summary>Thinking\u2026{_ts_span(ts)}</summary>"
        '<pre class="out-pre">'
    )


def _open_tool(name: str, ts: str = "", tool_call_id: str = "") -> str:
    safe = html.escape(name)
    return (
        f'<details class="out-tool" open>'
        f"<summary>\u2699\ufe0e {safe}{_id_badge(tool_call_id)}{_ts_span(ts)}</summary>"
        f'<pre class="out-pre">'
    )


def _open_result_or_error(kind: str, name: str = "", ts: str = "", tool_call_id: str = "") -> str:
    label = ""
    if name:
        safe = html.escape(name)
        id_ts = f"{_id_badge(tool_call_id)}{_ts_span(ts)}"
        label = f'<span class="out-{kind}-label">\u21a9 {safe}{id_ts}</span>'
    return f'<div class="out-{kind}">{label}<pre class="out-pre">'


def _open_block(css_class: str, ts: str = "") -> str:
    return f'<div class="{css_class}"><pre class="out-pre">{_ts_span(ts)}\n'


def _open_plain() -> str:
    return '<div class="out-text">'


def _open_compaction(ts: str = "") -> str:
    return (
        '<details class="out-compaction">'
        f"<summary>✂︎ Context compacted{_ts_span(ts)}</summary>"
        '<pre class="out-pre">'
    )


def _open_notice(ts: str = "") -> str:
    return (
        '<div class="out-notice">'
        f'<span class="out-notice-label">⚑ Notice{_ts_span(ts)}</span>'
        '<pre class="out-pre">'
    )


_CLOSE: dict[_Section, str] = {
    _Section.THINKING: "</pre></details>",
    _Section.TOOL_CALL: "</pre></details>",
    _Section.TOOL_RESULT: "</pre></div>",
    _Section.TOOL_ERROR: "</pre></div>",
    _Section.RUN_SUMMARY: "</pre></div>",
    _Section.CYCLE_ERROR: "</pre></div>",
    _Section.COMPACTION: "</pre></details>",
    _Section.NOTICE: "</pre></div>",
    _Section.PLAIN: "</div>",
}

# ── Streaming-mode CSS class mapping ────────────────────────────────────────

_CHUNK_CLASS: dict[_Section, str] = {
    _Section.PLAIN: "out-chunk out-chunk-plain",
    _Section.THINKING: "out-chunk out-chunk-thinking",
    _Section.TOOL_CALL: "out-chunk out-chunk-tool",
    _Section.TOOL_RESULT: "out-chunk out-chunk-result",
    _Section.TOOL_ERROR: "out-chunk out-chunk-error",
    _Section.RUN_SUMMARY: "out-chunk out-chunk-summary",
    _Section.CYCLE_ERROR: "out-chunk out-chunk-cycle-error",
    _Section.COMPACTION: "out-chunk out-chunk-compaction",
    _Section.NOTICE: "out-chunk out-chunk-notice",
}


# ── Formatter ────────────────────────────────────────────────────────────────


class OutputFormatter:
    """Stateful converter from typed agent events to styled HTML.

    When *streaming* is True, emit flat self-contained ``<div>`` elements
    (appended over SSE); otherwise emit nested ``<details>``/``<pre>`` blocks.
    """

    def __init__(self, *, streaming: bool = False) -> None:
        self._section = _Section.PLAIN
        self._streaming = streaming
        self._opened = False
        self._current_parent_id: str | None = None
        self._current_tool_call_id: str | None = None
        self._subagent_names: dict[str, str] = {}

    def format_event(
        self,
        event_type: str,
        content: str,
        tool_name: str = "",
        timestamp: str = "",
        tool_call_id: str = "",
        parent_tool_use_id: str = "",
        *,
        new_block: bool = False,
    ) -> str:
        """Convert a typed event into HTML.

        When *event_type* differs from the current section or *new_block* is True,
        a section transition is emitted.  Set *new_block* for reassembled blocks
        (static rendering); leave False for streaming chunks of the same block.
        """
        parts: list[str] = []

        if event_type == EventType.TOOL_CALL and tool_call_id:
            self._subagent_names[tool_call_id] = tool_name

        # Emit context marker when subagent attribution changes
        ptid = parent_tool_use_id or None
        if ptid != self._current_parent_id:
            old_parent = self._current_parent_id
            self._current_parent_id = ptid
            if ptid:
                # A nested subagent whose spawning tool_call was never recorded has
                # no name to map to — show a generic label with a short id suffix
                # rather than leaking the raw toolu_ id into the UI.
                name = self._subagent_names.get(ptid) or f"subagent …{ptid[-4:]}"
                parts.append(self._emit_context_marker(name))
            elif old_parent:
                parts.append(self._emit_context_marker(None))

        section = _EVENT_TO_SECTION.get(event_type, _Section.PLAIN)

        # A different tool_call_id within a tool section is a new unit, even
        # though the section is unchanged — otherwise parallel calls/results
        # collapse under the first marker and get mis-attributed.
        tool_unit_changed = (
            section in _TOOL_SECTIONS
            and bool(tool_call_id)
            and tool_call_id != self._current_tool_call_id
        )
        needs_transition = (
            section != self._section or not self._opened or new_block or tool_unit_changed
        )
        if needs_transition:
            parts.append(self._transition(section, tool_name, timestamp, tool_call_id))

        if section in _TOOL_SECTIONS:
            self._current_tool_call_id = tool_call_id or None
        else:
            self._current_tool_call_id = None

        if content:
            parts.append(self._emit_content(content))

        return "".join(parts)

    def close(self) -> str:
        """Close any open section."""
        if not self._streaming and self._opened:
            out = _CLOSE[self._section]
            self._opened = False
            return out
        return ""

    # ── internals ────────────────────────────────────────────────────────

    def _emit_context_marker(self, label: str | None) -> str:
        """Emit a subagent attribution marker. label=None means returning to main agent."""
        if label is not None:
            arrow = f"\u25b6 {html.escape(label)}"
            css_variant = "subagent"
            static_variant = "enter"
        else:
            arrow = "\u25c0"
            css_variant = "main"
            static_variant = "exit"
        if self._streaming:
            return f'<div class="out-marker out-marker-{css_variant}">{arrow}</div>'
        out = ""
        if self._opened:
            out += _CLOSE[self._section]
            self._opened = False
        return (
            out + f'<div class="out-subagent-header out-subagent-header-{static_variant}">'
            f"{arrow}</div>"
        )

    def _transition(
        self, section: _Section, tool_name: str, timestamp: str, tool_call_id: str
    ) -> str:
        if self._streaming:
            return self._transition_streaming(section, tool_name, timestamp, tool_call_id)
        return self._transition_static(section, tool_name, timestamp, tool_call_id)

    def _transition_static(
        self, section: _Section, tool_name: str, timestamp: str, tool_call_id: str
    ) -> str:
        out = ""
        if self._opened:
            out += _CLOSE[self._section]
        self._section = section
        self._opened = True

        match section:
            case _Section.THINKING:
                out += _open_thinking(timestamp)
            case _Section.TOOL_CALL:
                out += _open_tool(tool_name, timestamp, tool_call_id)
            case _Section.TOOL_RESULT:
                out += _open_result_or_error("result", tool_name, timestamp, tool_call_id)
            case _Section.TOOL_ERROR:
                out += _open_result_or_error("error", tool_name, timestamp, tool_call_id)
            case _Section.RUN_SUMMARY:
                out += _open_block("out-run-summary", timestamp)
            case _Section.CYCLE_ERROR:
                out += _open_block("out-cycle-error", timestamp)
            case _Section.COMPACTION:
                out += _open_compaction(timestamp)
            case _Section.NOTICE:
                out += _open_notice(timestamp)
            case _Section.PLAIN:
                out += _open_plain()
            case _:
                raise ValueError(f"Unknown section: {section}")
        return out

    def _transition_streaming(
        self, section: _Section, tool_name: str, timestamp: str, tool_call_id: str
    ) -> str:
        self._section = section
        self._opened = True
        ts_html = _ts_span(timestamp)
        badge = _id_badge(tool_call_id)
        match section:
            case _Section.THINKING:
                return f'<div class="out-marker out-marker-thinking">Thinking\u2026{ts_html}</div>'
            case _Section.TOOL_CALL:
                safe = html.escape(tool_name)
                return (
                    f'<div class="out-marker out-marker-tool">'
                    f"\u2699\ufe0e {safe}{badge}{ts_html}</div>"
                )
            case _Section.TOOL_RESULT | _Section.TOOL_ERROR:
                if tool_name:
                    safe = html.escape(tool_name)
                    suffix = "result" if section is _Section.TOOL_RESULT else "error"
                    return (
                        f'<div class="out-marker out-marker-{suffix}">'
                        f"\u21a9 {safe}{badge}{ts_html}</div>"
                    )
                return ""
            case _Section.RUN_SUMMARY:
                return f'<div class="out-marker out-marker-summary">{ts_html}</div>'
            case _Section.CYCLE_ERROR:
                return f'<div class="out-marker out-marker-cycle-error">Error{ts_html}</div>'
            case _Section.COMPACTION:
                return (
                    f'<div class="out-marker out-marker-compaction">'
                    f"✂︎ Context compacted{ts_html}</div>"
                )
            case _Section.NOTICE:
                return f'<div class="out-marker out-marker-notice">⚑ Notice{ts_html}</div>'
            case _Section.PLAIN:
                return ""
            case _:
                raise ValueError(f"Unknown section: {section}")

    def _emit_content(self, text: str) -> str:
        if self._streaming:
            return self._emit_content_streaming(text)
        return self._emit_content_static(text)

    def _emit_content_static(self, text: str) -> str:
        return html.escape(text)

    def _emit_content_streaming(self, text: str) -> str:
        escaped = html.escape(text)
        if not escaped.strip():
            return ""
        css = _CHUNK_CLASS[self._section]
        return f'<div class="{css}">{escaped}</div>'


# ── Post-processing ──────────────────────────────────────────────────────────

# Tool calls with no args produce an empty <pre> inside a <details>.
# Replace these with a plain non-interactive <div>.
_EMPTY_TOOL_RE = re.compile(
    r'<details class="out-tool" open><summary>((?:(?!</summary>).)*?)</summary>'
    r'<pre class="out-pre"></pre></details>'
)


# ── Convenience ──────────────────────────────────────────────────────────────


def format_events(events: list[EventBlock]) -> str:
    """Format a list of typed event blocks into complete HTML (non-streaming)."""
    fmt = OutputFormatter()
    parts = [
        fmt.format_event(
            ev["event_type"],
            ev["content"],
            tool_name=ev["tool_name"] or "",
            timestamp=ev["timestamp"] or "",
            tool_call_id=ev["tool_call_id"] or "",
            parent_tool_use_id=ev.get("parent_tool_use_id") or "",
            new_block=True,
        )
        for ev in events
    ]
    parts.append(fmt.close())
    return _EMPTY_TOOL_RE.sub(r'<div class="out-tool-empty">\1</div>', "".join(parts))
