"""Internal message / content model for the custom agent loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

import structlog

from printer.support.utils import dec_str

_log = structlog.get_logger()

# ── Content blocks ──────────────────────────────────────────────────────────


@dataclass
class TextBlock:
    text: str = ""
    # The assistant message's phase as the Responses API labelled it (e.g.
    # "commentary", "final_answer"); replayed so its reasoning stays usable.
    phase: str | None = None


@dataclass
class ThinkingBlock:
    thinking: str = ""
    # Encrypted reasoning; required to retain the thought chain across turns.
    encrypted_content: str | None = None


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class TextChunk:
    text: str = ""
    kind: Literal["text"] = "text"


@dataclass
class ImageChunk:
    """``data`` is base64-encoded."""

    media_type: str = ""
    data: str = ""
    kind: Literal["image"] = "image"


ToolResultChunk = TextChunk | ImageChunk


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str | list[ToolResultChunk]
    is_error: bool = False


@dataclass
class ServerToolBlock:
    """One opaque wire block from a provider-native tool round-trip.

    Used for server-side tools the provider executes natively (e.g. OpenAI
    ``web_search_call``). A provider may surface one round-trip as a single
    block or a call+result pair; we mirror its shape 1:1, storing the raw
    wire dict so it round-trips verbatim on subsequent turns.
    """

    raw: dict[str, Any] = field(default_factory=dict)


ContentBlock = TextBlock | ThinkingBlock | ToolUseBlock | ToolResultBlock | ServerToolBlock


# ── Messages ────────────────────────────────────────────────────────────────


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: list[ContentBlock] = field(default_factory=list)


@dataclass
class AssistantMessage(Message):
    """An in-flight assistant message accumulated across stream events."""

    role: Literal["user", "assistant"] = "assistant"
    # Per-tool-call accumulators keyed by tool_use_id.
    _tool_input_chunks: dict[str, list[str]] = field(default_factory=dict)
    _tool_names: dict[str, str] = field(default_factory=dict)
    # Active block index for streaming (None = no block in progress).
    _active_text_idx: int | None = None
    _active_thinking_idx: int | None = None

    def append_text(self, delta: str) -> None:
        if self._active_text_idx is None:
            self._active_text_idx = len(self.content)
            self.content.append(TextBlock(text=""))
        block = self.content[self._active_text_idx]
        if isinstance(block, TextBlock):
            block.text += delta

    def append_thinking(self, delta: str, encrypted_content: str | None = None) -> None:
        if self._active_thinking_idx is None:
            self._active_thinking_idx = len(self.content)
            self.content.append(ThinkingBlock(thinking=""))
        block = self.content[self._active_thinking_idx]
        if isinstance(block, ThinkingBlock):
            block.thinking += delta
            if encrypted_content is not None:
                block.encrypted_content = encrypted_content

    def end_text(self, phase: str | None = None) -> None:
        if phase is not None and self._active_text_idx is not None:
            block = self.content[self._active_text_idx]
            if isinstance(block, TextBlock):
                block.phase = phase
        self._active_text_idx = None

    def end_thinking(self) -> None:
        self._active_thinking_idx = None

    def apply(self, event: ProviderEvent) -> ContentBlock | None:
        """Fold one stream event into the message. Returns the block a stop event
        closed: the text or thinking block streaming into (None when none was), or
        the finished tool call. Events that carry no content change nothing."""
        match event:
            case TextDeltaEvent(delta=delta):
                self.append_text(delta)
            case TextStopEvent(phase=phase):
                closed = self._block_at(self._active_text_idx)
                self.end_text(phase=phase)
                return closed
            case ThinkingDeltaEvent(delta=delta, encrypted_content=encrypted):
                self.append_thinking(delta, encrypted_content=encrypted)
            case ThinkingStopEvent():
                closed = self._block_at(self._active_thinking_idx)
                self.end_thinking()
                return closed
            case ToolUseStartEvent(tool_id=tool_id, name=name):
                self.start_tool_use(tool_id, name)
            case ToolUseDeltaEvent(tool_id=tool_id, json_fragment=fragment):
                self.tool_use_chunk(tool_id, fragment)
            case ToolUseStopEvent(tool_id=tool_id):
                return self.finalize_tool_use(tool_id)
            case ServerToolCallEvent(raw_blocks=raw):
                self.append_server_tool(raw)
            case (
                TextStartEvent()
                | ThinkingStartEvent()
                | UsageEvent()
                | MessageStopEvent()
                | ProviderErrorEvent()
                | StreamResetEvent()
            ):
                pass
            case _:
                raise ValueError(f"Unknown provider event: {type(event).__name__}")
        return None

    def _block_at(self, index: int | None) -> ContentBlock | None:
        return None if index is None else self.content[index]

    def append_server_tool(self, raw_blocks: list[dict[str, Any]]) -> None:
        """Append one ServerToolBlock per wire block — used for provider-native tools."""
        self.end_text()
        self.end_thinking()
        for raw in raw_blocks:
            self.content.append(ServerToolBlock(raw=dict(raw)))

    def start_tool_use(self, tool_id: str, name: str) -> None:
        self._tool_names[tool_id] = name
        self._tool_input_chunks[tool_id] = []
        # End any in-flight text/thinking blocks before tool use.
        self.end_text()
        self.end_thinking()

    def tool_use_chunk(self, tool_id: str, json_fragment: str) -> None:
        self._tool_input_chunks.setdefault(tool_id, []).append(json_fragment)

    def finalize_tool_use(self, tool_id: str) -> ToolUseBlock:
        """Build the final ToolUseBlock with parsed input. Empty input → {}; on
        parse failure log and fall back to {} (mirrors Claude Code)."""
        name = self._tool_names.get(tool_id, "")
        raw = "".join(self._tool_input_chunks.get(tool_id, [])).strip()
        parsed: dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                _log.warning("tool_input_json_parse_fail", tool_name=name, input_len=len(raw))
        block = ToolUseBlock(id=tool_id, name=name, input=parsed)
        self.content.append(block)
        return block

    def tool_calls(self) -> list[ToolUseBlock]:
        """All finalized tool use blocks in this assistant message."""
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    def text_only(self) -> str:
        """Concatenated text content (excludes thinking and tool calls)."""
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))


# ── Tool schema seen by providers ───────────────────────────────────────────


@dataclass
class ToolSchema:
    """Provider-agnostic tool schema for the agent loop.

    Each provider translates this into its wire format (e.g. OpenAI
    ``parameters``).
    """

    name: str
    description: str
    input_schema: dict[str, Any]


# ── Usage accounting ────────────────────────────────────────────────────────


@dataclass
class Usage:
    """Token counts for one or more provider calls.

    ``input_tokens`` is the whole prompt, cache reads and writes included; the
    two cache fields are subsets of it.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens

    def metadata_fields(
        self, cost: Decimal | None, peak_context_tokens: int | None = None
    ) -> dict[str, str]:
        """Token/cost fields in the string-keyed ``AgentResult.metadata`` shape;
        cost is left out when unknown."""
        fields = {
            "input_tokens": str(self.input_tokens),
            "output_tokens": str(self.output_tokens),
            "cache_read_input_tokens": str(self.cache_read_input_tokens),
            "cache_creation_input_tokens": str(self.cache_creation_input_tokens),
        }
        if cost is not None:
            fields["cost_usd"] = dec_str(cost)
        if peak_context_tokens is not None:
            fields["peak_context_tokens"] = str(peak_context_tokens)
        return fields


# ── Stream events ───────────────────────────────────────────────────────────


class StopReason(StrEnum):
    """Normalized stop reasons across providers."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


@dataclass
class TextStartEvent:
    pass


@dataclass
class TextDeltaEvent:
    delta: str


@dataclass
class TextStopEvent:
    phase: str | None = None


@dataclass
class ThinkingStartEvent:
    pass


@dataclass
class ThinkingDeltaEvent:
    delta: str
    encrypted_content: str | None = None


@dataclass
class ThinkingStopEvent:
    pass


@dataclass
class ToolUseStartEvent:
    tool_id: str
    name: str


@dataclass
class ToolUseDeltaEvent:
    tool_id: str
    json_fragment: str


@dataclass
class ToolUseStopEvent:
    tool_id: str


@dataclass
class ServerToolCallEvent:
    """Atomic server-side tool invocation+result.

    Emitted when the provider executed a built-in tool natively (e.g.
    OpenAI web search). Carries the trace summaries for the
    EventSink and the raw wire blocks so the AssistantMessage can replay
    them on subsequent turns.
    """

    tool_id: str
    tool_name: str
    input_summary: str
    result_summary: str
    raw_blocks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class UsageEvent:
    usage: Usage


@dataclass
class MessageStopEvent:
    stop_reason: StopReason


@dataclass
class ProviderErrorEvent:
    """Terminal error event — no further events follow.

    ``kind`` is a coarse category; the runner returns it as the run's ``error_type``.
    ``retry_after_s`` is populated when the provider returned a Retry-After
    header (e.g., on 429 rate limit responses).
    """

    kind: Literal["auth", "rate_limit", "transient", "client_error", "other"]
    message: str
    retry_after_s: float | None = None


@dataclass
class StreamResetEvent:
    """The provider dropped mid-stream and is re-requesting the whole turn.

    The consumer must discard any partial assistant content it accumulated
    this turn; a fresh stream of events follows. Mirrors how the codex CLI
    recovers from a stream closing before ``response.completed``.
    """


ProviderEvent = (
    TextStartEvent
    | TextDeltaEvent
    | TextStopEvent
    | ThinkingStartEvent
    | ThinkingDeltaEvent
    | ThinkingStopEvent
    | ToolUseStartEvent
    | ToolUseDeltaEvent
    | ToolUseStopEvent
    | ServerToolCallEvent
    | UsageEvent
    | MessageStopEvent
    | ProviderErrorEvent
    | StreamResetEvent
)


# ── Tool calls (lightweight handle for dispatch) ────────────────────────────


@dataclass
class ToolCall:
    """A finalized tool call ready for dispatch."""

    id: str
    name: str
    input: dict[str, Any]
