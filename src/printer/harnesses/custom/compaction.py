"""Context compaction — summarize older turns when input tokens approach the model window.

The runner calls these helpers between turns when ``_context_since_compaction``
crosses the threshold. Cut at an ``assistant`` boundary so role alternation stays valid;
pin ``messages[0]`` (the initial user prompt) verbatim; replace the dropped
span with an assistant message holding the LLM-generated summary plus a
generic state-refresh user message. Same model as the agent does the
summarization.
"""

from __future__ import annotations

import json

from printer.harnesses.custom.types import (
    ImageChunk,
    Message,
    ServerToolBlock,
    TextBlock,
    TextChunk,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)

# ── Tunables (intentionally not Settings — change as code) ──────────────────

THRESHOLD_FRACTION = 0.75
KEEP_RECENT_TOKENS = 30_000
MAX_COMPACTIONS_PER_RUN = 5
MIN_TURNS_BETWEEN = 3
TIMEOUT_SECONDS = 120
TOOL_RESULT_TRUNCATE_CHARS = 2000

# Past this fraction of the window, overflow is imminent: if no summary can be
# produced (summarizer failed, or the attempts cap is exhausted), drop the
# compactable span outright rather than let the next turn overflow.
CRITICAL_FRACTION = 0.95

# chars/3 biases high so we trigger early on dense JSON / CJK / base64.
CHARS_PER_TOKEN = 3

# Marker tags used to detect a prior summary on subsequent compactions.
COMPACTED_SUMMARY_OPEN = "<compacted-summary>"
COMPACTED_SUMMARY_CLOSE = "</compacted-summary>"


# ── Token estimation ────────────────────────────────────────────────────────


def estimate_tokens(text: str) -> int:
    """Rough char-based token estimate. Biases high (chars/3)."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_message_tokens(msg: Message) -> int:
    """Sum estimated tokens across all content blocks in a message."""
    total = 0
    for block in msg.content:
        match block:
            case TextBlock():
                total += estimate_tokens(block.text)
            case ThinkingBlock():
                total += estimate_tokens(block.thinking)
                # Encrypted reasoning blobs are base64-ish — count their
                # length close to 1:1 with bytes.
                if block.encrypted_content:
                    total += len(block.encrypted_content)
            case ToolUseBlock():
                total += estimate_tokens(json.dumps(block.input, default=str))
            case ToolResultBlock():
                if isinstance(block.content, str):
                    total += estimate_tokens(block.content)
                else:
                    for chunk in block.content:
                        match chunk:
                            case TextChunk():
                                total += estimate_tokens(chunk.text)
                            case ImageChunk():
                                # Base64; cheap upper bound vs decoding.
                                total += len(chunk.data) // 4
                            case _:
                                raise ValueError(f"Unknown ToolResultChunk: {type(chunk).__name__}")
            case ServerToolBlock():
                total += estimate_tokens(json.dumps(block.raw, default=str))
            case _:
                raise ValueError(f"Unknown content block: {type(block).__name__}")
    return total


# ── Cut-point ───────────────────────────────────────────────────────────────


def find_cut_point(messages: list[Message], keep_tokens: int, *, pin_index: int = 0) -> int | None:
    """Return the suffix start index, or None if no valid cut exists.

    Walks backward from the newest message, accumulating estimated tokens.
    Snaps the cut to the first ``assistant``-role message whose suffix totals
    >= keep_tokens. The cut never lands at or before pin_index, and at least
    one message must be dropped between pin and cut.

    Why "before assistant"? Two reasons:
      1. A `tool_use → tool_result` pair always spans assistant → user, so
         cutting before an assistant never splits a pair.
      2. The post-compaction layout is `[pinned_user, summary_assistant,
         state_refresh_user, suffix_assistant, ...]` — strict role alternation
         requires the suffix to start with assistant.
    """
    n = len(messages)
    if n <= pin_index + 2:
        return None

    total = 0
    for i in range(n - 1, pin_index, -1):
        total += estimate_message_tokens(messages[i])
        if total >= keep_tokens and messages[i].role == "assistant" and i > pin_index + 1:
            return i
    return None


# ── Serialization for the summarizer ────────────────────────────────────────


def _truncate(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"\n... (truncated {len(s) - max_len} more chars)"


def _render_block(role: str, block: object, truncate_chars: int) -> str:
    label = "User" if role == "user" else "Assistant"
    match block:
        case TextBlock():
            if not block.text:
                return ""
            return f"[{label}]: {_truncate(block.text, truncate_chars)}"
        case ThinkingBlock():
            if not block.thinking:
                return ""
            return f"[Assistant thinking]: {_truncate(block.thinking, truncate_chars)}"
        case ToolUseBlock():
            args = json.dumps(block.input, default=str)
            return f"[Tool call id={block.id} name={block.name}]: {_truncate(args, truncate_chars)}"
        case ToolResultBlock():
            if isinstance(block.content, str):
                content = block.content
            else:
                pieces = []
                for chunk in block.content:
                    if isinstance(chunk, TextChunk):
                        pieces.append(chunk.text)
                    elif isinstance(chunk, ImageChunk):
                        pieces.append(f"[image {chunk.media_type}]")
                content = "\n".join(pieces)
            err = " (error)" if block.is_error else ""
            return (
                f"[Tool result id={block.tool_use_id}{err}]: {_truncate(content, truncate_chars)}"
            )
        case ServerToolBlock():
            raw = json.dumps(block.raw, default=str)
            return f"[Server tool block]: {_truncate(raw, truncate_chars)}"
        case _:
            raise ValueError(f"Unknown content block: {type(block).__name__}")


def serialize_messages_for_summary(
    messages: list[Message], *, truncate_chars: int = TOOL_RESULT_TRUNCATE_CHARS
) -> str:
    """Render a message list as plain text wrapped in <conversation> tags.

    Tool results are truncated to ``truncate_chars`` to keep the summarizer
    input bounded; the dropped tail length is appended as a marker.
    """
    parts = ["<conversation>"]
    for msg in messages:
        for block in msg.content:
            line = _render_block(msg.role, block, truncate_chars)
            if line:
                parts.append(line)
    parts.append("</conversation>")
    return "\n".join(parts)


# ── Prior-summary detection ─────────────────────────────────────────────────


def extract_prior_summary(messages: list[Message]) -> str | None:
    """Return the prior summary text if ``messages[1]`` is a compacted summary."""
    if len(messages) < 2:
        return None
    msg = messages[1]
    if msg.role != "assistant":
        return None
    for block in msg.content:
        if isinstance(block, TextBlock) and COMPACTED_SUMMARY_OPEN in block.text:
            start = block.text.index(COMPACTED_SUMMARY_OPEN) + len(COMPACTED_SUMMARY_OPEN)
            end_idx = block.text.find(COMPACTED_SUMMARY_CLOSE, start)
            if end_idx == -1:
                return None
            return block.text[start:end_idx].strip()
    return None


# ── Prompts ─────────────────────────────────────────────────────────────────


COMPACTION_SYSTEM_PROMPT = (
    "You are a context summarization assistant. The conversation below is a "
    "snapshot of an autonomous agent's work session.\n\n"
    "Your job is to produce a structured summary of what happened so the agent "
    "can continue from a compacted context.\n\n"
    "Do NOT continue the conversation. Do NOT respond to any questions in the "
    "conversation. Do NOT use any tools. ONLY output the structured summary "
    "in the format requested."
)

_INITIAL_USER_PROMPT = """Here is the conversation to summarize:

{serialized}

Produce a structured summary in EXACTLY this Markdown format. Preserve all
numbers, IDs, and identifiers verbatim — never paraphrase them. Be concise
but complete.

## Goal
What is the agent trying to accomplish in this session?

## Constraints & Preferences
Constraints, hard limits, or preferences expressed in the system or user prompts.

## Progress

### Done
- ...

### In Progress
- ...

### Blocked
- ...

## Key Decisions and Rationale
Decisions the agent made and why.

## Critical Numbers
Preserve verbatim: order IDs, transaction IDs, fill prices, sizes, addresses,
hashes, exact timestamps, version numbers, etc. Group by category.

## Open Tool Calls / Pending Work
Tool calls that were initiated but not resolved, or work that is queued.

## Next Steps
What the agent should do next.

Output the summary now."""


_UPDATE_USER_PROMPT = """A previous summary already exists. UPDATE it with new
progress; do not re-derive from scratch.

<previous-summary>
{prior_summary}
</previous-summary>

Here is the conversation continuing from that point:

{serialized}

Produce an updated summary in the SAME Markdown format. Rules:
- Preserve all entries from the previous summary that are still relevant.
- Migrate items from "In Progress" → "Done" when finished, and from "Blocked"
  → "In Progress" or "Done" as resolved.
- Append new entries to the existing sections; never drop a section.
- ALL Critical Numbers from the prior summary MUST be retained verbatim. Add
  any new Critical Numbers from the new conversation.
- Be concise; prefer keeping prior entries as-is rather than re-paraphrasing.

Output the updated summary now."""


def build_compaction_user_prompt(serialized: str, prior_summary: str | None) -> str:
    """Initial summary prompt or iterative-update prompt."""
    if prior_summary:
        return _UPDATE_USER_PROMPT.format(prior_summary=prior_summary, serialized=serialized)
    return _INITIAL_USER_PROMPT.format(serialized=serialized)


# ── Post-compaction message helpers ─────────────────────────────────────────


STATE_REFRESH_INSTRUCTION = (
    "Your conversation was compacted. Older turns are summarized in the "
    "preceding assistant message. If a tool result you previously saw is no "
    "longer in your visible context and you need it to proceed, call the "
    "relevant tool again to refresh it before taking action."
)


def wrap_summary_text(summary_md: str) -> str:
    """Wrap the LLM-generated summary in the marker tags used for re-detection."""
    return f"{COMPACTED_SUMMARY_OPEN}\n{summary_md.strip()}\n{COMPACTED_SUMMARY_CLOSE}"


def build_post_compaction_messages(
    *,
    pinned: Message,
    summary_md: str,
    suffix: list[Message],
) -> list[Message]:
    """Reshape ``messages`` into the post-compaction layout.

    Layout: ``[pinned_user, summary_assistant, state_refresh_user, *suffix]``.
    Caller guarantees ``suffix`` starts with an ``assistant`` message (via
    ``find_cut_point``), so the result has valid user/assistant alternation.
    """
    summary_msg = Message(
        role="assistant",
        content=[TextBlock(text=wrap_summary_text(summary_md))],
    )
    state_refresh_msg = Message(
        role="user",
        content=[TextBlock(text=STATE_REFRESH_INSTRUCTION)],
    )
    return [pinned, summary_msg, state_refresh_msg, *suffix]


def drop_compactable_span(messages: list[Message], cut_idx: int) -> list[Message]:
    """Graceful-degradation reshape: keep pinned + suffix, drop the compactable span.

    Used when the summarizer fails and we'd otherwise overflow. A prior summary
    (+ state-refresh) at ``messages[1:3]`` is preserved — it's the only record of
    what was already compacted away. Suffix starts on an assistant boundary (per
    ``find_cut_point``), so alternation stays valid either way.
    """
    keep = 3 if extract_prior_summary(messages) is not None else 1
    return [*messages[:keep], *messages[cut_idx:]]
