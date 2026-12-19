"""SubagentRegistry — named subagent specs for the custom harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from printer.agents.subagents.spec import SubagentSpec
    from printer.harnesses.custom.types import Message


@dataclass(frozen=True)
class SubagentEntry:
    """Resolved subagent definition.

    Each child uses ``mcp_token`` as its bearer so the server-side tool
    allowlist + audit attribution apply to its calls. ``general-purpose``
    is an ordinary entry too — it arrives as a registered spec
    (``agents/subagents/general_purpose.py``) with its own bearer.
    """

    name: str
    description: str
    system_prompt: str
    mcp_token: str = ""


class SubagentRegistry:
    """Lookup-only registry built once per cycle from the caller's SubagentSpec list."""

    def __init__(self, entries: list[SubagentEntry]) -> None:
        self._entries: dict[str, SubagentEntry] = {e.name: e for e in entries}

    @classmethod
    def from_specs(cls, specs: Sequence[SubagentSpec]) -> SubagentRegistry:
        return cls(
            [
                SubagentEntry(
                    name=spec.name,
                    description=spec.description,
                    system_prompt=spec.prompt,
                    mcp_token=spec.mcp_token,
                )
                for spec in specs
            ]
        )

    @property
    def names(self) -> list[str]:
        return sorted(self._entries.keys())

    def get(self, name: str) -> SubagentEntry | None:
        return self._entries.get(name)

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class SubagentConversation:
    """A finished child conversation retained for within-cycle follow-ups.

    ``conversation_id`` is either a foreground ``conv_…`` id or a completed
    background task's ``bg_…`` task_id — one lookup namespace, two minting
    paths. ``messages`` is the child runner's final (post-compaction) history;
    a follow-up seeds a new child runner with it via ``resume_messages``.
    ``parent_tool_use_id`` is the ORIGINAL spawn's tool_use id so continuation
    events nest under the original subagent label in the trace. ``in_use``
    serializes follow-ups per conversation (independent conversations may run
    in parallel).
    """

    conversation_id: str
    entry: SubagentEntry
    parent_tool_use_id: str
    messages: list[Message] = field(repr=False, default_factory=list)
    in_use: bool = False
    last_used: float = 0.0
