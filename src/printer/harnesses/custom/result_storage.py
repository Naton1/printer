"""Persist oversized tool results to disk; replace in-context payload with a placeholder."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from printer.support.paths import makedirs_beneath, open_beneath

# Per-result threshold in characters.
DEFAULT_MAX_RESULT_CHARS = 50_000

# Aggregate budget across all tool results in one assistant→tool-result turn.
DEFAULT_AGGREGATE_BUDGET_CHARS = 200_000

# Length of preview shown inside the placeholder.
PREVIEW_CHARS = 2000


@dataclass
class ResultStorage:
    """One instance per run, spilling into ``tool-results/`` under its workspace.

    Files outlive the run: a main cycle's workspace is the session's, so its
    spills stay until the session is deleted.
    """

    workspace: Path
    threshold_chars: int = DEFAULT_MAX_RESULT_CHARS
    aggregate_budget_chars: int = DEFAULT_AGGREGATE_BUDGET_CHARS
    _bytes_this_turn: int = 0

    @property
    def storage_dir(self) -> Path:
        path = self.workspace / "tool-results"
        makedirs_beneath(self.workspace, path)
        return path

    def _write(self, path: Path, text: str) -> None:
        """Write beneath the workspace: the agent's shell can swap its dirs for symlinks."""
        fd = open_beneath(self.workspace, path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        with os.fdopen(fd, "w") as f:
            f.write(text)

    def reset_turn(self) -> None:
        """Call at the start of each tool-result turn so the aggregate budget refreshes."""
        self._bytes_this_turn = 0

    async def maybe_persist(
        self,
        *,
        tool_use_id: str,
        tool_name: str,
        full_text: str,
    ) -> str:
        """Return the text the model should see for this tool result.

        If the text is small (under per-result threshold) AND the per-turn
        aggregate budget hasn't been blown by other big results yet, returns
        the original text unchanged. Otherwise persists to disk and returns a
        placeholder describing the file.
        """
        size = len(full_text)
        # Persisting a sub-preview result would just embed the full text inside
        # a wrapper — strictly worse than inlining. Skip the budget check too.
        if size <= PREVIEW_CHARS:
            return full_text
        if (
            size <= self.threshold_chars
            and self._bytes_this_turn + size <= self.aggregate_budget_chars
        ):
            self._bytes_this_turn += size
            return full_text

        path = self.storage_dir / f"{tool_use_id}.txt"
        # Let OSError propagate; runner converts to TOOL_ERROR.
        await asyncio.to_thread(self._write, path, full_text)
        relpath = path.relative_to(self.workspace).as_posix()
        preview = full_text[:PREVIEW_CHARS] + "\n\u2026 [truncated]"
        # Don't count the placeholder against the per-turn budget.
        return (
            f'<persisted-output path="{relpath}" bytes="{size}" tool="{tool_name}">\n'
            f"{preview}\n"
            f"</persisted-output>"
        )
