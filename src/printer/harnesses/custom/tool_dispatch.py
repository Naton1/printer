"""Partition tool calls into batches: consecutive read-only runs in parallel, others serial."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from printer.harnesses.custom.types import ToolCall

# Matches Claude Code's default; balances MCP-server fairness vs parallelism.
DEFAULT_PARALLEL_CAP = 10


@dataclass
class Batch:
    """A group of ``ToolCall``s to dispatch together."""

    calls: list[ToolCall]
    parallel: bool


def partition(
    calls: list[ToolCall],
    is_concurrency_safe: Callable[[str], bool],
) -> list[Batch]:
    """Walk *calls* left-to-right grouping consecutive concurrency-safe entries.

    Returns a list of batches in the original order. Each batch is either:

    - A single non-safe tool call (``parallel=False``) — must run alone.
    - A run of one-or-more consecutive safe calls (``parallel=True``).

    Single safe calls are still marked ``parallel=True`` for uniformity (they
    just have one call in the batch).
    """
    batches: list[Batch] = []
    for call in calls:
        safe = is_concurrency_safe(call.name)
        if safe and batches and batches[-1].parallel:
            batches[-1].calls.append(call)
        else:
            batches.append(Batch(calls=[call], parallel=safe))
    return batches
