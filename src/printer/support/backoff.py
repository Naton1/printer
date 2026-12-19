"""Shared exponential-backoff + jitter helpers."""

from __future__ import annotations

import random


def exponential_backoff(attempt: int, *, base_seconds: float, max_seconds: float) -> float:
    """Capped exponential with no jitter: ``min(base * 2**(attempt-1), max)``.

    ``attempt`` is 1-based (first attempt → ``base_seconds``).
    """
    # Clamp the exponent: the result is capped at max_seconds anyway, and an
    # unbounded 2**(attempt-1) overflows float once attempt reaches ~1024.
    exp = min(max(attempt - 1, 0), 60)
    # annotated local absorbs int**non-literal → Any from mypy's pow overload
    value: float = min(base_seconds * (2**exp), max_seconds)
    return value


def jitter(seconds: float, *, fraction: float = 0.25) -> float:
    """Add ``0..fraction`` upward jitter — desynchronizes concurrent sleepers."""
    return seconds + random.uniform(0, seconds * fraction)


def backoff(attempt: int, *, base_seconds: float, max_seconds: float) -> float:
    """Capped exponential backoff with 0-25% jitter."""
    return jitter(exponential_backoff(attempt, base_seconds=base_seconds, max_seconds=max_seconds))
