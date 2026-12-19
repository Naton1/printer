"""Finding delimited blocks in text from the open web in one scan.

A lazy regex such as ``<!--.*?-->`` retries from every opener that has no closer after
it, each try reading to the end, so crafted text takes time growing with its square.
"""

from __future__ import annotations

from collections.abc import Callable


def replace_blocks(text: str, start: str, end: str, replace: Callable[[str], str]) -> str:
    """*text* with each block from *start* through the first *end* after it replaced by
    *replace* of the block; a *start* with no *end* after it stays."""
    parts: list[str] = []
    at = 0
    while (begin := text.find(start, at)) != -1:
        close = text.find(end, begin + len(start))
        if close == -1:
            break
        close += len(end)
        parts += (text[at:begin], replace(text[begin:close]))
        at = close
    parts.append(text[at:])
    return "".join(parts)
