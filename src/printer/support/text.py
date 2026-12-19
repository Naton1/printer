"""Text helpers: HTML-to-text / HTML-to-markdown conversion and length bounding."""

from __future__ import annotations

import re
from html import unescape

# Turn "<br>", "<br/>", "</p><p>" into real newlines before stripping all tags.
_BR_OR_BLOCK_BREAK = re.compile(r"<br\s*/?>|</p\s*>\s*<p[^>]*>", re.IGNORECASE)
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")

# Boilerplate tags dropped before markdown conversion — they add noise, not content.
_MARKDOWN_STRIP_TAGS = ["script", "style", "nav", "noscript"]


def truncate(text: str, limit: int, marker: str = "…") -> str:
    """Bound ``text`` to ``limit`` chars, appending ``marker`` when it overflows.

    When ``limit >= len(marker)`` the result never exceeds ``limit`` — the marker
    is counted within the budget. (A ``limit`` smaller than the marker can't be
    honored and yields the bare marker; no live caller's budget is that small.)
    Callers pass ``limit`` explicitly; there is deliberately no default.
    """
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(marker))].rstrip() + marker


def utf16_len(text: str) -> int:
    """Length in UTF-16 code units, as JavaScript and Telegram count it."""
    return len(text.encode("utf-16-le")) // 2


def truncate_utf16(text: str, limit: int, marker: str = "…") -> str:
    """``truncate`` with ``limit`` in UTF-16 code units; a cut through a
    surrogate pair drops its stray half."""
    if utf16_len(text) <= limit:
        return text
    kept = text.encode("utf-16-le")[: 2 * max(0, limit - utf16_len(marker))]
    return kept.decode("utf-16-le", errors="ignore").rstrip() + marker


def strip_html(html_text: str, limit: int) -> str:
    """Convert content HTML to plain text, bounded to ``limit`` chars.

    Preserves paragraph breaks as newlines, strips remaining tags, unescapes
    entities, and collapses runs of blank lines. A no-op on already-plain text,
    so it is safe to apply to content of unknown markup.
    """
    if not html_text:
        return ""
    with_breaks = _BR_OR_BLOCK_BREAK.sub("\n", html_text)
    no_tags = _strip_tags(with_breaks)
    text = _MULTI_BLANK_LINES.sub("\n\n", unescape(no_tags)).strip()
    return truncate(text, limit)


def _strip_tags(text: str) -> str:
    """*text* without its tags as ``<[^>]+>`` finds them, each ``<`` through the first
    ``>`` after it with something between, in one scan: the pattern rereads the rest of
    the text from every ``<`` left open."""
    parts: list[str] = []
    at = search = 0
    while (begin := text.find("<", search)) != -1:
        close = text.find(">", begin + 1)
        if close == -1:
            break
        if close == begin + 1:  # "<>" holds nothing, so its "<" stays
            search = close
            continue
        parts.append(text[at:begin])
        at = search = close + 1
    parts.append(text[at:])
    return "".join(parts)


def html_to_markdown(html: str) -> str:
    """Convert HTML to markdown, dropping boilerplate tags first.

    Preserves structure — headings, links, emphasis, lists — producing the same
    representation ``fetch_webpage`` returns, so callers render consistently.
    Returns an empty string for empty input; unbounded (caller bounds length).
    """
    if not html:
        return ""
    # Lazy: ~30 ms of import that every CLI command would pay without converting HTML.
    from bs4 import BeautifulSoup
    from markdownify import MarkdownConverter

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_MARKDOWN_STRIP_TAGS):
        tag.decompose()
    # Custom link elements (<mnt-link href>, web components) carry the same
    # href an <a> would; rename leaf ones so the target survives conversion.
    # Leaf-only keeps a container's subtree from collapsing into one link.
    for tag in soup.find_all(href=True):
        if tag.name != "a" and tag.find(True) is None:
            tag.name = "a"
    md = MarkdownConverter().convert_soup(soup)
    return _MULTI_BLANK_LINES.sub("\n\n", md).strip()
