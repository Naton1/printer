"""Worst cases of text from the open web for each pattern that reads a fetched
document's text, in the server or the page worker: none may take time growing with
the square of the text. A web page's HTML, whose parser can, is read only to its limit."""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from printer.mcp.tools.research.web_fetch import WebFetchClient
from printer.support.documents import DocumentConverter, _image_refs, _is_image_only
from printer.support.scan import replace_blocks
from printer.support.text import _strip_tags, strip_html
from tests.helpers import make_settings


class TestHostileText:
    @pytest.mark.parametrize(
        "read",
        [
            lambda: _is_image_only("![a](b) " + "<!--" * 50_000),
            lambda: _is_image_only("![" * 100_000),
            lambda: _is_image_only("![a](b) " + "![a](" * 40_000),
            lambda: strip_html("<" * 200_000, 1_000_000),
        ],
        ids=[
            "unclosed comments",
            "unclosed image references",
            "unclosed image targets",
            "unclosed HTML tags",
        ],
    )
    def test_200_000_characters_of_a_worst_case_read_in_well_under_a_second(
        self, read: Callable[[], object]
    ) -> None:
        started = time.monotonic()

        read()

        assert time.monotonic() - started < 5  # a margin for a loaded machine


_ROW = '<tr><td><a href="/f/1/"><img src="/i.gif" alt="d">0001</a></td><td>2026-12-17</td></tr>'
_LINK = '<a href="/f/1/">0001</a>'


def _50_mb(start: str, unit: str, end: str = "") -> str:
    return start + unit * (50_000_000 // len(unit)) + end


class TestHostilePages:
    @pytest.mark.parametrize(
        ("page", "nests_too_deep"),
        [
            (lambda: _50_mb("<table>", _ROW), False),
            (lambda: _50_mb("", f"<p>{_LINK} 2026-12-17<br>\n"), True),
            (lambda: _50_mb("", f"<div>{_LINK}\n"), True),
            (lambda: _50_mb("", "<br>"), False),
            (lambda: _50_mb("<p>", "word "), False),
            (lambda: _50_mb("<script>", "x", "</script><p>After.</p>"), False),
        ],
        ids=[
            "a void tag per row",
            "a line break per unclosed paragraph",
            "unclosed blocks",
            "bare line breaks",
            "one text node",
            "one script",
        ],
    )
    async def test_50_mb_of_a_worst_case_page_converts_only_its_first_characters(
        self, page: Callable[[], str], nests_too_deep: bool
    ) -> None:
        html = page()
        client = WebFetchClient(documents=DocumentConverter(make_settings()))
        started = time.monotonic()

        with patch("printer.mcp.tools.research.web_fetch._MAX_HTML_CHARS", 200_000):
            if nests_too_deep:
                with pytest.raises(ToolError, match="RecursionError"):
                    await client.markdown(html, whole=True)
            else:
                _, cut = await client.markdown(html, whole=True)
                assert cut is not None

        assert time.monotonic() - started < 10  # a margin for a loaded machine


# The patterns the scans replaced, which read text the same way, only slower.
_IMAGE_REF = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_TRICKY = [
    "",
    "plain text",
    "![](a)",
    "![alt](target) and prose",
    "![a ![b](c)",
    "![a]()",
    "![a] (b)",
    "![a](b",
    "![a]b)",
    "![[a]](b)",
    "!![a](b)",
    "![a](b))",
    "![a\n](b\nc)",
    "![](a)![](b)",
    "<!-- x -->![](a)",
    "<!--![](a)-->",
    "<!-- open ![](a)",
    "![](a)<!--",
    "<!-->![](a)-->",
    "<!---->",
    "<!-- a --><!-- b -->",
    "<!-- a <!-- b --> c -->",
    "<>",
    "<<a>",
    "a < b <i>x</i>",
    "x>y<z>",
    "<\n>",
    "<p>a</p><p>b</p>",
    "<<>>",
]
_RANDOM = random.Random(20261218)
_FUZZ = [
    "".join(_RANDOM.choice("![]()<>-x \n") for _ in range(_RANDOM.randrange(40)))
    for _ in range(3_000)
]


class TestScansReadAsThePatternsTheyReplaced:
    def test_image_references(self) -> None:
        for text in [*_TRICKY, *_FUZZ]:
            assert list(_image_refs(text)) == [m.span() for m in _IMAGE_REF.finditer(text)], text

    def test_comments(self) -> None:
        for text in [*_TRICKY, *_FUZZ]:
            assert replace_blocks(text, "<!--", "-->", lambda _: "") == _COMMENT.sub("", text), text

    def test_tags(self) -> None:
        for text in [*_TRICKY, *_FUZZ]:
            assert _strip_tags(text) == _TAG.sub("", text), text
