"""Tests for the shared text helpers (HTML conversion + length bounding)."""

from __future__ import annotations

from printer.support.text import (
    html_to_markdown,
    strip_html,
    truncate,
    truncate_utf16,
)


class TestTruncate:
    def test_under_limit_unchanged(self) -> None:
        assert truncate("hello", 100) == "hello"

    def test_over_limit_appends_marker_within_budget(self) -> None:
        result = truncate("x" * 50, 10)
        assert result.endswith("…")
        assert len(result) <= 10

    def test_custom_marker_counted_in_budget(self) -> None:
        marker = " [more]"
        result = truncate("y" * 200, 30, marker)
        assert result.endswith(marker)
        assert len(result) <= 30


class TestTruncateUtf16:
    def test_counts_an_emoji_as_two_units(self) -> None:
        assert truncate_utf16("\N{ROCKET}" * 3, 6) == "\N{ROCKET}" * 3
        assert truncate_utf16("\N{ROCKET}" * 4, 6, marker="..") == "\N{ROCKET}" * 2 + ".."

    def test_a_cut_through_a_pair_drops_its_half(self) -> None:
        assert truncate_utf16("a\N{ROCKET}bc", 4, marker=".") == "a\N{ROCKET}."
        assert truncate_utf16("a\N{ROCKET}bc", 3, marker=".") == "a."


class TestStripHtml:
    def test_empty_returns_empty(self) -> None:
        assert strip_html("", 8000) == ""

    def test_basic_paragraph(self) -> None:
        assert strip_html("<p>Hello world</p>", 8000) == "Hello world"

    def test_paragraph_break_becomes_newline(self) -> None:
        assert strip_html("<p>First</p><p>Second</p>", 8000) == "First\nSecond"

    def test_br_becomes_newline(self) -> None:
        assert strip_html("Line1<br>Line2<br/>Line3", 8000) == "Line1\nLine2\nLine3"

    def test_strips_anchor_tags(self) -> None:
        assert (
            strip_html('<p>Check <a href="https://x.com">this link</a> out</p>', 8000)
            == "Check this link out"
        )

    def test_unescapes_entities(self) -> None:
        assert strip_html("<p>Tom &amp; Jerry &#x2014; great</p>", 8000) == "Tom & Jerry — great"

    def test_collapses_excess_blank_lines(self) -> None:
        assert strip_html("<p>A</p><p></p><p></p><p>B</p>", 8000) == "A\n\nB"

    def test_explicit_limit_truncates(self) -> None:
        result = strip_html(f"<p>{'x' * 9000}</p>", 8000)
        assert len(result) <= 8000
        assert result.endswith("…")

    def test_no_module_default_limit_is_honored_per_caller(self) -> None:
        # The limit is per-call: the same content bounds differently by limit.
        long = f"<p>{'z' * 5000}</p>"
        assert len(strip_html(long, 1000)) <= 1000
        assert len(strip_html(long, 4000)) <= 4000


class TestHtmlToMarkdown:
    def test_empty_returns_empty(self) -> None:
        assert html_to_markdown("") == ""

    def test_plain_text_passthrough(self) -> None:
        assert html_to_markdown("just text") == "just text"

    def test_headings_and_emphasis(self) -> None:
        md = html_to_markdown("<h2>Title</h2><p>Some <strong>bold</strong> text</p>")
        assert "Title" in md
        assert "**bold**" in md

    def test_preserves_links(self) -> None:
        md = html_to_markdown('<p>See <a href="https://example.com">this page</a></p>')
        assert "this page" in md
        assert "https://example.com" in md

    def test_custom_link_elements_keep_their_target(self) -> None:
        """Web-component links (<mnt-link href>) carry the href an <a> would."""
        md = html_to_markdown(
            '<head><link href="/style.css" rel="stylesheet"></head>'
            '<p><mnt-link href="/documents/18592/parlour.pdf">Parlour Paper</mnt-link></p>'
        )
        assert "[Parlour Paper](/documents/18592/parlour.pdf)" in md
        assert "style.css" not in md

    def test_preserves_tables(self) -> None:
        html = "<table><tr><th>Name</th><th>Value</th></tr><tr><td>A</td><td>1</td></tr></table>"
        md = html_to_markdown(html)
        assert "Name" in md
        assert "Value" in md
        assert "A" in md

    def test_strips_script_tags(self) -> None:
        md = html_to_markdown('<p>Hello</p><script>alert("xss")</script><p>World</p>')
        assert "alert" not in md
        assert "Hello" in md
        assert "World" in md

    def test_strips_script_with_attributes(self) -> None:
        md = html_to_markdown('<script type="module" src="app.js">var x = 1;</script><p>Keep</p>')
        assert "var x" not in md
        assert "module" not in md
        assert "Keep" in md

    def test_strips_style_tags(self) -> None:
        md = html_to_markdown("<style>.foo { color: red; }</style><p>Content</p>")
        assert "color" not in md
        assert "Content" in md

    def test_strips_nav_tags(self) -> None:
        md = html_to_markdown('<nav><a href="/">Home</a></nav><h1>Title</h1>')
        assert "Home" not in md
        assert "Title" in md

    def test_strips_noscript_tags(self) -> None:
        md = html_to_markdown("<noscript>Enable JS</noscript><p>Content</p>")
        assert "Enable JS" not in md
        assert "Content" in md

    def test_collapses_excessive_newlines(self) -> None:
        md = html_to_markdown("<p>One</p>\n\n\n\n\n<p>Two</p>")
        assert "\n\n\n" not in md
