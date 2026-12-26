"""Regression tests for ``_parse_rss`` in printer.trading.world_news.

The module's pubDate guard was written with Python-2 except syntax
(``except TypeError, ValueError:``), a SyntaxError under Python 3 that made
the module un-importable. These tests pin the skip-and-continue behavior
that guard exists to provide.
"""

from datetime import UTC

from printer.trading.world_news import _parse_rss


def _rss(*items: str) -> bytes:
    """Wrap ``items`` (each an item element's inner XML) in an RSS document."""
    body = "".join(f"<item>{item}</item>" for item in items)
    return f"<rss>{body}</rss>".encode()


def test_parse_rss_skips_item_with_unparseable_pub_date() -> None:
    """An item whose pubDate can't be parsed is skipped; the rest survive."""
    data = _rss(
        "<title>Markets rally on earnings - Reuters</title>"
        "<pubDate>Mon, 06 Jan 2025 12:00:00 GMT</pubDate>",
        "<title>Headline with a broken date - Source</title>"
        "<pubDate>not a date at all</pubDate>",
    )
    headlines = _parse_rss(data)
    assert [h.title for h in headlines] == ["Markets rally on earnings - Reuters"]


def test_parse_rss_normalizes_naive_pub_date_to_utc() -> None:
    """A pubDate that parses but carries no timezone is stamped UTC."""
    data = _rss(
        "<title>Naive timestamp headline</title>"
        "<pubDate>06 Jan 2025 12:00:00</pubDate>"
    )
    headlines = _parse_rss(data)
    assert len(headlines) == 1
    assert headlines[0].published_at.tzinfo is UTC
