"""Tests for Reddit research MCP tools."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastmcp.exceptions import ToolError

from printer.mcp.responses import PAGE_BUDGET_CHARS
from printer.mcp.tools.research.reddit import (
    RedditClient,
    RedditComment,
    RedditPost,
    _parse_comment,
    _parse_post,
    get_reddit_post,
    get_subreddit_posts,
    search_reddit,
)
from tests.helpers import mock_response

# ── Sample payloads ──────────────────────────────────────────────────────

_NOW_UTC = 1710700000.0  # fixed timestamp for tests

_SAMPLE_POST_DATA = {
    "id": "abc123",
    "title": "AAPL earnings beat expectations",
    "selftext": "Apple just crushed it this quarter...",
    "author": "trader42",
    "subreddit": "stocks",
    "score": 1500,
    "upvote_ratio": 0.92,
    "num_comments": 340,
    "url": "https://www.reddit.com/r/stocks/comments/abc123/aapl_earnings/",
    "permalink": "/r/stocks/comments/abc123/aapl_earnings/",
    "created_utc": _NOW_UTC,
    "link_flair_text": "DD",
}

_SAMPLE_COMMENT_DATA = {
    "id": "xyz789",
    "author": "bearish_bob",
    "body": "Revenue was great but guidance was soft",
    "score": 245,
    "created_utc": _NOW_UTC,
    "is_submitter": False,
    "depth": 0,
}


def _make_listing(*posts: dict[str, object], kind: str = "t3") -> dict[str, object]:
    """Build a Reddit Listing wrapper."""
    return {
        "kind": "Listing",
        "data": {
            "children": [{"kind": kind, "data": p} for p in posts],
            "after": None,
        },
    }


def _make_comment_listing(
    *comments: dict[str, object], include_more: bool = False
) -> dict[str, object]:
    """Build a comment Listing with optional 'more' stub."""
    children: list[dict[str, object]] = [{"kind": "t1", "data": c} for c in comments]
    if include_more:
        children.append({"kind": "more", "data": {"id": "m1", "children": ["aaa", "bbb"]}})
    return {
        "kind": "Listing",
        "data": {"children": children, "after": None},
    }


def _reddit_ctx(client: RedditClient) -> Mock:
    """Create a mock MCP context with a RedditClient."""
    resources = Mock()
    resources.reddit = client
    ctx = Mock()
    ctx.lifespan_context = resources
    return ctx


# ── Parser tests ─────────────────────────────────────────────────────────


class TestParsePost:
    def test_basic(self) -> None:
        post = _parse_post(_SAMPLE_POST_DATA)
        assert post.id == "abc123"
        assert post.title == "AAPL earnings beat expectations"
        assert post.author == "trader42"
        assert post.subreddit == "stocks"
        assert post.score == 1500
        assert post.upvote_ratio == 0.92
        assert post.num_comments == 340
        assert post.flair == "DD"
        assert post.created_utc == datetime.fromtimestamp(_NOW_UTC, tz=UTC)

    def test_truncates_selftext(self) -> None:
        data = {**_SAMPLE_POST_DATA, "selftext": "x" * 5000}
        post = _parse_post(data)
        assert len(post.selftext) <= 1500
        assert post.selftext.endswith("x\n...[truncated from 5000 chars]")

    def test_short_selftext_unmarked(self) -> None:
        data = {**_SAMPLE_POST_DATA, "selftext": "x" * 1500}
        assert _parse_post(data).selftext == "x" * 1500

    def test_missing_fields_default(self) -> None:
        post = _parse_post({})
        assert post.id == ""
        assert post.author == "[deleted]"
        assert post.score == 0
        assert post.flair is None

    def test_none_selftext(self) -> None:
        data = {**_SAMPLE_POST_DATA, "selftext": None}
        post = _parse_post(data)
        assert post.selftext == ""


class TestParseComment:
    def test_basic(self) -> None:
        comment = _parse_comment(_SAMPLE_COMMENT_DATA)
        assert comment.id == "xyz789"
        assert comment.author == "bearish_bob"
        assert comment.body == "Revenue was great but guidance was soft"
        assert comment.score == 245
        assert comment.is_submitter is False

    def test_truncates_body(self) -> None:
        data = {**_SAMPLE_COMMENT_DATA, "body": "x" * 2000}
        comment = _parse_comment(data)
        assert len(comment.body) <= 500
        assert comment.body.endswith("x\n...[truncated from 2000 chars]")

    def test_missing_fields_default(self) -> None:
        comment = _parse_comment({})
        assert comment.author == "[deleted]"
        assert comment.body == ""
        assert comment.score == 0


# ── Client tests ─────────────────────────────────────────────────────────


class TestRedditClient:
    @pytest.fixture
    def http(self) -> AsyncMock:
        return AsyncMock(spec=httpx.AsyncClient)

    @pytest.fixture
    def client(self, http: AsyncMock) -> RedditClient:
        return RedditClient(http=http)

    async def test_search(self, client: RedditClient, http: AsyncMock) -> None:
        listing = _make_listing(_SAMPLE_POST_DATA)
        http.get.return_value = mock_response(200, listing)

        posts = await client.search("AAPL earnings")
        assert len(posts) == 1
        assert posts[0].title == "AAPL earnings beat expectations"

        # Verify URL and params
        call_args = http.get.call_args
        assert call_args[0][0] == "/search.json"
        assert call_args[1]["params"]["q"] == "AAPL earnings"

    async def test_search_scoped_to_subreddit(self, client: RedditClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, _make_listing(_SAMPLE_POST_DATA))

        await client.search("AAPL", subreddit="wallstreetbets")

        call_args = http.get.call_args
        assert call_args[0][0] == "/r/wallstreetbets/search.json"
        assert call_args[1]["params"]["restrict_sr"] == 1

    async def test_get_subreddit(self, client: RedditClient, http: AsyncMock) -> None:
        listing = _make_listing(_SAMPLE_POST_DATA)
        http.get.return_value = mock_response(200, listing)

        posts = await client.get_subreddit("stocks", sort="hot")
        assert len(posts) == 1

        call_args = http.get.call_args
        assert call_args[0][0] == "/r/stocks/hot.json"

    async def test_get_post_comments(self, client: RedditClient, http: AsyncMock) -> None:
        post_listing = _make_listing(_SAMPLE_POST_DATA)
        comment_listing = _make_comment_listing(_SAMPLE_COMMENT_DATA, include_more=True)
        http.get.return_value = mock_response(200, [post_listing, comment_listing])

        post, comments = await client.get_post_comments("abc123")
        assert post.id == "abc123"
        assert len(comments) == 1  # 'more' stubs are skipped
        assert comments[0].author == "bearish_bob"

    async def test_search_invalid_subreddit(self, client: RedditClient) -> None:
        with pytest.raises(ValueError, match="Invalid subreddit"):
            await client.search("test", subreddit="../evil")

    async def test_get_subreddit_invalid_name(self, client: RedditClient) -> None:
        with pytest.raises(ValueError, match="Invalid subreddit"):
            await client.get_subreddit("wall street bets")

    async def test_get_subreddit_invalid_sort(self, client: RedditClient) -> None:
        with pytest.raises(ValueError, match="Invalid sort"):
            await client.get_subreddit("stocks", sort="../../exploit")

    async def test_get_post_comments_invalid_id(self, client: RedditClient) -> None:
        with pytest.raises(ValueError, match="Invalid post ID"):
            await client.get_post_comments("../../api/v1/me")

    async def test_fetch_posts_non_dict_response(
        self, client: RedditClient, http: AsyncMock
    ) -> None:
        """Non-dict response (e.g. quarantined subreddit) returns empty list."""
        http.get.return_value = mock_response(200, "not a dict")
        posts = await client.search("test")
        assert posts == []

    async def test_skips_non_post_kinds(self, client: RedditClient, http: AsyncMock) -> None:
        """Non-t3 children (like ads) are ignored."""
        listing = {
            "kind": "Listing",
            "data": {
                "children": [
                    {"kind": "t3", "data": _SAMPLE_POST_DATA},
                    {"kind": "t5", "data": {"id": "ad1"}},  # subreddit/ad
                ],
                "after": None,
            },
        }
        http.get.return_value = mock_response(200, listing)
        posts = await client.search("test")
        assert len(posts) == 1

    async def test_limit_clamped(self, client: RedditClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, _make_listing())
        await client.search("test", limit=100)
        assert http.get.call_args[1]["params"]["limit"] == 25

    async def test_http_error_raises_tool_error(
        self, client: RedditClient, http: AsyncMock
    ) -> None:
        resp = httpx.Response(403, request=httpx.Request("GET", "https://test"))
        http.get.side_effect = httpx.HTTPStatusError(
            "forbidden", request=resp.request, response=resp
        )
        with pytest.raises(ToolError, match="HTTP 403"):
            await client.search("test")

    async def test_rate_limit_raises_tool_error(
        self, client: RedditClient, http: AsyncMock
    ) -> None:
        resp = httpx.Response(429, request=httpx.Request("GET", "https://test"))
        http.get.side_effect = httpx.HTTPStatusError(
            "rate limited", request=resp.request, response=resp
        )
        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ToolError, match="rate limit"),
        ):
            await client.search("test")

    async def test_timeout_raises_tool_error(self, client: RedditClient, http: AsyncMock) -> None:
        http.get.side_effect = httpx.TimeoutException("timed out")
        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ToolError, match="request failed"),
        ):
            await client.search("test")

    async def test_post_not_found(self, client: RedditClient, http: AsyncMock) -> None:
        empty_post_listing = _make_listing()  # no children
        comment_listing = _make_comment_listing()
        http.get.return_value = mock_response(200, [empty_post_listing, comment_listing])
        with pytest.raises(ToolError, match="not found"):
            await client.get_post_comments("missing")

    async def test_malformed_comments_response(self, client: RedditClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, {"not": "a list"})
        with pytest.raises(ToolError, match="Unexpected"):
            await client.get_post_comments("abc123")


# ── Tool function tests ──────────────────────────────────────────────────


class TestToolFunctions:
    @pytest.fixture
    def http(self) -> AsyncMock:
        return AsyncMock(spec=httpx.AsyncClient)

    @pytest.fixture
    def client(self, http: AsyncMock) -> RedditClient:
        return RedditClient(http=http)

    @pytest.fixture
    def ctx(self, client: RedditClient) -> Mock:
        return _reddit_ctx(client)

    async def test_search_reddit(self, ctx: Mock, http: AsyncMock) -> None:
        listing = _make_listing(_SAMPLE_POST_DATA)
        http.get.return_value = mock_response(200, listing)

        result = await search_reddit(query="AAPL", ctx=ctx)
        assert result.query == "AAPL"
        assert len(result.posts) == 1
        assert isinstance(result.posts[0], RedditPost)

    async def test_get_subreddit_posts(self, ctx: Mock, http: AsyncMock) -> None:
        listing = _make_listing(_SAMPLE_POST_DATA)
        http.get.return_value = mock_response(200, listing)

        result = await get_subreddit_posts(subreddit="stocks", ctx=ctx)
        assert result.subreddit == "stocks"
        assert result.sort == "hot"
        assert len(result.posts) == 1

    async def test_get_reddit_post(self, ctx: Mock, http: AsyncMock) -> None:
        post_listing = _make_listing(_SAMPLE_POST_DATA)
        comment_listing = _make_comment_listing(_SAMPLE_COMMENT_DATA)
        http.get.return_value = mock_response(200, [post_listing, comment_listing])

        result = await get_reddit_post(post_id="abc123", ctx=ctx)
        assert result.post.id == "abc123"
        assert len(result.comments) == 1
        assert isinstance(result.comments[0], RedditComment)

    @pytest.mark.parametrize(("chars", "cut"), [(6000, False), (40_000, True)])
    async def test_get_reddit_post_returns_the_post_past_the_listing_excerpt(
        self, ctx: Mock, http: AsyncMock, chars: int, cut: bool
    ) -> None:
        """The listing excerpt stops at 1,500 chars; the post's own page goes
        further, marking only a very long post as cut."""
        post_listing = _make_listing({**_SAMPLE_POST_DATA, "selftext": "d" * chars})
        comments = [_SAMPLE_COMMENT_DATA | {"body": "c" * 2000}] * 25
        http.get.return_value = mock_response(200, [post_listing, _make_comment_listing(*comments)])

        result = await get_reddit_post(post_id="abc123", comment_limit=25, ctx=ctx)
        marker = f"\n...[truncated from {chars} chars]"
        assert result.post.selftext.endswith(marker) is cut
        assert len(result.post.selftext) == (15_000 if cut else chars)
        assert len(result.model_dump_json()) <= PAGE_BUDGET_CHARS

    async def test_no_reddit_client_raises_tool_error(self) -> None:
        ctx = Mock()
        ctx.lifespan_context = Mock()
        ctx.lifespan_context.reddit = None  # client not configured
        ctx.lifespan_context.cycle_id = None
        with pytest.raises(ToolError, match="not configured"):
            await search_reddit(query="test", ctx=ctx)


# ── OAuth tests ─────────────────────────────────────────────────────────


class TestRedditOAuth:
    def test_unauthenticated_uses_public_base_url(self) -> None:
        client = RedditClient()
        assert not client._authenticated
        assert client._http.base_url == httpx.URL("https://www.reddit.com")

    def test_authenticated_uses_oauth_base_url(self) -> None:
        client = RedditClient(client_id="id", client_secret="secret")
        assert client._authenticated
        assert client._http.base_url == httpx.URL("https://oauth.reddit.com")
        assert client._auth_http is not None

    async def test_token_fetch(self) -> None:
        auth_http = AsyncMock(spec=httpx.AsyncClient)
        auth_http.post.return_value = mock_response(
            200, {"access_token": "tok123", "token_type": "bearer", "expires_in": 86400}
        )
        client = RedditClient(
            client_id="cid", client_secret="csec", http=AsyncMock(spec=httpx.AsyncClient)
        )
        client._auth_http = auth_http

        token = await client._ensure_token()
        assert token == "tok123"
        assert client._token == "tok123"
        assert client._token_expires_at > 0

        # Second call should use cached token
        auth_http.post.reset_mock()
        token2 = await client._ensure_token()
        assert token2 == "tok123"
        auth_http.post.assert_not_called()

    async def test_token_refresh_on_expiry(self) -> None:
        auth_http = AsyncMock(spec=httpx.AsyncClient)
        auth_http.post.return_value = mock_response(
            200, {"access_token": "new_tok", "token_type": "bearer", "expires_in": 86400}
        )
        client = RedditClient(
            client_id="cid", client_secret="csec", http=AsyncMock(spec=httpx.AsyncClient)
        )
        client._auth_http = auth_http
        # Simulate expired token
        client._token = "old_tok"
        client._token_expires_at = 0.0

        token = await client._ensure_token()
        assert token == "new_tok"
        auth_http.post.assert_called_once()

    async def test_authenticated_request_sends_bearer_header(self) -> None:
        http = AsyncMock(spec=httpx.AsyncClient)
        http.get.return_value = mock_response(200, _make_listing(_SAMPLE_POST_DATA))
        auth_http = AsyncMock(spec=httpx.AsyncClient)
        auth_http.post.return_value = mock_response(
            200, {"access_token": "tok", "token_type": "bearer", "expires_in": 86400}
        )
        client = RedditClient(client_id="cid", client_secret="csec", http=http)
        client._auth_http = auth_http

        await client.search("AAPL")
        call_kwargs = http.get.call_args[1]
        assert call_kwargs["headers"]["Authorization"] == "bearer tok"

    async def test_unauthenticated_request_no_auth_header(self) -> None:
        http = AsyncMock(spec=httpx.AsyncClient)
        http.get.return_value = mock_response(200, _make_listing(_SAMPLE_POST_DATA))
        client = RedditClient(http=http)

        await client.search("AAPL")
        call_kwargs = http.get.call_args[1]
        assert call_kwargs["headers"] == {}

    async def test_close_closes_both_clients(self) -> None:
        http = AsyncMock(spec=httpx.AsyncClient)
        auth_http = AsyncMock(spec=httpx.AsyncClient)
        client = RedditClient(client_id="cid", client_secret="csec", http=http)
        client._auth_http = auth_http

        await client.close()
        http.aclose.assert_called_once()
        auth_http.aclose.assert_called_once()
