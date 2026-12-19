"""Reddit API — research tools for MCP (OAuth when configured, public fallback)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import httpx
import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.config import RESEARCH_TOOL_TAG
from printer.mcp.auth import MARKET_READ, tool_spec
from printer.mcp.state import get_lifespan_resources, require_resource
from printer.support.retry import AsyncHttpClient, is_retryable_http, retry_async
from printer.support.text import truncate

logger = structlog.get_logger()

_TOKEN_REFRESH_BUFFER = 60  # refresh token 60s before expiry

_MAX_SELFTEXT = 1500
# A single post's page: room for 25 cut comments within PAGE_BUDGET_CHARS.
_MAX_POST_SELFTEXT = 15_000
_MAX_BODY = 500


# ── Response models ──────────────────────────────────────────────────────


class RedditPost(BaseModel):
    """A Reddit post."""

    id: str
    title: str
    selftext: str
    author: str
    subreddit: str
    score: int
    upvote_ratio: float
    num_comments: int
    url: str
    permalink: str
    created_utc: datetime
    flair: str | None = None


class RedditComment(BaseModel):
    """A Reddit comment."""

    id: str
    author: str
    body: str
    score: int
    created_utc: datetime
    is_submitter: bool = False
    depth: int = 0


class RedditSearchResults(BaseModel):
    """Reddit search results."""

    query: str
    posts: list[RedditPost]


class RedditSubredditPosts(BaseModel):
    """Posts from a subreddit."""

    subreddit: str
    sort: str
    posts: list[RedditPost]


class RedditPostDetail(BaseModel):
    """A Reddit post with top comments."""

    post: RedditPost
    comments: list[RedditComment]


# ── Helpers ──────────────────────────────────────────────────────────────


def _is_retryable_reddit(e: Exception, authenticated: bool) -> bool:
    """Check if a Reddit API error is retryable.

    401s are retryable only for authenticated clients — they signal token
    revocation, which is handled by invalidating the cached token on the
    next retry attempt.
    """
    if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 401:
        return authenticated
    return is_retryable_http(e)


# ── Client ───────────────────────────────────────────────────────────────


def _clip(text: str, cap: int) -> str:
    """*text* bounded to *cap* chars, marked with its full length when cut."""
    return truncate(text, cap, marker=f"\n...[truncated from {len(text)} chars]")


def _parse_post(data: dict[str, Any], max_selftext: int = _MAX_SELFTEXT) -> RedditPost:
    """Parse a Reddit post from JSON data."""
    return RedditPost(
        id=data.get("id", ""),
        title=data.get("title", ""),
        selftext=_clip(data.get("selftext", "") or "", max_selftext),
        author=data.get("author", "[deleted]"),
        subreddit=data.get("subreddit", ""),
        score=data.get("score", 0),
        upvote_ratio=data.get("upvote_ratio", 0.0),
        num_comments=data.get("num_comments", 0),
        url=data.get("url", ""),
        permalink=data.get("permalink", ""),
        created_utc=datetime.fromtimestamp(data.get("created_utc", 0), tz=UTC),
        flair=data.get("link_flair_text"),
    )


def _parse_comment(data: dict[str, Any]) -> RedditComment:
    """Parse a Reddit comment from JSON data."""
    return RedditComment(
        id=data.get("id", ""),
        author=data.get("author", "[deleted]"),
        body=_clip(data.get("body", "") or "", _MAX_BODY),
        score=data.get("score", 0),
        created_utc=datetime.fromtimestamp(data.get("created_utc", 0), tz=UTC),
        is_submitter=data.get("is_submitter", False),
        depth=data.get("depth", 0),
    )


class RedditClient(AsyncHttpClient):
    """Reddit API client — OAuth when credentials provided, public fallback."""

    def __init__(
        self,
        *,
        client_id: str = "",
        client_secret: str = "",
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._authenticated = bool(client_id and client_secret)
        base_url = "https://oauth.reddit.com" if self._authenticated else "https://www.reddit.com"
        self._http = http or httpx.AsyncClient(
            base_url=base_url,
            headers={"User-Agent": "printer/1.0 (research)"},
            timeout=15.0,
            follow_redirects=True,
        )

        # OAuth token state
        self._auth_http: httpx.AsyncClient | None = None
        self._client_id = client_id
        self._client_secret = client_secret
        self._token: str | None = None
        self._token_expires_at: float = 0.0

        if self._authenticated:
            self._auth_http = httpx.AsyncClient(
                headers={"User-Agent": "printer/1.0 (research)"},
                timeout=15.0,
            )

    async def _ensure_token(self) -> str:
        """Fetch or refresh the OAuth access token."""
        if self._token and time.monotonic() < self._token_expires_at:
            return self._token

        if self._auth_http is None:
            raise RuntimeError("Reddit auth HTTP client not initialized")
        resp = await self._auth_http.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(self._client_id, self._client_secret),
            data={"grant_type": "client_credentials"},
        )
        resp.raise_for_status()
        data = resp.json()

        token: str = data["access_token"]
        self._token = token
        self._token_expires_at = (
            time.monotonic() + data.get("expires_in", 3600) - _TOKEN_REFRESH_BUFFER
        )
        logger.debug("reddit_token_refreshed", expires_in=data.get("expires_in"))
        return token

    async def close(self) -> None:
        """Close HTTP clients."""
        await super().close()
        if self._auth_http is not None:
            await self._auth_http.aclose()

    async def search(
        self,
        query: str,
        *,
        subreddit: str | None = None,
        sort: str = "relevance",
        time_filter: str = "week",
        limit: int = 10,
    ) -> list[RedditPost]:
        """Search Reddit posts."""
        params: dict[str, str | int] = {
            "q": query,
            "sort": sort,
            "t": time_filter,
            "limit": min(limit, 25),
            "raw_json": 1,
        }
        if subreddit:
            if not re.match(r"^[a-zA-Z0-9_]+$", subreddit):
                raise ValueError(f"Invalid subreddit name: {subreddit}")
            url = f"/r/{subreddit}/search.json"
            params["restrict_sr"] = 1
        else:
            url = "/search.json"
        return await self._fetch_posts(url, params)

    _SUBREDDIT_SORTS = frozenset({"hot", "new", "top", "rising"})

    async def get_subreddit(
        self,
        subreddit: str,
        *,
        sort: str = "hot",
        time_filter: str = "day",
        limit: int = 10,
    ) -> list[RedditPost]:
        """Get posts from a subreddit."""
        if not re.match(r"^[a-zA-Z0-9_]+$", subreddit):
            raise ValueError(f"Invalid subreddit name: {subreddit}")
        if sort not in self._SUBREDDIT_SORTS:
            raise ValueError(f"Invalid sort: {sort}")
        params: dict[str, str | int] = {
            "t": time_filter,
            "limit": min(limit, 25),
            "raw_json": 1,
        }
        return await self._fetch_posts(f"/r/{subreddit}/{sort}.json", params)

    async def get_post_comments(
        self,
        post_id: str,
        *,
        sort: str = "best",
        limit: int = 10,
    ) -> tuple[RedditPost, list[RedditComment]]:
        """Get a post and its top comments."""
        if not re.match(r"^[a-zA-Z0-9]+$", post_id):
            raise ValueError(f"Invalid post ID: {post_id}")
        params: dict[str, str | int] = {
            "sort": sort,
            "limit": min(limit, 25),
            "raw_json": 1,
        }
        data = await self._get(f"/comments/{post_id}.json", params)
        if not isinstance(data, list) or len(data) < 2:
            raise ToolError("Unexpected Reddit response format for post comments")

        # First listing: the post
        post_children = data[0].get("data", {}).get("children", [])
        if not post_children or post_children[0].get("kind") != "t3":
            raise ToolError(f"Post '{post_id}' not found")
        post = _parse_post(post_children[0]["data"], _MAX_POST_SELFTEXT)

        # Second listing: comments (skip 'more' stubs)
        comments: list[RedditComment] = []
        for child in data[1].get("data", {}).get("children", []):
            if child.get("kind") != "t1":
                continue
            comments.append(_parse_comment(child["data"]))

        return post, comments

    async def _fetch_posts(self, url: str, params: dict[str, str | int]) -> list[RedditPost]:
        """Fetch and parse a post listing."""
        data = await self._get(url, params)
        if not isinstance(data, dict):
            return []
        posts: list[RedditPost] = []
        for child in data.get("data", {}).get("children", []):
            if child.get("kind") != "t3":
                continue
            posts.append(_parse_post(child["data"]))
        return posts

    async def _get(self, url: str, params: dict[str, str | int]) -> Any:
        """GET with retry on transient errors."""

        async def _request() -> Any:
            headers: dict[str, str] = {}
            if self._authenticated:
                token = await self._ensure_token()
                headers["Authorization"] = f"bearer {token}"
            resp = await self._http.get(url, params=params, headers=headers)
            if resp.status_code == 401:
                self._token = None  # token revoked server-side — force refresh on next attempt
            resp.raise_for_status()
            return resp.json()

        try:
            return await retry_async(
                _request,
                is_retryable=lambda e: _is_retryable_reddit(e, self._authenticated),
                event_name="reddit_retry",
            )
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 429:
                raise ToolError("Reddit rate limit exceeded — try again later") from e
            raise ToolError(f"Reddit API error: HTTP {status}") from e
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise ToolError(f"Reddit request failed: {e}") from e


# ── MCP Tool Functions ───────────────────────────────────────────────────


def _get_client(ctx: Context) -> RedditClient:
    """Extract Reddit client from lifespan context."""
    return require_resource(get_lifespan_resources(ctx).reddit, "Reddit")


@tool_spec(MARKET_READ, tags=RESEARCH_TOOL_TAG)
async def search_reddit(
    query: Annotated[
        str,
        Field(description=("Search query (e.g. 'AAPL earnings', 'fed rate decision', '$TSLA')")),
    ],
    ctx: Context,
    subreddit: Annotated[
        str | None,
        Field(description="Limit search to a subreddit (e.g. 'wallstreetbets')"),
    ] = None,
    sort: Annotated[
        Literal["relevance", "hot", "top", "new", "comments"],
        Field(description="Sort order"),
    ] = "relevance",
    time_filter: Annotated[
        Literal["hour", "day", "week", "month", "year", "all"],
        Field(description="Time window"),
    ] = "week",
    limit: Annotated[int, Field(description="Max results (1-25)", ge=1, le=25)] = 10,
) -> RedditSearchResults:
    """Search Reddit for posts matching a query.

    Great for gauging retail sentiment, finding DD posts, and monitoring
    discussions about specific stocks, crypto, or market events. Popular
    finance subreddits: wallstreetbets, stocks, investing, cryptocurrency,
    options, stockmarket. Returns posts with id, title, selftext excerpt,
    subreddit, score, upvote ratio, comment count, and created time.
    """
    client = _get_client(ctx)
    posts = await client.search(
        query, subreddit=subreddit, sort=sort, time_filter=time_filter, limit=limit
    )
    return RedditSearchResults(query=query, posts=posts)


@tool_spec(MARKET_READ, tags=RESEARCH_TOOL_TAG)
async def get_subreddit_posts(
    subreddit: Annotated[
        str,
        Field(description="Subreddit name without r/ (e.g. 'wallstreetbets', 'stocks')"),
    ],
    ctx: Context,
    sort: Annotated[
        Literal["hot", "new", "top", "rising"],
        Field(description="Sort order"),
    ] = "hot",
    time_filter: Annotated[
        Literal["hour", "day", "week", "month", "year", "all"],
        Field(description="Time window (for 'top' sort)"),
    ] = "day",
    limit: Annotated[int, Field(description="Max results (1-25)", ge=1, le=25)] = 10,
) -> RedditSubredditPosts:
    """Get posts from a subreddit.

    Monitor finance communities for trending discussions, unusual activity,
    or emerging narratives. Key subreddits: wallstreetbets (meme stocks,
    YOLO plays), stocks (general), investing (long-term), cryptocurrency
    (crypto), options (options flow). Returns posts with id, title, selftext
    excerpt, score, upvote ratio, comment count, and created time.
    """
    client = _get_client(ctx)
    posts = await client.get_subreddit(subreddit, sort=sort, time_filter=time_filter, limit=limit)
    return RedditSubredditPosts(subreddit=subreddit, sort=sort, posts=posts)


@tool_spec(MARKET_READ, tags=RESEARCH_TOOL_TAG)
async def get_reddit_post(
    post_id: Annotated[
        str,
        Field(description="Reddit post ID (alphanumeric from URL, e.g. '1abc23')"),
    ],
    ctx: Context,
    comment_sort: Annotated[
        Literal["best", "top", "new", "controversial"],
        Field(description="Comment sort order"),
    ] = "best",
    comment_limit: Annotated[int, Field(description="Max comments (1-25)", ge=1, le=25)] = 10,
) -> RedditPostDetail:
    """Get a Reddit post with its top comments.

    Use when a post from search results looks relevant and you want the full
    post and its discussion. The post_id is the alphanumeric ID from Reddit
    URLs (e.g. for reddit.com/r/stocks/comments/1abc23/..., the id is '1abc23').
    Returns the post plus comments with author, body, score, and depth; a
    very long post and long comments are cut, marked with their full length.
    """
    client = _get_client(ctx)
    post, comments = await client.get_post_comments(post_id, sort=comment_sort, limit=comment_limit)
    return RedditPostDetail(post=post, comments=comments)


# ── Tool Registration ────────────────────────────────────────────────────

REDDIT_TOOLS: tuple[Callable[..., Any], ...] = (
    search_reddit,
    get_subreddit_posts,
    get_reddit_post,
)
