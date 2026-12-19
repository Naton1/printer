"""Truth Social — Mastodon-compatible public timeline reads (no auth).

Public profiles for prominent accounts are readable directly via
``https://truthsocial.com/api/v1/accounts/...``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Self

import structlog
from curl_cffi.requests import AsyncSession, Response
from curl_cffi.requests import exceptions as ce
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.config import RESEARCH_TOOL_TAG
from printer.mcp.auth import MARKET_READ, tool_spec
from printer.mcp.state import get_lifespan_resources, require_resource
from printer.mcp.tools.research.url_guard import validate_fetch_url
from printer.support.http import RetryingSession
from printer.support.ocr import OcrEngine, OcrUnavailableError
from printer.support.retry import http_status_code
from printer.support.text import strip_html, truncate
from printer.support.utils import error_text

logger = structlog.get_logger()


class TruthSocialAccountNotFoundError(ToolError):
    """Raised when the account-lookup endpoint reports the account missing (404).

    A ``ToolError`` subclass so the MCP tool surface and message-passing callers
    are unaffected; callers that need to tell a permanent dead handle from a
    transient failure catch this type instead of matching the message string.
    Other endpoints' 404s stay plain ``ToolError`` — they occur transiently for
    accounts that exist.
    """


DEFAULT_ACCT = "realDonaldTrump"

# Trump's account ID seeded so the first DEFAULT_ACCT call skips a lookup round-trip.
_TRUMP_ACCOUNT_ID = "107780257626128497"
_DEFAULT_ACCT_HINTS: dict[str, str] = {DEFAULT_ACCT: _TRUMP_ACCOUNT_ID}

# Long enough to hold the longest posts in full: a shorter cap silently drops a
# long post's tail, which a keyword watch needs.
_MAX_CONTENT_CHARS = 8000

# Skip OCR on absurdly large downloads (defensive — Truth images are well under).
_MAX_OCR_IMAGE_BYTES = 10 * 1024 * 1024

# Attachment types that are permanently non-transcribable. An 'unknown'/missing
# type is deliberately excluded — it can be an image still transcoding.
_KNOWN_NON_IMAGE_TYPES = frozenset({"video", "gifv", "audio"})


def _image_ref(url: str) -> str:
    return f"full image via fetch_webpage {url}"


def _ocr_found_marker(url: str, text: str) -> str:
    return f"[image post — OCR summary below; {_image_ref(url)}]\n{text}"


def _ocr_none_marker(url: str) -> str:
    return f"[image post — no text detected via OCR; {_image_ref(url)}]"


def _ocr_failed_marker(url: str, reason: str) -> str:
    return f"[image post — OCR FAILED ({reason}); {_image_ref(url)}]"


def _non_image_marker(kinds: str) -> str:
    return f"[media post — {kinds} attachment, no transcribable text]"


def _join_image_markers(markers: list[str]) -> str:
    """Combine per-image OCR markers, bounded to ~``_MAX_CONTENT_CHARS`` total.

    Single image is returned verbatim. For multiple, each image gets an equal
    slice of the budget so every image's text *and* its ``fetch_webpage``
    reference survive — truncating the joined whole would instead drop the tail
    images outright, losing exactly the screenshots multi-image OCR exists to
    capture."""
    if len(markers) == 1:
        return markers[0]
    budget = _MAX_CONTENT_CHARS // len(markers)
    return "\n\n".join(truncate(m, budget) for m in markers)


# ── Response models ──────────────────────────────────────────────────────


class TruthSocialPost(BaseModel):
    """A single Truth (Mastodon status) — stripped to what an LLM needs."""

    id: str = Field(description="Monotonic post ID. Pass as ``since_id`` to fetch newer posts.")
    created_at: datetime = Field(description="UTC timestamp the post was created.")
    content_text: str = Field(
        description="Post body with HTML stripped, entities unescaped, truncated to "
        "~8000 chars. For image-only Truths, holds an OCR transcription of the image "
        "text (prefixed with an ``[image post …]`` marker) when available. Video/gif/"
        "audio-only Truths carry no text and show a ``[media post …]`` marker instead."
    )
    url: str = Field(description="Canonical truthsocial.com link to the post.")
    is_reblog: bool = Field(
        description="True if this is a 're-Truth' (boost of someone else's post)."
    )
    reblog_of_acct: str | None = Field(
        default=None,
        description="If ``is_reblog``, the original poster's username (e.g. 'WhiteHouse'). "
        "None for original posts.",
    )
    reblog_of_url: str | None = Field(
        default=None, description="If ``is_reblog``, the original post URL. None otherwise."
    )
    media_urls: list[str] = Field(
        default_factory=list,
        description="URLs of attached images / videos / gifs. Empty when text-only.",
    )
    replies_count: int = Field(default=0, description="Reply count at fetch time.")
    favourites_count: int = Field(default=0, description="Like count at fetch time.")
    reblogs_count: int = Field(default=0, description="Re-Truth count at fetch time.")


class TruthSocialPosts(BaseModel):
    """Paginated Truth Social timeline slice for one account."""

    acct: str = Field(description="Username queried (without the leading @).")
    account_id: str = Field(description="Mastodon account ID — stable; use to skip lookup later.")
    posts: list[TruthSocialPost] = Field(
        description="Newest first. Empty list when there's nothing new past ``since_id``."
    )
    fetched_at: datetime = Field(description="UTC fetch timestamp.")


# ── Helpers ──────────────────────────────────────────────────────────────


def _parse_created_at(raw: object) -> datetime:
    """Parse Mastodon's ISO 8601 ``created_at`` field; epoch fallback on garbage."""
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw).astimezone(UTC)
        except ValueError:
            pass
    return datetime.fromtimestamp(0, tz=UTC)


def _media_attachments(data: dict[str, Any]) -> list[dict[str, Any]]:
    attachments = data.get("media_attachments")
    if not isinstance(attachments, list):
        return []
    return [att for att in attachments if isinstance(att, dict)]


def _attachment_url(att: dict[str, Any]) -> str | None:
    url = att.get("url") or att.get("preview_url") or att.get("remote_url")
    return url if isinstance(url, str) and url else None


def _reblog_source(data: dict[str, Any]) -> dict[str, Any]:
    """The status carrying the real content/media: the reblogged status for a
    re-Truth, else the status itself."""
    reblog = data.get("reblog")
    return reblog if isinstance(reblog, dict) else data


def _media_urls(data: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    for att in _media_attachments(data):
        url = _attachment_url(att)
        if url:
            urls.append(url)
    return urls


def _image_urls(entry: dict[str, Any]) -> list[str]:
    """URLs of every ``image`` attachment, in order (Mastodon allows up to 4).

    Reads the attachment ``type`` so video/gifv/audio are skipped without
    downloading — OCR only ever runs on actual images. Some posts carry several
    images (article screenshots), and a watched phrase can be in any of them, so
    all images are transcribed, not just the first.
    """
    urls: list[str] = []
    for att in _media_attachments(_reblog_source(entry)):
        if att.get("type") == "image":
            url = _attachment_url(att)
            if url:
                urls.append(url)
    return urls


def _media_kinds(entry: dict[str, Any]) -> str:
    """Comma-joined sorted set of attachment types (e.g. ``video`` or ``gifv, video``)."""
    kinds = sorted(
        {str(att.get("type") or "unknown") for att in _media_attachments(_reblog_source(entry))}
    )
    return ", ".join(kinds) if kinds else "unknown"


def _parse_post(data: dict[str, Any]) -> TruthSocialPost:
    """Parse one Mastodon status into a :class:`TruthSocialPost`.

    Handles re-Truths (Mastodon "reblog") by taking content/media from the
    reblogged status while keeping the outer ID/timestamp/url (those describe
    when *this* account boosted it, which is what wakes the watcher).
    """
    reblog = data.get("reblog") if isinstance(data.get("reblog"), dict) else None
    body_source = _reblog_source(data)
    reblog_acct: str | None = None
    reblog_url: str | None = None
    if reblog is not None:
        original_account = reblog.get("account")
        if isinstance(original_account, dict):
            acct = original_account.get("acct")
            if isinstance(acct, str):
                reblog_acct = acct
        original_url = reblog.get("url")
        if isinstance(original_url, str):
            reblog_url = original_url

    return TruthSocialPost(
        id=str(data.get("id", "")),
        created_at=_parse_created_at(data.get("created_at")),
        content_text=strip_html(body_source.get("content", "") or "", _MAX_CONTENT_CHARS),
        url=str(data.get("url") or data.get("uri") or ""),
        is_reblog=reblog is not None,
        reblog_of_acct=reblog_acct,
        reblog_of_url=reblog_url,
        media_urls=_media_urls(body_source),
        replies_count=int(body_source.get("replies_count") or 0),
        favourites_count=int(body_source.get("favourites_count") or 0),
        reblogs_count=int(body_source.get("reblogs_count") or 0),
    )


# ── Client ───────────────────────────────────────────────────────────────


class TruthSocialClient:
    """Truth Social HTTP client — Mastodon-compatible public endpoints.

    No auth needed for public profiles. Caches ``acct → account_id`` so subsequent
    calls for the same account skip the lookup. Pass ``proxy`` (an HTTP or SOCKS proxy
    URL) to send its requests through it.
    """

    def __init__(
        self,
        *,
        http: AsyncSession | None = None,
        proxy: str | None = None,
        ocr: OcrEngine | None = None,
    ) -> None:
        self._session = RetryingSession(
            timeout=15.0, base_url="https://truthsocial.com", proxy=proxy, session=http
        )
        self._acct_id_cache: dict[str, str] = dict(_DEFAULT_ACCT_HINTS)
        # Injected shared engine; None disables image transcription entirely
        # (media-only posts stay empty, matching pre-OCR behavior).
        self._ocr = ocr

    async def close(self) -> None:
        await self._session.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def get_account_id(self, acct: str) -> str:
        """Resolve ``acct`` (username, no leading @) to its Mastodon account ID."""
        normalized = acct.lstrip("@")
        cached = self._acct_id_cache.get(normalized)
        if cached is not None:
            return cached
        data = await self._get("/api/v1/accounts/lookup", {"acct": normalized}, acct_lookup=True)
        if not isinstance(data, dict):
            raise ToolError(f"Truth Social account lookup returned unexpected payload for {acct!r}")
        account_id = data.get("id")
        if not isinstance(account_id, str) or not account_id:
            raise TruthSocialAccountNotFoundError(f"Truth Social account {acct!r} not found")
        self._acct_id_cache[normalized] = account_id
        return account_id

    async def get_posts(
        self,
        *,
        acct: str = DEFAULT_ACCT,
        since_id: str | None = None,
        exclude_replies: bool = True,
        exclude_reblogs: bool = False,
        transcribe: bool = True,
    ) -> TruthSocialPosts:
        """Fetch the most recent slice of an account's public timeline.

        Mastodon semantics: results are newest-first; ``since_id`` filters to
        posts strictly newer than the given ID. Truth Social's fork serves
        ~20 posts per response and ignores any ``limit`` param at small
        values (and breaks at >20), so we don't bother sending one.

        With ``transcribe=False`` image-only posts keep their empty
        ``content_text`` instead of being OCR'd — for callers that only need
        post ids and want to skip the per-image OCR latency.
        """
        normalized = acct.lstrip("@")
        account_id = await self.get_account_id(normalized)
        params: dict[str, str | int] = {
            "exclude_replies": "true" if exclude_replies else "false",
            "exclude_reblogs": "true" if exclude_reblogs else "false",
        }
        if since_id:
            params["since_id"] = since_id
        data = await self._get(f"/api/v1/accounts/{account_id}/statuses", params)
        if not isinstance(data, list):
            raise ToolError(f"Truth Social timeline for {acct!r} returned unexpected payload type")
        posts: list[TruthSocialPost] = []
        parsed: list[tuple[TruthSocialPost, dict[str, Any]]] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            post = _parse_post(entry)
            posts.append(post)
            parsed.append((post, entry))
        if transcribe:
            await self._transcribe_media_only(parsed)
        return TruthSocialPosts(
            acct=normalized,
            account_id=account_id,
            posts=posts,
            fetched_at=datetime.now(UTC),
        )

    async def _transcribe_media_only(
        self, items: list[tuple[TruthSocialPost, dict[str, Any]]]
    ) -> None:
        """Populate ``content_text`` for image-only posts via OCR.

        Media-only Truths arrive with empty ``content_text``; left as-is they're
        invisible to the text-only watcher and the agent. When an OCR engine is
        injected we transcribe every image attachment and write an explicit
        marker for each outcome — text found, no text, or OCR failed — never a
        silent empty. Video/gifv/audio posts carry no transcribable text and are
        marked without any download. With no engine, image-only posts stay empty
        (pre-OCR behavior).
        """
        if self._ocr is None:
            return
        targets = [(p, e) for p, e in items if not p.content_text.strip() and p.media_urls]
        # Sequential, not gathered: every fetch shares one request session.
        for post, entry in targets:
            await self._transcribe_one(self._ocr, post, entry)

    async def _transcribe_one(
        self, ocr: OcrEngine, post: TruthSocialPost, entry: dict[str, Any]
    ) -> None:
        image_urls = _image_urls(entry)
        if not image_urls:
            # No image attachment — nothing to OCR.
            key = post.media_urls[0]
            cached = ocr.cache_get(key)
            if cached is not None:
                post.content_text = cached
                return
            marker = _non_image_marker(_media_kinds(entry))
            # Cache only known-permanent non-image media. An 'unknown'/missing
            # type can be an image still transcoding — leave it uncached so the
            # next poll re-checks once the type resolves.
            types = {att.get("type") for att in _media_attachments(_reblog_source(entry))}
            if types and types <= _KNOWN_NON_IMAGE_TYPES:
                ocr.cache_put(key, marker)
            post.content_text = marker
            return
        markers: list[str] = []
        for url in image_urls:
            cached = ocr.cache_get(url)
            markers.append(cached if cached is not None else await self._build_ocr_marker(ocr, url))
        post.content_text = _join_image_markers(markers)

    async def _build_ocr_marker(self, ocr: OcrEngine, url: str) -> str:
        try:
            content_type, data = await self._fetch_media(url)
        except Exception as e:
            logger.warning("truth_social_ocr_download_failed", url=url, error=error_text(e))
            return _ocr_failed_marker(url, "image download failed")
        if not content_type.startswith("image/"):
            # Defensive: the API typed this attachment as an image but the CDN
            # served something else. Mark by content-type rather than OCR'ing.
            marker = _non_image_marker(content_type or "non-image")
            ocr.cache_put(url, marker)
            return marker
        if len(data) > _MAX_OCR_IMAGE_BYTES:
            return _ocr_failed_marker(url, "image too large to transcribe")
        try:
            text = await ocr.transcribe(data)
        except OcrUnavailableError as e:
            logger.error("truth_social_ocr_unavailable", error=error_text(e))
            return _ocr_failed_marker(url, "OCR engine unavailable")
        except Exception as e:
            logger.warning("truth_social_ocr_failed", url=url, error=error_text(e))
            return _ocr_failed_marker(url, "OCR error")
        # Cap the transcription like a parsed body — a dense screenshot can OCR
        # to tens of thousands of chars that would otherwise blow the per-post budget.
        marker = (
            _ocr_found_marker(url, truncate(text, _MAX_CONTENT_CHARS))
            if text
            else _ocr_none_marker(url)
        )
        ocr.cache_put(url, marker)
        return marker

    async def _fetch_media(self, url: str) -> tuple[str, bytes]:
        """Download a media URL; return (content_type, bytes). Raises on HTTP error.

        Goes through the same request session as the API. The URL comes from
        third-party timeline JSON, so it's SSRF-guarded like any other fetched URL
        before the request goes out.
        """
        validate_fetch_url(url)

        async def _do(session: AsyncSession) -> Response:
            resp = await session.get(url, timeout=15.0)
            resp.raise_for_status()
            return resp

        resp = await self._request(_do)
        content_type = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        return content_type, resp.content

    async def _get(
        self, url: str, params: dict[str, str | int], *, acct_lookup: bool = False
    ) -> Any:
        async def _do(session: AsyncSession) -> Any:
            resp = await session.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

        return await self._request(_do, acct_lookup=acct_lookup)

    async def _request[T](
        self, do_request: Callable[[AsyncSession], Awaitable[T]], *, acct_lookup: bool = False
    ) -> T:
        """Run a request through the request session, mapping HTTP/transport errors
        to Truth-Social-flavored ``ToolError``s.

        404 means "account missing" only on the lookup endpoint (``acct_lookup``);
        other endpoints 404 transiently for live accounts, so those stay generic.
        """
        try:
            return await self._session.request(do_request)
        except ce.HTTPError as e:
            status = http_status_code(e)
            if status is None:
                raise ToolError("Truth Social request failed before a complete response") from e
            if status == 429:
                raise ToolError("Truth Social rate limit exceeded — back off and try again") from e
            if status in (401, 403):
                raise ToolError(
                    "Truth Social blocked the request (anti-bot / private profile)"
                ) from e
            if status == 404:
                if acct_lookup:
                    raise TruthSocialAccountNotFoundError("Truth Social account not found") from e
                raise ToolError(
                    "Truth Social returned 404 — possibly transient; retry later"
                ) from e
            raise ToolError(f"Truth Social API error: HTTP {status}") from e
        except ce.Timeout as e:
            raise ToolError(f"Truth Social request timed out: {e}") from e
        except ce.RequestException as e:
            raise ToolError(f"Truth Social request failed: {e}") from e


# ── MCP Tool Functions ───────────────────────────────────────────────────


def _get_client(ctx: Context) -> TruthSocialClient:
    """Extract Truth Social client from lifespan context."""
    return require_resource(get_lifespan_resources(ctx).truth_social, "Truth Social client")


@tool_spec(MARKET_READ, tags=RESEARCH_TOOL_TAG)
async def get_truth_social_posts(
    ctx: Context,
    acct: Annotated[
        str,
        Field(
            description="Truth Social username without the leading @ "
            "(e.g. 'realDonaldTrump', 'WhiteHouse', 'JDVance')."
        ),
    ] = DEFAULT_ACCT,
    since_id: Annotated[
        str | None,
        Field(
            description="Return only posts strictly newer than this post ID. "
            "Pass the ``id`` of the most recent post you've already seen to "
            "page forward incrementally. Omit to fetch the latest posts."
        ),
    ] = None,
    exclude_replies: Annotated[
        bool,
        Field(description="Skip replies to other users. Defaults to true."),
    ] = True,
    exclude_reblogs: Annotated[
        bool,
        Field(description="Skip re-Truths (boosts of other accounts). Defaults to false."),
    ] = False,
) -> TruthSocialPosts:
    """Fetch recent posts from a Truth Social account.

    Returns up to ~20 posts newest-first with HTML stripped to plain text.
    Each post includes its ID — pass that as ``since_id`` next call to page
    forward. Re-Truths surface as ``is_reblog=True`` with the original
    account/URL populated. Use this to monitor political accounts whose posts
    move markets (tariff signals, drug pricing rhetoric, Fed commentary,
    geopolitical statements, personnel announcements).

    Returns a ``TruthSocialPosts`` envelope with ``acct``, ``account_id``,
    ``posts`` (list of ``TruthSocialPost`` — ``id``, ``created_at``,
    ``content_text``, ``url``, ``is_reblog``, ``reblog_of_acct``,
    ``reblog_of_url``, ``media_urls``, ``replies_count``, ``favourites_count``,
    ``reblogs_count``), and ``fetched_at``.
    """
    client = _get_client(ctx)
    return await client.get_posts(
        acct=acct,
        since_id=since_id,
        exclude_replies=exclude_replies,
        exclude_reblogs=exclude_reblogs,
    )


# ── Tool Registration ────────────────────────────────────────────────────

TRUTH_SOCIAL_TOOLS: tuple[Callable[..., Any], ...] = (get_truth_social_posts,)
