"""Tests for the Truth Social research MCP tool."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from curl_cffi.const import CurlECode
from curl_cffi.requests import AsyncSession
from curl_cffi.requests import exceptions as ce
from fastmcp.exceptions import ToolError
from PIL import Image
from structlog.testing import capture_logs

from printer.mcp.tools.research.truth_social import (
    _MAX_CONTENT_CHARS,
    TruthSocialAccountNotFoundError,
    TruthSocialClient,
    TruthSocialPost,
    _parse_post,
    get_truth_social_posts,
)
from printer.support.documents import _WORKER_MEMORY_CAP, DocumentConverter
from printer.support.ocr import OcrEngine, OcrUnavailableError
from tests.helpers import curl_transport_error, make_ctx, make_settings, mock_response

# ── Sample payloads ──────────────────────────────────────────────────────


_SAMPLE_STATUS = {
    "id": "112345678901234567",
    "created_at": "2025-05-22T18:14:00.000Z",
    "content": "<p>Big news on tariffs <strong>coming</strong> Monday!</p>",
    "url": "https://truthsocial.com/@realDonaldTrump/posts/112345678901234567",
    "uri": "https://truthsocial.com/users/realDonaldTrump/statuses/112345678901234567",
    "replies_count": 3000,
    "favourites_count": 50000,
    "reblogs_count": 8000,
    "media_attachments": [],
    "reblog": None,
}

_SAMPLE_REBLOG = {
    "id": "112345678901234568",
    "created_at": "2025-05-22T19:00:00.000Z",
    "content": "",
    "url": "https://truthsocial.com/@realDonaldTrump/posts/112345678901234568",
    "uri": "https://truthsocial.com/users/realDonaldTrump/statuses/112345678901234568",
    "media_attachments": [],
    "replies_count": 0,
    "favourites_count": 0,
    "reblogs_count": 0,
    "reblog": {
        "id": "112000000000000000",
        "content": "<p>Original post by WhiteHouse account</p>",
        "url": "https://truthsocial.com/@WhiteHouse/posts/112000000000000000",
        "account": {"acct": "WhiteHouse", "id": "999"},
        "media_attachments": [
            {"url": "https://example.com/img.jpg", "preview_url": "https://example.com/pre.jpg"}
        ],
        "replies_count": 12,
        "favourites_count": 200,
        "reblogs_count": 30,
    },
}


def _ts_ctx(client: TruthSocialClient) -> Mock:
    """Create a mock MCP context with a TruthSocialClient."""
    return make_ctx(Mock(truth_social=client, cycle_id=None))


# ── Helper tests ─────────────────────────────────────────────────────────


class TestParsePostContentBound:
    """``_parse_post`` strips HTML and bounds body text to ``_MAX_CONTENT_CHARS``.

    Guards the shared-helper extraction: ``_parse_post`` must keep passing the
    8000 limit, not fall through to some other default.
    """

    def test_truncates_long_content_at_cap(self) -> None:
        post = _parse_post({**_SAMPLE_STATUS, "content": f"<p>{'x' * 9000}</p>"})
        assert len(post.content_text) <= _MAX_CONTENT_CHARS
        assert post.content_text.endswith("…")

    def test_keeps_long_content_under_cap(self) -> None:
        body = "y" * 4200
        post = _parse_post({**_SAMPLE_STATUS, "content": f"<p>{body}</p>"})
        assert post.content_text == body
        assert not post.content_text.endswith("…")


class TestParsePost:
    def test_basic_post(self) -> None:
        post = _parse_post(_SAMPLE_STATUS)
        assert post.id == "112345678901234567"
        assert post.content_text == "Big news on tariffs coming Monday!"
        assert post.url == "https://truthsocial.com/@realDonaldTrump/posts/112345678901234567"
        assert post.is_reblog is False
        assert post.reblog_of_acct is None
        assert post.reblog_of_url is None
        assert post.replies_count == 3000
        assert post.favourites_count == 50000
        assert post.reblogs_count == 8000
        assert post.media_urls == []
        assert post.created_at == datetime(2025, 5, 22, 18, 14, tzinfo=UTC)

    def test_reblog_extracts_original_content_and_acct(self) -> None:
        post = _parse_post(_SAMPLE_REBLOG)
        # Outer id/created_at describe THIS account's boost — that's what
        # wakes the watcher and what we dedup on.
        assert post.id == "112345678901234568"
        assert post.is_reblog is True
        # Body, media, counts come from the reblogged content.
        assert post.content_text == "Original post by WhiteHouse account"
        assert post.reblog_of_acct == "WhiteHouse"
        assert post.reblog_of_url == "https://truthsocial.com/@WhiteHouse/posts/112000000000000000"
        assert post.media_urls == ["https://example.com/img.jpg"]
        assert post.favourites_count == 200

    def test_missing_fields_default(self) -> None:
        post = _parse_post({})
        assert post.id == ""
        assert post.content_text == ""
        assert post.url == ""
        assert post.is_reblog is False
        assert post.replies_count == 0
        # Garbage created_at defaults to epoch.
        assert post.created_at == datetime.fromtimestamp(0, tz=UTC)

    def test_media_with_preview_fallback(self) -> None:
        data = {
            **_SAMPLE_STATUS,
            "media_attachments": [
                {"preview_url": "https://example.com/preview.jpg"},
                {"url": "https://example.com/video.mp4"},
                {},  # malformed entry skipped
                "not-a-dict",  # type-mismatch skipped
            ],
        }
        post = _parse_post(data)
        assert post.media_urls == [
            "https://example.com/preview.jpg",
            "https://example.com/video.mp4",
        ]

    def test_malformed_created_at_falls_back_to_epoch(self) -> None:
        data = {**_SAMPLE_STATUS, "created_at": "not-an-iso-date"}
        post = _parse_post(data)
        assert post.created_at == datetime.fromtimestamp(0, tz=UTC)


# ── Client tests ─────────────────────────────────────────────────────────


class TestTruthSocialClient:
    @pytest.fixture
    def http(self) -> AsyncMock:
        return AsyncMock(spec=AsyncSession)

    @pytest.fixture
    def client(self, http: AsyncMock) -> TruthSocialClient:
        return TruthSocialClient(http=http)

    async def test_default_acct_skips_lookup(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        """realDonaldTrump's ID is hardcoded so the very first poll skips a round-trip."""
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        envelope = await client.get_posts(acct="realDonaldTrump")
        assert envelope.account_id == "107780257626128497"
        # Single GET — only the timeline call, no lookup.
        assert http.get.await_count == 1
        url = http.get.call_args[0][0]
        assert url == "/api/v1/accounts/107780257626128497/statuses"

    async def test_lookup_called_for_unknown_acct(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.side_effect = [
            mock_response(200, {"id": "424242", "username": "JDVance"}),
            mock_response(200, [_SAMPLE_STATUS]),
        ]
        envelope = await client.get_posts(acct="JDVance")
        assert envelope.account_id == "424242"
        assert http.get.await_count == 2
        first_call_url = http.get.call_args_list[0][0][0]
        assert first_call_url == "/api/v1/accounts/lookup"
        first_call_params = http.get.call_args_list[0][1]["params"]
        assert first_call_params == {"acct": "JDVance"}

    async def test_lookup_cached_per_client(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.side_effect = [
            mock_response(200, {"id": "424242"}),
            mock_response(200, [_SAMPLE_STATUS]),
            mock_response(200, [_SAMPLE_STATUS]),  # second poll
        ]
        await client.get_posts(acct="JDVance")
        await client.get_posts(acct="JDVance")
        # 1 lookup + 2 timelines == 3 total.
        assert http.get.await_count == 3

    async def test_leading_at_stripped(self, client: TruthSocialClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        envelope = await client.get_posts(acct="@realDonaldTrump")
        assert envelope.acct == "realDonaldTrump"

    async def test_since_id_passed_to_url(self, client: TruthSocialClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        await client.get_posts(acct="realDonaldTrump", since_id="112000000000000000")
        params = http.get.call_args[1]["params"]
        assert params["since_id"] == "112000000000000000"
        assert params["exclude_replies"] == "true"
        assert params["exclude_reblogs"] == "false"
        # No `limit` — Truth Social's fork ignores it under 20 and breaks above.
        assert "limit" not in params

    async def test_empty_response(self, client: TruthSocialClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [])
        envelope = await client.get_posts(acct="realDonaldTrump")
        assert envelope.posts == []
        assert envelope.acct == "realDonaldTrump"

    async def test_transcribe_false_skips_ocr(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        with patch.object(client, "_transcribe_media_only", new=AsyncMock()) as spy:
            await client.get_posts(acct="realDonaldTrump", transcribe=False)
        spy.assert_not_called()

    async def test_transcribe_default_runs_ocr(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        with patch.object(client, "_transcribe_media_only", new=AsyncMock()) as spy:
            await client.get_posts(acct="realDonaldTrump")
        spy.assert_awaited_once()

    async def test_skips_non_dict_entries(self, client: TruthSocialClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS, "garbage", None])
        envelope = await client.get_posts(acct="realDonaldTrump")
        assert len(envelope.posts) == 1

    async def test_lookup_missing_id_raises(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, {})  # no "id" key
        with pytest.raises(TruthSocialAccountNotFoundError, match="not found"):
            await client.get_account_id("ghost")

    async def test_lookup_non_dict_raises(self, client: TruthSocialClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [])
        with pytest.raises(ToolError, match="unexpected payload"):
            await client.get_account_id("ghost")

    async def test_timeline_non_list_raises(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, {"error": "oops"})
        with pytest.raises(ToolError, match="unexpected payload"):
            await client.get_posts(acct="realDonaldTrump")

    async def test_rate_limit_raises_tool_error(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        resp = Mock(status_code=429)
        http.get.side_effect = ce.HTTPError("rate limited", response=resp)
        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ToolError, match="rate limit"),
        ):
            await client.get_posts(acct="realDonaldTrump")

    async def test_blocked_403_raises_tool_error(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        resp = Mock(status_code=403)
        http.get.side_effect = ce.HTTPError("forbidden", response=resp)
        with pytest.raises(ToolError, match="blocked"):
            await client.get_posts(acct="realDonaldTrump")

    async def test_reads_truth_social_through_the_proxy_given(self) -> None:
        proxy = "http://user:pass@proxy.example:1"
        client = TruthSocialClient(proxy=proxy)
        try:
            http = client._session._session
            assert (http.base_url, http.timeout, http.proxies) == (
                "https://truthsocial.com",
                15.0,
                {"all": proxy},
            )
        finally:
            await client.close()

    async def test_a_403_is_tried_once(self, client: TruthSocialClient, http: AsyncMock) -> None:
        """A 403 is a refusal: one request, no retry."""
        http.get.side_effect = ce.HTTPError("forbidden", response=Mock(status_code=403))
        with pytest.raises(ToolError, match="blocked"):
            await client.get_posts(acct="realDonaldTrump")
        assert http.get.await_count == 1

    async def test_lookup_404_raises_account_not_found(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        # 404 from the lookup endpoint = the account doesn't exist; the typed
        # subclass lets the watcher prune tell a dead handle from a transient blip.
        resp = Mock(status_code=404)
        http.get.side_effect = ce.HTTPError("not found", response=resp)
        with pytest.raises(TruthSocialAccountNotFoundError, match="account not found"):
            await client.get_posts(acct="someghost")

    async def test_statuses_404_is_transient_tool_error(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        # The default account resolves from the built-in ID cache, so this 404
        # comes from /statuses — observed transiently in prod for live accounts.
        # It must NOT read as a permanently missing account.
        resp = Mock(status_code=404)
        http.get.side_effect = ce.HTTPError("not found", response=resp)
        with pytest.raises(ToolError, match="transient") as exc:
            await client.get_posts(acct="realDonaldTrump")
        assert not isinstance(exc.value, TruthSocialAccountNotFoundError)

    async def test_truncated_response_is_not_an_http_status(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        # curl reports a body cut short as HTTPError over a partial 200 — not "HTTP 200".
        http.get.side_effect = curl_transport_error(
            CurlECode.PARTIAL_FILE, "transfer closed with 812 bytes remaining", status=200
        )
        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ToolError, match="failed before a complete response") as exc,
        ):
            await client.get_posts(acct="realDonaldTrump")
        assert "HTTP" not in str(exc.value)
        assert http.get.await_count == 3

    async def test_timeout_raises_tool_error(
        self, client: TruthSocialClient, http: AsyncMock
    ) -> None:
        http.get.side_effect = ce.Timeout("timed out")
        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ToolError, match="timed out"),
        ):
            await client.get_posts(acct="realDonaldTrump")

    async def test_close_closes_http_client(self) -> None:
        http = AsyncMock(spec=AsyncSession)
        client = TruthSocialClient(http=http)
        await client.close()
        http.close.assert_called_once()


# ── Tool function tests ──────────────────────────────────────────────────


class TestGetTruthSocialPosts:
    @pytest.fixture
    def http(self) -> AsyncMock:
        return AsyncMock(spec=AsyncSession)

    @pytest.fixture
    def client(self, http: AsyncMock) -> TruthSocialClient:
        return TruthSocialClient(http=http)

    @pytest.fixture
    def ctx(self, client: TruthSocialClient) -> Mock:
        return _ts_ctx(client)

    async def test_default_call(self, ctx: Mock, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [_SAMPLE_STATUS])
        result = await get_truth_social_posts(ctx=ctx)
        assert result.acct == "realDonaldTrump"
        assert len(result.posts) == 1
        assert isinstance(result.posts[0], TruthSocialPost)
        assert result.posts[0].content_text == "Big news on tariffs coming Monday!"

    async def test_custom_acct(self, ctx: Mock, http: AsyncMock) -> None:
        http.get.side_effect = [
            mock_response(200, {"id": "424242"}),
            mock_response(200, []),
        ]
        result = await get_truth_social_posts(ctx=ctx, acct="JDVance")
        assert result.acct == "JDVance"
        assert result.account_id == "424242"

    async def test_since_id_forwarded(self, ctx: Mock, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, [])
        await get_truth_social_posts(ctx=ctx, since_id="112000000000000000")
        timeline_params = http.get.call_args[1]["params"]
        assert timeline_params["since_id"] == "112000000000000000"

    async def test_not_configured_raises(self) -> None:
        ctx = Mock()
        ctx.lifespan_context = Mock()
        ctx.lifespan_context.truth_social = None
        ctx.lifespan_context.cycle_id = None
        with pytest.raises(ToolError, match="not configured"):
            await get_truth_social_posts(ctx=ctx)


class _FakeOcr(OcrEngine):
    """OcrEngine that returns canned text without starting a worker."""

    def __init__(self, *, text: str = "MOCK TEXT", fail: bool = False) -> None:
        super().__init__(Mock(spec=DocumentConverter))
        self._text = text
        self._fail = fail
        self.calls = 0

    async def transcribe(self, image_bytes: bytes) -> str:
        self.calls += 1
        if self._fail:
            raise RuntimeError("decode boom")
        return self._text


def _media_item(
    *,
    media_type: str = "image",
    url: str = "https://cdn.example.com/x.jpg",
    content_text: str = "",
) -> tuple[TruthSocialPost, dict[str, Any]]:
    """A (post, raw-entry) pair for the transcription path.

    The raw entry carries ``media_attachments[].type`` — the authoritative
    signal the transcriber uses to decide whether to OCR (image) or skip
    (video/gifv/audio) without downloading.
    """
    post = TruthSocialPost(
        id="999",
        created_at=datetime(2026, 5, 30, tzinfo=UTC),
        content_text=content_text,
        url="https://truthsocial.com/p/999",
        is_reblog=False,
        media_urls=[url],
    )
    entry: dict[str, Any] = {
        "id": "999",
        "media_attachments": [{"type": media_type, "url": url}],
    }
    return post, entry


def _media_http(
    content: bytes = b"\xff\xd8\xffjpeg", content_type: str = "image/jpeg"
) -> AsyncMock:
    resp = Mock()
    resp.content = content
    resp.headers = {"content-type": content_type}
    resp.raise_for_status = Mock()
    http = AsyncMock(spec=AsyncSession)
    http.get.return_value = resp
    return http


class TestImageOcr:
    async def test_text_found_marker(self) -> None:
        client = TruthSocialClient(http=_media_http(), ocr=_FakeOcr(text="GOLDEN DOME"))
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        assert "OCR summary below" in post.content_text
        assert "GOLDEN DOME" in post.content_text
        assert "fetch_webpage https://cdn.example.com/x.jpg" in post.content_text

    async def test_no_text_marker(self) -> None:
        client = TruthSocialClient(http=_media_http(), ocr=_FakeOcr(text=""))
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        assert "no text detected via OCR" in post.content_text

    async def test_ocr_failure_is_explicit_not_silent(self) -> None:
        client = TruthSocialClient(http=_media_http(), ocr=_FakeOcr(fail=True))
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        assert "OCR FAILED" in post.content_text

    async def test_video_post_skipped_without_download(self) -> None:
        # A video attachment carries no transcribable text — the type comes
        # straight from the API, so we never download or OCR it.
        ocr = _FakeOcr()
        http = _media_http()
        client = TruthSocialClient(http=http, ocr=ocr)
        post, entry = _media_item(media_type="video", url="https://cdn.example.com/clip.mp4")
        await client._transcribe_media_only([(post, entry)])
        assert "video attachment" in post.content_text
        assert "no transcribable text" in post.content_text
        assert ocr.calls == 0
        http.get.assert_not_awaited()  # the 87 MB video is never fetched

    async def test_video_marker_is_cached(self) -> None:
        ocr = _FakeOcr()
        client = TruthSocialClient(http=_media_http(), ocr=ocr)
        post, entry = _media_item(media_type="video", url="https://cdn.example.com/clip.mp4")
        await client._transcribe_media_only([(post, entry)])
        assert ocr.cache_get("https://cdn.example.com/clip.mp4") is not None

    async def test_mixed_media_ocrs_the_image_not_the_video(self) -> None:
        # A post can carry up to 4 attachments, mixed. Pick the image to OCR and
        # never touch the video, regardless of attachment order.
        ocr = _FakeOcr(text="ON-SCREEN TEXT")
        http = _media_http()
        client = TruthSocialClient(http=http, ocr=ocr)
        post = TruthSocialPost(
            id="777",
            created_at=datetime(2026, 5, 30, tzinfo=UTC),
            content_text="",
            url="https://truthsocial.com/p/777",
            is_reblog=False,
            media_urls=["https://cdn.example.com/clip.mp4", "https://cdn.example.com/shot.png"],
        )
        entry: dict[str, Any] = {
            "id": "777",
            "media_attachments": [
                {"type": "video", "url": "https://cdn.example.com/clip.mp4"},
                {"type": "image", "url": "https://cdn.example.com/shot.png"},
            ],
        }
        await client._transcribe_media_only([(post, entry)])
        assert "ON-SCREEN TEXT" in post.content_text
        assert ocr.calls == 1
        http.get.assert_awaited_once()
        assert http.get.await_args[0][0] == "https://cdn.example.com/shot.png"

    async def test_all_images_transcribed_not_just_first(self) -> None:
        # Some Truths carry several images (article screenshots);
        # a trigger phrase can be in any image, so every image is OCR'd.
        ocr = _FakeOcr(text="SHOT")
        http = _media_http()
        client = TruthSocialClient(http=http, ocr=ocr)
        urls = [f"https://cdn.example.com/s{i}.png" for i in range(3)]
        post = TruthSocialPost(
            id="778",
            created_at=datetime(2026, 5, 30, tzinfo=UTC),
            content_text="",
            url="https://truthsocial.com/p/778",
            is_reblog=False,
            media_urls=urls,
        )
        entry: dict[str, Any] = {
            "id": "778",
            "media_attachments": [{"type": "image", "url": u} for u in urls],
        }
        await client._transcribe_media_only([(post, entry)])
        assert ocr.calls == 3
        assert http.get.await_count == 3
        assert post.content_text.count("OCR summary below") == 3
        for u in urls:
            assert f"fetch_webpage {u}" in post.content_text

    async def test_multi_image_budget_keeps_every_image(self) -> None:
        # Even when each image OCRs to a large body, every image's marker (and
        # its fetch_webpage URL) survives — the join is budgeted per image, not
        # truncated as a whole (which would drop the tail images).
        ocr = _FakeOcr(text="y" * 7000)
        client = TruthSocialClient(http=_media_http(), ocr=ocr)
        urls = [f"https://cdn.example.com/big{i}.png" for i in range(3)]
        post = TruthSocialPost(
            id="780",
            created_at=datetime(2026, 5, 30, tzinfo=UTC),
            content_text="",
            url="https://truthsocial.com/p/780",
            is_reblog=False,
            media_urls=urls,
        )
        entry: dict[str, Any] = {
            "id": "780",
            "media_attachments": [{"type": "image", "url": u} for u in urls],
        }
        await client._transcribe_media_only([(post, entry)])
        for u in urls:  # no image dropped
            assert f"fetch_webpage {u}" in post.content_text
        assert len(post.content_text) <= _MAX_CONTENT_CHARS + 50  # bounded

    async def test_cdn_content_type_mismatch_falls_back(self) -> None:
        # API typed the attachment 'image' but the CDN served a non-image body —
        # the post-download content-type guard catches it without OCR'ing.
        ocr = _FakeOcr()
        client = TruthSocialClient(
            http=_media_http(content_type="application/octet-stream"), ocr=ocr
        )
        post, entry = _media_item(media_type="image")
        await client._transcribe_media_only([(post, entry)])
        assert "no transcribable text" in post.content_text
        assert "application/octet-stream" in post.content_text
        assert ocr.calls == 0

    async def test_unknown_type_marker_not_cached(self) -> None:
        # An 'unknown'/missing type may be an image still transcoding — mark it
        # but don't cache, so the next poll re-checks once the type resolves.
        ocr = _FakeOcr()
        client = TruthSocialClient(http=_media_http(), ocr=ocr)
        post, entry = _media_item(media_type="unknown", url="https://cdn.example.com/wip")
        await client._transcribe_media_only([(post, entry)])
        assert "no transcribable text" in post.content_text
        assert ocr.cache_get("https://cdn.example.com/wip") is None  # not cached

    async def test_unavailable_model_is_named_and_sticky(self) -> None:
        documents = Mock(spec=DocumentConverter)
        documents.image = AsyncMock(side_effect=OcrUnavailableError("no model"))
        client = TruthSocialClient(http=_media_http(), ocr=OcrEngine(documents))
        first, first_entry = _media_item(url="https://cdn.example.com/a.jpg")
        second, second_entry = _media_item(url="https://cdn.example.com/b.jpg")

        await client._transcribe_media_only([(first, first_entry), (second, second_entry)])

        assert first.content_text == (
            "[image post — OCR FAILED (OCR engine unavailable); "
            "full image via fetch_webpage https://cdn.example.com/a.jpg]"
        )
        assert "OCR engine unavailable" in second.content_text
        documents.image.assert_awaited_once()

    async def test_download_failure_is_explicit(self) -> None:
        http = AsyncMock(spec=AsyncSession)
        http.get.side_effect = ce.RequestException("network down")
        client = TruthSocialClient(http=http, ocr=_FakeOcr())
        post, entry = _media_item()
        with patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock):
            await client._transcribe_media_only([(post, entry)])
        assert "OCR FAILED" in post.content_text

    async def test_disabled_leaves_empty(self) -> None:
        # No engine injected → media-only posts stay empty (pre-OCR behavior).
        client = TruthSocialClient(http=_media_http(), ocr=None)
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        assert post.content_text == ""

    async def test_text_posts_untouched(self) -> None:
        client = TruthSocialClient(http=_media_http(), ocr=_FakeOcr())
        post, entry = _media_item(content_text="A real text post")
        await client._transcribe_media_only([(post, entry)])
        assert post.content_text == "A real text post"

    async def test_cache_dedupes_repeat_url(self) -> None:
        ocr = _FakeOcr(text="CACHED")
        client = TruthSocialClient(http=_media_http(), ocr=ocr)
        await client._transcribe_media_only([_media_item()])
        await client._transcribe_media_only([_media_item()])  # same URL
        assert ocr.calls == 1

    async def test_internal_media_url_is_ssrf_blocked(self) -> None:
        """An image URL pointing at an internal address is refused before any GET."""
        http = _media_http()
        ocr = _FakeOcr()
        client = TruthSocialClient(http=http, ocr=ocr)
        post, entry = _media_item(url="http://169.254.169.254/latest/meta-data")
        await client._transcribe_media_only([(post, entry)])
        assert "OCR FAILED" in post.content_text
        http.get.assert_not_awaited()  # blocked before the request
        assert ocr.calls == 0

    async def test_ocr_text_is_capped(self) -> None:
        """A dense image's OCR text is bounded like a parsed body, not dumped whole."""
        client = TruthSocialClient(http=_media_http(), ocr=_FakeOcr(text="x" * 20000))
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        assert post.content_text.endswith("…")
        assert "x" * 20000 not in post.content_text


class TestImageOcrInTheWorker:
    """A real engine: each image is read by a real worker process. Every way the worker
    fails reads the same to the agent."""

    _FAILED = (
        "[image post — OCR FAILED (OCR error); "
        "full image via fetch_webpage https://cdn.example.com/x.jpg]"
    )

    @staticmethod
    def _png() -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (64, 64), (255, 255, 255)).save(out, "PNG")
        return out.getvalue()

    async def _marker(self, body: bytes, converter: DocumentConverter | None = None) -> str:
        converter = converter or DocumentConverter(make_settings())
        client = TruthSocialClient(http=_media_http(body), ocr=OcrEngine(converter))
        post, entry = _media_item()
        await client._transcribe_media_only([(post, entry)])
        return post.content_text

    async def test_undecodable_image(self) -> None:
        assert await self._marker(b"\xff\xd8\xffjpeg") == self._FAILED

    async def test_worker_crash(self) -> None:
        with (
            patch(
                "printer.support.documents.process_memory_bytes",
                return_value=_WORKER_MEMORY_CAP + 1,
            ),
            capture_logs() as logs,
        ):
            assert await self._marker(self._png()) == self._FAILED

        assert "document_worker_over_memory" in [log["event"] for log in logs]

    async def test_a_reader_busy_past_the_deadline_is_a_failed_marker(self) -> None:
        converter = DocumentConverter(make_settings())
        with patch("printer.support.ocr._TIMEOUT_S", 0.2), capture_logs() as logs:
            async with converter._quick_slot:  # held past the image's deadline
                assert await self._marker(self._png(), converter) == self._FAILED

        assert "document_worker_busy" in [log["event"] for log in logs]
