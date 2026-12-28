"""Tests for printer.support.retry — exponential backoff retry utilities."""

import time
from datetime import UTC, datetime, timedelta
from email.utils import formatdate
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from curl_cffi.const import CurlECode
from curl_cffi.requests import exceptions as ce

from printer.support.retry import (
    MAX_ATTEMPTS,
    MAX_RETRY_AFTER_SECONDS,
    MAX_THROTTLE_WAIT_SECONDS,
    BrokerAPIError,
    http_status_code,
    is_retryable_http,
    is_retryable_http_no_timeout,
    is_retryable_network,
    is_retryable_page_fetch,
    outcome_unknown,
    proxy_connect_status,
    retry_after_hint,
    retry_after_seconds,
    retry_async,
)
from tests.helpers import curl_transport_error


def _http_status_error(
    *, retry_after: str | None = None, status: int = 429
) -> httpx.HTTPStatusError:
    """Build an HTTPStatusError carrying the given Retry-After header."""
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    request = httpx.Request("POST", "https://example.test/hook")
    response = httpx.Response(status, headers=headers, request=request)
    return httpx.HTTPStatusError("rate limited", request=request, response=response)


# ── retry_after_seconds ─────────────────────────────────────────────────────


class TestRetryAfterSeconds:
    def test_numeric_is_uncapped(self) -> None:
        assert retry_after_seconds({"retry-after": "3600"}) == 3600.0

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0),
            ("-5", 0.0),
            ("0", 0.0),
            (None, None),
            ("garbage", None),
            ("inf", None),
            ("nan", None),
        ],
    )
    def test_past_or_invalid(self, header: str | None, expected: float | None) -> None:
        headers = {"retry-after": header} if header is not None else {}
        assert retry_after_seconds(headers) == expected

    def test_minus_zero_http_date_reads_as_utc(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A '-0000' date parses naive; read as local time it is off by the UTC offset."""
        header = (datetime.now(UTC) + timedelta(seconds=120)).strftime(
            "%a, %d %b %Y %H:%M:%S -0000"
        )
        monkeypatch.setenv("TZ", "Asia/Tokyo")
        time.tzset()
        try:
            seconds = retry_after_seconds({"retry-after": header})
        finally:
            monkeypatch.undo()
            time.tzset()
        assert seconds is not None
        assert 100 < seconds <= 120

    def test_hint_caps_and_drops_a_zero_wait(self) -> None:
        assert retry_after_hint(_http_status_error(retry_after="600")) == MAX_RETRY_AFTER_SECONDS
        assert retry_after_hint(_http_status_error(retry_after="0")) is None


# ── is_retryable_network ────────────────────────────────────────────────────


class TestIsRetryableNetwork:
    def test_connection_error(self) -> None:
        assert is_retryable_network(ConnectionError("refused")) is True

    def test_timeout_error(self) -> None:
        assert is_retryable_network(TimeoutError("timed out")) is True

    def test_os_error(self) -> None:
        assert is_retryable_network(OSError("network unreachable")) is True

    def test_value_error_not_retryable(self) -> None:
        assert is_retryable_network(ValueError("bad input")) is False

    def test_runtime_error_not_retryable(self) -> None:
        assert is_retryable_network(RuntimeError("something broke")) is False

    def test_httpx_read_error(self) -> None:
        assert is_retryable_network(httpx.ReadError("broken pipe")) is True

    def test_httpx_write_error(self) -> None:
        assert is_retryable_network(httpx.WriteError("write failed")) is True

    def test_httpx_connect_error(self) -> None:
        assert is_retryable_network(httpx.ConnectError("refused")) is True

    def test_httpx_remote_protocol_error(self) -> None:
        assert is_retryable_network(httpx.RemoteProtocolError("Server disconnected")) is True

    def test_httpx_unsupported_protocol_not_retryable(self) -> None:
        assert is_retryable_network(httpx.UnsupportedProtocol("ftp://")) is False


@pytest.mark.parametrize(
    ("error", "unknown"),
    [
        (httpx.ReadTimeout("no answer"), True),
        (httpx.WriteTimeout("cut off"), True),
        (httpx.ReadError("reset"), True),
        (httpx.RemoteProtocolError("disconnected"), True),
        (httpx.ConnectError("refused"), False),
        (httpx.ConnectTimeout("no route"), False),
        (httpx.PoolTimeout("no free connection"), False),
        (BrokerAPIError(500, "server error"), True),
        (BrokerAPIError(504, "gateway timeout"), True),
        (BrokerAPIError(403, "refused"), False),
        (RuntimeError("something broke"), False),
    ],
    ids=lambda v: v if isinstance(v, bool) else f"{type(v).__name__}-{v}",
)
def test_outcome_unknown(error: Exception, unknown: bool) -> None:
    """A request may have been carried out once it could have been sent, unless the API
    refused it."""
    assert outcome_unknown(error) is unknown


# ── is_retryable_http (curl_cffi) ───────────────────────────────────────────


class TestIsRetryableHttpCurlCffi:
    """curl_cffi exceptions inherit from OSError via CurlError. Without the
    status-check-first ordering in is_retryable_http, 4xx errors would be
    silently retried because is_retryable_network catches OSError."""

    def test_curl_cffi_429_retryable(self) -> None:
        err = ce.HTTPError("rate limited", response=Mock(status_code=429))
        assert is_retryable_http(err) is True

    def test_curl_cffi_500_retryable(self) -> None:
        err = ce.HTTPError("server error", response=Mock(status_code=500))
        assert is_retryable_http(err) is True

    def test_curl_cffi_403_not_retryable(self) -> None:
        err = ce.HTTPError("forbidden", response=Mock(status_code=403))
        assert is_retryable_http(err) is False

    def test_curl_cffi_404_not_retryable(self) -> None:
        err = ce.HTTPError("not found", response=Mock(status_code=404))
        assert is_retryable_http(err) is False

    def test_curl_cffi_timeout_retryable_via_network(self) -> None:
        assert is_retryable_http(ce.Timeout("timed out")) is True


class TestCurlTransportErrors:
    """curl_cffi raises ``HTTPError`` for transport failures too, carrying a
    nonzero curl code and a status-0 or partial-200 response that isn't the
    server's answer."""

    def test_http2_reset_has_no_status_and_retries(self) -> None:
        err = curl_transport_error(CurlECode.HTTP2, "HTTP/2 stream 1 was not closed cleanly")
        assert isinstance(err, ce.HTTPError)
        assert http_status_code(err) is None
        assert retry_after_hint(err) is None
        assert is_retryable_http(err) is True
        assert is_retryable_page_fetch(err) is True

    def test_truncated_200_has_no_status_and_retries(self) -> None:
        err = curl_transport_error(
            CurlECode.PARTIAL_FILE, "transfer closed with 1024 bytes remaining", status=200
        )
        assert isinstance(err, ce.IncompleteRead)
        assert http_status_code(err) is None
        assert is_retryable_page_fetch(err) is True

    def test_certificate_failure_not_retried(self) -> None:
        err = curl_transport_error(
            CurlECode.PEER_FAILED_VERIFICATION, "SSL certificate problem: unable to get issuer"
        )
        assert isinstance(err, ce.CertificateVerifyError)
        assert is_retryable_http(err) is False
        assert is_retryable_page_fetch(err) is False

    def test_bad_content_encoding_not_retried(self) -> None:
        err = curl_transport_error(
            CurlECode.BAD_CONTENT_ENCODING, "Error while processing content unencoding", status=200
        )
        assert http_status_code(err) is None
        assert is_retryable_http(err) is False

    def test_raise_for_status_error_keeps_its_status(self) -> None:
        err = ce.HTTPError("HTTP Error 503: ", 0, Mock(status_code=503, headers={}))
        assert http_status_code(err) == 503
        assert is_retryable_http(err) is True

    @pytest.mark.parametrize("status", [403, 407])
    def test_proxy_connect_refusal_not_retried(self, status: int) -> None:
        """A proxy refusing the tunnel (a blocked domain, bad credentials) refuses
        the retry too."""
        err = curl_transport_error(
            CurlECode.COULDNT_CONNECT, f"CONNECT tunnel failed, response {status}"
        )
        assert isinstance(err, ce.ConnectionError)
        assert http_status_code(err) is None
        assert proxy_connect_status(err) == status
        assert is_retryable_http(err) is False

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_proxy_connect_overload_retried(self, status: int) -> None:
        err = curl_transport_error(
            CurlECode.COULDNT_CONNECT, f"CONNECT tunnel failed, response {status}"
        )
        assert is_retryable_http(err) is True

    def test_proxy_connect_odd_status_fails_fast(self) -> None:
        """Only the retryable status set retries, as for an origin's status."""
        err = curl_transport_error(CurlECode.COULDNT_CONNECT, "CONNECT tunnel failed, response 522")
        assert is_retryable_http(err) is False

    def test_origin_reason_phrase_is_not_a_connect_status(self) -> None:
        err = ce.HTTPError(
            "HTTP Error 403: CONNECT tunnel failed, response 407",
            0,
            Mock(status_code=403, headers={}),
        )
        assert proxy_connect_status(err) is None

    def test_plain_connect_failure_still_retried(self) -> None:
        err = curl_transport_error(
            CurlECode.COULDNT_CONNECT,
            "Failed to connect to example.com port 443 after 3 ms: Couldn't connect to server",
        )
        assert proxy_connect_status(err) is None
        assert is_retryable_http(err) is True


# ── is_retryable_http_no_timeout ────────────────────────────────────────────


class TestIsRetryableHttpNoTimeout:
    def test_httpx_timeout_not_retryable(self) -> None:
        assert is_retryable_http_no_timeout(httpx.TimeoutException("timed out")) is False

    def test_curl_cffi_timeout_not_retryable(self) -> None:
        """ce.Timeout inherits OSError via CurlError; without explicit
        exclusion it would slip through is_retryable_http → is_retryable_network."""
        assert is_retryable_http_no_timeout(ce.Timeout("timed out")) is False

    def test_curl_cffi_500_still_retryable(self) -> None:
        err = ce.HTTPError("server error", response=Mock(status_code=500))
        assert is_retryable_http_no_timeout(err) is True

    def test_connection_error_still_retryable(self) -> None:
        assert is_retryable_http_no_timeout(ConnectionError("refused")) is True


# ── retry_async ──────────────────────────────────────────────────────────────


class TestHttpStatusCode:
    def test_httpx_status_error(self) -> None:
        assert http_status_code(_http_status_error(status=503)) == 503

    def test_curl_cffi_status_error(self) -> None:
        err = ce.HTTPError("blocked", response=Mock(status_code=429, headers={}))
        assert http_status_code(err) == 429

    def test_non_http_error_is_none(self) -> None:
        assert http_status_code(ConnectionError("boom")) is None


class TestIsRetryablePageFetch:
    """A 429 is only worth repeating when the origin named a short wait; one naming
    none is a refusal."""

    def test_429_without_hint_not_retryable(self) -> None:
        assert is_retryable_page_fetch(_http_status_error(retry_after=None)) is False

    def test_429_with_short_hint_retryable(self) -> None:
        assert is_retryable_page_fetch(_http_status_error(retry_after="3")) is True

    def test_429_at_threshold_retryable(self) -> None:
        hint = str(int(MAX_THROTTLE_WAIT_SECONDS))
        assert is_retryable_page_fetch(_http_status_error(retry_after=hint)) is True

    def test_429_with_long_hint_not_retryable(self) -> None:
        """600 clamps to MAX_RETRY_AFTER_SECONDS (60), still far above the threshold."""
        assert is_retryable_page_fetch(_http_status_error(retry_after="600")) is False

    def test_server_error_still_retryable(self) -> None:
        assert is_retryable_page_fetch(_http_status_error(status=503)) is True

    def test_client_error_not_retryable(self) -> None:
        assert is_retryable_page_fetch(_http_status_error(status=404)) is False

    def test_timeout_not_retryable(self) -> None:
        assert is_retryable_page_fetch(ce.Timeout("slow")) is False

    def test_network_error_retryable(self) -> None:
        assert is_retryable_page_fetch(ConnectionError("reset")) is True

    def test_curl_cffi_429_without_hint_not_retryable(self) -> None:
        err = ce.HTTPError("blocked", response=Mock(status_code=429, headers={}))
        assert is_retryable_page_fetch(err) is False

    def test_shared_predicate_still_retries_429(self) -> None:
        """Broker and alert callers must keep waiting out a 429 — pins no leakage."""
        assert is_retryable_http(_http_status_error(retry_after=None)) is True


class TestRetryAsync:
    async def test_succeeds_first_try(self) -> None:
        async def ok() -> str:
            return "done"

        result = await retry_async(ok)
        assert result == "done"

    async def test_retries_on_retryable_then_succeeds(self) -> None:
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("transient")
            return "recovered"

        with patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock):
            result = await retry_async(flaky)

        assert result == "recovered"
        assert call_count == 2

    async def test_exhausts_retries(self) -> None:
        async def always_fail() -> str:
            raise TimeoutError("persistent")

        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(TimeoutError, match="persistent"),
        ):
            await retry_async(always_fail)

    async def test_non_retryable_raises_immediately(self) -> None:
        call_count = 0

        async def bad() -> str:
            nonlocal call_count
            call_count += 1
            raise RuntimeError("not retryable")

        with pytest.raises(RuntimeError, match="not retryable"):
            await retry_async(bad)

        assert call_count == 1

    async def test_backoff_timing(self) -> None:
        sleep_mock = AsyncMock()

        async def always_fail() -> str:
            raise OSError("fail")

        with patch("printer.support.retry.asyncio.sleep", sleep_mock), pytest.raises(OSError):
            await retry_async(always_fail, max_attempts=4, backoff_base=0.5)

        # 3 sleeps between 4 attempts, each with up to 25% jitter
        assert sleep_mock.call_count == 3
        delays = [call.args[0] for call in sleep_mock.call_args_list]
        assert 0.5 <= delays[0] <= 0.5 * 1.25  # 0.5 * 2^0 + jitter
        assert 1.0 <= delays[1] <= 1.0 * 1.25  # 0.5 * 2^1 + jitter
        assert 2.0 <= delays[2] <= 2.0 * 1.25  # 0.5 * 2^2 + jitter

    async def test_default_max_attempts_from_module(self) -> None:
        """Uses module-level MAX_ATTEMPTS by default."""
        call_count = 0

        async def always_fail() -> str:
            nonlocal call_count
            call_count += 1
            raise ConnectionError("fail")

        with (
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(ConnectionError),
        ):
            await retry_async(always_fail)

        assert call_count == MAX_ATTEMPTS


class TestRetryAfter:
    """Retry-After header drives the sleep duration on HTTP status errors."""

    async def test_numeric_retry_after_is_honored(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after="7")
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            result = await retry_async(flaky, is_retryable=is_retryable_http)

        assert result == "ok"
        assert sleep_mock.call_count == 1
        # hint plus up to min(25%, 5s) jitter
        assert 7.0 <= sleep_mock.call_args.args[0] <= 7.0 * 1.25

    async def test_http_date_retry_after_is_honored(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0
        target = time.time() + 9.0
        http_date = formatdate(timeval=target, usegmt=True)

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after=http_date)
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http)

        delay = sleep_mock.call_args.args[0]
        assert 7.0 <= delay <= 13.5  # ~9s, plus clock skew and jitter

    async def test_naive_http_date_is_treated_as_utc(self) -> None:
        """A '-0000' HTTP-date parses to a naive datetime — it must be read as
        UTC, not local time, or the computed wait is off by the UTC offset."""
        sleep_mock = AsyncMock()
        call_count = 0
        target = time.time() + 9.0
        http_date = formatdate(timeval=target)  # no usegmt → "-0000" → naive parse

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after=http_date)
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http)

        delay = sleep_mock.call_args.args[0]
        assert 7.0 <= delay <= 13.5  # ~9s, plus clock skew and jitter

    async def test_retry_after_clamped_to_max(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after="600")
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http)

        assert (
            MAX_RETRY_AFTER_SECONDS <= sleep_mock.call_args.args[0] <= MAX_RETRY_AFTER_SECONDS + 5.0
        )

    async def test_missing_retry_after_falls_back_to_exponential(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after=None)
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http, backoff_base=2.0)

        delay = sleep_mock.call_args.args[0]
        assert 2.0 <= delay <= 2.0 * 1.25  # exponential at attempt 0 with backoff_base=2.0

    async def test_unparseable_retry_after_falls_back_to_exponential(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise _http_status_error(retry_after="not a number")
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http, backoff_base=2.0)

        delay = sleep_mock.call_args.args[0]
        assert 2.0 <= delay <= 2.0 * 1.25

    async def test_curl_cffi_retry_after_is_honored(self) -> None:
        """curl_cffi HTTPError must also honor Retry-After — page fetches' 429s
        come through curl_cffi, and the server hint is the only reliable signal of
        the actual cooldown window."""
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                response = Mock(status_code=429, headers={"retry-after": "42"})
                raise ce.HTTPError("rate limited", response=response)
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            result = await retry_async(flaky, is_retryable=is_retryable_http)

        assert result == "ok"
        # hint plus up to min(25%, 5s) jitter
        assert 42.0 <= sleep_mock.call_args.args[0] <= 47.0

    async def test_curl_cffi_missing_retry_after_falls_back(self) -> None:
        sleep_mock = AsyncMock()
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                response = Mock(status_code=429, headers={})
                raise ce.HTTPError("rate limited", response=response)
            return "ok"

        with patch("printer.support.retry.asyncio.sleep", sleep_mock):
            await retry_async(flaky, is_retryable=is_retryable_http, backoff_base=2.0)

        delay = sleep_mock.call_args.args[0]
        assert 2.0 <= delay <= 2.0 * 1.25
