"""Shared async retry with exponential backoff."""

import asyncio
import json
import math
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Self

import httpx
import structlog

from printer.support.backoff import backoff
from printer.support.utils import error_text

if TYPE_CHECKING:
    from curl_cffi.requests import Response

logger = structlog.get_logger()

MAX_ATTEMPTS = 3
RETRY_BACKOFF_MAX = 60.0
RETRY_BACKOFF_BASE = 1.0  # seconds
MAX_RETRY_AFTER_SECONDS = 60.0
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
# Order responses meaning there's nothing left to act on: not found, or (to a
# cancel) already terminal.
ORDER_GONE_STATUSES = frozenset({404, 422})
# How long a new order may 404 on reads before reconciliation treats it as gone.
ORDER_READ_LAG_GRACE = timedelta(minutes=5)


class BrokerAPIError(Exception):
    """Base class for broker/data-provider HTTP API errors; *body* is the response's text."""

    def __init__(self, status_code: int, message: str, *, body: str = "") -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(message)

    @property
    def reason(self) -> str:
        """Why the API refused the request: the message a JSON error body gives, at its
        top level or under ``error``; '' for a body with none. A server error isn't a
        refusal (``outcome_unknown``)."""
        try:
            data = json.loads(self.body)
        except ValueError:
            return ""
        match data:
            case {"error": {"message": str(message)}} | {"message": str(message)}:
                return message
            case _:
                return ""


def order_read_gone(e: BrokerAPIError, created_at: datetime) -> bool:
    """Whether *e*, reading an order created at *created_at*, means the broker no longer
    has it. Reads can lag a new order's creation, so a young order's 404 doesn't."""
    return e.status_code == 404 and datetime.now(UTC) - created_at >= ORDER_READ_LAG_GRACE


def _curl_status_response(e: Exception) -> Response | None:
    """The response behind a curl_cffi ``raise_for_status`` error, else None.

    curl_cffi also raises ``HTTPError`` for transport failures (HTTP/2 resets,
    truncated bodies, bad content encoding). Those carry a nonzero curl code and
    a status of 0 or a partial 200 — not the server's answer.
    """
    # Lazy import — keep ``curl_cffi`` (heavy native lib) off the import path
    # for callers that only ever see ``httpx`` exceptions.
    from curl_cffi.requests import exceptions as ce

    if isinstance(e, ce.HTTPError) and e.code == 0:
        response: Response | None = e.response
        return response
    return None


def http_status_code(e: Exception) -> int | None:
    """HTTP status carried by an httpx or curl_cffi status error, else None."""
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code
    response = _curl_status_response(e)
    return response.status_code if response is not None else None


# curl's text when a proxy answers CONNECT with a status; curl_cffi exposes no
# CONNECT code on the error. Anchored to curl's own frame, so an origin's reason
# phrase quoting the words can't match.
_PROXY_CONNECT_STATUS = re.compile(r"curl: \(\d+\) CONNECT tunnel failed, response (\d{3})")


def proxy_connect_status(e: Exception) -> int | None:
    """Status a proxy refused the CONNECT tunnel with, else None."""
    from curl_cffi.requests import exceptions as ce

    if not isinstance(e, ce.RequestException):
        return None
    match = _PROXY_CONNECT_STATUS.search(str(e))
    return int(match.group(1)) if match else None


def is_retryable_http(e: Exception) -> bool:
    """Check if an exception is retryable (network or HTTP status error).

    Status-code checks run *before* :func:`is_retryable_network` because
    curl_cffi's errors extend ``OSError`` via its ``CurlError`` base — falling
    through to the network catch-all would treat 4xx as retryable.
    """
    # A proxy's CONNECT answer is a status like any other: 4xx is its policy for the
    # target (a refused domain, bad credentials) and a retry meets it again.
    status = http_status_code(e)
    if status is None:
        status = proxy_connect_status(e)
    if status is not None:
        return status in RETRYABLE_HTTP_CODES
    from curl_cffi.const import CurlECode
    from curl_cffi.requests import exceptions as ce

    # Deterministic: a retry meets the same certificate or the same encoding.
    if isinstance(e, ce.CertificateVerifyError) or (
        isinstance(e, ce.HTTPError) and e.code == CurlECode.BAD_CONTENT_ENCODING
    ):
        return False
    return is_retryable_network(e)


def is_retryable_http_no_timeout(e: Exception) -> bool:
    """Like is_retryable_http but never retries timeouts.

    Use for external web fetches where a timed-out site won't recover on retry.
    """
    from curl_cffi.requests import exceptions as ce

    if isinstance(e, httpx.TimeoutException | ce.Timeout):
        return False
    return is_retryable_http(e)


# Longest Retry-After a page fetch waits out in place — long enough for the
# burst limiters a genuine throttle uses, short enough to stay inside one call.
MAX_THROTTLE_WAIT_SECONDS = 10.0


def is_retryable_page_fetch(e: Exception) -> bool:
    """Retry policy for open-web page fetches.

    A 429 that names no wait is a refusal, not a throttle: asking again at once
    gets the same answer, so it isn't repeated.
    """
    if http_status_code(e) == 429:
        hint = retry_after_hint(e)
        return hint is not None and hint <= MAX_THROTTLE_WAIT_SECONDS
    return is_retryable_http_no_timeout(e)


def is_retryable_broker(e: Exception) -> bool:
    """Check if an exception is retryable (network, broker API, or HTTP status error)."""
    if is_retryable_http(e):
        return True
    if isinstance(e, BrokerAPIError):
        return e.status_code in RETRYABLE_HTTP_CODES
    return False


class AsyncHttpClient:
    """Mixin providing async context manager and close() for HTTP clients."""

    _http: httpx.AsyncClient

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


# Transport-layer failures where no usable HTTP response came back. Shared by the
# retry policy and by broker ``error_types`` so "what counts as a transport error"
# has a single definition.
TRANSIENT_NETWORK_ERRORS: tuple[type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
    httpx.NetworkError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
)


def is_retryable_network(e: Exception) -> bool:
    """Check if an exception is a retryable network/transient error."""
    return isinstance(e, TRANSIENT_NETWORK_ERRORS)


# Raised before a connection is open, so nothing was sent.
_NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def outcome_unknown(e: Exception) -> bool:
    """Whether the request that raised *e* may have been carried out: its connection was
    lost or timed out once open, or the API answered with a server error (5xx), which
    isn't a refusal."""
    if isinstance(e, BrokerAPIError):
        return e.status_code >= 500
    return is_retryable_network(e) and not isinstance(e, _NEVER_SENT)


def retry_after_seconds(headers: Mapping[str, str | None]) -> float | None:
    """The wait a Retry-After header asks for, as numeric seconds or an HTTP-date.

    Uncapped; 0 when the time has passed; None when absent or malformed.
    """
    raw = headers.get("retry-after")
    if not isinstance(raw, str) or not raw:
        return None
    raw = raw.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = parsedate_to_datetime(raw)
        except TypeError, ValueError:
            return None
        if when.tzinfo is None:
            # HTTP-dates are GMT; a naive parse would be read as local time.
            when = when.replace(tzinfo=UTC)
        seconds = when.timestamp() - time.time()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def retry_after_hint(e: Exception) -> float | None:
    """The positive Retry-After wait an httpx or curl_cffi HTTP error carries, capped."""
    headers: Mapping[str, str | None]
    if isinstance(e, httpx.HTTPStatusError):
        headers = e.response.headers
    elif (response := _curl_status_response(e)) is not None:
        headers = response.headers
    else:
        return None
    seconds = retry_after_seconds(headers)
    return min(seconds, MAX_RETRY_AFTER_SECONDS) if seconds else None


async def retry_async[T](
    fn: Callable[..., Awaitable[T]],
    *args: Any,
    is_retryable: Callable[[Exception], bool] = is_retryable_network,
    event_name: str = "retry",
    max_attempts: int = MAX_ATTEMPTS,
    backoff_base: float = RETRY_BACKOFF_BASE,
    backoff_max: float = RETRY_BACKOFF_MAX,
    **kwargs: Any,
) -> T:
    """Retry an async function with exponential backoff on transient errors.

    ``max_attempts`` is the total number of calls, including the first.
    """
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            if not is_retryable(e):
                raise
            last_err = e
            if attempt < max_attempts - 1:
                hinted = retry_after_hint(e)
                if hinted is not None:
                    # Jitter past the hint so callers sharing one rate-limit
                    # window don't all retry on the same tick.
                    sleep = hinted + random.uniform(0, min(hinted * 0.25, 5.0))
                else:
                    # attempt is 0-based here, backoff() is 1-based.
                    sleep = backoff(attempt + 1, base_seconds=backoff_base, max_seconds=backoff_max)
                logger.warning(
                    event_name,
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    error=error_text(e),
                    backoff_seconds=sleep,
                )
                await asyncio.sleep(sleep)
    if last_err is not None:
        raise last_err
    raise RuntimeError("Retry loop exited without success or error")
