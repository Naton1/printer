"""The research clients' HTTP sessions: Printer's own User-Agent, and a session that
retries transient errors."""

from collections.abc import Callable
from unittest.mock import AsyncMock, Mock, patch

import pytest
from curl_cffi.const import CurlECode
from curl_cffi.requests import AsyncSession
from curl_cffi.requests import exceptions as ce

from printer.support.http import RetryingSession, http_session
from tests.helpers import curl_transport_error

_PROXY = "http://user:pass@proxy.example:1"


async def _get(session: AsyncSession) -> object:
    return await session.get("/x")


@pytest.mark.parametrize(
    "build",
    [
        lambda: http_session(timeout=5.0, base_url="https://x.example", proxy=_PROXY),
        lambda: RetryingSession(timeout=5.0, base_url="https://x.example", proxy=_PROXY)._session,
    ],
    ids=["http_session", "RetryingSession"],
)
async def test_sessions_name_themselves(build: Callable[[], AsyncSession]) -> None:
    session = build()
    try:
        assert session.headers["User-Agent"] == "printer/1.0"
        assert session.headers["Accept"] == "text/html,*/*;q=0.8"
        assert (session.base_url, session.timeout, session.proxies) == (
            "https://x.example",
            5.0,
            {"all": _PROXY},
        )
    finally:
        await session.close()


@patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_a_transient_error_is_retried(_sleep: AsyncMock) -> None:
    http = AsyncMock(spec=AsyncSession)
    http.get.side_effect = [curl_transport_error(CurlECode.HTTP2, "stream reset"), "OK"]
    assert await RetryingSession(timeout=5.0, session=http).request(_get) == "OK"


@pytest.mark.parametrize("status", [401, 403])
async def test_a_block_is_raised_after_one_try(status: int) -> None:
    http = AsyncMock(spec=AsyncSession)
    http.get.side_effect = ce.HTTPError("refused", response=Mock(status_code=status))
    with pytest.raises(ce.HTTPError):
        await RetryingSession(timeout=5.0, session=http).request(_get)
    assert http.get.await_count == 1


async def test_close_closes_the_session() -> None:
    http = AsyncMock(spec=AsyncSession)
    await RetryingSession(timeout=5.0, session=http).close()
    http.close.assert_awaited_once()
