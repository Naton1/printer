"""Tests for dashboard authentication."""

import asyncio
import logging
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from html import unescape
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog.testing
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from printer.config import Settings
from printer.core.manager import StrategyManager
from printer.dashboard.auth import (
    AuthMiddleware,
    LoginRateLimiter,
    LoopbackGuard,
    Unframeable,
    hash_password,
    resolve_password_hash,
    verify_password,
)
from printer.dashboard.deps import (
    dashboard_state,
    get_manager,
    get_services,
    get_store,
)
from printer.dashboard.web import _DashboardGZip, create_app
from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
from printer.mcp.serve import serving
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    DASHBOARD_URL,
    fake_services,
    loopback_socket,
    mock_session_brokers,
    seed_cycle,
    seed_session,
)

_TEST_PASSWORD = "test-password"
_TEST_HASH = hash_password(_TEST_PASSWORD)


def _make_authed_app(store: TrackingStore | None = None) -> FastAPI:
    """Create a dashboard app with auth enabled."""
    return _make_app(_TEST_HASH, store)


def _make_open_app(store: TrackingStore | None = None) -> FastAPI:
    """Create a dashboard app with no password configured (auth disabled)."""
    return _make_app("", store)


def _make_app(password: str, store: TrackingStore | None, *, api_token: str = "") -> FastAPI:
    """When *store* is provided, uses a real (in-memory) store so that
    downstream async calls in the session-page route chain don't TypeError
    on MagicMock.  Callers that only exercise auth middleware can pass
    ``None`` and override ``get_store`` themselves.
    """
    mgr = MagicMock(
        spec=StrategyManager,
        credentials={},
        openai_auth=FakeOpenAIAuth(),
        claude_code=ClaudeCodeLogin(),
        refused_keys={},
    )
    settings = Settings(printer_password=password, printer_api_token=api_token)
    app = create_app(manager=mgr, settings=settings)
    if store is None:
        store = MagicMock()
        store.ping = AsyncMock(return_value=True)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_services] = lambda: fake_services(
        store, brokers=mock_session_brokers()
    )
    app.dependency_overrides[get_manager] = lambda: mgr
    return app


def _raw_client(app: FastAPI, client: tuple[str, int] = ("127.0.0.1", 123)) -> AsyncClient:
    """Unauthenticated httpx client (no login), connecting from ``client``."""
    return AsyncClient(transport=ASGITransport(app=app, client=client), base_url=DASHBOARD_URL)


class TestPasswordHashing:
    def test_hash_and_verify(self) -> None:
        h = hash_password("my-secret")
        assert verify_password("my-secret", h) is True

    def test_wrong_password(self) -> None:
        h = hash_password("correct")
        assert verify_password("wrong", h) is False

    def test_different_hashes_for_same_password(self) -> None:
        """Each call uses a different random salt."""
        h1 = hash_password("same")
        h2 = hash_password("same")
        assert h1 != h2
        assert verify_password("same", h1) is True
        assert verify_password("same", h2) is True

    def test_hash_format(self) -> None:
        h = hash_password("test")
        parts = h.split(":")
        assert len(parts) == 5
        assert parts[0] == "pbkdf2"
        assert parts[1] == "sha256"
        assert parts[2].isdigit()

    def test_invalid_hash_returns_false(self) -> None:
        assert verify_password("x", "garbage") is False
        assert verify_password("x", "") is False
        assert verify_password("x", "a:b:c") is False

    def test_resolve_hashes_plaintext_and_passes_a_hash_through(self) -> None:
        assert resolve_password_hash("") == ""
        assert resolve_password_hash(_TEST_HASH) == _TEST_HASH
        assert verify_password("plain", resolve_password_hash("plain")) is True


class TestGzipCompression:
    """Gzip must sit inside auth — BaseHTTPMiddleware re-streams whatever it
    wraps, and GZip always compresses streamed bodies, so an outer gzip would
    ignore minimum_size and compress every tiny response."""

    async def test_small_response_not_compressed(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/healthz", headers={"Accept-Encoding": "gzip"})
            assert resp.status_code == 200
            assert "content-encoding" not in resp.headers

    async def test_large_response_compressed(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/login", headers={"Accept-Encoding": "gzip"})
            assert resp.status_code == 200
            assert resp.headers.get("content-encoding") == "gzip"


_DRIFT_LINE = (
    "2026-01-02T03:04:05.000001Z [warning  ] position_drift                 "
    "component=reconciliation symbol={symbol}\n"
)


@asynccontextmanager
async def _served(
    app: FastAPI, password: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """A client of *app* served on a loopback port without its lifespan, logged in
    when it has a password. Uvicorn's log reaches caplog, and leaving the block
    waits for every request to end."""
    sock, port = loopback_socket()
    async with serving(app, sock, lifespan="off"):
        monkeypatch.setattr(logging.getLogger("uvicorn"), "propagate", True)
        async with AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            if password:
                await client.post("/login", data={"password": _TEST_PASSWORD})
            yield client


async def _leave_early(client: AsyncClient, path: str) -> Response | None:
    """Open the event stream at *path* and close it before its first event: once its
    headers arrive, or after a few seconds without them."""
    try:
        async with asyncio.timeout(5), client.stream("GET", path) as stream:
            return stream
    except TimeoutError:
        return None


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


class TestLeavingALiveStream:
    """A reader who closes a tab mid-stream is no server error, with a password or
    without; a stream that fails still is."""

    @pytest.mark.parametrize("password", [_TEST_HASH, ""], ids=["password", "no-password"])
    async def test_leaving_before_the_first_event_logs_no_error(
        self,
        password: str,
        tracking_store: TrackingStore,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The Logs page the drift notice links to streams only drift logged after it
        loaded, and a cycle that hasn't written yet streams nothing."""
        log = tmp_path / "printer.log"
        log.write_text(_DRIFT_LINE.format(symbol="AAPL"))
        cycle_id = await seed_cycle(tracking_store, await seed_session(tracking_store), output="")
        app = _make_app(password, tracking_store)
        dashboard_state(app).log_path = log
        async with _served(app, password, monkeypatch) as client:
            page = await client.get("/logs?event=position_drift")
            connect = re.search(r'sse-connect="([^"]+)"', page.text)
            assert connect is not None
            live = unescape(connect[1])
            left = [await _leave_early(client, p) for p in (live, f"/sse/cycles/{cycle_id}/output")]

            with log.open("a") as f:
                f.write(_DRIFT_LINE.format(symbol="MSFT"))
            received = ""
            async with asyncio.timeout(10), client.stream("GET", live) as stream:
                async for chunk in stream.aiter_text():
                    received += chunk
                    if "\n\n" in received:
                        break

        assert _errors(caplog) == []
        assert page.status_code == 200
        assert "AAPL" in page.text
        for response in left:
            assert response is not None
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
        assert received.startswith("event: log\n")
        assert "MSFT" in received
        assert "AAPL" not in received

    async def test_a_stream_that_fails_is_still_an_error(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def unreadable(*_: object) -> NoReturn:
            raise OSError("log unreadable")

        monkeypatch.setattr("printer.dashboard.log_reader.read_new_lines", unreadable)
        app = _make_authed_app()
        dashboard_state(app).log_path = tmp_path / "printer.log"
        async with (
            _served(app, _TEST_HASH, monkeypatch) as client,
            client.stream("GET", "/sse/logs") as stream,
        ):
            await stream.aread()

        assert _errors(caplog) == ["Exception in ASGI application\n"]
        assert [str(r.exc_info[1]) for r in caplog.records if r.exc_info] == ["log unreadable"]


class TestAuthMiddleware:
    async def test_unauthenticated_redirects_to_login(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/", follow_redirects=False)
            assert resp.status_code == 302
            assert resp.headers["location"] == "/login"

    async def test_login_page_accessible(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/login")
            assert resp.status_code == 200
            assert "password" in resp.text.lower()

    async def test_login_correct_password(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.post(
                "/login",
                data={"password": _TEST_PASSWORD},
                follow_redirects=False,
            )
            assert resp.status_code == 302
            assert resp.headers["location"] == "/"
            assert "printer_session" in resp.cookies

    async def test_login_form_lets_password_managers_save(self) -> None:
        """Keychain offers and saves the password only for a current-password field
        with an account (username) to file it under."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            page = (await client.get("/login")).text
            assert 'autocomplete="current-password"' in page
            assert 'autocomplete="username"' in page
            assert "one-time-code" not in page
            assert 'autocomplete="off"' not in page

    async def test_manifest_is_public_with_cache_busted_icons(self) -> None:
        """Browsers fetch the manifest without cookies; its icons resolve to real
        static files through the ?v= buster the immutable cache relies on."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/manifest.webmanifest", follow_redirects=False)
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/manifest+json")
            manifest = resp.json()
            assert manifest["display"] == "standalone"
            assert manifest["start_url"] == "/"
            for icon in manifest["icons"]:
                assert "?v=" in icon["src"]
                assert (await client.get(icon["src"])).status_code == 200

            page = (await client.get("/login")).text
            assert '<link rel="manifest" href="/manifest.webmanifest">' in page
            assert '<meta name="theme-color" content="#0a0e14">' in page

    async def test_page_loads_slide_the_cookie_expiry(self, tracking_store: TrackingStore) -> None:
        """A page load re-issues the same cookie for a fresh 30 days, so a device in
        use stays signed in. Background reads never do: one still in flight at
        logout would otherwise land after it and sign the browser back in."""
        app = _make_authed_app(store=tracking_store)
        async with _raw_client(app) as client:
            login = await client.post("/login", data={"password": _TEST_PASSWORD})
            cookie = login.cookies["printer_session"]

            page = await client.get("/", headers={"Sec-Fetch-Dest": "document"})
            assert page.status_code == 200
            assert f"printer_session={cookie}" in page.headers["set-cookie"]
            assert "Max-Age=2592000" in page.headers["set-cookie"]

            await client.post("/logout", headers={"HX-Request": "true"})
            poll = await client.get(
                "/partials/summary-bar",
                headers={"Cookie": f"printer_session={cookie}", "Sec-Fetch-Dest": "empty"},
            )
            assert poll.status_code == 200
            assert "set-cookie" not in poll.headers
            assert (await client.get("/", follow_redirects=False)).status_code == 302

    async def test_login_wrong_password(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.post("/login", data={"password": "wrong"})
            assert resp.status_code == 401
            assert "Invalid password" in resp.text

    async def test_valid_cookie_passes_through(self, tracking_store: TrackingStore) -> None:
        app = _make_authed_app(store=tracking_store)
        async with _raw_client(app) as client:
            # Login first
            await client.post("/login", data={"password": _TEST_PASSWORD})
            # Now access a protected route
            resp = await client.get("/", follow_redirects=False)
            # Should get 200 (or at least not 302 to /login)
            assert resp.status_code != 302
            assert 'hx-post="/logout"' in resp.text

    async def test_htmx_gets_hx_redirect(self) -> None:
        """HTMX requests should get HX-Redirect header, not 302."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get(
                "/",
                headers={"HX-Request": "true"},
                follow_redirects=False,
            )
            assert resp.status_code == 200
            assert resp.headers.get("HX-Redirect") == "/login"

    async def test_static_accessible_without_auth(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/static/css/dashboard.css", follow_redirects=False)
            # Static files should be accessible (not redirected)
            assert resp.status_code != 302

    async def test_favicon_accessible_without_auth(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/favicon.ico", follow_redirects=False)
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "image/png"

    async def test_healthz_accessible_without_auth(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/healthz")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    async def test_healthz_returns_503_when_db_down(self) -> None:
        app = _make_authed_app()
        bad_store = MagicMock()
        bad_store.ping = AsyncMock(side_effect=Exception("db down"))
        app.dependency_overrides[get_store] = lambda: bad_store
        async with _raw_client(app) as client:
            resp = await client.get("/healthz")
            assert resp.status_code == 503
            assert resp.json()["status"] == "unhealthy"

    async def test_logout_clears_cookie(self) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            # Login
            await client.post("/login", data={"password": _TEST_PASSWORD})
            # Logout (sent via HTMX in the UI)
            resp = await client.post(
                "/logout", headers={"HX-Request": "true"}, follow_redirects=False
            )
            assert resp.status_code == 200
            assert resp.headers["HX-Redirect"] == "/login"
            # After logout, accessing / should redirect to login
            resp = await client.get("/", follow_redirects=False)
            assert resp.status_code == 302


class TestLoginRateLimiter:
    def test_allows_initial_attempts(self) -> None:
        limiter = LoginRateLimiter()
        assert limiter.check("127.0.0.1") == 0

    def test_allows_up_to_threshold(self) -> None:
        limiter = LoginRateLimiter()
        for _ in range(4):
            limiter.record_failure("127.0.0.1")
        assert limiter.check("127.0.0.1") == 0

    def test_rate_limits_after_threshold(self) -> None:
        limiter = LoginRateLimiter()
        for _ in range(5):
            limiter.record_failure("127.0.0.1")
        assert limiter.check("127.0.0.1") > 0

    def test_reset_clears_failures(self) -> None:
        limiter = LoginRateLimiter()
        for _ in range(10):
            limiter.record_failure("127.0.0.1")
        limiter.reset("127.0.0.1")
        assert limiter.check("127.0.0.1") == 0

    def test_independent_per_ip(self) -> None:
        limiter = LoginRateLimiter()
        for _ in range(10):
            limiter.record_failure("1.1.1.1")
        assert limiter.check("1.1.1.1") > 0
        assert limiter.check("2.2.2.2") == 0


class TestCSRFProtection:
    async def test_post_without_htmx_header_rejected(self) -> None:
        """Authenticated POST without HX-Request header should be rejected."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            await client.post("/login", data={"password": _TEST_PASSWORD})
            resp = await client.post("/logout", follow_redirects=False)
            assert resp.status_code == 403

    async def test_post_with_htmx_header_allowed(self) -> None:
        """Authenticated POST with HX-Request header should succeed."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            await client.post("/login", data={"password": _TEST_PASSWORD})
            resp = await client.post(
                "/logout", headers={"HX-Request": "true"}, follow_redirects=False
            )
            assert resp.status_code == 200


class TestBearerSessionExchange:
    async def test_bearer_to_session_exchange(self, tracking_store: TrackingStore) -> None:
        """POST /api/auth/session with Bearer token sets a session cookie."""
        app = _make_authed_app(store=tracking_store)
        async with _raw_client(app) as client:
            resp = await client.post(
                "/api/auth/session",
                headers={"Authorization": f"Bearer {_TEST_HASH}"},
            )
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}
            assert "printer_session" in resp.cookies

            # Cookie should grant access without Bearer header
            resp2 = await client.get("/", follow_redirects=False)
            assert resp2.status_code != 302

    async def test_bearer_session_rejects_invalid_token(self) -> None:
        """POST /api/auth/session with bad Bearer token returns 401."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.post(
                "/api/auth/session",
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert resp.status_code == 401

    @pytest.mark.parametrize(
        "headers",
        [
            {"Authorization": b"Bearer caf\xe9"},
            {"Cookie": b"printer_session=token:sig\xe9"},
        ],
        ids=["bearer", "cookie"],
    )
    async def test_a_non_ascii_credential_is_refused_like_any_other(
        self, headers: dict[str, bytes]
    ) -> None:
        app = _make_authed_app()
        async with _raw_client(app) as client:
            resp = await client.get("/api/sessions", headers=headers, follow_redirects=False)
            assert resp.status_code == 401

    async def test_cookie_to_session_exchange(self) -> None:
        """POST /api/auth/session authed by cookie mints a fresh cookie (no 500)."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            await client.post("/login", data={"password": _TEST_PASSWORD})
            resp = await client.post(
                "/api/auth/session",
                headers={"HX-Request": "true"},  # cookie-authed POSTs need the CSRF header
            )
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}
            assert "printer_session" in resp.headers.get("set-cookie", "")


class TestPasswordGuessThrottle:
    """Agents share the dashboard's loopback, so a plaintext-password guess on any
    path — Bearer or /login — must be rate limited, and counted before it is hashed."""

    @staticmethod
    def _fake_verify(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
        """Swap the PBKDF2 check for an instant one; record whether each ran on the loop."""
        on_loop: list[bool] = []

        def verify(password: str, _hash: str) -> bool:
            on_loop.append(threading.current_thread() is threading.main_thread())
            return password == _TEST_PASSWORD

        monkeypatch.setattr("printer.dashboard.auth.verify_password", verify)
        return on_loop

    async def test_plaintext_bearer_guesses_are_throttled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_verify(monkeypatch)
        app = _make_authed_app()
        async with _raw_client(app) as client:
            for _ in range(5):
                await client.get("/api/sessions", headers={"Authorization": "Bearer guess"})
            # /login shares the key, and `printer ctl`'s hash Bearer is never throttled.
            assert (await client.post("/login", data={"password": "x"})).status_code == 429
            hashed = {"Authorization": f"Bearer {_TEST_HASH}"}
            assert (await client.post("/api/auth/session", headers=hashed)).status_code == 200

    async def test_fresh_loopback_sources_share_one_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The operator, arriving from the bridge gateway, keeps its own key."""
        self._fake_verify(monkeypatch)
        app = _make_authed_app()

        async def guess(source: str) -> int:
            async with _raw_client(app, client=(source, 40000)) as client:
                headers = {"Authorization": "Bearer guess"}
                return (await client.get("/api/sessions", headers=headers)).status_code

        statuses = [await guess(f"127.0.{i}.2") for i in range(6)]
        assert statuses == [401] * 5 + [429]
        assert await guess("172.17.0.1") == 401

    @pytest.mark.parametrize(
        ("method", "url", "kwargs"),
        [
            ("GET", "/api/sessions", {"headers": {"Authorization": "Bearer x"}}),
            ("POST", "/login", {"data": {"password": "x"}}),
        ],
    )
    async def test_concurrent_guesses_get_only_the_free_tries_off_the_loop(
        self, method: str, url: str, kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        on_loop = self._fake_verify(monkeypatch)
        app = _make_authed_app()
        async with _raw_client(app) as client:
            responses = await asyncio.gather(
                *(client.request(method, url, **kwargs) for _ in range(40))
            )
        statuses = [r.status_code for r in responses]
        assert len(on_loop) == 5
        assert not any(on_loop)
        assert sorted(statuses) == [401] * 5 + [429] * 35


class TestApiToken:
    """``PRINTER_API_TOKEN`` takes the hash's place as the CLI's bearer. Unset, nothing
    changes, which is what makes deploying it safe for a CLI that sends the hash."""

    _TOKEN = "test-api-token-of-at-least-32-chars"

    def _token_app(self, store: TrackingStore | None = None) -> FastAPI:
        return _make_app(_TEST_HASH, store, api_token=self._TOKEN)

    async def test_the_token_is_accepted_while_guesses_are_throttled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        TestPasswordGuessThrottle._fake_verify(monkeypatch)
        async with _raw_client(self._token_app()) as client:
            for _ in range(5):
                await client.get("/api/sessions", headers={"Authorization": "Bearer guess"})
            assert (await client.post("/login", data={"password": "x"})).status_code == 429
            token = {"Authorization": f"Bearer {self._TOKEN}"}
            assert (await client.post("/api/auth/session", headers=token)).status_code == 200

    async def test_a_prefix_of_the_token_is_refused(self) -> None:
        async with _raw_client(self._token_app()) as client:
            prefix = {"Authorization": f"Bearer {self._TOKEN[:-1]}"}
            assert (await client.get("/api/sessions", headers=prefix)).status_code == 401

    async def test_the_hash_is_a_wrong_password_once_a_token_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        TestPasswordGuessThrottle._fake_verify(monkeypatch)
        async with _raw_client(self._token_app()) as client:
            hashed = {"Authorization": f"Bearer {_TEST_HASH}"}
            statuses = [
                (await client.post("/api/auth/session", headers=hashed)).status_code
                for _ in range(6)
            ]
            assert statuses == [401] * 5 + [429]

    async def test_the_plaintext_password_still_works_as_a_bearer(self) -> None:
        async with _raw_client(self._token_app()) as client:
            plain = {"Authorization": f"Bearer {_TEST_PASSWORD}"}
            assert (await client.post("/api/auth/session", headers=plain)).status_code == 200

    async def test_adding_a_token_signs_browsers_out_and_a_new_login_works(
        self, tracking_store: TrackingStore
    ) -> None:
        async with _raw_client(_make_authed_app(store=tracking_store)) as client:
            await client.post("/login", data={"password": _TEST_PASSWORD})
            old_cookie = client.cookies["printer_session"]
        async with _raw_client(self._token_app(store=tracking_store)) as client:
            stale = await client.get(
                "/", headers={"Cookie": f"printer_session={old_cookie}"}, follow_redirects=False
            )
            assert stale.status_code == 302
            login = await client.post("/login", data={"password": _TEST_PASSWORD})
            assert login.status_code == 302
            assert (await client.get("/", follow_redirects=False)).status_code == 200

    async def test_the_token_reaches_no_log_line_error_body_or_page(
        self, tracking_store: TrackingStore
    ) -> None:
        bodies: list[str] = []
        with structlog.testing.capture_logs() as logs:
            async with _raw_client(self._token_app(store=tracking_store)) as client:
                for header in (self._TOKEN[:-1], _TEST_HASH, self._TOKEN):
                    auth = {"Authorization": f"Bearer {header}"}
                    bodies.append((await client.get("/api/sessions", headers=auth)).text)
                bodies.append((await client.post("/login", data={"password": "x"})).text)
                await client.post("/api/auth/session", headers=auth)
                bodies.append((await client.get("/")).text)
        assert all(self._TOKEN not in body for body in bodies)
        assert self._TOKEN not in repr(logs)


class TestCreateAppAuth:
    @pytest.mark.parametrize(
        ("password", "outer"), [(_TEST_HASH, AuthMiddleware), ("", LoopbackGuard)]
    )
    def test_password_picks_auth_or_guard(self, password: str, outer: type) -> None:
        settings = Settings(printer_password=password)
        web_app = create_app(manager=MagicMock(spec=StrategyManager), settings=settings)
        middleware_classes: list[type] = [m.cls for m in web_app.user_middleware]  # type: ignore[misc]
        assert middleware_classes == [outer, Unframeable, _DashboardGZip]

    @pytest.mark.parametrize(
        ("password", "headers"),
        [
            pytest.param(_TEST_HASH, {"Authorization": f"Bearer {_TEST_HASH}"}, id="password"),
            pytest.param("", {}, id="no-password"),
        ],
    )
    async def test_pages_forbid_framing(
        self, password: str, headers: dict[str, str], tracking_store: TrackingStore
    ) -> None:
        """A page that frames the dashboard could trick clicks into its own buttons."""
        app = _make_app(password, tracking_store)
        async with _raw_client(app) as client:
            resp = await client.get("/", headers={"Sec-Fetch-Dest": "document", **headers})
        assert resp.status_code == 200
        assert resp.headers["content-security-policy"] == "frame-ancestors 'none'"

    async def test_plaintext_password_is_hashed_once_at_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _make_app(_TEST_PASSWORD, None)

        def no_hashing(_password: str) -> str:
            raise AssertionError("hashed per request")

        monkeypatch.setattr("printer.dashboard.auth.hash_password", no_hashing)
        async with _raw_client(app) as client:
            assert (await client.get("/login")).status_code == 200
            login = await client.post(
                "/login", data={"password": _TEST_PASSWORD}, follow_redirects=False
            )
            assert login.status_code == 302
            session = await client.post("/api/auth/session", headers={"HX-Request": "true"})
            assert session.status_code == 200


_FOREIGN_ORIGIN = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}


class TestLoopbackGuard:
    """Without a password, only requests addressed to this server on loopback get
    through, and a browser can change state only from the dashboard's own pages."""

    @pytest.mark.parametrize(
        "headers",
        [
            pytest.param(_FOREIGN_ORIGIN, id="cross-site"),
            pytest.param(
                {"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"},
                id="other-local-port",
            ),
            pytest.param({"Origin": "null"}, id="opaque-origin"),
            pytest.param({"Origin": "http://127.0.0.1:3000"}, id="origin-other-port"),
            pytest.param(
                {"Host": "localhost:9090", "Origin": "http://localhost:3000"},
                id="forwarded-port-other-origin",
            ),
            # The browser's word wins over an Origin that happens to match.
            pytest.param(
                {"Origin": DASHBOARD_URL, "Sec-Fetch-Site": "cross-site"}, id="site-header-wins"
            ),
        ],
    )
    async def test_cross_origin_browser_post_refused(self, headers: dict[str, str]) -> None:
        app = _make_open_app()
        async with _raw_client(app) as client:
            resp = await client.post("/api/sessions/stop-all", headers=headers)
        assert resp.status_code == 403
        assert "Cross-site request refused" in resp.text
        dashboard_state(app).manager.signal_stop_all.assert_not_awaited()

    @pytest.mark.parametrize(
        "headers",
        [
            pytest.param(
                {"Origin": DASHBOARD_URL, "Sec-Fetch-Site": "same-origin", "HX-Request": "true"},
                id="dashboard-page",
            ),
            pytest.param({"Origin": DASHBOARD_URL}, id="origin-only"),
            pytest.param(
                {"Host": "localhost:9090", "Origin": "http://localhost:9090"},
                id="forwarded-port-own-origin",
            ),
            pytest.param({"Sec-Fetch-Site": "none"}, id="user-initiated"),
            pytest.param({}, id="cli-no-browser-headers"),
        ],
    )
    async def test_same_origin_and_cli_posts_pass(self, headers: dict[str, str]) -> None:
        app = _make_open_app()
        async with _raw_client(app) as client:
            resp = await client.post("/api/sessions/stop-all", headers=headers)
        assert resp.status_code == 200
        dashboard_state(app).manager.signal_stop_all.assert_awaited_once()

    async def test_cross_site_get_passes(self, tracking_store: TrackingStore) -> None:
        """A cross-site GET changes nothing, and the browser withholds the answer."""
        app = _make_open_app(tracking_store)
        async with _raw_client(app) as client:
            resp = await client.get("/api/ctl/sessions", headers=_FOREIGN_ORIGIN)
        assert resp.status_code == 200

    @pytest.mark.parametrize(
        "host", ["attacker.example:8080", "attacker.example", "localhost.attacker.example", ""]
    )
    async def test_foreign_host_refused(self, host: str) -> None:
        """A DNS-rebinding page reaches loopback under its own name."""
        app = _make_open_app()
        async with _raw_client(app) as client:
            read = await client.get("/api/ctl/sessions", headers={"Host": host})
            write = await client.post("/api/sessions/stop-all", headers={"Host": host})
        assert (read.status_code, write.status_code) == (400, 400)
        assert "Invalid Host header" in read.text
        dashboard_state(app).manager.signal_stop_all.assert_not_awaited()

    @pytest.mark.parametrize(
        "host",
        [
            "localhost:8080",
            "127.0.0.1:8080",
            "[::1]:8080",
            "localhost:9090",
            "[::1]",
            "localhost",
            "LOCALHOST:8080",
        ],
    )
    async def test_loopback_hosts_pass_on_any_port(
        self, host: str, tracking_store: TrackingStore
    ) -> None:
        """A forwarded port (``ssh -L 9090:localhost:8080``) reaches the dashboard."""
        app = _make_open_app(tracking_store)
        async with _raw_client(app) as client:
            resp = await client.get("/api/ctl/sessions", headers={"Host": host})
        assert resp.status_code == 200

    async def test_paths_a_password_leaves_open_stay_open(self) -> None:
        """``/mcp`` authenticates its own callers. Here it isn't mounted, so a 404
        shows the request got past the guard."""
        app = _make_open_app()
        async with _raw_client(app) as client:
            foreign = {"Host": "attacker.example"}
            assert (await client.get("/healthz", headers=foreign)).status_code == 200
            mcp = await client.post("/mcp/", headers=foreign | _FOREIGN_ORIGIN)
        assert mcp.status_code == 404

    async def test_password_path_has_no_guard(self) -> None:
        """With a password, a tunnel's or private network's Host name and a bearer from
        anywhere still work, and a cross-site POST without credentials gets 401."""
        app = _make_authed_app()
        async with _raw_client(app) as client:
            bearer = {"Authorization": f"Bearer {_TEST_HASH}", "Host": "printer.example.com"}
            authed = await client.post("/api/sessions/stop-all", headers=bearer | _FOREIGN_ORIGIN)
            anon = await client.post("/api/sessions/stop-all", headers=_FOREIGN_ORIGIN)
        assert authed.status_code == 200
        assert anon.status_code == 401


class TestNoPasswordMode:
    """Without a configured password the auth routes must not 500 on the
    missing request.state auth attrs — they short-circuit instead."""

    async def test_header_offers_no_logout(self, tracking_store: TrackingStore) -> None:
        """Without a password there is no session to end."""
        app = _make_open_app(tracking_store)
        async with _raw_client(app) as client:
            page = await client.get("/")
        assert page.status_code == 200
        assert 'hx-post="/logout"' not in page.text

    async def test_login_page_redirects_home(self) -> None:
        app = _make_open_app()
        async with _raw_client(app) as client:
            resp = await client.get("/login", follow_redirects=False)
            assert resp.status_code == 302
            assert resp.headers["location"] == "/"

    async def test_login_submit_redirects_home(self) -> None:
        app = _make_open_app()
        async with _raw_client(app) as client:
            resp = await client.post(
                "/login", data={"password": "anything"}, follow_redirects=False
            )
            assert resp.status_code == 302
            assert resp.headers["location"] == "/"

    async def test_api_session_ok_without_cookie(self) -> None:
        """The documented Playwright flow still succeeds — no cookie needed."""
        app = _make_open_app()
        async with _raw_client(app) as client:
            resp = await client.post("/api/auth/session")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}
            assert "set-cookie" not in resp.headers
