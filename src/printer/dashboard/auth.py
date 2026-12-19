"""Dashboard authentication — single-user password + signed session cookie."""

import asyncio
import hashlib
import hmac
import ipaddress
import os
import secrets
import time
from typing import Any

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger()

_COOKIE_NAME = "printer_session"
_LOGIN_PATH = "/login"
_PUBLIC_EXACT = frozenset({"/login", "/healthz", "/favicon.ico", "/manifest.webmanifest"})
_PUBLIC_PREFIXES = ("/static", "/mcp")
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "DELETE", "PATCH"})

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
"""The bind addresses the dashboard may serve without a password."""


def _is_public(path: str) -> bool:
    """Paths a password leaves open; ``/mcp`` authenticates its own callers."""
    return path in _PUBLIC_EXACT or path.startswith(_PUBLIC_PREFIXES)


# PBKDF2 parameters (OWASP 2024 recommendation for SHA-256)
_PBKDF2_ITERATIONS = 600_000
_SALT_BYTES = 16
_HASH_ALGO = "sha256"


# ── Password hashing ────────────────────────────────────────────────────────


def hash_password(password: str) -> str:
    """Hash a password with PBKDF2-SHA256, returning a portable string.

    Format: ``pbkdf2:sha256:<iterations>:<hex-salt>:<hex-hash>``
    """
    salt = os.urandom(_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        _HASH_ALGO,
        password.encode(),
        salt,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2:{_HASH_ALGO}:{_PBKDF2_ITERATIONS}:{salt.hex()}:{dk.hex()}"


def resolve_password_hash(password: str) -> str:
    """The PBKDF2 hash a configured password checks against: a ``pbkdf2:`` value as
    is, plaintext hashed with a fresh salt, and ``""`` when none is set."""
    if not password or password.startswith("pbkdf2:"):
        return password
    return hash_password(password)


def verify_password(password: str, hash_string: str) -> bool:
    """Verify a password against a PBKDF2 hash string (constant-time)."""
    try:
        parts = hash_string.split(":")
        if len(parts) != 5 or parts[0] != "pbkdf2":
            return False
        algo, iterations_s, salt_hex, hash_hex = parts[1], parts[2], parts[3], parts[4]
        salt = bytes.fromhex(salt_hex)
        iterations = int(iterations_s)
    except ValueError, IndexError:
        return False

    dk = hashlib.pbkdf2_hmac(algo, password.encode(), salt, iterations)
    return hmac.compare_digest(dk.hex(), hash_hex)


# ── Login rate limiting ──────────────────────────────────────────────────────


_RATE_LIMIT_THRESHOLD = 5
_MAX_DELAY = 60.0


class TooManyAttemptsError(Exception):
    def __init__(self, wait: float) -> None:
        super().__init__(f"Too many attempts — try again in {wait:.0f}s")
        self.wait = wait


def client_address(request: Request) -> str:
    """The key password attempts are limited by. Every loopback address is one key:
    any process in the container can pick its own loopback source address."""
    if request.client is None:
        return "unknown"
    host = request.client.host
    return "loopback" if ipaddress.ip_address(host).is_loopback else host


class LoginRateLimiter:
    """In-memory rate limiter for login attempts (exponential backoff)."""

    def __init__(self) -> None:
        self._attempts: dict[str, tuple[int, float]] = {}

    def check(self, ip: str) -> float:
        """Return seconds to wait before next attempt, or 0 if allowed."""
        # Purge stale entries (no activity for 2x max delay)
        now = time.monotonic()
        cutoff = now - _MAX_DELAY * 2
        self._attempts = {k: v for k, v in self._attempts.items() if v[1] > cutoff}

        entry = self._attempts.get(ip)
        if entry is None:
            return 0
        failures, last_failure = entry
        if failures < _RATE_LIMIT_THRESHOLD:
            return 0
        delay: float = min(2 ** (failures - _RATE_LIMIT_THRESHOLD), _MAX_DELAY)
        remaining = delay - (now - last_failure)
        return remaining if remaining > 0 else 0.0

    def record_failure(self, ip: str) -> None:
        entry = self._attempts.get(ip)
        count = (entry[0] if entry else 0) + 1
        self._attempts[ip] = (count, time.monotonic())

    def reset(self, ip: str) -> None:
        self._attempts.pop(ip, None)

    async def verify(self, ip: str, password: str, password_hash: str) -> bool:
        """Verify a password attempt from ``ip`` off the event loop; raise
        ``TooManyAttemptsError`` while ``ip`` is throttled.

        The attempt counts as a failure before the hash runs, so concurrent
        guesses each count; a match clears it.
        """
        if (wait := self.check(ip)) > 0:
            raise TooManyAttemptsError(wait)
        self.record_failure(ip)
        if not await asyncio.to_thread(verify_password, password, password_hash):
            return False
        self.reset(ip)
        return True


# ── Session cookies ──────────────────────────────────────────────────────────


def _sign_token(token: str, secret: str) -> str:
    """Create HMAC-SHA256 signature for a session token."""
    sig = hmac.new(secret.encode(), token.encode(), hashlib.sha256).hexdigest()
    return f"{token}:{sig}"


def _verify_cookie(cookie_value: str, secret: str) -> bool:
    """Verify an HMAC-signed session cookie."""
    if ":" not in cookie_value:
        return False
    token, sig = cookie_value.rsplit(":", 1)
    expected = hmac.new(secret.encode(), token.encode(), hashlib.sha256).hexdigest()
    # As bytes: compare_digest raises on a str with non-ASCII characters.
    return hmac.compare_digest(sig.encode(), expected.encode())


def is_secure_request(request: Request) -> bool:
    """Check if the request arrived over HTTPS (direct or via reverse proxy)."""
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"


def _set_session_cookie(response: Response, value: str, *, secure: bool) -> None:
    response.set_cookie(
        _COOKIE_NAME,
        value,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=60 * 60 * 24 * 30,  # 30 days
    )


def create_session_cookie(response: Response, secret: str, *, secure: bool = False) -> None:
    """Set a signed session cookie on the response."""
    token = secrets.token_urlsafe(32)
    _set_session_cookie(response, _sign_token(token, secret), secure=secure)


def clear_session_cookie(response: Response) -> None:
    """Delete the session cookie."""
    response.delete_cookie(_COOKIE_NAME)


# ── Middleware ────────────────────────────────────────────────────────────────


class AuthMiddleware(BaseHTTPMiddleware):
    """Redirect unauthenticated requests to /login.

    HTMX-aware: for ``HX-Request`` requests, returns a 200 with
    ``HX-Redirect`` header instead of a 302 (which HTMX would inject
    into the target element as raw HTML).
    """

    def __init__(
        self, app: Any, password_hash: str, api_token: str, limiter: LoginRateLimiter
    ) -> None:
        super().__init__(app)
        self._password_hash = password_hash
        # What `printer ctl` and scripts send: the API token, or with none the hash.
        self._api_token = api_token or password_hash
        self._limiter = limiter
        # From the credentials: sessions survive restarts and end when either changes.
        key = f"{api_token}:{password_hash}" if api_token else password_hash
        self._secret = hashlib.sha256(f"printer-session:{key}".encode()).hexdigest()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path

        if _is_public(path):
            request.state.auth_secret = self._secret
            request.state.auth_password_hash = self._password_hash
            return await call_next(request)

        # Bearer-authed requests bypass CSRF — browsers cannot attach
        # Authorization headers cross-origin without explicit CORS approval.
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            # Accept either the API token (an O(1) check, never throttled) or the
            # plaintext password, which shares /login's limiter.
            if not hmac.compare_digest(token.encode(), self._api_token.encode()):
                try:
                    valid = await self._limiter.verify(
                        client_address(request), token, self._password_hash
                    )
                except TooManyAttemptsError as e:
                    return JSONResponse({"error": str(e)}, status_code=429)
                if not valid:
                    return JSONResponse({"error": "Invalid bearer token"}, status_code=401)
            request.state.auth_secret = self._secret
            request.state.auth_password_hash = self._password_hash
            return await call_next(request)

        cookie = request.cookies.get(_COOKIE_NAME)
        if cookie and _verify_cookie(cookie, self._secret):
            # CSRF: state-changing requests must come via HTMX (XHR with custom
            # header).  Cross-origin XHR cannot set custom headers without CORS
            # approval, which this server does not grant.
            if (
                request.method in _STATE_CHANGING_METHODS
                and request.headers.get("HX-Request") != "true"
            ):
                return Response("CSRF check failed", status_code=403)
            request.state.auth_secret = self._secret
            request.state.auth_password_hash = self._password_hash
            response = await call_next(request)
            # Sliding 30-day expiry (the server never expires a cookie), on page
            # loads only: a poll or fetch landing after logout would re-set the
            # cookie it cleared.
            if request.headers.get("sec-fetch-dest") == "document":
                _set_session_cookie(response, cookie, secure=is_secure_request(request))
            return response

        # API routes get JSON 401 (CLI expects JSON, not redirects)
        if path.startswith("/api/"):
            return JSONResponse({"error": "Authentication required"}, status_code=401)

        if request.headers.get("HX-Request") == "true":
            resp = Response(status_code=200)
            resp.headers["HX-Redirect"] = _LOGIN_PATH
            return resp

        return RedirectResponse(_LOGIN_PATH, status_code=302)


# As they appear in a Host header: an IPv6 address goes in brackets.
_LOOPBACK_NAMES = tuple(f"[{h}]" if ":" in h else h for h in LOOPBACK_HOSTS)
_HOST_ERROR = (
    "Invalid Host header: without a password, the dashboard answers only at "
    f"{', '.join(_LOOPBACK_NAMES)}."
)
_CROSS_ORIGIN_ERROR = (
    "Cross-site request refused: without a password, the dashboard accepts changes "
    "only from its own pages."
)


def _is_loopback_host(host: str) -> bool:
    """Whether a Host header names this machine's loopback, on any port."""
    host = host.lower()
    return host in _LOOPBACK_NAMES or host.rpartition(":")[0] in _LOOPBACK_NAMES


def _is_cross_origin(headers: Headers, own_origin: str) -> bool:
    """Whether a browser sent the request from a page on another origin.

    ``Sec-Fetch-Site`` decides when present, else ``Origin`` must be
    ``own_origin``. A request with neither comes from a client that isn't a browser.
    """
    if site := headers.get("sec-fetch-site"):
        return site not in ("same-origin", "none")
    origin = headers.get("origin")
    return origin is not None and origin != own_origin


async def _refuse(
    scope: Scope, receive: Receive, send: Send, headers: Headers, status: int, text: str
) -> None:
    logger.warning(
        "dashboard_request_refused",
        status=status,
        method=scope["method"],
        path=scope["path"],
        host=headers.get("host"),
        origin=headers.get("origin"),
        sec_fetch_site=headers.get("sec-fetch-site"),
    )
    await PlainTextResponse(text, status_code=status)(scope, receive, send)


#: The header that forbids framing a dashboard page.
UNFRAMEABLE = ("Content-Security-Policy", "frame-ancestors 'none'")


class Unframeable:
    """Forbids framing every response on the paths a password guards, which stops
    another page from tricking clicks."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or _is_public(scope["path"]):
            await self._app(scope, receive, send)
            return

        async def send_unframeable(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append(*UNFRAMEABLE)
            await send(message)

        await self._app(scope, receive, send_unframeable)


class LoopbackGuard:
    """What guards the paths a password would when none is set.

    Answers only requests whose Host is a loopback name, which stops DNS
    rebinding; any port passes, so a forwarded one works. Refuses state-changing
    requests a browser sends from another origin, which stops cross-site forgery.
    Clients that send no browser headers (``printer ctl``, curl) pass.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or _is_public(scope["path"]):
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        if not _is_loopback_host(host):
            await _refuse(scope, receive, send, headers, 400, _HOST_ERROR)
        elif scope["method"] in _STATE_CHANGING_METHODS and _is_cross_origin(
            headers, f"{scope['scheme']}://{host}"
        ):
            await _refuse(scope, receive, send, headers, 403, _CROSS_ORIGIN_ERROR)
        else:
            await self._app(scope, receive, send)
