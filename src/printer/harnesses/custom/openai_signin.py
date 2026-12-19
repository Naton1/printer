"""Sign in with ChatGPT: the browser flow that issues a sign-in record, for this machine
or another, plus importing a record and signing out.

Another machine (a VPS) never opens a browser: this machine runs the flow with that
host's ID and hands the record over as a file, which ``printer openai-auth import``
saves there. Requests go only to ``auth.openai.com``, and redirects are refused.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import http.server
import json
import secrets
import socket
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt

from printer.config import OPENAI_API_BASE_URL
from printer.harnesses.custom._http import json_or_none
from printer.harnesses.custom.openai_record import (
    AUTHORIZE_URL,
    DISCOVERY_URL,
    ISSUER,
    PLAN_SCOPE,
    SCOPES,
    TOKEN_URL,
    AuthFiles,
    HostIdentity,
    RecordError,
    SignInRecord,
    load_host,
    load_record,
    optional_float,
    record_lock,
    refusal_code,
    save_host_client_id,
    save_record,
)

APP_NAME = "Printer"
CALLBACK_PORT = 1455
CALLBACK_PATH = "/auth/callback"
_DYNAMIC_CLIENT = "dynamic_agent_client"
_TIMEOUT = httpx.Timeout(30.0)
CONSENT_PROMPT = (
    "Printer runs its agents in the background on a schedule, without you present. Every "
    "`custom_openai` run (agents, watchers, dreams, the web-page summarizer) uses your ChatGPT "
    "plan and counts toward its usage limits. Allow Printer to use your ChatGPT plan in the "
    "background?"
)
CONFIRMATION = (
    "You're using your ChatGPT plan. Eligible usage in this app uses your ChatGPT plan. "
    "Manage usage in your ChatGPT settings: https://chatgpt.com/settings/usage"
)


class SignInError(Exception):
    """The sign-in failed; the message never carries a credential."""


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=False)


def _on_issuer(url: object) -> str:
    """*url* if it is on the issuer's origin; anything else is refused."""
    parts = urllib.parse.urlsplit(str(url))
    if f"{parts.scheme}://{parts.netloc}" != ISSUER:
        raise SignInError(f"refusing an endpoint off {ISSUER}: {url}")
    return str(url)


@dataclass(frozen=True)
class Discovery:
    """The issuer's endpoints, each checked to be on its origin."""

    revocation_endpoint: str
    jwks_uri: str


async def discover(client: httpx.AsyncClient) -> Discovery:
    resp = await client.get(DISCOVERY_URL)
    if resp.status_code != 200:
        raise SignInError(f"OIDC discovery failed (HTTP {resp.status_code})")
    doc = resp.json()
    if doc.get("token_endpoint") != TOKEN_URL:
        raise SignInError(f"the issuer's token endpoint moved from {TOKEN_URL}")
    return Discovery(
        revocation_endpoint=_on_issuer(doc.get("revocation_endpoint")),
        jwks_uri=_on_issuer(doc.get("jwks_uri")),
    )


# ── Authorize and callback ──────────────────────────────────────────────────


@dataclass(frozen=True)
class AuthorizeRequest:
    url: str = field(repr=False)
    redirect_uri: str
    state: str = field(repr=False)
    nonce: str = field(repr=False)
    verifier: str = field(repr=False)
    # The saved registration's id; None on a first registration.
    client_id: str | None


def authorize_request(host: HostIdentity, port: int) -> AuthorizeRequest:
    """The authorize URL for *host* with a fresh state, nonce and S256 PKCE pair."""
    state, nonce, verifier = (_b64url(secrets.token_bytes(32)) for _ in range(3))
    redirect_uri = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
    params = {
        "client_id": host.client_id or _DYNAMIC_CLIENT,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPES,
        "resource": OPENAI_API_BASE_URL,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
        "ext_agent_host_id": host.ext_agent_host_id,
    }
    if host.client_id is None:
        params["agent_name_hint"] = APP_NAME
    return AuthorizeRequest(
        url=f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}",
        redirect_uri=redirect_uri,
        state=state,
        nonce=nonce,
        verifier=verifier,
        client_id=host.client_id,
    )


def callback_port(registered: bool) -> int:
    """1455, the port the first registration used; a later sign-in takes any free port
    when it's busy."""
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", CALLBACK_PORT))
        except OSError:
            if not registered:
                raise SignInError(
                    f"port {CALLBACK_PORT} is busy; a first sign-in needs it free"
                ) from None
        else:
            return CALLBACK_PORT
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port: int = free.getsockname()[1]
        return port


def wait_for_callback(port: int, state: str, timeout: float) -> dict[str, str]:
    """Serve 127.0.0.1:*port* until a callback carrying *state* arrives; a request with
    another state is answered 400 and ignored. Raises ``SignInError`` on timeout."""
    result: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 5  # an idle browser preconnect can't hold the loop

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
            if parsed.path != CALLBACK_PATH or query.get("state") != state:
                self._reply(400, "Printer: this isn't the sign-in it's waiting for.")
                return
            result.update(query)
            self._reply(200, "Printer: sign-in received. Return to the terminal.")

        def _reply(self, status: int, text: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # the request line carries the authorization code

    server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    server.timeout = 1.0
    deadline = time.monotonic() + timeout
    try:
        while not result and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()
    if not result:
        raise SignInError(f"no sign-in callback within {timeout:.0f}s")
    return result


def check_callback(query: dict[str, str], request: AuthorizeRequest) -> tuple[str, str]:
    """``(code, client_id)`` from a callback, after its checks: no error, the issuer
    when named (RFC 9207), and the registration it was asked for."""
    if error := query.get("error"):
        raise SignInError(f"authorization refused: {error}")
    if "iss" in query and query["iss"] != ISSUER:
        raise SignInError("the callback names another issuer")
    issued = query.get("client_id")
    if request.client_id is not None and issued not in (None, request.client_id):
        raise SignInError("the callback names another registration than the saved one")
    client_id = request.client_id or issued
    if not client_id or client_id == _DYNAMIC_CLIENT:
        raise SignInError("the callback issued no client_id")
    if not query.get("code"):
        raise SignInError("the callback carried no authorization code")
    return query["code"], client_id


# ── Exchange and verification ───────────────────────────────────────────────


async def exchange(
    client: httpx.AsyncClient, request: AuthorizeRequest, code: str, client_id: str
) -> dict[str, Any]:
    form = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "code_verifier": request.verifier,
        "redirect_uri": request.redirect_uri,
        "resource": OPENAI_API_BASE_URL,
    }
    resp = await client.post(TOKEN_URL, data=form, headers={"Accept": "application/json"})
    payload = json_or_none(resp.text)
    if resp.status_code != 200 or not isinstance(payload, dict):
        reason = refusal_code(payload) or "no code"
        raise SignInError(f"code exchange failed (HTTP {resp.status_code}, {reason})")
    return payload


def verify_id_token(
    id_token: str, jwks: dict[str, Any], *, client_id: str, nonce: str
) -> dict[str, Any]:
    """The ID token's claims once its RS256 signature, issuer, audience, expiry and
    nonce check out against the issuer's key set."""
    try:
        kid = jwt.get_unverified_header(id_token).get("kid")
        key = next((k for k in jwt.PyJWKSet.from_dict(jwks).keys if k.key_id == kid), None)
        if key is None:
            raise SignInError("the ID token's signing key isn't in the issuer's key set")
        claims: dict[str, Any] = jwt.decode(
            id_token,
            key=key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as e:
        raise SignInError(f"the ID token didn't verify ({type(e).__name__})") from None
    if claims.get("nonce") != nonce:
        raise SignInError("the ID token's nonce doesn't match this sign-in")
    return claims


def build_record(
    tokens: dict[str, Any],
    claims: dict[str, Any],
    *,
    client_id: str,
    host_id: str,
    consented_at: float,
    now: float,
) -> SignInRecord:
    """The record for a verified exchange; refused without the plan scope."""
    scopes = tuple(str(tokens.get("scope", "")).split())
    if PLAN_SCOPE not in scopes:
        raise SignInError(
            f"ChatGPT plan usage wasn't granted (no {PLAN_SCOPE}); this account or plan "
            "can't run Printer's agents"
        )
    for key in ("access_token", "refresh_token", "id_token"):
        if not tokens.get(key):
            raise SignInError(f"the token response has no {key}")
    return SignInRecord(
        issuer=ISSUER,
        subject=str(claims["sub"]),
        email=str(claims.get("email", "")),
        client_id=client_id,
        ext_agent_host_id=host_id,
        id_token=str(tokens["id_token"]),
        access_token=str(tokens["access_token"]),
        refresh_token=str(tokens["refresh_token"]),
        token_type=str(tokens.get("token_type", "Bearer")),
        scopes=scopes,
        expires_at=now + float(tokens.get("expires_in", 3600)),
        earliest_refresh_at=optional_float(tokens.get("earliest_refresh_at")),
        signed_in_at=now,
        refreshed_at=None,
        background_use_consented_at=consented_at,
    )


async def sign_in(
    host: HostIdentity,
    *,
    consented_at: float,
    save_client_id: Callable[[str], None],
    on_url: Callable[[str], None],
    open_browser: bool = True,
    timeout: float = 600.0,
) -> SignInRecord:
    """Run the browser flow for *host* and return its verified record. A newly issued
    client_id goes to *save_client_id* before the exchange, so a failed exchange
    can't cause a second registration."""
    async with _http() as client:
        discovery = await discover(client)
        port = callback_port(registered=host.client_id is not None)
        request = authorize_request(host, port)
        on_url(request.url)
        if open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(request.url, new=2)
        query = await asyncio.to_thread(wait_for_callback, port, request.state, timeout)
        code, client_id = check_callback(query, request)
        if host.client_id is None:
            save_client_id(client_id)
        tokens = await exchange(client, request, code, client_id)
        jwks = (await client.get(discovery.jwks_uri)).json()
        claims = verify_id_token(
            str(tokens.get("id_token", "")), jwks, client_id=client_id, nonce=request.nonce
        )
    return build_record(
        tokens,
        claims,
        client_id=client_id,
        host_id=host.ext_agent_host_id,
        consented_at=consented_at,
        now=time.time(),
    )


# ── This machine, another machine ───────────────────────────────────────────


def save_signed_in(files: AuthFiles, record: SignInRecord) -> None:
    """Save this machine's new record under the refresh lock."""
    with record_lock(files):
        save_record(files, record)


def stash_host(files: AuthFiles, host_id: str) -> HostIdentity:
    """Another machine's identity as last stashed here (no client_id before its first
    registration)."""
    try:
        data = json.loads(files.stash(host_id).read_bytes())
    except FileNotFoundError:
        return HostIdentity(ext_agent_host_id=host_id)
    return HostIdentity(ext_agent_host_id=host_id, client_id=data.get("client_id"))


def stash_client_id(files: AuthFiles, host_id: str, client_id: str) -> None:
    files.write(files.stash(host_id), {"ext_agent_host_id": host_id, "client_id": client_id})


def import_record(files: AuthFiles, raw: bytes) -> SignInRecord:
    """Save a record signed in for this host elsewhere. Refuses a foreign host, a
    missing scope or consent, and a record no newer than the current one."""
    try:
        record = SignInRecord.from_json(json.loads(raw))
    except ValueError:
        raise SignInError("the input isn't a sign-in record") from None
    except RecordError as e:
        raise SignInError(f"the record is unusable: {e}") from None
    host = load_host(files)
    if record.ext_agent_host_id != host.ext_agent_host_id:
        raise SignInError(
            f"the record is for host {record.ext_agent_host_id}, but this is "
            f"{host.ext_agent_host_id}: sign in again with this host's ID"
        )
    with record_lock(files):
        try:
            current = load_record(files)
        except RecordError:
            current = None
        if current is not None and record.signed_in_at <= current.signed_in_at:
            raise SignInError("the record is no newer than the one already here")
        save_host_client_id(files, record.client_id)
        save_record(files, record)
    return record


async def sign_out(files: AuthFiles) -> bool:
    """Revoke this machine's refresh token and drop the record, keeping the host ID and
    client_id. False when there was no record; a failed revocation keeps it and raises."""
    try:
        record = load_record(files)
    except RecordError:
        record = None
    if record is None:
        return False
    async with _http() as client:
        discovery = await discover(client)
        resp = await client.post(
            discovery.revocation_endpoint,
            data={
                "token": record.refresh_token,
                "token_type_hint": "refresh_token",
                "client_id": record.client_id,
            },
        )
    if resp.status_code != 200:
        raise SignInError(f"revocation failed (HTTP {resp.status_code}); the record is kept")
    with record_lock(files):
        files.record.unlink(missing_ok=True)
    return True
