"""HTTP helpers for the custom harness's provider and its sign-in."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from printer.support.paths import DEBUG_DIR, atomic_write_bytes

# ── Retry policy ────────────────────────────────────────────────────────────

# Max total request attempts per streamed turn. 401-refresh passes consume
# attempts too — the refresh loop itself is separately bounded by MAX_AUTH_RETRIES.
MAX_ATTEMPTS = 5
MAX_AUTH_RETRIES = 2  # bounded so revoked tokens can't drive an infinite refresh loop
BASE_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0

TRANSIENT_HTTPX_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.PoolTimeout,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)


_BEARER = re.compile(r"(?i)\bbearer\s+\S+")


def redact(text: str, *secrets: str) -> str:
    """*text* with each of *secrets*, and any bearer token, replaced by ``[redacted]``:
    for server-provided text that could echo a credential."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return _BEARER.sub("Bearer [redacted]", text)


def request_id(resp: httpx.Response) -> str | None:
    """The request id OpenAI stamps on a response, for the logs."""
    rid = resp.headers.get("x-request-id") or resp.headers.get("x-oai-request-id")
    return str(rid) if rid else None


def json_or_none(text: str) -> object:
    """*text* parsed as JSON; None when it isn't."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ── Body draining for error inclusion ───────────────────────────────────────


async def read_error_body(resp: httpx.Response, *, max_bytes: int = 4096) -> str:
    """Drain a streaming response body for inclusion in error messages."""
    chunks: list[bytes] = []
    with contextlib.suppress(Exception):
        async for chunk in resp.aiter_bytes():
            chunks.append(chunk)
            if sum(len(c) for c in chunks) > max_bytes:
                break
    return b"".join(chunks).decode("utf-8", errors="replace")


# ── Debug request dump ──────────────────────────────────────────────────────


def agent_debug() -> bool:
    """Whether PRINTER_AGENT_DEBUG=1 asks for request and response dumps."""
    return os.environ.get("PRINTER_AGENT_DEBUG") == "1"


def _debug_path(provider: str, kind: str) -> Path | None:
    """Where a debug dump goes; None when debugging is off."""
    if not agent_debug():
        return None
    debug_dir = DEBUG_DIR / "agent"
    debug_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return debug_dir / f"{provider}-{time.time_ns()}.{kind}.json"


def maybe_dump_request(provider: str, body: dict[str, Any], headers: dict[str, str]) -> None:
    """When PRINTER_AGENT_DEBUG=1, persist a request with its Authorization redacted.

    The body is verbatim (uncompressed), and written 0600: it carries the whole
    agent context (prompt, positions, tool I/O).
    """
    try:
        if (path := _debug_path(provider, "request")) is None:
            return
        redacted = {**headers}
        if "Authorization" in redacted:
            redacted["Authorization"] = "Bearer [REDACTED]"
        payload = json.dumps({"headers": redacted, "body": body}, indent=2, default=str)
        atomic_write_bytes(path, payload.encode())
    except OSError:
        pass


def maybe_dump_response(provider: str, events: list[tuple[str, Any]]) -> None:
    """When PRINTER_AGENT_DEBUG=1, persist a response's SSE events with encrypted
    reasoning cut to its length — the shape of a recorded test fixture."""
    try:
        if (path := _debug_path(provider, "response")) is None:
            return
        payload = [{"event": name, "data": _redact_encrypted(data)} for name, data in events]
        atomic_write_bytes(path, json.dumps(payload, indent=2, default=str).encode())
    except OSError:
        pass


def _redact_encrypted(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: f"<{len(v)} chars>"
            if k == "encrypted_content" and isinstance(v, str)
            else _redact_encrypted(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_encrypted(v) for v in value]
    return value
