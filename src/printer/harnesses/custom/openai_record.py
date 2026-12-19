"""A ChatGPT sign-in on disk: the record, this host's identity, and the refresh lock.

The record (``AUTH_DIR/openai.json``, 0600) holds one sign-in for one host. The host
file (``openai-host.json``) keeps the host ID and the issued ``client_id`` apart from
it, so a deleted record or a fresh sign-in reuses the registration. Every writer of
the record holds the ``flock`` on ``openai.lock``.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from filelock import AsyncFileLock, FileLock

from printer.support import paths
from printer.support.paths import atomic_write_bytes

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
# Plan usage needs this scope; the rest is the documented sign-in set.
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
MANAGE_USAGE_URL = "https://chatgpt.com/settings/usage"
SIGN_IN_HINT = (
    "Sign in with ChatGPT: `printer setup` on this machine, or `printer openai-auth import` "
    "for a record signed in for it elsewhere"
)
RECORD_VERSION = 1

_PROACTIVE_LEAD_SECONDS = 300.0
# A refresh never starts later than this before expiry, whatever earliest_refresh_at says.
_LATEST_LEAD_SECONDS = 60.0
FLOCK_TIMEOUT_SECONDS = 30.0


class RecordError(Exception):
    """A sign-in record that can't be used; the message never quotes its content."""


# ── Files ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AuthFiles:
    """Where the sign-in lives: the record, this host's identity, the refresh lock,
    and the stashes of registrations made for other machines."""

    directory: Path

    @property
    def record(self) -> Path:
        return self.directory / "openai.json"

    @property
    def host(self) -> Path:
        return self.directory / "openai-host.json"

    @property
    def lock(self) -> Path:
        return self.directory / "openai.lock"

    def stash(self, host_id: str) -> Path:
        """The registration stash for another machine, keyed by its host ID."""
        return self.directory / f"openai-remote-{re.sub(r'[^A-Za-z0-9_-]', '_', host_id)}.json"

    def ensure(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)

    def write(self, path: Path, data: dict[str, Any]) -> None:
        """Write *data* as JSON to *path* atomically, mode 0600."""
        self.ensure()
        atomic_write_bytes(path, json.dumps(data, indent=2).encode())


def default_auth_files() -> AuthFiles:
    return AuthFiles(paths.AUTH_DIR)


def record_lock(files: AuthFiles) -> FileLock:
    """The cross-process lock every writer of the record holds; its ``Timeout`` is a
    ``TimeoutError``."""
    files.ensure()
    return FileLock(files.lock, timeout=FLOCK_TIMEOUT_SECONDS, mode=0o600, preserve_lock_file=True)


def async_record_lock(files: AuthFiles) -> AsyncFileLock:
    """The same lock, acquired off the event loop."""
    files.ensure()
    return AsyncFileLock(
        files.lock, timeout=FLOCK_TIMEOUT_SECONDS, mode=0o600, preserve_lock_file=True
    )


# ── The sign-in record ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class SignInRecord:
    """One ChatGPT sign-in, bound to one host. Times are epoch seconds."""

    issuer: str
    subject: str
    email: str
    client_id: str
    ext_agent_host_id: str
    id_token: str = field(repr=False)
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    token_type: str
    scopes: tuple[str, ...]
    expires_at: float
    earliest_refresh_at: float | None
    signed_in_at: float
    refreshed_at: float | None
    background_use_consented_at: float
    needs_sign_in: bool = False
    version: int = RECORD_VERSION

    @property
    def refresh_due_at(self) -> float:
        """When a proactive refresh starts: five minutes before expiry, or the server's
        earliest_refresh_at if later, but never inside the last minute."""
        start = self.expires_at - _PROACTIVE_LEAD_SECONDS
        if self.earliest_refresh_at is not None:
            start = max(start, self.earliest_refresh_at)
        return min(start, self.expires_at - _LATEST_LEAD_SECONDS)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["scopes"] = list(self.scopes)
        return data

    @classmethod
    def from_json(cls, data: object) -> SignInRecord:
        """Parse a record; ``RecordError`` names the first problem, never a value."""
        if not isinstance(data, dict):
            raise RecordError("not a JSON object")
        if data.get("version") != RECORD_VERSION:
            raise RecordError(f"unsupported version (expected {RECORD_VERSION})")
        if not data.get("background_use_consented_at"):
            raise RecordError("no consent to background use")
        scopes = data.get("scopes")
        if not isinstance(scopes, list) or PLAN_SCOPE not in scopes:
            raise RecordError(f"the {PLAN_SCOPE} scope wasn't granted")
        try:
            return cls(
                issuer=str(data["issuer"]),
                subject=str(data["subject"]),
                email=str(data["email"]),
                client_id=_required_str(data, "client_id"),
                ext_agent_host_id=_required_str(data, "ext_agent_host_id"),
                id_token=str(data["id_token"]),
                access_token=_required_str(data, "access_token"),
                refresh_token=_required_str(data, "refresh_token"),
                token_type=str(data["token_type"]),
                scopes=tuple(str(s) for s in scopes),
                expires_at=float(data["expires_at"]),
                earliest_refresh_at=optional_float(data["earliest_refresh_at"]),
                signed_in_at=float(data["signed_in_at"]),
                refreshed_at=optional_float(data["refreshed_at"]),
                background_use_consented_at=float(data["background_use_consented_at"]),
                needs_sign_in=bool(data["needs_sign_in"]),
            )
        except KeyError as e:
            raise RecordError(f"missing field {e.args[0]!r}") from None
        except (TypeError, ValueError) as e:
            raise RecordError(f"malformed field ({type(e).__name__})") from None


def _required_str(data: dict[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value:
        raise RecordError(f"empty field {key!r}")
    return value


def optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"expected a number, got {type(value).__name__}")


def load_record(files: AuthFiles) -> SignInRecord | None:
    """The saved record, or None when there is none. A record that won't parse
    raises ``RecordError`` naming only its path."""
    try:
        raw = files.record.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return SignInRecord.from_json(json.loads(raw))
    except (RecordError, ValueError) as e:
        raise RecordError(f"unusable sign-in record at {files.record}") from e


def save_record(files: AuthFiles, record: SignInRecord) -> None:
    files.write(files.record, record.to_json())


@dataclass(frozen=True)
class HostIdentity:
    """This machine's stable host ID and, once issued, its registration's client_id."""

    ext_agent_host_id: str
    client_id: str | None = None


def load_host(files: AuthFiles) -> HostIdentity:
    """This host's identity, created on first use. A file that won't parse raises
    ``RecordError`` naming only its path."""
    try:
        data = json.loads(files.host.read_bytes())
    except FileNotFoundError:
        host = HostIdentity(ext_agent_host_id=f"urn:uuid:{uuid.uuid4()}")
        files.write(files.host, asdict(host))
        return host
    except ValueError as e:
        raise RecordError(f"unusable host identity at {files.host}") from e
    if not isinstance(data, dict) or not data.get("ext_agent_host_id"):
        raise RecordError(f"unusable host identity at {files.host}")
    return HostIdentity(
        ext_agent_host_id=str(data["ext_agent_host_id"]), client_id=data.get("client_id")
    )


def save_host_client_id(files: AuthFiles, client_id: str) -> None:
    host = load_host(files)
    files.write(files.host, asdict(replace(host, client_id=client_id)))


_CODE_SHAPE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def refusal_code(payload: object) -> str | None:
    """A token-endpoint refusal's code, OAuth-style (``{"error": "invalid_grant"}``)
    or API-style (``{"error": {"code": …}}``); ``"unrecognised"`` for a value that
    isn't code-shaped, so free text that could echo a token is never passed on."""
    if not isinstance(payload, dict):
        return None
    err = payload.get("error")
    code = (
        str(err.get("code") or err.get("type") or "") if isinstance(err, dict) else str(err or "")
    )
    if not code:
        return None
    return code if _CODE_SHAPE.fullmatch(code) else "unrecognised"
