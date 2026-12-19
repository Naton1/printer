"""URL validation shared by the HTTP and Playwright fetch paths.

Best-effort, defence-in-depth guard against an agent (or an injected web page
steering a follow-up fetch) reaching internal endpoints — the in-process
dashboard or a cloud-metadata service. It validates the *entered* URL only.

Known limitations (deliberately not handled here):
  - Redirects: both fetch clients follow 3xx automatically, so a public URL that
    redirects to an internal target is NOT re-validated. For a real boundary
    against cloud metadata, block it at the network layer (egress firewall /
    IMDSv2), which app-level URL parsing can't reliably enforce anyway.
  - DNS rebinding / hostnames that resolve to internal IPs: we don't resolve the
    host (no blocking DNS, no resolve-vs-connect TOCTOU), so a hostname whose A
    record points at 127.0.0.1 is allowed.

We do canonicalise the legacy IPv4 literals (e.g. 127.1, 2130706433, 0x7f.0.0.1)
that the OS resolver accepts but ``ipaddress`` rejects, so those can't slip the
loopback/private check by masquerading as hostnames.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

from fastmcp.exceptions import ToolError

_BLOCKED_HOSTNAMES = frozenset({"localhost", "metadata", "metadata.google.internal"})


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return *host* as an IP literal, or None if it's a real hostname.

    Covers canonical IPv4/IPv6 plus the legacy IPv4 forms (decimal, octal, hex,
    short) that ``ipaddress`` rejects but ``inet_aton``/the OS resolver accept.
    """
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_aton(host))
    except OSError:
        return None  # not an IPv4 literal in any form — a real hostname


def validate_fetch_url(url: str) -> None:
    """Reject non-web URLs and internal targets before fetching.

    Raises ToolError when the URL isn't a safe public http(s) target. See the
    module docstring for the limitations this deliberately doesn't cover.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ToolError(
            f"Only http(s) URLs can be fetched (got scheme '{parts.scheme or '(none)'}')"
        )
    # A trailing dot makes an absolute FQDN that still resolves (localhost. →
    # 127.0.0.1) but defeats the blocklist and IP-literal checks — strip it.
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise ToolError("URL has no host")
    if host.lower() in _BLOCKED_HOSTNAMES:
        raise ToolError(f"Refusing to fetch internal host '{host}'")
    ip = _parse_ip(host)
    if ip is not None and (
        ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_unspecified
    ):
        raise ToolError(f"Refusing to fetch internal address '{host}'")
