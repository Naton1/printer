"""Tests for fetch URL validation (SSRF guard)."""

import pytest
from fastmcp.exceptions import ToolError

from printer.mcp.tools.research.url_guard import validate_fetch_url


class TestValidateFetchUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/path",
            "http://example.com",
            "https://sub.domain.co.uk/x?y=1",
            "https://8.8.8.8/",  # public IP literal is fine
        ],
    )
    def test_allows_public_http_urls(self, url: str) -> None:
        validate_fetch_url(url)  # does not raise

    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/passwd",
            "ftp://example.com/x",
            "gopher://example.com",
            "//example.com/x",  # scheme-relative — no scheme
            "http://localhost/admin",
            "http://127.0.0.1:9090/",
            "https://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "http://[::1]/",
            "http://0.0.0.0/",
            "http://metadata.google.internal/",
            # Legacy IPv4 literals that ``ipaddress`` rejects but the OS resolves
            # to 127.0.0.1 — must not slip through as "hostnames".
            "http://2130706433/",  # decimal
            "http://127.1/",  # short form
            "http://0x7f.0.0.1/",  # hex octet
            "http://017700000001/",  # octal
            # Trailing-dot FQDNs still resolve but defeat naive checks.
            "http://localhost./",
            "http://127.0.0.1./",
            "http://169.254.169.254./",
            "http://metadata/",  # bare single-label (GCP search-domain target)
        ],
    )
    def test_rejects_non_public_targets(self, url: str) -> None:
        with pytest.raises(ToolError):
            validate_fetch_url(url)
