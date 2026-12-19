"""Tests for KalshiAuth RSA request signing."""

import base64
import hashlib
import time
from collections.abc import Callable
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from printer.brokers.kalshi.auth import KalshiAuth
from tests.helpers import kalshi_test_pem

_HLEN = hashlib.sha256().digest_size


def _mgf1_sha256(seed: bytes, length: int) -> bytes:
    blocks = (
        hashlib.sha256(seed + i.to_bytes(4, "big")).digest() for i in range(length // _HLEN + 1)
    )
    return b"".join(blocks)[:length]


def _assert_pss_sha256(signature: bytes, message: bytes, n: int, e: int) -> None:
    """RFC 8017 RSASSA-PSS verify with SHA-256, MGF1-SHA-256 and a salt as long as the
    hash, in plain integers, apart from the library that signed."""
    em_bits = n.bit_length() - 1
    em = pow(int.from_bytes(signature, "big"), e, n).to_bytes(-(-em_bits // 8), "big")
    assert em[-1] == 0xBC
    masked_db, digest = em[: -_HLEN - 1], em[-_HLEN - 1 : -1]
    db = bytes(a ^ b for a, b in zip(masked_db, _mgf1_sha256(digest, len(masked_db)), strict=True))
    db = bytes([db[0] & (0xFF >> (8 * len(em) - em_bits))]) + db[1:]
    assert db[:-_HLEN] == bytes(len(db) - _HLEN - 1) + b"\x01"
    salt = db[-_HLEN:]
    assert hashlib.sha256(bytes(8) + hashlib.sha256(message).digest() + salt).digest() == digest


def _pkcs1_test_pem() -> str:
    """The throwaway test key as PKCS#1 (``BEGIN RSA PRIVATE KEY``), a format a key file
    can be in."""
    key = serialization.load_pem_private_key(kalshi_test_pem().encode(), password=None)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    assert pem.startswith("-----BEGIN RSA PRIVATE KEY-----\n")
    return pem


class TestKalshiAuthInit:
    def test_loads_valid_rsa_key(self) -> None:
        auth = KalshiAuth("my-key-id", kalshi_test_pem())
        assert auth.key_id == "my-key-id"
        assert auth.private_key is not None

    def test_rejects_non_rsa_key(self) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec

        ec_key = ec.generate_private_key(ec.SECP256R1())
        ec_pem = ec_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()

        with pytest.raises(ValueError, match="RSA key"):
            KalshiAuth("key-id", ec_pem)

    def test_rejects_invalid_pem(self) -> None:
        with pytest.raises(ValueError):
            KalshiAuth("key-id", "not-a-valid-pem")


class TestCreateAuthHeaders:
    def test_returns_required_headers(self) -> None:
        auth = KalshiAuth("my-key-id", kalshi_test_pem())
        headers = auth.create_auth_headers("GET", "/trade-api/v2/markets")

        assert "KALSHI-ACCESS-KEY" in headers
        assert "KALSHI-ACCESS-SIGNATURE" in headers
        assert "KALSHI-ACCESS-TIMESTAMP" in headers
        assert headers["KALSHI-ACCESS-KEY"] == "my-key-id"

    def test_signature_verifies(self) -> None:
        auth = KalshiAuth("my-key-id", kalshi_test_pem())
        fixed_time = 1700000000.0

        with patch.object(time, "time", return_value=fixed_time):
            headers = auth.create_auth_headers("GET", "/trade-api/v2/markets")

        timestamp_str = str(int(fixed_time * 1000))
        assert headers["KALSHI-ACCESS-TIMESTAMP"] == timestamp_str

        # Verify the signature with the public key
        message = (timestamp_str + "GET" + "/trade-api/v2/markets").encode("utf-8")
        signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])

        public_key = auth.private_key.public_key()
        # Should not raise — signature is valid
        public_key.verify(
            signature,
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )

    @pytest.mark.parametrize("pem", [kalshi_test_pem, _pkcs1_test_pem], ids=["pkcs8", "pkcs1"])
    def test_signature_is_standard_rsassa_pss(self, pem: Callable[[], str]) -> None:
        """What Kalshi's verifier checks, read without the cryptography library."""
        auth = KalshiAuth("my-key-id", pem())
        with patch.object(time, "time", return_value=1700000000.0):
            headers = auth.create_auth_headers("post", "https://x.invalid/trade-api/v2/orders?a=1")

        public = auth.private_key.public_key().public_numbers()
        _assert_pss_sha256(
            base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"], validate=True),
            b"1700000000000POST/trade-api/v2/orders",
            public.n,
            public.e,
        )

    def test_extracts_path_from_full_url(self) -> None:
        auth = KalshiAuth("my-key-id", kalshi_test_pem())
        fixed_time = 1700000000.0
        timestamp_str = str(int(fixed_time * 1000))
        expected_message = (timestamp_str + "GET" + "/trade-api/v2/markets").encode("utf-8")
        public_key = auth.private_key.public_key()

        with patch.object(time, "time", return_value=fixed_time):
            headers = auth.create_auth_headers("GET", "https://api.kalshi.co/trade-api/v2/markets")

        # Signature should verify against the path-only message
        signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
        public_key.verify(
            signature,
            expected_message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )

    def test_method_uppercased(self) -> None:
        auth = KalshiAuth("my-key-id", kalshi_test_pem())
        fixed_time = 1700000000.0
        timestamp_str = str(int(fixed_time * 1000))
        expected_message = (timestamp_str + "GET" + "/trade-api/v2/markets").encode("utf-8")
        public_key = auth.private_key.public_key()

        with patch.object(time, "time", return_value=fixed_time):
            headers = auth.create_auth_headers("get", "/trade-api/v2/markets")

        # Lowercase method should still produce a valid signature with uppercased method
        signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
        public_key.verify(
            signature,
            expected_message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
