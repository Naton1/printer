"""Kalshi RSA request signing.

Extracted from kalshi-python-async SDK so we can drop the SDK dependency.
"""

import base64
import time
from urllib.parse import urlparse

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey


class KalshiAuth:
    """Signs Kalshi API requests with RSA-PSS."""

    def __init__(self, key_id: str, private_key_pem: str) -> None:
        self.key_id = key_id
        loaded_key = serialization.load_pem_private_key(
            private_key_pem.encode(),
            password=None,
        )
        if not isinstance(loaded_key, RSAPrivateKey):
            raise ValueError("Private key must be an RSA key")
        self.private_key = loaded_key

    def create_auth_headers(self, method: str, url: str) -> dict[str, str]:
        """Build Kalshi auth headers for a request."""
        timestamp_str = str(int(time.time() * 1000))
        # Works for full URLs and bare paths alike; query strings are excluded.
        path = urlparse(url).path
        message = (timestamp_str + method.upper() + path).encode("utf-8")
        signature = self.private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("utf-8"),
            "KALSHI-ACCESS-TIMESTAMP": timestamp_str,
        }
