"""BrokerName enum — in its own module so adapters and the registry can both
import it without a cycle through ``brokers/__init__.py``.
"""

from __future__ import annotations

from enum import StrEnum


class BrokerName(StrEnum):
    ALPACA = "alpaca"
    KALSHI = "kalshi"
