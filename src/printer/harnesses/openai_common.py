"""What the OpenAI harnesses share: list prices and the web-search trace text."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

# Telemetry only on a plan login, which bills usage quota, not tokens; real spend
# on an API key. Responses-API semantics: cached tokens are a subset of
# input_tokens, and output_tokens includes reasoning tokens — shared by the custom
# provider and the codex CLI harness (both surface the same API's usage counts).
# List prices as of 2026-12-12 (developers.openai.com/api/docs/pricing). Requests
# past 272k input tokens bill the whole request at 2x input / 1.5x output; not
# modelled here. Cache writes bill at the input rate on these models.
OPENAI_COST_PER_MTOK: dict[str, dict[str, Decimal]] = {
    "gpt-6.3-astra": {
        "input": Decimal("8.0"),
        "output": Decimal("40.0"),
        "cache_read": Decimal("0.40"),
    },
    "gpt-6.2-sol": {
        "input": Decimal("2.0"),
        "output": Decimal("10.0"),
        "cache_read": Decimal("0.10"),
    },
    "gpt-6-astra": {
        "input": Decimal("10.0"),
        "output": Decimal("50.0"),
        "cache_read": Decimal("1.0"),
    },
    "gpt-6-sol": {
        "input": Decimal("2.0"),
        "output": Decimal("10.0"),
        "cache_read": Decimal("0.20"),
    },
    "gpt-6-luna": {
        "input": Decimal("0.10"),
        "output": Decimal("0.50"),
        "cache_read": Decimal("0.01"),
    },
    "gpt-5.6-sol": {
        "input": Decimal("5.0"),
        "output": Decimal("30.0"),
        "cache_read": Decimal("0.50"),
    },
    "gpt-5.6-terra": {
        "input": Decimal("2.0"),
        "output": Decimal("12.0"),
        "cache_read": Decimal("0.20"),
    },
    "gpt-5.6-luna": {
        "input": Decimal("0.20"),
        "output": Decimal("1.20"),
        "cache_read": Decimal("0.02"),
    },
    "gpt-5.5": {
        "input": Decimal("5.0"),
        "output": Decimal("30.0"),
        "cache_read": Decimal("0.50"),
    },
}


def estimate_openai_cost(
    model: str, *, input_tokens: int, output_tokens: int, cached_input_tokens: int
) -> Decimal | None:
    """List-price cost estimate; None for an unpriced model."""
    prices = OPENAI_COST_PER_MTOK.get(model)
    if prices is None:
        return None
    million = Decimal("1000000")
    cached = Decimal(cached_input_tokens)
    uncached_input = max(Decimal(input_tokens) - cached, Decimal("0"))
    return (
        uncached_input * prices["input"]
        + Decimal(output_tokens) * prices["output"]
        + cached * prices.get("cache_read", Decimal("0"))
    ) / million


def openai_web_search_text(item: dict[str, Any], executor: str) -> tuple[str, str]:
    """(call, result) transcript text for an OpenAI web-search item *executor* ran."""
    action = item.get("action")
    query = item.get("query") or (action.get("query") if isinstance(action, dict) else None)
    status = item.get("status") or "completed"
    call = f"query: {query}" if query else f"status: {status}"
    return call, f"executed by {executor} (status={status})"
