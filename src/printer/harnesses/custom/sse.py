"""Server-Sent Events line iterator for httpx streaming responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import structlog

_log = structlog.get_logger()


async def iter_sse(response: httpx.Response) -> AsyncIterator[tuple[str, Any]]:
    """Iterate SSE events from a streaming httpx Response.

    Caller is responsible for opening the stream via ``client.stream(...)`` and
    passing the response into this iterator inside the ``async with`` block.
    """
    event_name = "message"
    data_lines: list[str] = []

    async for raw_line in response.aiter_lines():
        # SSE separates events with a blank line.
        if raw_line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                yield event_name, _maybe_json(payload)
                event_name = "message"
                data_lines = []
            continue

        if raw_line.startswith(":"):
            # Comment line — ignore (used for keep-alive pings).
            continue

        if ":" not in raw_line:
            field = raw_line
            value = ""
        else:
            field, _, value = raw_line.partition(":")
            if value.startswith(" "):
                value = value[1:]

        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
        # Other fields (id, retry) are not used.

    # Flush any trailing event without a terminating blank line.
    if data_lines:
        payload = "\n".join(data_lines)
        yield event_name, _maybe_json(payload)


def _maybe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Provider sent non-JSON in a `data:` line — translators reject it via
        # `isinstance(data, dict)`, so log so future drift is visible.
        _log.debug("sse_non_json_data", text=text[:200])
        return text
