"""Thin wrapper around ``fastmcp.Client`` for the custom agent loop."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import Any

import structlog
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ClientError, FastMCPError
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    REQUEST_TIMEOUT,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
)
from mcp.types import Tool as MCPTool

from printer.harnesses.custom.types import ImageChunk, TextChunk, ToolResultChunk
from printer.mcp.tools.meta.background_tasks import MAX_WAIT_SECONDS

logger = structlog.get_logger()

# Base per-call timeout; blocking calls add their declared duration on top.
DEFAULT_CALL_TIMEOUT_S = 300.0

# Failures where the server never answered, so the call may or may not have run:
# JSON-RPC connection-closed / request-timeout (-32000/-32001), plus connect
# timeouts, which arrive as code 408 (httpx2's REQUEST_TIMEOUT, different value).
_NO_RESPONSE_CODES = frozenset({CONNECTION_CLOSED, REQUEST_TIMEOUT, 408})


def _blocking_headroom(args: dict[str, Any]) -> float:
    """Extra transport headroom for a call's caller-declared blocking duration:
    task_status holds up to ``wait_seconds`` (clamped to MAX_WAIT_SECONDS), and
    bash / run_agent run up to ``timeout_seconds`` (the server rejects values
    past each tool's cap). The client deadline must stretch by the same amount
    or a full-length call dies at the transport."""
    headroom = 0.0
    wait = args.get("wait_seconds")
    if isinstance(wait, int | float):
        headroom = min(max(float(wait), 0.0), float(MAX_WAIT_SECONDS))
    timeout = args.get("timeout_seconds")
    if isinstance(timeout, int | float):
        headroom = max(headroom, float(timeout))
    return headroom


# Per-image size cap providers will accept; larger images fall back to placeholder text.
MAX_IMAGE_BYTES = 5_000_000


@dataclass
class ToolDescriptor:
    """Schema for a single MCP tool, plus cached concurrency-safety hint."""

    name: str
    description: str
    input_schema: dict[str, Any]
    is_concurrency_safe: bool


@dataclass
class ToolResult:
    text: str
    is_error: bool
    chunks: list[ToolResultChunk] = field(default_factory=list)


class MCPClient:
    """Async context-manager wrapper over ``fastmcp.Client``."""

    def __init__(self, url: str, bearer_token: str) -> None:
        self._url = url
        self._bearer_token = bearer_token
        self._client: Client[StreamableHttpTransport] | None = None
        # Serializes session swaps: concurrent calls on a dead session share one
        # reconnect attempt, and its failure if it fails.
        self._reconnect_lock = asyncio.Lock()
        self._reconnects_done = 0
        self._reconnect_error: Exception | None = None
        self._tools_by_name: dict[str, ToolDescriptor] = {}
        self._null = False
        self._log = logger.bind(component="mcp_client", url=url)

    @classmethod
    def null(cls) -> MCPClient:
        """A client with no server — exposes zero MCP tools.

        For raw-text role runs (e.g. a scripted ``run_agent`` with no schema)
        that need no trading server and end on a natural-stop final message.
        """
        inst = cls(url="", bearer_token="")
        inst._null = True
        return inst

    @property
    def url(self) -> str:
        return self._url

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _new_client(self) -> Client[StreamableHttpTransport]:
        # Auth via httpx auth flow, NOT a raw Authorization header: the flow sets
        # the header per-request with case-insensitive replacement, which defeats
        # fastmcp's header-forwarding (off by default in v4, on in proxy mode: it
        # merges the AMBIENT request's ``authorization`` into client headers when
        # connecting inside a server handler — a raw capital-A header survives
        # that merge as a duplicate and the ambient token wins at the server,
        # executing this client's calls under the PARENT run's identity).
        return Client(transport=StreamableHttpTransport(url=self._url, auth=self._bearer_token))

    async def _open_client(self) -> Client[StreamableHttpTransport]:
        """A connected fastmcp client; nothing is left half-open on failure."""
        client = self._new_client()
        try:
            await client.__aenter__()  # type: ignore[no-untyped-call]
        except Exception:
            await _discard(client)
            raise
        return client

    async def connect(self) -> None:
        if self._null or self._client is not None:
            return
        self._client = await self._open_client()
        try:
            # Eager list_tools so concurrency-safety is cached up front.
            await self._refresh_tools()
        except Exception:
            # Don't leave a half-initialized client; next connect() must retry.
            await _discard(self._client)
            self._client = None
            self._tools_by_name = {}
            raise

    async def close(self) -> None:
        # Under the lock, so a reconnect in flight can't install a client after close.
        async with self._reconnect_lock:
            client, self._client = self._client, None
            self._tools_by_name = {}
            if client is None:
                return
            if client.is_connected():
                await client.__aexit__(None, None, None)  # type: ignore[no-untyped-call]
            else:
                await _discard(client)

    async def _live_client(
        self, client: Client[StreamableHttpTransport]
    ) -> Client[StreamableHttpTransport]:
        """*client*, or a fresh one if its session died — fastmcp never reconnects,
        and ``is_connected()`` turns false exactly when its session task ends."""
        if client.is_connected():
            return client
        done = self._reconnects_done
        async with self._reconnect_lock:
            if self._client is not client:
                if self._client is None:
                    raise RuntimeError("MCPClient closed")
                return self._client
            if self._reconnects_done != done and self._reconnect_error is not None:
                # An attempt failed while this call waited: share its failure; the
                # next call retries.
                raise self._reconnect_error
            self._log.warning("mcp_session_lost")
            # Cleared per attempt: a cancelled one must not hand waiters an older failure.
            self._reconnect_error = None
            await _discard(client)
            try:
                self._client = await self._open_client()
            except Exception as e:
                # Keep the dead client: the next call finds it disconnected and retries.
                self._reconnect_error = e
                raise
            finally:
                # Counted on completion, so calls that queued during it see it finish.
                self._reconnects_done += 1
            return self._client

    async def _refresh_tools(self) -> None:
        """Re-fetch the tool list and rebuild the local descriptor cache."""
        if self._client is None:
            raise RuntimeError("MCPClient.connect() not called")
        # Sort by name — a stable tool order keeps the provider's prompt cache warm.
        tools: list[MCPTool] = sorted(await self._client.list_tools(), key=lambda t: t.name)
        cache: dict[str, ToolDescriptor] = {}
        for tool in tools:
            safe = _is_concurrency_safe(tool)
            cache[tool.name] = ToolDescriptor(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {"type": "object", "properties": {}}),
                is_concurrency_safe=safe,
            )
        self._tools_by_name = cache
        self._log.info("mcp_tools_listed", count=len(cache))

    def list_descriptors(self) -> list[ToolDescriptor]:
        """All available tools as descriptors (post-connect)."""
        return list(self._tools_by_name.values())

    def is_concurrency_safe(self, name: str) -> bool:
        """Return True if the tool may be dispatched in parallel with other safe tools."""
        desc = self._tools_by_name.get(name)
        if desc is None:
            # Unknown name → conservative: serial.
            return False
        return desc.is_concurrency_safe

    async def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        if self._client is None:
            raise RuntimeError("MCPClient.connect() not called")
        try:
            client = await self._live_client(self._client)
        except Exception as e:
            self._log.warning("mcp_reconnect_failed", tool=name, error=_describe(e))
            return ToolResult(
                text=f"Tools unreachable ({_describe(e)}); this call was not sent — retry it.",
                is_error=True,
            )
        try:
            result = await client.call_tool(
                name=name,
                arguments=args,
                timeout=DEFAULT_CALL_TIMEOUT_S + _blocking_headroom(args),
            )
        # FastMCPError is ToolError's parent — fastmcp raises it for server-side tool
        # errors. Transport failures arrive as MCPError too (the SDK wraps connection
        # loss and timeouts per request), distinguishable by code.
        except (ClientError, FastMCPError) as e:
            return ToolResult(text=raised_text(e), is_error=True)
        except MCPError as e:
            if e.code not in _NO_RESPONSE_CODES:
                return ToolResult(text=raised_text(e), is_error=True)
            return self._no_response(name, e)
        except Exception as e:
            # A dead session re-raises its transport failure (httpx2 errors, "not
            # connected"); on a live one this is a client-side bug — let it surface.
            if client.is_connected():
                raise
            return self._no_response(name, e)

        chunks = _extract_chunks(result.content)
        has_image = any(isinstance(c, ImageChunk) for c in chunks)
        return ToolResult(
            text=_chunks_to_text(chunks),
            is_error=bool(result.is_error),
            chunks=chunks if has_image else [],
        )

    def _no_response(self, tool: str, error: Exception) -> ToolResult:
        self._log.warning("mcp_transport_error", tool=tool, error=_describe(error))
        return ToolResult(
            text=(
                f"No response ({_describe(error)}). The call may or may not have run — "
                "check current state before repeating anything that changes it; "
                "read-only calls are safe to retry."
            ),
            is_error=True,
        )


# ── Helpers ─────────────────────────────────────────────────────────────────


async def _discard(client: Client[StreamableHttpTransport]) -> None:
    """Exit a client whose session may be dead — that failure was already reported."""
    with contextlib.suppress(Exception):
        await client.__aexit__(None, None, None)  # type: ignore[no-untyped-call]


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def raised_text(error: BaseException) -> str:
    """What the model reads for a tool call that raised *error*."""
    return f"Tool call raised: {_describe(error)}"


def _is_concurrency_safe(tool: MCPTool) -> bool:
    """A tool is parallel-safe iff its annotations declare it read-only.

    This intentionally treats ``open_world_hint=True`` reads (e.g., MARKET_READ
    quote fetches) as safe — multiple concurrent quote fetches are idempotent
    from our perspective. Destructive or write tools are always serial.
    """
    annotations = tool.annotations
    if annotations is None:
        # No annotations → conservative.
        return False
    return annotations.read_only_hint is True


def _extract_chunks(content: list[Any]) -> list[ToolResultChunk]:
    # Walk MCP content blocks; images become ImageChunk (or TextChunk if oversized),
    # non-text resources become bracketed-placeholder TextChunks.
    chunks: list[ToolResultChunk] = []
    for block in content:
        match block:
            case TextContent():
                chunks.append(TextChunk(text=block.text))
            case ImageContent():
                decoded_size = len(block.data) * 3 // 4
                if decoded_size > MAX_IMAGE_BYTES:
                    chunks.append(
                        TextChunk(
                            text=f"[image content: {block.mime_type}, "
                            f"{decoded_size} bytes — exceeds {MAX_IMAGE_BYTES} limit]"
                        )
                    )
                else:
                    chunks.append(ImageChunk(media_type=block.mime_type, data=block.data))
            case EmbeddedResource():
                resource = block.resource
                match resource:
                    case TextResourceContents():
                        chunks.append(TextChunk(text=f"[resource {resource.uri}]\n{resource.text}"))
                    case BlobResourceContents():
                        chunks.append(
                            TextChunk(
                                text=f"[binary resource {resource.uri}: "
                                f"{len(resource.blob)} bytes — not shown to model]"
                            )
                        )
                    case _:
                        chunks.append(TextChunk(text=f"[resource {resource.uri}]"))
            case _:
                chunks.append(TextChunk(text=f"[unknown MCP content type: {type(block).__name__}]"))
    return chunks


def _chunks_to_text(chunks: list[ToolResultChunk]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        match chunk:
            case TextChunk():
                parts.append(chunk.text)
            case ImageChunk():
                decoded_size = len(chunk.data) * 3 // 4
                parts.append(
                    f"[image content: {chunk.media_type}, "
                    f"{decoded_size} bytes — not shown to model]"
                )
            case _:
                raise ValueError(f"Unhandled tool result chunk: {type(chunk).__name__}")
    return "\n".join(parts)
