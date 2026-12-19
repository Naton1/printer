"""Script Protocol and ScriptContext for code-based (non-LLM) strategies."""

from __future__ import annotations

import asyncio
import json
import typing
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, overload

import structlog
from pydantic import BaseModel, ValidationError

from printer.mcp.tools.notes import note_not_found_message
from printer.support.utils import generate_id
from printer.tracking.models import (
    SCRIPT_STATE_KEY_PREFIX,
    TextEvent,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from printer.harnesses.base import EventSink
    from printer.harnesses.custom.mcp_client import MCPClient
    from printer.harnesses.models import CycleReport
    from printer.scripted.typed_tools import TypedTools


T = TypeVar("T", bound=BaseModel)


def script_config_type(script_class: type) -> type[BaseModel] | None:
    """Pydantic config type for a Script, derived from its ``__init__(config: ...)`` annotation.

    NameError from ``get_type_hints`` (typo in the annotation under
    ``from __future__ import annotations``) propagates so it surfaces at strategy load.
    """
    hints = typing.get_type_hints(script_class.__init__)  # type: ignore[misc]
    config_hint = hints.get("config")
    if isinstance(config_hint, type) and issubclass(config_hint, BaseModel):
        return config_hint
    return None


def _to_jsonable(value: Any) -> Any:
    """Convert Pydantic BaseModel instances anywhere in *value* to JSON dicts.

    Required because ``json.dumps(default=str)`` would coerce a BaseModel to
    its repr string, and the underlying MCP client's argument encoder isn't
    Pydantic-aware. Walks lists and dicts to handle nested models.
    """
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    return value


class ScriptToolError(RuntimeError):
    """Raised when an MCP tool call returns ``is_error=True``."""


@dataclass
class ScriptContext:
    """Per-cycle context handed to a :class:`Script` ``cycle()`` call.

    Scripts call MCP tools via :meth:`call_tool` (or the raw :attr:`mcp` client),
    log via :attr:`log`, and emit dashboard-visible text via :meth:`emit_text`.
    Cross-cycle state goes through :meth:`save_state` / :meth:`load_state`.
    """

    session_id: str
    mcp: MCPClient
    log: structlog.stdlib.BoundLogger
    sink: EventSink
    # Serializes block→write sequences so concurrent emits don't interleave on the sink.
    _emit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @overload
    async def call_tool(self, name: str, args: dict[str, Any]) -> Any: ...
    @overload
    async def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        response_model: type[T],
    ) -> T: ...
    async def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        response_model: type[BaseModel] | None = None,
    ) -> Any:
        """Call an MCP tool, emitting TOOL_CALL/TOOL_RESULT events.

        Auto-parses the tool's text result as JSON; falls back to the raw text
        when it isn't JSON. When *response_model* is provided, validates the
        parsed value against it and returns the typed instance.

        Raises :class:`ScriptToolError` when the tool reports ``is_error=True``.
        """
        tool_call_id = generate_id()
        # _to_jsonable handles Pydantic models; default=str handles raw Decimal /
        # datetime / etc that survived (model_dump already converts those inside models).
        wire_args = _to_jsonable(args)
        args_text = json.dumps(wire_args, default=str)

        # MCP call runs without the lock — preserves HTTP parallelism in gather.
        result = await self.mcp.call_tool(name, wire_args)

        # Emit the call+result pair atomically so concurrent calls don't interleave.
        result_cls = ToolErrorEvent if result.is_error else ToolResultEvent
        async with self._emit_lock:
            await self.sink.emit(
                ToolCallEvent(
                    tool_name=name,
                    tool_call_id=tool_call_id,
                    content=args_text,
                )
            )
            await self.sink.emit(
                result_cls(
                    tool_name=name,
                    tool_call_id=tool_call_id,
                    content=result.text,
                )
            )

        if result.is_error:
            raise ScriptToolError(result.text)

        try:
            parsed = json.loads(result.text)
        except json.JSONDecodeError:
            parsed = result.text

        if response_model is not None:
            try:
                return response_model.model_validate(parsed)
            except ValidationError as e:
                # The result doesn't match the tool's model (e.g. fetch_webpage
                # returned an image, which the scripted path can't consume). Surface
                # it as a ScriptToolError so try_* variants handle it instead of
                # crashing the cycle with a raw ValidationError.
                raise ScriptToolError(f"{name} returned an unparseable result: {e}") from e
        return parsed

    async def emit_text(self, text: str) -> None:
        """Emit a TEXT block — visible in the dashboard Agent Log timeline."""
        async with self._emit_lock:
            await self.sink.emit(TextEvent(content=text))

    async def save_state(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable value across cycles via the notes API."""
        await self.call_tool(
            "save_note",
            {"key": f"{SCRIPT_STATE_KEY_PREFIX}{key}", "content": json.dumps(value)},
        )

    @overload
    async def load_state(self, key: str, default: Any = None) -> Any: ...
    @overload
    async def load_state(
        self,
        key: str,
        default: Any = None,
        *,
        response_model: type[T],
    ) -> T | None: ...
    async def load_state(
        self,
        key: str,
        default: Any = None,
        *,
        response_model: type[BaseModel] | None = None,
    ) -> Any:
        """Load a previously-saved state value.

        Returns *default* only when the underlying note does not exist; other
        tool errors propagate as :class:`ScriptToolError`. When *response_model*
        is supplied, the parsed value is validated against it and the typed
        instance is returned (or *default* on missing).
        """
        prefixed_key = f"{SCRIPT_STATE_KEY_PREFIX}{key}"
        try:
            note = await self.call_tool("get_note", {"key": prefixed_key})
        except ScriptToolError as e:
            if note_not_found_message(prefixed_key) in str(e):
                return default
            raise
        content = note["content"] if isinstance(note, dict) else note
        parsed = json.loads(content)
        if response_model is not None:
            return response_model.model_validate(parsed)
        return parsed

    async def delete_state(self, key: str) -> bool:
        """Delete a saved state value. Returns True when it existed."""
        result = await self.call_tool("delete_note", {"key": f"{SCRIPT_STATE_KEY_PREFIX}{key}"})
        if isinstance(result, dict):
            status = result.get("status")
            return status == "deleted"
        return False

    @cached_property
    def tools(self) -> TypedTools:
        """Typed, IDE-friendly wrappers over every MCP tool — generated; see typed_tools.py."""
        from printer.scripted.typed_tools import TypedTools

        return TypedTools(self)


class Script(Protocol):
    """A code-based strategy.

    The class is instantiated fresh each cycle and ``cycle()`` is awaited with
    a :class:`ScriptContext`. The script must return a :class:`CycleReport`.

    For type-safe config validation at YAML load time, annotate
    ``__init__(self, config: MyConfig)`` with a Pydantic class. The Strategy
    validator runs ``MyConfig.model_validate(config)`` when the YAML loads, and
    the script receives the validated instance. With ``config: dict[str, Any]``
    (or no annotation), the script receives the raw dict.
    """

    def __init__(self, config: Any) -> None: ...

    async def cycle(self, ctx: ScriptContext) -> CycleReport: ...
