"""Generate src/printer/scripted/typed_tools.py — typed wrappers for MCP tools.

Builds the unified FastMCP server in-process, lists every registered tool, and
emits one strict and one ``try_*`` method per tool that delegate to
``ScriptContext.call_tool`` (so audit logging and TOOL_CALL/TOOL_RESULT event
emission stay intact).

Run after adding/changing a tool:

    uv run s gen_mcp_client
    uv run s gen_mcp_client --check   # fail if the committed file is stale
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import subprocess
import sys
import textwrap
import typing
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Literal, get_args, get_origin

from fastmcp import FastMCP
from pydantic import BaseModel, SecretStr

from printer.config import Settings
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.server import register_all_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "src" / "printer" / "scripted" / "typed_tools.py"


# ── Imports collector ────────────────────────────────────────────────────────


class Imports:
    """Tracks `from x import y` lines and renders types as source while doing it."""

    def __init__(self) -> None:
        self._modules: dict[str, set[str]] = {}

    def add(self, module: str, name: str) -> None:
        self._modules.setdefault(module, set()).add(name)

    def render_class(self, cls: type) -> str:
        """Record the import for *cls* (unless builtin) and return its bare name."""
        if cls.__module__ != "builtins":
            self.add(cls.__module__, cls.__name__)
        return cls.__name__

    def render_type(self, annotation: Any) -> str:
        """Convert an evaluated annotation back to Python source, recording imports."""
        if annotation is type(None) or annotation is None:
            return "None"
        if annotation is Any:
            self.add("typing", "Any")
            return "Any"

        origin = get_origin(annotation)
        args = get_args(annotation)

        if origin is None:
            if isinstance(annotation, type):
                return self.render_class(annotation)
            return str(annotation)  # forward refs etc.

        if origin in (UnionType, typing.Union):
            return " | ".join(self.render_type(a) for a in args)

        if origin is Literal:
            self.add("typing", "Literal")
            return f"Literal[{', '.join(repr(a) for a in args)}]"

        inner = ", ".join(self.render_type(a) for a in args)
        if isinstance(origin, type):
            name = origin.__name__ if origin.__module__ == "builtins" else self.render_class(origin)
            return f"{name}[{inner}]"
        return f"{origin.__name__}[{inner}]"

    def render(self) -> str:
        return "\n".join(
            f"from {module} import {', '.join(sorted(names))}"
            for module, names in sorted(self._modules.items())
        )


# ── Per-tool inspection ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class Param:
    """One wrapper-method parameter — kept structured so we can render both the
    signature *and* a default-aware args-dict assembly."""

    name: str
    type_repr: str
    default_repr: str | None  # None marks a required parameter.
    description: str | None
    constraints: tuple[str, ...]

    @property
    def required(self) -> bool:
        return self.default_repr is None

    def signature(self) -> str:
        if self.default_repr is None:
            return f"{self.name}: {self.type_repr}"
        return f"{self.name}: {self.type_repr} = {self.default_repr}"


@dataclass(frozen=True)
class ToolView:
    """Everything we need from a tool function to render its wrappers."""

    name: str
    docstring: str
    params: list[Param]
    return_type: Any
    return_repr: str  # rendered source for return annotation


def _param_doc(prop: Any) -> tuple[str | None, tuple[str, ...]]:
    """Pull description + human-readable constraints out of a JSON Schema property.

    Recurses into ``anyOf``/``allOf``/``oneOf`` so constraints lifted into a
    branch (the common Optional[...] case in pydantic v2) still surface.
    """
    if not isinstance(prop, dict):
        return None, ()

    description = prop.get("description")
    constraints: list[str] = []

    # Numeric bounds. ``exclusiveMinimum``/``exclusiveMaximum`` are numeric in
    # JSON Schema 2020-12 (what pydantic emits) but boolean in older drafts.
    excl_min = prop.get("exclusiveMinimum")
    if isinstance(excl_min, bool):
        if excl_min and "minimum" in prop:
            constraints.append(f">{prop['minimum']}")
    elif isinstance(excl_min, (int, float)):
        constraints.append(f">{excl_min}")
    elif "minimum" in prop:
        constraints.append(f">={prop['minimum']}")

    excl_max = prop.get("exclusiveMaximum")
    if isinstance(excl_max, bool):
        if excl_max and "maximum" in prop:
            constraints.append(f"<{prop['maximum']}")
    elif isinstance(excl_max, (int, float)):
        constraints.append(f"<{excl_max}")
    elif "maximum" in prop:
        constraints.append(f"<={prop['maximum']}")

    if "minLength" in prop:
        constraints.append(f"min_length={prop['minLength']}")
    if "maxLength" in prop:
        constraints.append(f"max_length={prop['maxLength']}")
    if "pattern" in prop:
        constraints.append(f"pattern={prop['pattern']!r}")
    if "enum" in prop:
        constraints.append("one of: " + ", ".join(repr(v) for v in prop["enum"]))

    for branch_key in ("anyOf", "allOf", "oneOf"):
        for sub in prop.get(branch_key, []) or []:
            sub_desc, sub_constraints = _param_doc(sub)
            if sub_desc and not description:
                description = sub_desc
            for c in sub_constraints:
                if c not in constraints:
                    constraints.append(c)

    return description, tuple(constraints)


def _inspect_tool(tool: Any, imports: Imports) -> ToolView:
    tool_fn = tool.fn
    sig = inspect.signature(tool_fn)
    hints = typing.get_type_hints(tool_fn, include_extras=False)
    schema_props: dict[str, Any] = (tool.parameters or {}).get("properties", {})
    params: list[Param] = []
    for p in sig.parameters.values():
        if p.name == "ctx":  # FastMCP injects this server-side
            continue
        type_repr = imports.render_type(hints.get(p.name, Any))
        default_repr = None if p.default is inspect.Parameter.empty else repr(p.default)
        description, constraints = _param_doc(schema_props.get(p.name, {}))
        params.append(
            Param(
                name=p.name,
                type_repr=type_repr,
                default_repr=default_repr,
                description=description,
                constraints=constraints,
            )
        )
    return_type = hints.get("return", Any)
    return ToolView(
        name=tool_fn.__name__,
        docstring=inspect.getdoc(tool_fn) or "",
        params=params,
        return_type=return_type,
        return_repr=imports.render_type(return_type),
    )


# ── Body rendering ───────────────────────────────────────────────────────────


def _list_inner_basemodel(t: Any) -> type[BaseModel] | None:
    if get_origin(t) is list:
        (inner,) = get_args(t) or (None,)
        if isinstance(inner, type) and issubclass(inner, BaseModel):
            return inner
    return None


def _union_basemodel(t: Any) -> type[BaseModel] | None:
    """For an ``A | B`` return type, the single BaseModel arm (or None).

    Tools that return a model OR a content block (e.g. ``WebpageContent | Image``)
    collapse to the model for the scripted facade — non-model arms (images) can't
    be consumed by a scripted strategy and surface as a ScriptToolError when the
    parse fails.
    """
    if get_origin(t) not in (UnionType, typing.Union):
        return None
    models = [a for a in get_args(t) if isinstance(a, type) and issubclass(a, BaseModel)]
    return models[0] if len(models) == 1 else None


def _build_args(params: list[Param], imports: Imports) -> str:
    """Render the args-dict construction.

    Required params land in the initial dict literal; defaulted params are added
    only when the caller's value differs from the default — so the wire payload
    matches what someone would hand-write and the server's own defaults still
    apply when a kwarg is omitted.
    """
    if not params:
        return "args: dict[str, Any] = {}"

    required = [p for p in params if p.required]
    defaulted = [p for p in params if not p.required]

    literal = "{" + ", ".join(f'"{p.name}": {p.name}' for p in required) + "}"
    if not defaulted:
        return f"args: dict[str, Any] = {literal}"

    imports.add("typing", "Any")
    lines = [f"args: dict[str, Any] = {literal}"]
    for p in defaulted:
        lines.append(f"if {_default_check(p)}:")
        lines.append(f'    args["{p.name}"] = {p.name}')
    return "\n".join(lines)


def _default_check(p: Param) -> str:
    """Render the 'value differs from default' predicate idiomatically.

    Avoids `!= None` / `!= False` comparisons that trip ruff (E711/E712), and
    falls back to plain inequality for everything else.
    """
    match p.default_repr:
        case "None":
            return f"{p.name} is not None"
        case "False":
            return p.name
        case "True":
            return f"not {p.name}"
        case _:
            return f"{p.name} != {p.default_repr}"


def _strict_body(view: ToolView, imports: Imports) -> str:
    """Body for the strict ``X(...)`` method — calls ScriptContext.call_tool."""
    args_setup = _build_args(view.params, imports)

    direct_model = (
        view.return_type
        if (isinstance(view.return_type, type) and issubclass(view.return_type, BaseModel))
        else _union_basemodel(view.return_type)
    )
    if direct_model is not None:
        model = imports.render_class(direct_model)
        return (
            f"{args_setup}\n"
            f"return await self._ctx.call_tool(\n"
            f"    {view.name!r},\n"
            f"    args,\n"
            f"    response_model={model},\n"
            f")"
        )

    inner = _list_inner_basemodel(view.return_type)
    if inner is not None:
        model = imports.render_class(inner)
        return (
            f"{args_setup}\n"
            f"raw = await self._ctx.call_tool({view.name!r}, args)\n"
            f"return [{model}.model_validate(item) for item in raw]"
        )

    if view.return_type is str:
        return (
            f"{args_setup}\n"
            f"raw = await self._ctx.call_tool({view.name!r}, args)\n"
            f"return raw if isinstance(raw, str) else str(raw)"
        )

    imports.add("typing", "cast")
    return (
        f"{args_setup}\n"
        f"raw = await self._ctx.call_tool({view.name!r}, args)\n"
        f"return cast({view.return_repr}, raw)"
    )


def _try_body(view: ToolView) -> str:
    """Body for the ``try_X(...)`` variant — wraps the strict call with error handling.

    Emits a failure message that includes the (length-bounded) repr of each
    argument, so kalshi-style ticker context comes free without a `label=`
    parameter on every method.
    """
    forwarded = ", ".join(f"{p.name}={p.name}" for p in view.params)
    args_fragment = ", ".join(f"{p.name}={{_short_repr({p.name})}}" for p in view.params)
    return (
        f"try:\n"
        f"    return await self.{view.name}({forwarded})\n"
        f"except ScriptToolError as e:\n"
        f'    await self._ctx.emit_text(f"{view.name}({args_fragment}) failed: {{e}}")\n'
        f"    return None"
    )


# ── Method rendering ─────────────────────────────────────────────────────────


def _format_docstring(text: str) -> str:
    """Render *text* as a triple-quoted docstring (no leading indent)."""
    if not text:
        return '""""""'
    text = text.strip()
    if "\n" not in text:
        return f'"""{text}"""'
    return f'"""{text}\n"""'


def _strict_docstring(view: ToolView) -> str:
    """Function docstring + a ``Parameters:`` block built from JSON Schema metadata."""
    param_lines: list[str] = []
    for p in view.params:
        if not p.description and not p.constraints:
            continue
        line = f"    {p.name}:"
        if p.description:
            line += " " + p.description.strip()
        if p.constraints:
            line += f" ({', '.join(p.constraints)})"
        param_lines.append(line)

    if not param_lines:
        return _format_docstring(view.docstring)

    base = view.docstring.strip()
    body = (base + "\n\n" if base else "") + "Parameters:\n" + "\n".join(param_lines)
    return f'"""{body}\n"""'


def _render_method(name: str, args: str, return_type: str, docstring: str, body: str) -> str:
    """Assemble one async method, indented for placement inside a class body."""
    body_block = textwrap.indent(f"{docstring}\n{body}", "    ")
    return textwrap.indent(f"async def {name}({args}) -> {return_type}:\n{body_block}", "    ")


def _strict_method(view: ToolView, imports: Imports) -> str:
    rendered_params = [p.signature() for p in view.params]
    args = "self" if not rendered_params else "self, *, " + ", ".join(rendered_params)
    return _render_method(
        name=view.name,
        args=args,
        return_type=view.return_repr,
        docstring=_strict_docstring(view),
        body=_strict_body(view, imports),
    )


def _try_method(view: ToolView) -> str:
    extra_doc = (
        f"Try-variant of {view.name}: returns None on ScriptToolError after "
        "emitting a `<name>(<args>) failed: <reason>` text block."
    )
    rendered_params = [p.signature() for p in view.params]
    args = "self" if not rendered_params else "self, *, " + ", ".join(rendered_params)
    return _render_method(
        name=f"try_{view.name}",
        args=args,
        return_type=f"{view.return_repr} | None",
        docstring=_format_docstring(extra_doc),
        body=_try_body(view),
    )


# ── Module assembly ──────────────────────────────────────────────────────────


HEADER = """\
# AUTO-GENERATED by scripts/gen_mcp_client.py — DO NOT EDIT BY HAND.
#
# Regenerate with: uv run s gen_mcp_client
#
# Each method here mirrors an MCP tool registered in
# printer.mcp.server.register_all_tools.  Methods delegate to
# ScriptContext.call_tool so audit logging and TOOL_CALL/TOOL_RESULT
# event emission stay intact.

# ruff: noqa: E501

from __future__ import annotations
"""

MODULE_TEMPLATE = '''\
{header}

{imports}

if TYPE_CHECKING:
    from printer.scripted.base import ScriptContext


def _short_repr(value: Any, max_len: int = 50) -> str:
    """Bounded repr — keeps try_* failure messages readable when args are large."""
    s = repr(value)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


class TypedTools:
    """Typed wrapper over MCP tools — one strict method per tool, plus a ``try_*`` variant."""

    def __init__(self, ctx: ScriptContext) -> None:
        self._ctx = ctx

{methods}
'''


def render_module(tools: list[Any]) -> str:
    imports = Imports()
    imports.add("typing", "TYPE_CHECKING")
    imports.add("printer.scripted.base", "ScriptToolError")

    methods: list[str] = []
    for tool in tools:
        view = _inspect_tool(tool, imports)
        methods.append(_strict_method(view, imports))
        methods.append(_try_method(view))

    return MODULE_TEMPLATE.format(
        header=HEADER.rstrip(),
        imports=imports.render(),
        methods="\n\n".join(methods),
    )


# ── Driver ───────────────────────────────────────────────────────────────────


async def collect_tools() -> list[Any]:
    # Permissive secrets so requires=... callbacks don't filter tools out; no
    # .env, so the output doesn't depend on whose machine generated it.
    settings = Settings(
        _env_file=None,
        fmp_api_key=SecretStr("codegen-key"),
        reddit_client_id=SecretStr("codegen-key"),
        reddit_client_secret=SecretStr("codegen-key"),
        semantic_scholar_api_key=SecretStr("codegen-key"),
    )
    server = FastMCP(name="codegen")
    register_all_tools(server, settings, RunContextRegistry())
    return sorted(await server.list_tools(), key=lambda t: t.name)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="fail if the committed file is stale, changing nothing"
    )
    check = parser.parse_args().check
    tools = asyncio.run(collect_tools())
    original = OUT_PATH.read_text() if OUT_PATH.exists() else None

    OUT_PATH.write_text(render_module(tools))
    try:
        # Already inside `uv run`; call ruff directly. Both checks are fatal —
        # silent lint failures would let the generator regress unnoticed.
        # Format/fix against the real path so per-file ruff config matches.
        subprocess.run(["ruff", "format", str(OUT_PATH)], check=True, cwd=REPO_ROOT)
        subprocess.run(["ruff", "check", "--fix", str(OUT_PATH)], check=True, cwd=REPO_ROOT)
        generated = OUT_PATH.read_text()
    finally:
        if check:  # restore the tree exactly as we found it
            if original is not None:
                OUT_PATH.write_text(original)
            else:
                OUT_PATH.unlink(missing_ok=True)

    if check:
        if generated != (original or ""):
            print(
                f"ERROR: {OUT_PATH.relative_to(REPO_ROOT)} is out of date. "
                "Run `uv run s gen_mcp_client` and commit the result.",
                file=sys.stderr,
            )
            return 1
        print(f"{OUT_PATH.relative_to(REPO_ROOT)} is up to date.")
        return 0

    print(f"Wrote {OUT_PATH.relative_to(REPO_ROOT)} ({len(tools)} tools, {len(tools) * 2} methods)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
