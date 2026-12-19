"""Every call in Printer that hands a broker an order is listed here with its category, so a
new one fails this test until it's listed. The function holding a risk-checked one must call
one of RiskManager's order checks and a rejection gate, by name, on lines above it; an exit,
the close check and the gate.

A site is a reference to a broker's order method, called or handed on (the tools pass
``functools.partial(state.broker.submit_order, req)`` to the submit helper). An adapter's
own order method forwarding to its client is the implementation, not a site, and a cancel
isn't one: it takes risk off.

What the test doesn't see: a new caller of a listed function, which isn't a new site (an
agent tool calling the operator teardown would pass); a branch around the check and gate,
or a gate not handed that check's result, since it reads source order, not control flow;
and an order method named other than by a literal, or an order sent around these methods
(a raw request to an order endpoint)."""

import ast
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import printer

_SRC = Path(printer.__file__).parent

# The broker protocols' (brokers/base.py) methods that send an order: place, replace (a
# PATCH at Alpaca, not a cancel and a new order) and close.
_ORDER_METHODS = frozenset(
    {"submit_order", "submit_multileg_order", "replace_order", "close_position"}
)
_RISK_CHECKS = frozenset({"check_order", "check_multileg_order", "check_contract_order"})
_RISK_GATES = frozenset({"raise_on_risk_failure", "_check_risk_and_submit"})

# What the function holding a site of each category calls above it: one from each set.
_REQUIRED: dict[str, tuple[frozenset[str], ...]] = {
    "risk-checked": (_RISK_CHECKS, _RISK_GATES),
    # A breaker or cap must never block an exit: only the compliance block and the
    # sale of an option that covers a short apply.
    "exit": (frozenset({"check_close"}), _RISK_GATES),
    # Liquidation and session delete, from the dashboard or ctl: no limit applies.
    "operator": (),
}

_SITES = {
    "mcp/tools/market/execution.py:place_order_impl": "risk-checked",
    "mcp/tools/market/execution.py:place_spread_impl": "risk-checked",
    "mcp/tools/market/execution.py:replace_order_impl": "risk-checked",
    "mcp/tools/market/prediction.py:place_prediction_order": "risk-checked",
    "mcp/tools/market/execution.py:close_position_impl": "exit",
    "core/teardown.py:close_session_positions._close": "operator",
}

type _Site = tuple[str, ast.AST, int]


def _sites_in(node: ast.AST, rel: str, fn: ast.AST, scope: tuple[str, ...] = ()) -> Iterator[_Site]:
    """``(file:Qual.name, the function holding it, line)`` for each order site under
    ``node``, nested functions named through their parents."""
    for child in ast.iter_child_nodes(node):
        inner, inner_fn = scope, fn
        if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            inner = (*scope, child.name)
            inner_fn = fn if isinstance(child, ast.ClassDef) else child
        elif _names_order_method(child) and not (
            rel.startswith("brokers/") and len(scope) >= 2 and scope[-1] in _ORDER_METHODS
        ):
            yield f"{rel}:{'.'.join(scope)}", fn, child.lineno
        yield from _sites_in(child, rel, inner_fn, inner)


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else None


def _names_order_method(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr in _ORDER_METHODS
    # getattr(broker, "submit_order"), methodcaller("submit_order", req)
    return (
        isinstance(node, ast.Call)
        and _name(node.func) in {"getattr", "methodcaller"}
        and any(isinstance(a, ast.Constant) and a.value in _ORDER_METHODS for a in node.args)
    )


def _calls_above(fn: ast.AST, names: frozenset[str], line: int) -> bool:
    return any(
        isinstance(n, ast.Call) and _name(n.func) in names and n.lineno < line for n in ast.walk(fn)
    )


def _sites(source: str, rel: str) -> list[_Site]:
    tree = ast.parse(source)
    return list(_sites_in(tree, rel, tree))


@cache
def _src_sites() -> list[_Site]:
    return [
        site
        for path in sorted(_SRC.rglob("*.py"))
        for site in _sites(path.read_text(), path.relative_to(_SRC).as_posix())
    ]


def test_every_order_site_is_listed() -> None:
    found = {site for site, _, _ in _src_sites()}
    assert not found - set(_SITES), (
        f"Unlisted order sites {sorted(found - set(_SITES))}: route each through a risk "
        "check, or list it in _SITES with its category"
    )
    assert not set(_SITES) - found, (
        f"Listed, no longer an order site: {sorted(set(_SITES) - found)}"
    )


def test_each_site_calls_its_category_checks_above_it() -> None:
    missing = [
        f"{site} (line {line}) calls none of {sorted(names)} above it"
        for site, fn, line in _src_sites()
        if site in _SITES
        for names in _REQUIRED[_SITES[site]]
        if not _calls_above(fn, names, line)
    ]
    assert not missing, "\n".join(missing)


# Order forms an alias or indirection would hide from a call match: each must be found.
_PLANTED = """
import asyncio, functools, operator
from functools import partial as p

async def f1(broker, req): await broker.submit_order(req)
async def f2(state, req): await state.brokers["x"].submit_multileg_order(req)
async def f3(broker): send = broker.replace_order; await send("id", qty=1)
def f4(state, req): return functools.partial(state.broker.submit_order, req)
def f5(state): return p(state.broker.close_position, "X", 1)
def f6(broker): return lambda req: broker.submit_order(req)
def f7(broker): return getattr(broker, "submit_order")
def f8(): return operator.methodcaller("replace_order", "id")
async def f9(bs, rs): await asyncio.gather(*(b.submit_order(r) for b, r in zip(bs, rs)))
def f10(broker):
    async def inner(req): await broker.close_position(req)
    return inner
class F11:
    async def run(self, req): await self.broker.submit_order(req)
"""

# An adapter's order method forwards; any other function there that sends is a site, a
# module-level helper named for an order method included.
_ADAPTER = """
class Broker:
    async def submit_order(self, req): return await self._client.submit_order(req)
    async def exercise(self, req): return await self._client.submit_order(req)
async def submit_order(client, req): return await client.submit_order(req)
"""

# A check below the site, and a check with no gate.
_UNGATED = """
async def late(state, req):
    await state.broker.submit_order(req)
    await raise_on_risk_failure(state.risk.check_order(req))
async def ignored(state, req):
    state.risk.check_order(req)
    await state.broker.submit_order(req)
"""


def test_hidden_and_unchecked_order_sites_are_found() -> None:
    planted = {*(f"p.py:f{i}" for i in range(1, 10)), "p.py:f10.inner", "p.py:F11.run"}
    assert {site for site, _, _ in _sites(_PLANTED, "p.py")} == planted
    assert [site for site, _, _ in _sites(_ADAPTER, "brokers/b.py")] == [
        "brokers/b.py:Broker.exercise",
        "brokers/b.py:submit_order",
    ]
    ungated = _sites(_UNGATED, "p.py")
    assert [site for site, _, _ in ungated] == ["p.py:late", "p.py:ignored"]
    for _, fn, line in ungated:
        assert not all(_calls_above(fn, names, line) for names in _REQUIRED["risk-checked"])
