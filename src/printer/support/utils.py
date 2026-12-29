"""Shared utility functions."""

import asyncio
import inspect
import re
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_FLOOR, Decimal
from functools import lru_cache
from typing import Annotated, Any, Literal, overload

from pydantic import ValidationError
from pydantic.functional_serializers import PlainSerializer
from pydantic_core import ErrorDetails

from printer.support.types import OptionType

ZERO = Decimal("0")
ONE = Decimal("1")
AGGREGATE_SESSION_ID = "__aggregate__"
DATETIME_FORMAT_FULL = "%A, %Y-%m-%d %H:%M %Z"

DEFAULT_FANOUT_LIMIT = 10  # start high to preserve parallelism; tighten only if rate limits recur


def format_validation_error(exc: Exception) -> str:
    """Clean, human-readable message extracted from a caught exception.

    Strips Pydantic's wrapper (``N validation error for X`` header, the
    ``[type=…, input_value=…]`` dump, and the ``errors.pydantic.dev`` link) from a
    ``ValidationError``, surfacing only the validator message(s). Pydantic prepends
    ``Value error,`` to messages raised from validators — that prefix is dropped too,
    while the field location is kept for built-in type errors. Non-pydantic
    exceptions (plain ``ValueError``/``KeyError``) pass through unchanged.
    """
    if isinstance(exc, ValidationError):
        return format_error_details(exc.errors(include_url=False, include_input=False))
    return str(exc)


def format_error_details(errors: Sequence[ErrorDetails]) -> str:
    """Pydantic error details as ``loc: msg`` clauses joined by ``"; "``, with the
    ``Value error,`` prefix validators get dropped."""
    parts = []
    for err in errors:
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def error_text(exc: BaseException) -> str:
    """The exception's message, or its type name when the message is empty (as an
    httpx timeout's is)."""
    return str(exc) or type(exc).__name__


# Symbol-shape primitives live here (not in broker modules) so low-level code
# — domain models, virtual_book — can route by symbol shape without creating
# a cycle against the broker registry.  Prediction classification goes through
# ``printer.brokers.classify_symbol`` instead.
def is_crypto_symbol(symbol: str) -> bool:
    """Crypto pair convention: ``BASE/QUOTE`` (e.g. ``BTC/USD``)."""
    return "/" in symbol


_OCC_RE = re.compile(r"^[A-Z][A-Z0-9]{0,5}\d{6}[CP]\d{8}$")
# A stock ticker and its one-letter share class (BRK.B, or BRK-B as screeners print it).
_SHARE_CLASS = re.compile(r"([A-Z]{1,5})[.-]([A-Z])")


@lru_cache(maxsize=4096)
def is_options_symbol(symbol: str) -> bool:
    """OCC option symbol convention: ROOT(1-6, leading alpha + alphanum) + YYMMDD + C/P + STRIKE(8).

    Examples: ``SPY250127C00608000`` (standard), ``AAPL7250117C00160000``
    (adjusted root after a corporate action).  Class-share equities use
    ``.`` (BRK.B, BF.B) so don't collide.

    Date is fully validated (rejects e.g. ``SPY250230C00608000`` for Feb 30)
    so the implicit ``is_options_symbol(s) ⟹ parse_occ(s) won't raise``
    contract holds for callers like ``_format_positions``.

    Cached: called many times per cycle (vbook fills, prompt rendering,
    risk allowlist key resolution, position formatting).
    """
    if not _OCC_RE.match(symbol):
        return False
    yy, mm, dd = int(symbol[-15:-13]), int(symbol[-13:-11]), int(symbol[-11:-9])
    try:
        date(2000 + yy, mm, dd)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=4096)
def parse_occ(symbol: str) -> tuple[str, date, OptionType, Decimal]:
    """Parse an OCC option symbol into (underlying, expiry, type, strike).

    Format: ROOT(1-6 alphanum, leading alpha) + YYMMDD + C/P + STRIKE(8 digits, price * 1000).
    Example: ``SPY250127C00608000`` -> ('SPY', date(2025, 1, 27), OptionType.CALL, Decimal('608')).
    Raises ValueError if the symbol doesn't match the OCC shape.
    """
    if not is_options_symbol(symbol):
        msg = f"Not an OCC option symbol: {symbol!r}"
        raise ValueError(msg)
    # OCC is right-aligned: last 15 chars are YYMMDD(6) + C/P(1) + STRIKE(8). Root is the rest.
    tail = symbol[-15:]
    underlying = symbol[:-15]
    yy, mm, dd = int(tail[0:2]), int(tail[2:4]), int(tail[4:6])
    expiry = date(2000 + yy, mm, dd)
    option_type = OptionType.CALL if tail[6] == "C" else OptionType.PUT
    strike = Decimal(tail[7:]) / Decimal(1000)
    return underlying, expiry, option_type, strike


def underlying_symbol(symbol: str) -> str:
    """Return the underlying ticker for an OCC option, or the symbol itself."""
    if is_options_symbol(symbol):
        return parse_occ(symbol)[0]
    return symbol


def symbols_list(symbols_param: str | None) -> list[str]:
    """Split a comma-separated symbols string into a clean list."""
    if not symbols_param:
        return []
    return [s.strip() for s in symbols_param.split(",") if s.strip()]


def symbol_list_key(symbol: str) -> str:
    """Uppercased key for symbol allow/block/restricted-list matching: a list
    entry and an order's symbol match when their keys are equal.

    OCC option symbols collapse to their underlying, and adjusted OCC roots
    (``AAPL7`` after a corporate action) collapse to the plain company ticker
    — equity tickers never end in digits, so the strip only touches option
    roots. A crypto pair drops its slash, so ``BTC/USD`` and the broker's
    older ``BTCUSD`` are one key. A share class drops its dot or dash, as its
    OCC root does: ``BRK.B``, ``BRK-B`` and options on ``BRKB`` are one key.
    Prediction tickers pass through unchanged.
    """
    sym = symbol.upper()
    if is_options_symbol(sym):
        return parse_occ(sym)[0].rstrip("0123456789")
    if share_class := _SHARE_CLASS.fullmatch(sym):
        return share_class[1] + share_class[2]
    return sym.replace("/", "")


def symbol_list_keys(symbols: Iterable[str]) -> frozenset[str]:
    """``symbol_list_key`` of each entry of an allow/block/restricted list."""
    return frozenset(symbol_list_key(s) for s in symbols)


@overload
def position_unit_price(symbol: str, price: Decimal) -> Decimal: ...


@overload
def position_unit_price(symbol: str, price: None) -> None: ...


@overload
def position_unit_price(symbol: str, price: Decimal | None) -> Decimal | None: ...


def position_unit_price(symbol: str, price: Decimal | None) -> Decimal | None:
    """Convert a broker-quoted per-share price to per-position-unit price.

    For options, multiplies by the 100-share contract multiplier so the
    virtual book stores premium notional (dollars per contract).  For stocks,
    crypto, and prediction symbols, returns the price unchanged.

    Centralized here so every site that records a fill or computes value
    math from a broker price gets the multiplier without remembering to.
    """
    if price is None:
        return None
    if is_options_symbol(symbol):
        return price * Decimal(100)
    return price


@overload
def share_price(symbol: str, price: Decimal) -> Decimal: ...


@overload
def share_price(symbol: str, price: None) -> None: ...


@overload
def share_price(symbol: str, price: Decimal | None) -> Decimal | None: ...


def share_price(symbol: str, price: Decimal | None) -> Decimal | None:
    """Inverse of position_unit_price — convert per-position-unit back to per-share.

    Use when reading a stored per-position-unit price (OrderLog/FillEvent) to show
    or re-submit it as the broker-quoted per-share value — agent and dashboard
    renderings, or RiskManager.check_order, which re-applies the multiplier internally.
    """
    if price is None:
        return None
    if is_options_symbol(symbol):
        return price / Decimal(100)
    return price


def ensure_utc(dt: datetime | str) -> datetime:
    """Ensure a datetime is timezone-aware UTC.

    Accepts datetime objects and ISO-format strings (as returned by the Alpaca REST API).
    Raises ValueError on naive datetimes — callers at external boundaries
    (agent output, YAML) should explicitly handle naive values before calling.
    """
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        raise ValueError(f"Naive datetime {dt!r} — use datetime.now(UTC) instead of datetime.now()")
    return dt.astimezone(UTC)


def generate_id() -> str:
    """Generate a 12-character hex ID."""
    return uuid.uuid4().hex[:12]


def to_decimal(value: object) -> Decimal:
    """Convert a value to Decimal via str() — safe for float types."""
    return Decimal(str(value))


def safe_decimal(v: object) -> Decimal:
    """Convert to Decimal, treating None/empty as ZERO."""
    if v is None or v == "":
        return ZERO
    return Decimal(str(v))


def opt_decimal(v: Any) -> Decimal | None:
    """Convert to Decimal if not None/empty, otherwise return None."""
    if v is None or v == "":
        return None
    return to_decimal(v)


def dec_str(d: Decimal) -> str:
    """Format Decimal without trailing zeros or scientific notation."""
    if not d.is_finite():
        raise ValueError(f"Cannot format non-finite Decimal: {d}")
    normalized = d.normalize()
    return format(normalized, "f") if normalized else "0"


Dec = Annotated[Decimal, PlainSerializer(dec_str, return_type=str, when_used="json")]


def floor_dollars(amount: Decimal) -> str:
    """*amount* in whole dollars, rounded down: 1677.78 -> "$1,677". A limit never
    reads above the enforced value, nor usage above a limit it is under."""
    return f"${amount.quantize(Decimal(1), rounding=ROUND_FLOOR):,}"


_STORED_SYSTEM_PREFIX = "[SYSTEM]\n"
_STORED_USER_SEPARATOR = "\n\n---\n\n[USER]\n"


def format_stored_prompt(system: str, user: str) -> str:
    """Format a system + user prompt for database storage."""
    return f"{_STORED_SYSTEM_PREFIX}{system}{_STORED_USER_SEPARATOR}{user}"


def split_stored_prompt(stored: str) -> tuple[str, str]:
    """``(system, user)`` from a prompt written by :func:`format_stored_prompt`."""
    system, separator, user = stored.removeprefix(_STORED_SYSTEM_PREFIX).partition(
        _STORED_USER_SEPARATOR
    )
    if not separator:
        msg = "Not a stored system + user prompt"
        raise ValueError(msg)
    return system, user


def format_age(dt: datetime, now: datetime | None = None, *, compact: bool = False) -> str:
    """Elapsed time since *dt*, e.g. ``"5m ago"`` (clamped at 0 for future stamps)."""
    if now is None:
        now = datetime.now(UTC)
    return format_duration(max(int((now - dt).total_seconds()), 0), suffix=" ago", compact=compact)


def format_duration(seconds: int, *, suffix: str = "", compact: bool = False) -> str:
    """Format elapsed seconds into a compact human-readable string.

    *suffix* is appended to the result (e.g. " ago").  Pass ``suffix=""``
    for a bare duration like "5m".  When *compact* is set, only the leading
    unit is shown ("1h 15m" → "1h", "2w 3d" → "2w") — for space-constrained
    displays where the largest unit is enough.
    """
    if seconds < 120:
        return f"{seconds}s{suffix}"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m{suffix}"
    hours = minutes // 60
    if hours < 24:
        if compact:
            return f"{hours}h{suffix}"
        remaining_minutes = minutes % 60
        return f"{hours}h {remaining_minutes}m{suffix}"
    days = hours // 24
    if days < 7:
        if compact:
            return f"{days}d{suffix}"
        return f"{days}d {hours % 24}h{suffix}"
    weeks = days // 7
    remaining_days = days % 7
    if remaining_days and not compact:
        return f"{weeks}w {remaining_days}d{suffix}"
    return f"{weeks}w{suffix}"


def validate_regex_patterns(v: list[str]) -> list[str]:
    """Validate that all strings in *v* are valid regex patterns."""
    for pattern in v:
        try:
            re.compile(pattern)
        except re.error as e:
            msg = f"Invalid regex pattern {pattern!r}: {e}"
            raise ValueError(msg) from e
    return v


def clamp(value: int, *, lo: int = 1, hi: int = 50) -> int:
    """Clamp an integer to [lo, hi] — prevents negative or excessive values."""
    return max(lo, min(value, hi))


def pluralize(n: int, word: str, plural: str | None = None) -> str:
    """Return ``"<n> <word>"`` with a trailing 's' on the noun when n != 1."""
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def pnl_fraction(pnl: Decimal, qty: Decimal, entry_price: Decimal) -> Decimal:
    """P&L as a fraction of the entry's basis, ZERO without one. The basis is
    unsigned, so the sign follows P&L — a winning credit spread (negative net
    premium) reads positive."""
    basis = abs(qty * entry_price)
    return pnl / basis if basis else ZERO


def percent(ratio: Decimal) -> Decimal:
    """A ratio as a 2-dp percent: 0.0525 → 5.25."""
    return (ratio * 100).quantize(Decimal("0.01"))


def pnl_pct(pnl: Decimal, qty: Decimal, entry_price: Decimal) -> Decimal:
    """P&L as a 2-dp percent of the entry's basis."""
    return percent(pnl_fraction(pnl, qty, entry_price))


def make_cached_fetcher[T](
    items: list[T],
    key_fn: Callable[[T], str],
    fallback_fn: Callable[[str], Awaitable[T]],
) -> Callable[[str], Awaitable[T]]:
    """Build a fetcher that checks a pre-loaded cache before calling fallback_fn,
    and keeps what that returns.

    Useful for reconciliation flows that batch-fetch all orders up front,
    then look up individual orders by ID with a cache-first strategy.
    """
    cache: dict[str, T] = {key_fn(item): item for item in items}

    async def fetch(item_id: str) -> T:
        if item_id not in cache:
            cache[item_id] = await fallback_fn(item_id)
        return cache[item_id]

    return fetch


@overload
async def gather_bounded[T](
    aws: Iterable[Awaitable[T]],
    *,
    limit: int = ...,
    return_exceptions: Literal[False] = ...,
) -> list[T]: ...
@overload
async def gather_bounded[T](
    aws: Iterable[Awaitable[T]],
    *,
    limit: int = ...,
    return_exceptions: Literal[True],
) -> list[T | BaseException]: ...
async def gather_bounded[T](
    aws: Iterable[Awaitable[T]],
    *,
    limit: int = DEFAULT_FANOUT_LIMIT,
    return_exceptions: bool = False,
) -> list[T] | list[T | BaseException]:
    """Run awaitables concurrently with at most ``limit`` in flight at once.

    Order-preserving like ``asyncio.gather``. Caps pathological bursts (dozens of
    per-item broker calls fanned out at once) so they can't trip provider rate
    limits — the limit is a ceiling, not a target.
    """
    sem = asyncio.Semaphore(limit)

    async def _run(a: Awaitable[T]) -> T:
        async with sem:
            return await a

    def _start(a: Awaitable[T]) -> asyncio.Task[T]:
        task = asyncio.create_task(_run(a))
        if inspect.iscoroutine(a):
            # A task cancelled while queued never starts *a*: close it, or it is
            # reported as never awaited. Closing a finished coroutine does nothing.
            task.add_done_callback(lambda _: a.close())
        return task

    return await asyncio.gather(*(_start(a) for a in aws), return_exceptions=return_exceptions)


async def gather_or_cancel[T](
    calls: Iterable[Callable[[], Awaitable[T]]], *, limit: int = DEFAULT_FANOUT_LIMIT
) -> list[T]:
    """Run *calls* with at most ``limit`` in flight; the first failure cancels the rest.

    For all-or-nothing fan-outs (reads whose results are only useful together) —
    ``gather_bounded`` leaves the others running for a result nobody reads. Takes
    zero-arg callables so calls still queued for a slot when it cancels never start.
    """
    sem = asyncio.Semaphore(limit)

    async def _run(call: Callable[[], Awaitable[T]]) -> T:
        async with sem:
            return await call()

    tasks = [asyncio.create_task(_run(c)) for c in calls]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        await cancel_and_gather(*tasks)
        raise


async def gather_by_key[K, T](calls: Mapping[K, Awaitable[T]]) -> dict[K, T | BaseException]:
    """Await every call concurrently; each key maps to its result or the exception it raised."""
    results = await asyncio.gather(*calls.values(), return_exceptions=True)
    return dict(zip(calls, results, strict=True))


async def cancel_and_gather(*tasks: asyncio.Task[Any] | None) -> None:
    """Cancel *tasks* and wait for them to unwind, ignoring None and their errors.

    For teardown paths that abandon in-flight work: the results are already
    unwanted, so a task that fails while cancelling shouldn't mask the error
    that triggered the teardown.
    """
    present = [t for t in tasks if t is not None]
    for t in present:
        t.cancel()
    # Includes already-done tasks: gathering them retrieves any exception they
    # finished with, which otherwise surfaces as "Task exception was never
    # retrieved" at GC.
    await asyncio.gather(*present, return_exceptions=True)
