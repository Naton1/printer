"""The demo's story: four sessions of the example strategies over the weeks before
a given moment, every price, order and line of agent text invented.

Results are small and mixed on purpose (two sessions up a little, two down a
little, the total near flat), so no picture of the demo reads as a claim that
Printer makes money. The same moment and seed always tell the same story.
"""

from __future__ import annotations

import random
import uuid
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Literal

from printer.brokers.alpaca.fees import estimate_usd_fee
from printer.config import effective_risk_limits
from printer.core.cycle import cycle_risk_limits
from printer.core.risk import RejectionKind, RiskCheckResult, RiskManager
from printer.core.strategy import load_strategy
from printer.core.virtual_book import session_order_prefix
from printer.dashboard.formatters import fmt_decimal
from printer.demo.settings import DemoSettings
from printer.support.types import MarketType, TradingMode
from printer.support.utils import pluralize
from printer.trading.models import (
    OrderRequest,
    OrderSide,
    OrderType,
    Position,
    TimeInForce,
    build_strategy_account,
)
from printer.trading.prediction import MarketResult
from printer.trading.sessions import ET

SEED = 20261218
# The harnesses' own web search, Claude's and GPT's: it reaches the agent log, not the
# MCP tool calls.
NATIVE_TOOLS = frozenset({"WebSearch", "web_search"})
# An order fills this long into the cycle that places it; prices are pinned there.
FILL_DELAY = timedelta(minutes=4)
# Prices stop moving this long before now, so the last snapshots read what the live
# marks do.
SETTLE = timedelta(minutes=5)

_ZERO = Decimal(0)
_CENT = Decimal("0.01")
BUY, SELL = OrderSide.BUY, OrderSide.SELL


# ── What the seed writes ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Refusal:
    """An order the risk manager refused: the request the order tool built and the
    check's verdict."""

    request: OrderRequest
    verdict: RiskCheckResult

    @property
    def message(self) -> str:
        """What the agent got back, in the order tool's words."""
        return f"Risk check failed: {self.verdict.reason}"


@dataclass(frozen=True)
class Call:
    """One tool call: its arguments and a short result, or the refusal it got in
    place of one; then what the agent wrote before its next step, if anything."""

    tool: str
    args: Mapping[str, object]
    result: str
    subagent: str = ""
    refused: Refusal | None = None
    then: str = ""


@dataclass(frozen=True)
class Order:
    """An order a cycle placed: filled at ``fill`` a ``FILL_DELAY`` in, or resting at
    ``limit`` until ``canceled_at`` (never, when None)."""

    symbol: str
    side: OrderSide
    qty: Decimal
    fill: Decimal | None
    fee: Decimal = _ZERO
    limit: Decimal | None = None
    thesis: str | None = None
    invalidation: str | None = None
    canceled_at: datetime | None = None
    # The broker's id, when a later call names the order; otherwise the seed picks one.
    id: str | None = None

    @property
    def order_type(self) -> str:
        return "limit" if self.limit is not None else "market"


@dataclass(frozen=True)
class Check:
    """One watcher check; ``fired`` is the reason when it woke the agent."""

    at: datetime
    summary: str
    fired: str | None = None


@dataclass(frozen=True)
class Watch:
    """A watcher a cycle armed, its price triggers ``(symbol, "below"|"above",
    level)``, and the checks it ran before the next cycle."""

    prompt: str
    symbols: tuple[str, ...]
    baseline: str
    poll_seconds: int
    triggers: tuple[tuple[str, Literal["above", "below"], Decimal], ...]
    checks: tuple[Check, ...]


@dataclass(frozen=True)
class Tokens:
    """A run's token counts; the seed prices them at list price."""

    input: int
    output: int
    cache_read: int
    cache_write: int


@dataclass
class Cycle:
    """One agent cycle. ``error`` marks a failed one, which reports nothing."""

    at: datetime
    summary: str
    plan: str
    thinking: str
    calls: tuple[Call, ...]
    wake: datetime
    tokens: Tokens
    minutes: int = 6
    orders: tuple[Order, ...] = ()
    notes: tuple[tuple[str, str], ...] = ()
    watch: Watch | None = None
    wake_reason: str | None = None
    error: str | None = None
    feedback: tuple[str, str] | None = None

    @property
    def ended(self) -> datetime:
        return self.at + timedelta(minutes=self.minutes, seconds=25)


@dataclass(frozen=True)
class Settlement:
    at: datetime
    symbol: str
    price: Decimal
    result: MarketResult


@dataclass(frozen=True)
class Memory:
    """A light-dream revision of the running memory."""

    at: datetime
    content: str


@dataclass(frozen=True)
class Review:
    """A deep-dream review, delivered to the first cycle after it ends."""

    at: datetime
    minutes: int
    reason: str
    assessment: str
    learnings: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class Screen:
    at: datetime
    approved: bool
    reason: str


class PricePath:
    """A symbol's price over the story: straight lines between knots. A US stock's
    holds still while its market is closed."""

    def __init__(
        self, knots: Sequence[tuple[datetime, Decimal]], places: int, *, stock: bool = False
    ) -> None:
        ordered = sorted(knots)
        self._times = [t for t, _ in ordered]
        self._prices = [p for _, p in ordered]
        self._quantum = Decimal(1).scaleb(-places)
        self._stock = stock

    def at(self, t: datetime) -> Decimal:
        if self._stock:
            t = _market_time(t)
        i = bisect_right(self._times, t)
        if i == 0:
            return self._prices[0]
        if i == len(self._times):
            return self._prices[-1]
        t0, t1 = self._times[i - 1], self._times[i]
        p0, p1 = self._prices[i - 1], self._prices[i]
        frac = Decimal((t - t0) / (t1 - t0))
        return (p0 + (p1 - p0) * frac).quantize(self._quantum, ROUND_HALF_UP)


@dataclass
class SessionStory:
    """One session: its strategy, cycles and the rows around them."""

    id: str
    strategy: str
    started: datetime
    cycles: list[Cycle]
    paths: dict[str, PricePath]
    snapshot_every: timedelta
    # The capital its sizes and reports assume: its strategy file's.
    allocation: Decimal
    stopped: datetime | None = None
    settlements: list[Settlement] = field(default_factory=list)
    messages: list[tuple[datetime, str]] = field(default_factory=list)
    memories: list[Memory] = field(default_factory=list)
    review: Review | None = None
    screens: list[Screen] = field(default_factory=list)


@dataclass(frozen=True)
class Finding:
    severity: str
    category: str
    session: SessionStory
    finding: str
    evidence: str
    recommendation: str
    outcome: tuple[str, str] | None = None


@dataclass(frozen=True)
class OpsRun:
    at: datetime
    minutes: int
    assessment: str
    findings: tuple[Finding, ...] = ()


@dataclass
class Story:
    now: datetime
    sessions: list[SessionStory]
    ops_runs: list[OpsRun]

    def marks(self) -> dict[str, Decimal]:
        """Every symbol's price at the story's end, which the demo quotes."""
        return {sym: path.at(self.now) for s in self.sessions for sym, path in s.paths.items()}


# ── Calendar ─────────────────────────────────────────────────────────────────

_FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}
# Each cycle has finished this long before the story's end.
_LEAD = timedelta(minutes=20)
_STOCK_SLOTS = ((9, 41), (12, 16), (15, 32))


def _trades(day: date) -> bool:
    """A US equity session day: a weekday, not a fixed-date holiday or Thanksgiving."""
    thanksgiving = day.month == 11 and day.weekday() == 3 and 22 <= day.day <= 28
    return day.weekday() < 5 and (day.month, day.day) not in _FIXED_HOLIDAYS and not thanksgiving


def _et(day: date, hour: int, minute: int) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=ET).astimezone(UTC)


def _market_time(t: datetime) -> datetime:
    """The latest moment at or before *t* inside a US equity session (9:30 to 16:00 ET)."""
    local = t.astimezone(ET)
    day = local.date()
    if _trades(day) and local.time() >= time(9, 30):
        return min(t, _et(day, 16, 0))
    day -= timedelta(days=1)
    while not _trades(day):
        day -= timedelta(days=1)
    return _et(day, 16, 0)


class _StockDays:
    """Trading days counted back from the latest one with a cycle behind ``now``."""

    def __init__(self, now: datetime) -> None:
        self.now = now
        days: list[date] = []
        day = now.astimezone(ET).date()
        while len(days) < 25:
            if _trades(day) and _et(day, *_STOCK_SLOTS[0]) <= now - _LEAD:
                days.append(day)
            day -= timedelta(days=1)
        self.days = days

    def slot(self, back: int, i: int) -> datetime:
        return _et(self.days[back], *_STOCK_SLOTS[i])

    def slots(self, first_back: int, last_back: int = 0) -> list[datetime]:
        return [
            self.slot(back, i)
            for back in range(first_back, last_back - 1, -1)
            for i in range(len(_STOCK_SLOTS))
            if self.slot(back, i) <= self.now - _LEAD
        ]

    def next_slot(self, after: datetime) -> datetime:
        """The first slot past *after*."""
        day = after.astimezone(ET).date()
        while True:
            if _trades(day):
                for hm in _STOCK_SLOTS:
                    if (t := _et(day, *hm)) > after:
                        return t
            day += timedelta(days=1)


def _daily(now: datetime, start: datetime, *hm: tuple[int, int]) -> list[datetime]:
    """Every day's slots at the given ET times from *start* until ``now``."""
    out: list[datetime] = []
    day = start.astimezone(ET).date()
    while _et(day, 0, 0) <= now:
        out += [t for h, m in hm if start <= (t := _et(day, h, m)) <= now - _LEAD]
        day += timedelta(days=1)
    return out


def _ops_times(now: datetime) -> list[datetime]:
    """The nightly ops reviews over the story, oldest first."""
    today = now.astimezone(ET).date()
    times = (_et(today - timedelta(days=d), 2, 15) for d in range(12, -1, -1))
    return [t for t in times if t < now - timedelta(hours=1)]


# ── Prices, fees, tokens ─────────────────────────────────────────────────────


def _path(
    knots: Sequence[tuple[datetime, str]],
    noise_at: Sequence[datetime],
    rng: random.Random,
    *,
    swing: float,
    places: int,
    stock: bool = False,
) -> PricePath:
    """Straight lines through *knots*, with a wiggle of up to ±*swing* at each
    *noise_at* time not within a day of a knot."""
    base = PricePath([(t, Decimal(p)) for t, p in knots], places, stock=stock)
    explicit = [t for t, _ in knots]
    wiggles = [
        (t, base.at(t) * Decimal(1 + rng.uniform(-swing, swing)))
        for t in noise_at
        if all(abs(t - k) > timedelta(hours=20) for k in explicit)
    ]
    return PricePath([*((t, Decimal(p)) for t, p in knots), *wiggles], places, stock=stock)


def _alpaca_fee(market: MarketType, side: OrderSide, qty: Decimal, price: Decimal) -> Decimal:
    """Alpaca's fee in USD as Printer estimates it (a crypto buy's is taken in coin)."""
    fee = estimate_usd_fee(market, filled_qty=qty, filled_avg_price=price, side=side)
    if fee is None:
        raise ValueError(f"No fee estimate for {qty} at {price}")
    return fee


def _contract_fee(qty: Decimal, price: Decimal) -> Decimal:
    """The exchange's fee: 7% of contracts * price * (1 - price), up to the cent."""
    return (Decimal("0.07") * qty * price * (1 - price)).quantize(_CENT, ROUND_CEILING)


def _tokens(rng: random.Random, calls: int, *, heavy: bool = True) -> Tokens:
    """A cycle's usage: many turns over a long cached prompt, more for each call."""
    scale = 1.0 if heavy else 0.3
    return Tokens(
        input=int(rng.uniform(60_000, 140_000) * scale) + 8_000 * calls,
        output=int(rng.uniform(8_000, 18_000) * scale) + 1_500 * calls,
        cache_read=int(rng.uniform(2_200_000, 3_600_000) * scale) + 250_000 * calls,
        cache_write=int(rng.uniform(90_000, 160_000) * scale),
    )


def _days(t: datetime, days: int) -> dict[str, object]:
    """A calendar call's arguments: the *days* from *t*'s date in New York."""
    start = t.astimezone(ET).date()
    return {"from_date": start.isoformat(), "to_date": (start + timedelta(days=days)).isoformat()}


def _order_id(label: str) -> str:
    """A broker order id, the same on every run."""
    return str(uuid.UUID(int=random.Random(f"{SEED}-{label}").getrandbits(128), version=4))


def _pct(now: Decimal, then: Decimal) -> str:
    return f"{(now / then - 1) * 100:+.1f}%"


def _signed(x: Decimal) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


class _Book:
    """What a session holds while its story is written, from its orders' fills,
    priced on the story's *paths*."""

    def __init__(self, allocation: Decimal, paths: Mapping[str, PricePath]) -> None:
        self.allocation = allocation
        self.paths = paths
        self.held: dict[str, tuple[Decimal, Decimal]] = {}
        self.realized = _ZERO
        # Each holding's thesis and exit, as its entry wrote them.
        self.reasons: dict[str, str] = {}
        # Limit orders placed without a fill, canceled or not.
        self.resting: list[Order] = []

    def apply(self, order: Order) -> None:
        if order.fill is None:
            self.resting.append(order)
            return
        self.realized -= order.fee
        qty, avg = self.held.get(order.symbol, (_ZERO, _ZERO))
        if order.side is BUY:
            total = qty + order.qty
            self.held[order.symbol] = (total, (qty * avg + order.qty * order.fill) / total)
            if order.thesis:
                self.reasons[order.symbol] = f"{order.thesis} Out: {order.invalidation}"
            return
        self.realized += order.qty * (order.fill - avg)
        if (left := qty - order.qty) > 0:
            self.held[order.symbol] = (left, avg)
        else:
            del self.held[order.symbol]

    def positions_note(self) -> str:
        """The positions note an agent keeps: each holding, why, and its exit."""
        lines = [
            f"{sym} {qty.normalize()} @ {avg:,.2f}: {self.reasons.get(sym, '')}".rstrip(": ")
            for sym, (qty, avg) in self.held.items()
        ]
        return "\n".join(lines) or "Flat."

    def settle(self, settlement: Settlement) -> Decimal:
        """Close the contract at its settlement price; returns its P&L."""
        qty, avg = self.held.pop(settlement.symbol)
        pnl = qty * (settlement.price - avg)
        self.realized += pnl
        return pnl

    def since(self, symbol: str, t: datetime) -> str:
        """A holding's move since its entry, at *t*."""
        return _pct(self.paths[symbol].at(t), self.held[symbol][1])

    def equity(self, t: datetime) -> Decimal:
        unrealized = sum((q * (self.paths[s].at(t) - a) for s, (q, a) in self.held.items()), _ZERO)
        return self.allocation + self.realized + unrealized

    def positions(self) -> list[Position]:
        """The holdings as the virtual book lists them, unpriced."""
        return [
            Position(
                symbol=sym,
                qty=qty,
                side=BUY,
                avg_entry_price=avg,
                cost_basis=qty * avg,
                realized_pnl=_ZERO,
            )
            for sym, (qty, avg) in self.held.items()
        ]

    def reserved(self, t: datetime) -> dict[str, Decimal]:
        """What the buys still resting at *t* commit, by symbol, at their limits."""
        out: dict[str, Decimal] = {}
        for o in self.resting:
            if (
                o.side is BUY
                and o.limit is not None
                and (o.canceled_at is None or o.canceled_at > t)
            ):
                out[o.symbol] = out.get(o.symbol, _ZERO) + o.qty * o.limit
        return out

    def risk(self, strategy: str) -> RiskManager:
        """The risk manager a cycle of *strategy* starts on this book with: its
        strategy file's limits over the defaults, percentages resolved on the
        allocation plus realized P&L."""
        settings = DemoSettings()
        spec = load_strategy(strategy, trading_mode=TradingMode.PAPER)
        account = build_strategy_account(
            strategy, self.positions(), self.realized, spec.capital_allocation
        )
        limits, _ = cycle_risk_limits(effective_risk_limits(settings, spec), spec, account)
        return RiskManager(settings.risk.merge(limits), settings.portfolio_risk)

    def check(self, risk: RiskManager, t: datetime, request: OrderRequest) -> RiskCheckResult:
        """*risk*'s verdict on *request*, placed on this book at *t*."""
        return risk.check_order(
            request,
            virtual_positions=self.positions(),
            pending_buy_notional=self.reserved(t),
            realized_pnl=self.realized,
        )

    def invested(self, t: datetime, *new: Order) -> str:
        """The share of equity in positions at *t*, once *new* orders fill."""
        after = _Book(self.allocation, self.paths)
        after.held, after.realized = dict(self.held), self.realized
        for order in new:
            after.apply(order)
        value = sum((q * self.paths[s].at(t) for s, (q, _) in after.held.items()), _ZERO)
        return f"{value / after.equity(t):.0%}"


def _watch_checks(
    arm: datetime,
    until: datetime,
    poll: timedelta,
    describe: Callable[[datetime], str],
    *,
    fire: tuple[datetime, str, str] | None = None,
) -> tuple[Check, ...]:
    """The checks a watcher ran from *arm* until *until*, every *poll*; with *fire*
    ``(time, reason, summary)``, until the check that woke the agent. A minute short of
    *until*, so a check stays in the past however the seed spaces it."""
    end = fire[0] if fire else until - timedelta(minutes=1)
    checks = []
    t = arm + poll
    while t < end:
        checks.append(Check(t, describe(t)))
        t += poll
    if fire:
        at, reason, summary = fire
        checks.append(Check(at, summary, fired=reason))
    return tuple(checks)


def _spy(now: datetime, days: _StockDays) -> PricePath:
    """The stock sessions' benchmark, the same path for both."""
    rng = random.Random(f"{SEED}-spy")
    noise = [_et(d, 13, 5) for d in days.days[:20]]
    first = _et(days.days[19], 9, 30)
    settled = _market_time(now - SETTLE)
    return _path(
        [(first, "640.40"), (settled, "649.80")], noise, rng, swing=0.005, places=2, stock=True
    )


def _stock_sell(sym: str, qty: str, fill: str) -> Order:
    q, p = Decimal(qty), Decimal(fill)
    return Order(sym, SELL, q, p, fee=_alpaca_fee(MarketType.STOCKS, SELL, q, p))


def _stock_order(order: Order) -> Call:
    args: dict[str, object] = {
        "symbol": order.symbol,
        "side": order.side.value,
        "qty": int(order.qty),
    }
    if order.limit is not None:
        args |= {"order_type": "limit", "limit_price": float(order.limit), "time_in_force": "gtc"}
    else:
        args["order_type"] = "market"
    result = f"filled {order.qty} @ {order.fill}" if order.fill else "accepted, resting"
    return Call("place_stock_order", args, result)


def _stock_request(order: Order, session_id: str, label: str) -> OrderRequest:
    """The request the stock order tool builds from ``_stock_order(order)``'s
    arguments, with a client order id of the session's that is the same on every run."""
    return OrderRequest(
        symbol=order.symbol,
        qty=order.qty,
        side=order.side,
        order_type=OrderType(order.order_type),
        time_in_force=TimeInForce.GTC if order.limit is not None else TimeInForce.DAY,
        limit_price=order.limit,
        client_order_id=f"{session_order_prefix(session_id)}{_order_id(label)[-12:]}",
    )


# ── example-stock-trader: sleeping, up a little ──────────────────────────────


def _stock_trader(now: datetime, sid: str) -> SessionStory:
    rng = random.Random(f"{SEED}-stock")
    days = _StockDays(now)
    at = days.slot

    s_msft, s_jpm, s_xom = at(16, 0), at(16, 2), at(15, 1)
    s_note, s_msft_out, s_cost = at(12, 0), at(11, 2), at(10, 0)
    s_jpm_warn, s_jpm_out = at(9, 0), at(9, 1) - timedelta(minutes=5)
    jpm_fire = s_jpm_out - timedelta(minutes=2)
    s_avgo, s_failed, s_retry = at(8, 0), at(7, 1), at(7, 2)
    s_xom_out, s_avgo_out, s_lly = at(6, 1), at(5, 0), at(4, 1)
    s_review, s_hd = at(3, 0), at(2, 2)
    pg_order = _order_id("pg")
    start = s_msft - timedelta(minutes=2)
    first, settled = start - timedelta(days=1), _market_time(now - SETTLE)
    noise = [_et(d, 13, 5) for d in days.days[:18]]

    def stock(knots: list[tuple[datetime, str]]) -> PricePath:
        return _path(knots, noise, rng, swing=0.007, places=2, stock=True)

    paths = {
        "MSFT": stock(
            [
                (first, "404.10"),
                (s_msft + FILL_DELAY, "412.30"),
                (s_msft_out + FILL_DELAY, "423.80"),
                (s_review + FILL_DELAY, "411.20"),
                (settled, "414.60"),
            ]
        ),
        "JPM": stock(
            [
                (first, "240.50"),
                (s_jpm + FILL_DELAY, "243.80"),
                (at(12, 1), "245.10"),
                (s_jpm_warn + FILL_DELAY, "238.90"),
                (jpm_fire, "237.95"),
                (s_jpm_out + FILL_DELAY, "236.90"),
                (settled, "233.40"),
            ]
        ),
        "XOM": stock(
            [
                (first, "120.10"),
                (s_xom + FILL_DELAY, "118.40"),
                (at(10, 1), "119.60"),
                (s_xom_out + FILL_DELAY, "121.05"),
                (settled, "119.20"),
            ]
        ),
        "COST": stock([(first, "929.00"), (s_cost + FILL_DELAY, "938.50"), (settled, "962.40")]),
        "AVGO": stock(
            [
                (first, "221.30"),
                (s_avgo + FILL_DELAY, "226.70"),
                (s_avgo_out + FILL_DELAY, "219.40"),
                (settled, "221.80"),
            ]
        ),
        "LLY": stock([(first, "797.60"), (s_lly + FILL_DELAY, "812.00"), (settled, "836.30")]),
        "HD": stock([(first, "396.20"), (s_hd + FILL_DELAY, "402.00"), (settled, "409.50")]),
        "PG": stock([(first, "160.20"), (s_xom_out, "161.10"), (settled, "160.70")]),
        "SPY": _spy(now, days),
    }
    px = {sym: p.at for sym, p in paths.items()}
    book = _Book(Decimal(10_000), paths)

    def snapshots(t: datetime, syms: Sequence[str]) -> Call:
        body = ", ".join(f"{s} {px[s](t)}" for s in syms)
        return Call("get_stock_snapshots", {"symbols": ",".join(syms)}, body)

    def wake_after(t: datetime) -> datetime:
        return days.next_slot(t + timedelta(minutes=8))

    beats: dict[datetime, Callable[[datetime], Cycle]] = {}

    def beat(t: datetime) -> Callable[[Callable[[datetime], Cycle]], Callable[[datetime], Cycle]]:
        def register(fn: Callable[[datetime], Cycle]) -> Callable[[datetime], Cycle]:
            beats[t] = fn
            return fn

        return register

    @beat(s_msft)
    def _msft(t: datetime) -> Cycle:
        order = Order(
            "MSFT",
            BUY,
            Decimal(4),
            Decimal("412.30"),
            thesis="Reclaimed the 50-day on 1.6x volume after the cloud-margin update; "
            "the selloff priced a slowdown the update didn't show.",
            invalidation="A close back under 398.",
        )
        return Cycle(
            t,
            "First cycle: $10,000 in cash, no positions. Screened liquid large caps for "
            "news the price hasn't absorbed. MSFT reclaimed its 50-day on 1.6x volume "
            "after the cloud-margin update; bought 4 at $412.30 (16% of equity), out on a "
            "close under $398, target $440.",
            "Look for a second idea; JPM is testing $242 after raising net-interest "
            "guidance and is the lead candidate if it clears on volume.",
            "Cash only, so the question is what clears the bar. MSFT: the update answers "
            "the margin worry behind the selloff, and the volume says buyers agree. JPM: "
            "good news, but it hasn't cleared resistance yet. Take MSFT now, wait on JPM.",
            (
                Call("get_portfolio", {}, "equity 10,000.00, cash 10,000.00, no positions"),
                Call("get_stock_movers", {"top": 10}, "10 gainers, 10 losers; MSFT +2.1%"),
                Call("get_stock_news", {"symbols": "MSFT", "limit": 5}, "5 articles"),
                Call("get_stock_technicals", {"symbol": "MSFT"}, "close above 50-day"),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 5),
            minutes=9,
            orders=(order,),
            notes=(
                (
                    "playbook",
                    (
                        "Enter on news the price hasn't absorbed, confirmed by volume. Every "
                        "entry gets a written reason and the condition that proves it wrong. "
                        "Size 15-20% of equity; cash is fine when nothing clears the bar."
                    ),
                ),
            ),
        )

    @beat(s_jpm)
    def _jpm(t: datetime) -> Cycle:
        order = Order(
            "JPM",
            BUY,
            Decimal(7),
            Decimal("243.80"),
            thesis="Raised net-interest guidance; cleared 242 resistance on volume.",
            invalidation="The breakout fails back under 238.",
        )
        return Cycle(
            t,
            f"JPM cleared $242 on rising volume into the close; bought 7 at $243.80 (17% "
            f"of equity), out if the breakout fails back under $238. MSFT "
            f"{book.since('MSFT', t)} since entry. Two positions, "
            f"{book.invested(t, order)} invested.",
            "Morning: check both holdings against their exits; XOM's pullback to its "
            "50-day is the next setup to judge.",
            "JPM did what I was waiting for: through 242 with volume. The guidance raise "
            "is the reason; the level is the confirmation. Same size as MSFT.",
            (
                Call("get_portfolio", {}, "1 position"),
                snapshots(t, ["MSFT", "JPM"]),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 3),
            orders=(order,),
        )

    @beat(s_xom)
    def _xom(t: datetime) -> Cycle:
        order = Order(
            "XOM",
            BUY,
            Decimal(15),
            Decimal("118.40"),
            thesis="Pullback to the 50-day with crude steady near 70; the dip is "
            "positioning, not news.",
            invalidation="Crude loses 68, or a close under 114.",
        )
        arm = t + timedelta(minutes=7)
        wake = wake_after(t)
        return Cycle(
            t,
            "XOM pulled back to its 50-day with crude steady near $70; bought 15 at "
            "$118.40 (18% of equity), out if crude loses $68 or on a close under $114, "
            f"target $126. MSFT {book.since('MSFT', t)}, JPM {book.since('JPM', t)}. Three "
            f"positions, {book.invested(t, order)} invested.",
            "Hold all three; a watcher covers JPM's failure level and XOM's target while I sleep.",
            "XOM's dip came on no news while crude held, the kind of move that reverses. "
            "Sizing it like the others keeps the book balanced across tech, banks and "
            "energy.",
            (
                Call("get_stock_technicals", {"symbol": "XOM"}, "at 50-day, RSI 41"),
                Call("WebSearch", {"query": "crude oil inventories this week"}, "8 results"),
                _stock_order(order),
            ),
            wake,
            _tokens(rng, 3),
            minutes=7,
            orders=(order,),
            watch=Watch(
                "Wake if JPM trades below 238.00 or XOM above 125.00.",
                ("JPM", "XOM"),
                f"JPM {px['JPM'](arm)}, XOM {px['XOM'](arm)}",
                1800,
                (("JPM", "below", Decimal(238)), ("XOM", "above", Decimal(125))),
                _watch_checks(
                    arm,
                    min(wake, arm + timedelta(hours=3)),
                    timedelta(minutes=30),
                    lambda c: f"JPM {px['JPM'](c)}, XOM {px['XOM'](c)}: no trigger",
                ),
            ),
        )

    @beat(s_note)
    def _note(t: datetime) -> Cycle:
        return Cycle(
            t,
            "Read the operator's note: keep at least 20% in cash while the strategy is "
            f"evaluated. Invested is {book.invested(t)}, so nothing changes; saved it as a "
            f"standing rule. MSFT {book.since('MSFT', t)}, JPM {book.since('JPM', t)}, XOM "
            f"{book.since('XOM', t)} since entry; no exit triggered.",
            "Keep new entries inside the cash floor.",
            "The operator's floor is looser than where I am. Worth recording so a later "
            "cycle doesn't size past it.",
            (Call("get_portfolio", {}, "3 positions"), snapshots(t, ["MSFT", "JPM", "XOM"])),
            wake_after(t),
            _tokens(rng, 3),
            notes=(("operator", "Keep at least 20% of equity in cash (operator)."),),
        )

    @beat(s_msft_out)
    def _msft_out(t: datetime) -> Cycle:
        order = _stock_sell("MSFT", "4", "423.80")
        return Cycle(
            t,
            "Sold 4 MSFT at $423.80 (+$46.00, +2.8%): it reached resistance from the "
            "last high in six sessions, faster than planned, on fading volume. The $440 "
            "target assumed a slower grind; taking the move that happened. JPM "
            f"{book.since('JPM', t)}, XOM {book.since('XOM', t)}.",
            f"{book.invested(t, order)} invested leaves room for one new position; COST "
            "reports monthly comps in the morning.",
            "MSFT at 423.80 is where the last two rallies stalled, and volume is drying "
            "up. The thesis was a re-rating after the update, and that re-rating has "
            "largely happened.",
            (
                snapshots(t, ["MSFT", "JPM", "XOM"]),
                Call("get_stock_bars", {"symbol": "MSFT", "timeframe": "1Day"}, "30 bars"),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 3),
            orders=(order,),
        )

    @beat(s_cost)
    def _cost(t: datetime) -> Cycle:
        order = Order(
            "COST",
            BUY,
            Decimal(2),
            Decimal("938.50"),
            thesis="Monthly comps beat on traffic; the market read it as a one-off.",
            invalidation="A close under 905.",
        )
        return Cycle(
            t,
            "COST's monthly sales beat with traffic up 5%, and the stock opened only 1% "
            "higher; bought 2 at $938.50 (19% of equity), out under $905. JPM "
            f"{book.since('JPM', t)}, XOM {book.since('XOM', t)}. Three positions, "
            f"{book.invested(t, order)} invested.",
            "Watch JPM: regional banks are selling off and its failure level is $238.",
            "Traffic, not price, drove the beat, which tends to persist. The muted open "
            "is the opportunity.",
            (
                Call("get_stock_news", {"symbols": "COST", "limit": 5}, "3 articles"),
                snapshots(t, ["COST", "JPM", "XOM"]),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 3),
            orders=(order,),
        )

    @beat(s_jpm_warn)
    def _jpm_warn(t: datetime) -> Cycle:
        arm = t + timedelta(minutes=6)
        return Cycle(
            t,
            f"JPM slipped to ${px['JPM'](t + FILL_DELAY)} with the regional banks; the breakout "
            "is failing but hasn't failed. Holding, with a watcher on $238. COST "
            f"{book.since('COST', t)}, XOM {book.since('XOM', t)}.",
            "Midday review unless JPM breaks $238 first; if it does, sell.",
            "The selloff is in the regionals (KRE), with deposit flight in the headlines. JPM "
            "usually gains from that, but today it trades with the group. The line in "
            "the notes is 238; respect it rather than guess.",
            (
                snapshots(t, ["JPM", "COST", "XOM"]),
                Call("get_stock_news", {"symbols": "JPM,KRE", "limit": 8}, "8 articles"),
            ),
            s_jpm_out + timedelta(minutes=5),
            _tokens(rng, 2),
            watch=Watch(
                "Wake if JPM trades below 238.00.",
                ("JPM",),
                f"JPM {px['JPM'](arm)}; regional-bank selloff on deposit headlines",
                1800,
                (("JPM", "below", Decimal(238)),),
                _watch_checks(
                    arm,
                    jpm_fire,
                    timedelta(minutes=30),
                    lambda c: f"JPM {px['JPM'](c)}, above 238.00: no trigger",
                    fire=(
                        jpm_fire,
                        "JPM crossed below 238.00",
                        f"JPM {px['JPM'](jpm_fire)}, below 238.00: triggered",
                    ),
                ),
            ),
        )

    @beat(s_jpm_out)
    def _jpm_out(t: datetime) -> Cycle:
        order = _stock_sell("JPM", "7", "236.90")
        return Cycle(
            t,
            "Woken by the watcher: JPM broke $238. Sold 7 at $236.90 (-$48.30, -2.8%). "
            "The guidance raise still stands, but the trade was the breakout, and the "
            f"breakout failed. COST {book.since('COST', t)}, XOM {book.since('XOM', t)}.",
            f"Two positions, {book.invested(t, order)} invested. Look for a replacement "
            "outside banks.",
            "The watcher's trigger is the exit I wrote down. Bank stress spreading to the "
            "money centres is the case the invalidation was for.",
            (snapshots(t, ["JPM"]), _stock_order(order)),
            wake_after(t),
            _tokens(rng, 2, heavy=False),
            minutes=4,
            orders=(order,),
            wake_reason="JPM crossed below 238.00",
        )

    @beat(s_avgo)
    def _avgo(t: datetime) -> Cycle:
        avgo = Order(
            "AVGO",
            BUY,
            Decimal(8),
            Decimal("226.70"),
            thesis="Investor-day order commentary points to a stronger second half "
            "than the street models.",
            invalidation="A peer's guide says the orders aren't there, or under 218.",
        )
        pg = Order(
            "PG",
            BUY,
            Decimal(10),
            None,
            limit=Decimal("158.50"),
            thesis="Defensive ballast at the bottom of its range.",
            invalidation="A close under 154.",
            canceled_at=s_xom_out + timedelta(minutes=3),
            id=pg_order,
        )
        return Cycle(
            t,
            "Bought 8 AVGO at $226.70 (18% of equity) on the investor-day order "
            "commentary, out under $218 or if a peer's guide contradicts it. Placed a "
            "limit to buy 10 PG at $158.50, the bottom of its range, as ballast. Three "
            f"positions, {book.invested(t, avgo)} invested.",
            "Check whether PG fills; review AVGO after the networking peers report.",
            "AVGO: management quantified the orders, which beats adjectives. PG only "
            "makes sense at the range low, so a limit, not a market order.",
            (
                Call("get_stock_news", {"symbols": "AVGO", "limit": 6}, "6 articles"),
                Call("get_earnings_calendar", _days(t, 10), "14 reports; 2 networking peers"),
                _stock_order(avgo),
                _stock_order(pg),
            ),
            wake_after(t),
            _tokens(rng, 4),
            minutes=8,
            orders=(avgo, pg),
        )

    @beat(s_failed)
    def _failed(t: datetime) -> Cycle:
        return Cycle(
            t,
            "",
            "",
            "Reading the networking peer's results before deciding whether AVGO's "
            "order commentary still holds.",
            (
                Call("get_stock_news", {"symbols": "AVGO", "limit": 5}, "5 articles"),
                Call("fetch_webpage", {"url": "https://investors.example.com/results.pdf"}, ""),
            ),
            s_retry,
            _tokens(rng, 2),
            minutes=15,
            error="Agent timed out after 900s",
        )

    @beat(s_retry)
    def _retry(t: datetime) -> Cycle:
        return Cycle(
            t,
            "The previous cycle timed out while an issuer PDF loaded; nothing was "
            "placed. Re-ran the review from the filing summary instead: the peer's "
            "networking revenue grew, so AVGO's thesis holds for now. AVGO "
            f"{book.since('AVGO', t)}, COST {book.since('COST', t)}, XOM "
            f"{book.since('XOM', t)}. PG limit still resting.",
            "Morning: XOM against crude, which has slipped toward $69.",
            "Same question as last cycle, answered from a source that loads.",
            (
                Call("get_stock_news", {"symbols": "AVGO", "limit": 5}, "5 articles"),
                snapshots(t, ["AVGO", "COST", "XOM", "PG"]),
            ),
            wake_after(t),
            _tokens(rng, 2),
        )

    @beat(s_xom_out)
    def _xom_out(t: datetime) -> Cycle:
        order = _stock_sell("XOM", "15", "121.05")
        return Cycle(
            t,
            "Sold 15 XOM at $121.05 (+$39.75, +2.2%): crude slipped under $69 and the "
            "energy bid faded, so the reason for the trade weakened before the $126 "
            "target. Pulled the PG limit at $158.50: the pullback it waited for never "
            "came, and the idea is stale.",
            f"Two positions (AVGO, COST), {book.invested(t, order)} invested. AVGO's peer "
            "reports after the close.",
            "Crude is one step from the 68 line and the stock is green, the better place "
            "to leave. PG: an unfilled limit is a decision I'm still making every day, "
            "and I'm not.",
            (
                Call("get_stock_quote", {"symbol": "XOM"}, f"bid {px['XOM'](t)}"),
                _stock_order(order),
                Call("cancel_order", {"order_id": pg_order}, "canceled: PG buy 10 limit 158.50"),
            ),
            wake_after(t),
            _tokens(rng, 3),
            orders=(order,),
        )

    @beat(s_avgo_out)
    def _avgo_out(t: datetime) -> Cycle:
        order = _stock_sell("AVGO", "8", "219.40")
        return Cycle(
            t,
            "Sold 8 AVGO at $219.40 (-$58.40, -3.2%): a networking peer guided its next "
            f"quarter down on order timing, the condition the notes named. COST "
            f"{book.since('COST', t)} is the only holding, {book.invested(t, order)} invested.",
            "Rebuild slowly: one new position at most per day, at a planned level.",
            "The peer's guide is what the trade said would prove it wrong. The size of "
            "the loss isn't the reason; the guide is.",
            (
                Call("get_stock_news", {"symbols": "AVGO", "limit": 5}, "peer guide-down"),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 2),
            orders=(order,),
        )

    @beat(s_lly)
    def _lly(t: datetime) -> Cycle:
        order = Order(
            "LLY",
            BUY,
            Decimal(2),
            Decimal("812.00"),
            thesis="Label expansion widens the addressable market; the stock moved "
            "less than the news.",
            invalidation="A close under 785.",
        )
        return Cycle(
            t,
            "Bought 2 LLY at $812.00 (16% of equity) after the label expansion; the "
            f"stock rose 1.8% on news worth more, out under $785. COST {book.since('COST', t)}. "
            f"Two positions, {book.invested(t, order)} invested.",
            "Hold both; one more position only at a level set in advance.",
            "The approval adds a large patient group; a 1.8% move looks like the market "
            "hasn't done the arithmetic.",
            (
                Call("get_stock_news", {"symbols": "LLY", "limit": 5}, "4 articles"),
                Call("get_company_profile", {"symbol": "LLY"}, "profile"),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 3),
            orders=(order,),
        )

    @beat(s_review)
    def _review(t: datetime) -> Cycle:
        order = Order(
            "MSFT",
            BUY,
            Decimal(4),
            None,
            limit=Decimal("405.00"),
            thesis="Re-entry at the level the original thesis named, after the re-rating cooled.",
            invalidation="A close under 398.",
        )
        return Cycle(
            t,
            "Read the overnight review: exits followed the notes, but every entry was a "
            "market order placed after the move had begun. Entries go in as limits at "
            "the planned level from now on. Placed a limit to buy 4 MSFT at $405.00, the "
            f"level the original thesis named. COST {book.since('COST', t)}, LLY "
            f"{book.since('LLY', t)}.",
            "Leave the MSFT limit working; look at HD after housing starts.",
            "The review's point checks out against the fills. MSFT at 411 is close to "
            "where the thesis started; a limit at 405 is the patient version.",
            (
                Call("get_previous_reviews", {}, "1 review"),
                Call("get_fill_history", {"limit": 20}, "11 fills"),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 3),
            minutes=8,
            orders=(order,),
            notes=(
                (
                    "playbook",
                    (
                        "Enter on news the price hasn't absorbed, confirmed by volume. Every "
                        "entry gets a written reason and the condition that proves it wrong. "
                        "Size 15-20% of equity; cash is fine when nothing clears the bar. "
                        "Entries go in as limits at the planned level, not market orders "
                        "after the move."
                    ),
                ),
            ),
        )

    @beat(s_hd)
    def _hd(t: datetime) -> Cycle:
        # Sized at the top of the range, the first order is over the per-position
        # limit; the smaller one fits.
        limit = Decimal("402.00")
        tried = Order("HD", BUY, Decimal(5), None, limit=limit)
        order = Order(
            "HD",
            BUY,
            Decimal(4),
            limit,
            limit=limit,
            thesis="Housing starts beat; the stock hadn't moved.",
            invalidation="A close under 389.",
        )
        risk = book.risk("example-stock-trader")
        refusal = Refusal(
            request := _stock_request(tried, sid, "hd-tried"),
            book.check(risk, t, request),
        )
        cap = risk.limits.max_position_value
        if (
            cap is None
            or refusal.verdict.rejection_kind is not RejectionKind.MAX_POSITION_VALUE
            or not book.check(risk, t, _stock_request(order, sid, "hd")).passed
        ):
            raise ValueError("HD's two orders no longer fall either side of its position limit")
        base, equity = book.allocation + book.realized, book.equity(t)
        tried_value, value = tried.qty * limit, order.qty * limit
        share = f"{cap / base:.0%} of the allocation plus realized P&L"
        return Cycle(
            t,
            f"Bought {order.qty} HD with a limit at ${limit}, filled ({value / equity:.0%} of "
            f"equity), after the risk manager refused {tried.qty}: ${tried_value:,.2f} is over "
            f"the ${cap:,.2f} per-position limit, {share}. Housing starts beat and the stock "
            "hadn't moved; out under $389. The MSFT limit at $405 is still resting with MSFT "
            f"at ${px['MSFT'](t)}. Three positions, {book.invested(t, order)} invested.",
            f"Hold; the MSFT limit stays. Size new entries under the per-position limit "
            f"(${cap:,.2f} now), not at the top of the range.",
            "Starts lead remodeling spend by a couple of quarters, and HD hasn't moved on "
            f"the beat. Top of the sizing range, about {tried_value / equity:.0%} of equity: "
            f"{tried.qty} shares, as a limit at the morning's low per the new rule.",
            (
                Call("get_economic_calendar", _days(t, 1), "housing starts 1.42M vs 1.36M"),
                Call(
                    "get_portfolio",
                    {},
                    f"equity {equity:,.2f}, {pluralize(len(book.held), 'position')}",
                ),
                replace(
                    _stock_order(tried),
                    result="",
                    refused=refusal,
                    then=f"Refused: the per-position limit is ${cap:,.2f}, {share} "
                    f"(${base:,.2f}), and {tried.qty} shares is ${tried_value - cap:,.2f} over "
                    f"it. {order.qty} shares is ${value:,.2f} and fits; placing that at the "
                    "same limit.",
                ),
                _stock_order(order),
            ),
            wake_after(t),
            _tokens(rng, 4),
            orders=(order,),
        )

    def filler(t: datetime) -> Cycle:
        held = list(book.held)
        calls: list[Call] = [Call("get_portfolio", {}, f"{len(held)} positions")]
        if not held:
            return Cycle(
                t,
                "Flat. Screened large caps; nothing cleared the bar against cash.",
                "Screen again at the next session.",
                "No position to manage, and nothing worth the risk.",
                tuple(calls),
                wake_after(t),
                _tokens(rng, 1, heavy=False),
                minutes=4,
            )
        moves = sorted(held, key=lambda s: px[s](t) / book.held[s][1])
        worst, best = moves[0], moves[-1]
        listing = ", ".join(f"{s} {book.since(s, t)}" for s in reversed(moves))
        calls.append(snapshots(t, held))
        # Leader and laggard need two holdings.
        variant = rng.choice((0, 1, 2, 3) if len(held) > 1 else (0, 2, 3))
        if variant == 0:
            summary = f"Held {listing} since entry. No exit or target reached."
            plan = "Same review next cycle; no new entry unless a setup clears the bar."
        elif variant == 1:
            calls.append(Call("get_stock_news", {"symbols": best, "limit": 5}, "no thesis news"))
            summary = (
                f"No trades. {best} leads at {book.since(best, t)}; {worst} at "
                f"{book.since(worst, t)} is inside its exit. News checked; nothing touches a "
                "thesis."
            )
            plan = f"Recheck {worst} against its exit level."
        elif variant == 2:
            summary = (
                f"Quiet session for the book ({listing}). Checked each holding against "
                "its reason; all intact."
            )
            plan = "Scan for one new idea while cash is above the floor."
        else:
            calls.append(Call("get_stock_movers", {"top": 10}, "10 gainers, 10 losers"))
            summary = (
                f"Reviewed {listing}; screened movers for a new idea and passed: the "
                "gainers were headline spikes without volume."
            )
            plan = "Hold; check movers again at the next session."
        return Cycle(
            t,
            summary,
            plan,
            f"Nothing has changed the reasons behind {', '.join(held)}. "
            + (
                f"{best} is doing the work and {worst} is inside its exit."
                if len(held) > 1
                else f"{best} is inside its exit."
            ),
            tuple(calls),
            wake_after(t),
            _tokens(rng, len(calls), heavy=False),
            minutes=rng.choice((3, 4, 5)),
        )

    cycles: list[Cycle] = []
    for t in sorted({*days.slots(16), *beats} - {at(9, 1)}):
        cycle = beats[t](t) if t in beats else filler(t)
        for order in cycle.orders:
            book.apply(order)
        if any(o.fill for o in cycle.orders):
            cycle.notes = (*cycle.notes, ("positions", book.positions_note()))
        cycles.append(cycle)

    # The latest cycle: a full review, with a watcher over the sleep.
    last = cycles[-1]
    arm = last.at + timedelta(minutes=6)
    wake = days.next_slot(max(arm, now + timedelta(minutes=5)))
    quarters = round((wake - arm) / 4 / timedelta(minutes=15))
    poll = min(timedelta(hours=6), max(timedelta(minutes=30), quarters * timedelta(minutes=15)))
    listing = ", ".join(f"{s} {book.since(s, last.at)}" for s in sorted(book.held))
    cycles[-1] = Cycle(
        last.at,
        f"Reviewed the three holdings against their exits: {listing} since entry. None "
        "is near its exit (COST $905, LLY $785, HD $389). The MSFT limit at $405 is "
        f"still resting with MSFT at ${px['MSFT'](last.at)}. {book.invested(last.at)} "
        "invested; the operator's 20% cash floor leaves room for one more position.",
        "At the next wake: HD against housing data, and whether MSFT has come back "
        "toward $405. Any new entry goes in as a limit at a planned level.",
        "Each holding still has its reason: nothing today contradicts COST's comps, "
        "LLY's label or HD's starts. No reason to act; set the watcher a little inside "
        "each exit so a sharp move wakes me.",
        (
            Call("get_portfolio", {}, "3 positions"),
            snapshots(last.at, ["COST", "LLY", "HD", "MSFT"]),
            Call("get_orders", {"open_only": True}, "1 open: MSFT buy 4 limit 405.00"),
            Call("get_stock_news", {"symbols": "COST,LLY,HD", "limit": 8}, "no thesis news"),
        ),
        wake,
        _tokens(rng, 4),
        watch=Watch(
            "Wake if COST trades below 925, LLY below 795 or HD below 394, or on news "
            "that contradicts a thesis in my notes.",
            ("COST", "LLY", "HD"),
            f"COST {px['COST'](arm)}, LLY {px['LLY'](arm)}, HD {px['HD'](arm)}; no open "
            "headlines on any of them",
            int(poll.total_seconds()),
            (
                ("COST", "below", Decimal(925)),
                ("LLY", "below", Decimal(795)),
                ("HD", "below", Decimal(394)),
            ),
            _watch_checks(
                arm,
                now,
                poll,
                lambda c: (
                    f"COST {px['COST'](c)}, LLY {px['LLY'](c)}, HD {px['HD'](c)}; "
                    "no thesis news: no trigger"
                ),
            ),
        ),
    )

    number = {c.at: i + 1 for i, c in enumerate(cycles)}
    review_at = _et(days.days[4], 21, 30)
    reviewed = sum(c.at < review_at for c in cycles)
    base_memory = (
        "- Breakouts in mega-caps followed through within 2-4 sessions when volume "
        "confirmed (MSFT's 50-day reclaim, JPM through 242).\n"
        "- XOM tracks crude more than the tape; entries work when crude is stable.\n"
        "- Operator: keep at least 20% of equity in cash during evaluation."
    )
    return SessionStory(
        sid,
        "example-stock-trader",
        start,
        cycles,
        paths,
        snapshot_every=timedelta(hours=1),
        allocation=book.allocation,
        messages=[
            (
                _et(days.days[13], 19, 12),
                "Keep at least 20% in cash while we're evaluating this strategy.",
            )
        ],
        memories=[
            Memory(s_note + timedelta(minutes=9), base_memory),
            Memory(
                s_avgo + timedelta(minutes=14),
                f"{base_memory}\n"
                "- Bank breakouts are fragile to sector headlines: JPM's failed within a "
                "week on regional-bank stress, and the watcher on the failure level got "
                "the exit done at 236.90.\n"
                "- Taking profit at resistance (MSFT 423.80) beat holding for a target "
                "set before the move.",
            ),
            Memory(
                s_review + timedelta(minutes=12),
                "- Breakouts in mega-caps followed through within 2-4 sessions when "
                "volume confirmed.\n"
                "- Operator: keep at least 20% of equity in cash during evaluation.\n"
                "- Bank breakouts are fragile to sector headlines (JPM, cycle "
                f"{number[s_jpm_out]}).\n"
                "- Taking profit at resistance beat holding for a preset target (MSFT, "
                f"cycle {number[s_msft_out]}).\n"
                "- Peers' guidance moves single-name semis more than their own news "
                f"(AVGO, cycle {number[s_avgo_out]}): check peers before sizing.\n"
                "- Market entries after the move started cost 0.4-0.9% on each of the "
                "first five entries; limits at the planned level from now on.\n"
                "- An issuer PDF that never finished loading cost a whole cycle (cycle "
                f"{number[s_failed]}); prefer the filing summary.",
            ),
        ],
        screens=[
            Screen(
                _et(days.days[9], 20, 40),
                False,
                "Two round trips since the session began, both fresh; another week of "
                "cycles will say more.",
            ),
            Screen(
                review_at - timedelta(minutes=2),
                True,
                "Four round trips closed and none reviewed; two losses in a row.",
            ),
        ],
        review=Review(
            review_at,
            11,
            "Four round trips closed and none reviewed; two losses in a row.",
            f"Over {reviewed} cycles the session closed four round trips: two "
            "winners (MSFT +$46.00, XOM +$39.75) and two losers (JPM -$48.30, AVGO "
            "-$58.40), net -$20.95 before fees. Exits were disciplined: each followed the "
            "written invalidation on the cycle the condition broke, not the size of the "
            "loss. Entries were the weak side: every one was a market order placed after "
            "the move had started, and AVGO went in at full size the day after a 4% run. "
            "Cash stayed above the operator's 20% floor throughout.",
            (
                {
                    "insight": "Enter with a limit at the level the thesis names; market "
                    "orders after the move chase.",
                    "evidence": f"Cycles {number[s_msft]}, {number[s_jpm]}, "
                    f"{number[s_xom]}, {number[s_cost]}, {number[s_avgo]}: entries "
                    "0.4-0.9% above the level in the notes",
                },
                {
                    "insight": "Check sector peers' news before sizing a single-name "
                    "tech position.",
                    "evidence": f"Cycle {number[s_avgo_out]}: AVGO fell 3.2% on a peer's "
                    "guide-down",
                },
                {
                    "insight": "Keep writing an invalidation with every entry: the exits "
                    "worked because they were decided in advance.",
                    "evidence": f"Cycles {number[s_jpm_out]} and {number[s_avgo_out]}: "
                    "exits on the cycle the written condition broke",
                },
            ),
        ),
    )


# ── example-stock-trader-custom-openai: stopped, down a little ───────────────


def _custom_openai_trader(now: datetime, sid: str) -> SessionStory:
    rng = random.Random(f"{SEED}-custom")
    days = _StockDays(now)
    at = days.slot
    s_aapl, s_v, s_cat = at(15, 0), at(14, 1), at(12, 2)
    s_cat_out, s_v_out, s_aapl_out, s_last = at(10, 0), at(8, 1), at(6, 2), at(5, 0)
    start = s_aapl - timedelta(minutes=2)
    first, settled = start - timedelta(days=1), _market_time(now - SETTLE)
    noise = [_et(d, 13, 5) for d in days.days[:18]]

    def stock(knots: list[tuple[datetime, str]]) -> PricePath:
        return _path(knots, noise, rng, swing=0.006, places=2, stock=True)

    paths = {
        "AAPL": stock(
            [
                (first, "226.10"),
                (s_aapl + FILL_DELAY, "228.40"),
                (s_aapl_out + FILL_DELAY, "224.10"),
                (settled, "225.30"),
            ]
        ),
        "V": stock(
            [
                (first, "329.90"),
                (s_v + FILL_DELAY, "331.20"),
                (s_v_out + FILL_DELAY, "336.85"),
                (settled, "334.10"),
            ]
        ),
        "CAT": stock(
            [
                (first, "384.70"),
                (s_cat + FILL_DELAY, "388.00"),
                (s_cat_out + FILL_DELAY, "372.60"),
                (settled, "376.20"),
            ]
        ),
        "SPY": _spy(now, days),
    }
    px = {sym: p.at for sym, p in paths.items()}
    book = _Book(Decimal(10_000), paths)

    def wake_after(t: datetime) -> datetime:
        return days.next_slot(t + timedelta(minutes=8))

    def trade(
        t: datetime, order: Order, summary: str, plan: str, thinking: str, *calls: Call
    ) -> Cycle:
        return Cycle(
            t,
            summary,
            plan,
            thinking,
            (*calls, _stock_order(order)),
            wake_after(t),
            _tokens(rng, len(calls) + 1),
            minutes=7,
            orders=(order,),
        )

    aapl = Order(
        "AAPL",
        BUY,
        Decimal(8),
        Decimal("228.40"),
        thesis="Services growth re-accelerating; hardware fears priced in.",
        invalidation="A close under 221.",
    )
    visa = Order(
        "V",
        BUY,
        Decimal(6),
        Decimal("331.20"),
        thesis="Card-spend data above plan; cross-border volume up.",
        invalidation="A close under 322.",
    )
    cat = Order(
        "CAT",
        BUY,
        Decimal(4),
        Decimal("388.00"),
        thesis="Infrastructure backlog commentary; dealer inventories lean.",
        invalidation="A close under 376.",
    )
    cat_out = _stock_sell("CAT", "4", "372.60")
    v_out = _stock_sell("V", "6", "336.85")
    aapl_out = _stock_sell("AAPL", "8", "224.10")
    beats: dict[datetime, Callable[[datetime], Cycle]] = {
        s_aapl: lambda t: trade(
            t,
            aapl,
            "Started with $10,000 in cash. Bought 8 AAPL at $228.40 (18% of equity) on "
            "re-accelerating services revenue; exit on a close under $221.",
            "Look for one or two uncorrelated positions; payments and industrials are on the list.",
            "Services margin carries the stock, and the last print improved it. The "
            "hardware worry is already in the price.",
            Call("get_portfolio", {}, "equity 10,000.00, no positions"),
            Call("get_stock_technicals", {"symbol": "AAPL"}, "above 20- and 50-day"),
        ),
        s_v: lambda t: trade(
            t,
            visa,
            "Bought 6 V at $331.20 (20% of equity): card-spend data ran ahead of plan and "
            f"cross-border volume grew. AAPL {book.since('AAPL', t)}. Two positions, "
            f"{book.invested(t, visa)} invested.",
            "One more position at most this week; CAT is the candidate.",
            "Payments volume is the cleanest read on the consumer, and the data was good, "
            "MA's as well as V's. A different driver from AAPL.",
            Call("get_stock_news", {"symbols": "V,MA", "limit": 6}, "6 articles"),
        ),
        s_cat: lambda t: trade(
            t,
            cat,
            "Bought 4 CAT at $388.00 (16% of equity) on backlog commentary and lean "
            f"dealer inventories; exit under $376. AAPL {book.since('AAPL', t)}, V "
            f"{book.since('V', t)}. Three positions, {book.invested(t, cat)} invested.",
            "Hold all three; China construction data is due and matters for CAT.",
            "Backlog plus lean inventories means pricing power into next year.",
            Call("web_search", {"query": "Caterpillar dealer inventory backlog"}, "9 results"),
        ),
        s_cat_out: lambda t: trade(
            t,
            cat_out,
            "China construction data missed and CAT gapped through $376; sold 4 at "
            "$372.60 (-$61.60, -4.0%). The gap cost more than the planned exit. AAPL "
            f"{book.since('AAPL', t)}, V {book.since('V', t)}.",
            "Two positions; no new industrials exposure until the data turns.",
            "The data is the risk I named. A gap through the exit is still an exit.",
            Call("get_stock_quote", {"symbol": "CAT"}, f"bid {px['CAT'](t)}"),
        ),
        s_v_out: lambda t: trade(
            t,
            v_out,
            "Sold 6 V at $336.85 (+$33.90, +1.7%): it reached the level the spending data "
            f"justified. AAPL {book.since('AAPL', t)} is the only holding, "
            f"{book.invested(t, v_out)} invested.",
            "Decide on AAPL: services commentary at the conference this week.",
            "The data supported a few percent, and that happened.",
            Call("get_stock_snapshot", {"symbol": "V"}, f"last {px['V'](t)}"),
        ),
        s_aapl_out: lambda t: trade(
            t,
            aapl_out,
            "Sold 8 AAPL at $224.10 (-$34.40, -1.9%): management's conference remarks "
            "made the services re-acceleration sound priced in, which removes the reason "
            "to hold. Flat, all cash.",
            "Screen for a new idea; nothing is forced.",
            "Not a stop: the reason is gone, so the position goes.",
            Call("get_stock_news", {"symbols": "AAPL", "limit": 5}, "conference coverage"),
        ),
        s_last: lambda t: Cycle(
            t,
            f"Flat, all cash ({fmt_decimal(book.equity(t))}). Screened large "
            "caps and passed: nothing has a catalyst the price hasn't absorbed. Three "
            "round trips so far: V +$33.90, AAPL -$34.40, CAT -$61.60.",
            "Screen again at the open.",
            "Cash is the position until something clears the bar.",
            (
                Call("get_portfolio", {}, "no positions"),
                Call("get_stock_movers", {"top": 10}, "10 gainers, 10 losers"),
            ),
            wake_after(t),
            _tokens(rng, 2),
            minutes=5,
        ),
    }

    def filler(t: datetime) -> Cycle:
        held = list(book.held)
        if not held:
            return Cycle(
                t,
                "Flat. Nothing clears the bar.",
                "Screen again next session.",
                "No position, no setup.",
                (Call("get_portfolio", {}, "no positions"),),
                wake_after(t),
                _tokens(rng, 1, heavy=False),
                minutes=3,
            )
        listing = ", ".join(f"{s} {book.since(s, t)}" for s in held)
        return Cycle(
            t,
            rng.choice(
                (
                    f"Held {listing}. Each holding's reason is intact; no exit reached.",
                    f"No change: {listing}. Nothing new on the theses.",
                    f"Reviewed {listing} against "
                    + ("their exits; all clear." if len(held) > 1 else "its exit; all clear."),
                )
            ),
            "Same review next session.",
            "Theses unchanged; nothing to do.",
            (
                Call("get_portfolio", {}, f"{len(held)} positions"),
                Call(
                    "get_stock_snapshots",
                    {"symbols": ",".join(held)},
                    ", ".join(f"{s} {px[s](t)}" for s in held),
                ),
            ),
            wake_after(t),
            _tokens(rng, 2, heavy=False),
            minutes=rng.choice((3, 4)),
        )

    cycles = []
    for t in sorted({*days.slots(15, 5), *beats}):
        if t > s_last:
            continue
        cycle = beats[t](t) if t in beats else filler(t)
        for order in cycle.orders:
            book.apply(order)
        if any(o.fill for o in cycle.orders):
            cycle.notes = (*cycle.notes, ("positions", book.positions_note()))
        cycles.append(cycle)
    cycles[0].notes = (
        (
            "approach",
            (
                "Two to four uncorrelated positions, each sized 15-20% of equity, each "
                "with a written reason and exit. Exit when the reason goes, not only at the "
                "level."
            ),
        ),
        *cycles[0].notes,
    )
    return SessionStory(
        sid,
        "example-stock-trader-custom-openai",
        start,
        cycles,
        paths,
        snapshot_every=timedelta(hours=1),
        allocation=book.allocation,
        stopped=s_last + timedelta(minutes=48),
        memories=[
            Memory(
                s_v_out + timedelta(minutes=8),
                "- Gaps through an exit cost more than the exit: CAT's sale came 1% below "
                "the planned level after the China data.\n"
                "- Data-driven entries (V on card spend) worked when sized to what the "
                "data supported, not to a round target.",
            ),
            Memory(
                s_last + timedelta(minutes=6),
                "- Gaps through an exit cost more than the exit: CAT's sale came 1% below "
                "the planned level after the China data.\n"
                "- Data-driven entries (V on card spend) worked when sized to what the "
                "data supported.\n"
                "- Management commentary can remove a thesis without a price break "
                "(AAPL); exit on the reason, not only the level.",
            ),
        ],
    )


# ── example-crypto-trader: sleeping, started mid-way, down a little ──────────


def _crypto_trader(now: datetime, sid: str) -> SessionStory:
    rng = random.Random(f"{SEED}-crypto")
    start = (now - timedelta(days=9)).replace(minute=0, second=0, microsecond=0)
    times = [start + timedelta(minutes=3)]
    while (nxt := times[-1] + timedelta(minutes=rng.randrange(210, 390, 5))) <= now - _LEAD:
        times.append(nxt)
    i_sol, i_eth, i_eth_out, i_sol_out, i_btc, i_eth2 = 0, 3, 7, 10, 14, 18
    first, settled = start - timedelta(days=1), now - SETTLE
    noise = [start + timedelta(hours=6 * k) for k in range(-4, 40)]
    latest_review = max(_ops_times(now))

    def coin(knots: list[tuple[datetime, str]]) -> PricePath:
        return _path(knots, noise, rng, swing=0.004, places=2)

    paths = {
        "SOL/USD": coin(
            [
                (first, "181.60"),
                (times[i_sol] + FILL_DELAY, "184.20"),
                (times[i_sol_out] + FILL_DELAY, "189.90"),
                (settled, "186.40"),
            ]
        ),
        "ETH/USD": coin(
            [
                (first, "3298.00"),
                (times[i_eth] + FILL_DELAY, "3312.00"),
                (times[i_eth_out] + FILL_DELAY, "3245.00"),
                (times[i_eth2] + FILL_DELAY, "3198.00"),
                (settled, "3171.00"),
            ]
        ),
        "BTC/USD": coin(
            [
                (first, "95400.00"),
                (times[i_btc] - timedelta(hours=8), "96100.00"),
                (times[i_btc] + FILL_DELAY, "96850.00"),
                (settled, "96400.00"),
            ]
        ),
    }
    px = {sym: p.at for sym, p in paths.items()}
    majors = ("BTC/USD", "ETH/USD", "SOL/USD")
    book = _Book(Decimal(5_000), paths)

    def buy(sym: str, qty: str, fill: str, thesis: str, invalidation: str) -> Order:
        q, p = Decimal(qty), Decimal(fill)
        return Order(
            sym,
            BUY,
            q,
            p,
            fee=_alpaca_fee(MarketType.CRYPTO, BUY, q, p),
            thesis=thesis,
            invalidation=invalidation,
        )

    def sell(sym: str, qty: str, fill: str) -> Order:
        q, p = Decimal(qty), Decimal(fill)
        return Order(sym, SELL, q, p, fee=_alpaca_fee(MarketType.CRYPTO, SELL, q, p))

    def placed(o: Order) -> Call:
        return Call(
            "place_crypto_order",
            {"symbol": o.symbol, "side": o.side.value, "qty": float(o.qty), "order_type": "market"},
            f"filled {o.qty} @ {o.fill}",
        )

    def quotes(t: datetime) -> Call:
        body = ", ".join(f"{s} {px[s](t)}" for s in majors)
        return Call("get_crypto_quotes", {"symbols": ",".join(majors)}, body)

    def bars(symbols: Sequence[str]) -> tuple[Call, ...]:
        return tuple(
            Call("get_crypto_bars", {"symbol": s, "timeframe": tf, "limit": 60}, "60 bars")
            for tf in ("1Hour", "1Day")
            for s in symbols
        )

    def nap(i: int) -> datetime:
        if i + 1 < len(times):
            return times[i + 1]
        return now + timedelta(minutes=rng.randrange(70, 160))

    def beat(i: int) -> Cycle | None:
        t = times[i]
        if i == i_sol:
            o = buy(
                "SOL/USD",
                "8",
                "184.20",
                "Higher highs on rising volume for two weeks; trending, not ranging.",
                "A 4-hour close under 176.",
            )
            arm = t + timedelta(minutes=8)
            return Cycle(
                t,
                "First cycle with $5,000. BTC has ranged $94k-$98k for a week, ETH is "
                "weak against it, and SOL is trending with volume. Bought 8 SOL at $184.20 "
                "(29% of equity); exit on a 4-hour close under $176, target $198.",
                "Wait for ETH to show strength before adding; BTC only on a break of the range.",
                "Classify first: BTC ranging, ETH weak, SOL trending. Only the trend is "
                "worth following today.",
                (quotes(t), *bars(["SOL/USD"]), placed(o)),
                nap(i),
                _tokens(rng, 4),
                minutes=8,
                orders=(o,),
                watch=Watch(
                    "Wake if SOL/USD trades below 176 or above 198.",
                    ("SOL/USD",),
                    f"SOL/USD {px['SOL/USD'](arm)}",
                    3600,
                    (("SOL/USD", "below", Decimal(176)), ("SOL/USD", "above", Decimal(198))),
                    _watch_checks(
                        arm,
                        nap(i),
                        timedelta(hours=1),
                        lambda c: f"SOL/USD {px['SOL/USD'](c)}: no trigger",
                    ),
                ),
            )
        if i == i_eth:
            o = buy(
                "ETH/USD",
                "0.45",
                "3312.00",
                "Reclaimed 3,300 on the highest volume in a week.",
                "A 4-hour close under 3,220.",
            )
            return Cycle(
                t,
                "ETH reclaimed $3,300 on the week's highest volume; bought 0.45 at "
                f"$3,312.00 (30% of equity), exit under $3,220. SOL {book.since('SOL/USD', t)}. "
                f"Two positions, {book.invested(t, o)} invested.",
                "Hold both; BTC still inside its range.",
                "ETH's weakness against BTC was the reason to wait; the reclaim on volume "
                "is the change.",
                (quotes(t), *bars(["ETH/USD"]), placed(o)),
                nap(i),
                _tokens(rng, 4),
                minutes=7,
                orders=(o,),
            )
        if i == i_eth_out:
            o = sell("ETH/USD", "0.45", "3245.00")
            return Cycle(
                t,
                "ETH gave back the $3,300 reclaim as funding flipped negative; sold 0.45 at "
                f"$3,245.00 (-$30.15 before fees). SOL {book.since('SOL/USD', t)} carries the "
                "book.",
                "One position. BTC only on a break above $96,500 with volume.",
                "The reclaim failed within two days, and negative funding says leverage is "
                "leaving, which tends to continue. The reason is gone before the level.",
                (quotes(t), placed(o)),
                nap(i),
                _tokens(rng, 2),
                minutes=5,
                orders=(o,),
            )
        if i == i_sol_out:
            o = sell("SOL/USD", "8", "189.90")
            return Cycle(
                t,
                "SOL stalled at $190 on fading volume, short of the $198 target; sold 8 at "
                "$189.90 (+$45.60 before fees). Flat, all cash.",
                "Wait for BTC to resolve its range.",
                "Three failed pushes at 190 with volume falling: the trend is tiring.",
                (quotes(t), *bars(["SOL/USD"]), placed(o)),
                nap(i),
                _tokens(rng, 4),
                minutes=6,
                orders=(o,),
            )
        if i == i_btc:
            o = buy(
                "BTC/USD",
                "0.014",
                "96850.00",
                "Pushed through the range's midline with volume; funding still neutral.",
                "Back below 95,200.",
            )
            return Cycle(
                t,
                "BTC pushed through $96,500 on volume; bought 0.014 at $96,850.00 (27% of "
                "equity), exit back below $95,200.",
                "Hold; ETH at the bottom of its new range is the next candidate.",
                "Volume on the move and funding still neutral: room to run before leverage builds.",
                (quotes(t), *bars(["BTC/USD"]), placed(o)),
                nap(i),
                _tokens(rng, 4),
                minutes=7,
                orders=(o,),
            )
        if i == i_eth2:
            o = buy(
                "ETH/USD",
                "0.4",
                "3198.00",
                "Bottom of a 3,150-3,350 range that has held three tests.",
                "A 4-hour close under 3,120.",
            )
            return Cycle(
                t,
                "ETH tested the bottom of its $3,150-$3,350 range a third time and held; "
                f"bought 0.4 at $3,198.00 (26% of equity), exit under $3,120. BTC "
                f"{book.since('BTC/USD', t)}. Two positions, {book.invested(t, o)} invested.",
                "Hold both; fade nothing until the range breaks.",
                "A range that holds is tradeable at its edges, and this is the lower edge.",
                (quotes(t), *bars(["ETH/USD"]), placed(o)),
                nap(i),
                _tokens(rng, 4),
                minutes=6,
                orders=(o,),
            )
        return None

    def filler(i: int) -> Cycle:
        t = times[i]
        held = list(book.held)
        # A few cycles before the latest ops review re-fetch bars one symbol at a time.
        heavy = latest_review - timedelta(hours=30) <= t < latest_review
        calls = (quotes(t), *(bars(majors) if heavy else ()))
        if held:
            listing = ", ".join(f"{s} {book.since(s, t)}" for s in held)
            weekend = t.astimezone(ET).weekday() >= 5
            summary = f"Held {listing} since entry; no exit or target reached. " + rng.choice(
                (
                    "BTC still inside its range.",
                    "Funding neutral across the majors.",
                    "Volume light over the weekend." if weekend else "Volume normal for the hour.",
                )
            )
        else:
            summary = "Flat. " + rng.choice(
                (
                    "BTC still inside its range; nothing trending.",
                    "No setup: majors ranging on light volume.",
                )
            )
        return Cycle(
            t,
            summary,
            "Recheck in a few hours; exits are set.",
            "Trend or range? Range. Nothing to do away from the edges.",
            calls,
            nap(i),
            _tokens(rng, len(calls), heavy=False),
            minutes=rng.choice((3, 4, 5)),
        )

    cycles: list[Cycle] = []
    for i in range(len(times)):
        cycle = beat(i) or filler(i)
        for order in cycle.orders:
            book.apply(order)
        if any(o.fill for o in cycle.orders):
            cycle.notes = (*cycle.notes, ("positions", book.positions_note()))
        cycles.append(cycle)
    cycles[0].notes = (
        (
            "method",
            (
                "Classify trend or range before acting. Follow strength only with volume behind "
                "it; fade a range edge only while the range holds. Exit set at entry; positions "
                "small enough to survive a 10% move."
            ),
        ),
        *cycles[0].notes,
    )

    last = cycles[-1]
    arm = last.at + timedelta(minutes=6)
    cycles[-1] = Cycle(
        last.at,
        f"Holding BTC {book.since('BTC/USD', last.at)} and ETH {book.since('ETH/USD', last.at)} "
        "since entry; both inside their exits (BTC $95,200, ETH $3,120). BTC is back in "
        "the middle of its range: the push hasn't followed through, but it hasn't failed "
        f"either. {book.invested(last.at)} invested.",
        "Wake on either exit or a BTC break above $99,000; otherwise recheck in a couple of hours.",
        "Both positions are small enough to survive a sharp move. The watcher covers the "
        "levels that matter.",
        (quotes(last.at), *bars(["BTC/USD", "ETH/USD"])),
        last.wake,
        _tokens(rng, 5),
        watch=Watch(
            "Wake if BTC/USD trades below 95,200 or above 99,000, or ETH/USD below 3,120.",
            ("BTC/USD", "ETH/USD"),
            f"BTC/USD {px['BTC/USD'](arm)}, ETH/USD {px['ETH/USD'](arm)}",
            1800,
            (
                ("BTC/USD", "below", Decimal(95200)),
                ("BTC/USD", "above", Decimal(99000)),
                ("ETH/USD", "below", Decimal(3120)),
            ),
            _watch_checks(
                arm,
                now,
                timedelta(minutes=30),
                lambda c: f"BTC/USD {px['BTC/USD'](c)}, ETH/USD {px['ETH/USD'](c)}: no trigger",
            ),
        ),
    )
    return SessionStory(
        sid,
        "example-crypto-trader",
        start,
        cycles,
        paths,
        snapshot_every=timedelta(hours=2),
        allocation=book.allocation,
        memories=[
            Memory(
                times[i_sol_out] + timedelta(minutes=8),
                "- Classify trend or range before acting; this week BTC ranged 94k-98k "
                "while SOL trended.\n"
                "- ETH reclaims failed when funding turned negative within a day.\n"
                "- SOL's trend stalled at 190 on falling volume three times before rolling "
                "over.",
            ),
            Memory(
                times[i_eth2] + timedelta(minutes=7),
                "- Classify trend or range before acting; BTC ranged 94k-98k for most of "
                "the session.\n"
                "- ETH reclaims failed when funding turned negative within a day; at the "
                "range low it has held three tests.\n"
                "- Fees are 0.25% a side, a buy's taken in coin: a round trip needs more than "
                "half a percent just to break even.",
            ),
        ],
    )


# ── example-prediction-trader: sleeping and flat, up a little ────────────────


def _prediction_trader(now: datetime, sid: str) -> SessionStory:
    rng = random.Random(f"{SEED}-prediction")
    today = now.astimezone(ET).date()
    # The latest Thursday at least two days back, and the one before it.
    thu1 = today - timedelta(days=2 + (today.weekday() - 5) % 7)
    thu2 = thu1 - timedelta(days=7)
    w1, w2, w3 = thu2 - timedelta(days=3), thu1 - timedelta(days=2), today - timedelta(days=2)
    start = _et(thu2 - timedelta(days=5), 10, 5) - timedelta(minutes=2)
    slots = _daily(now, start, (10, 5), (18, 20))

    def code(day: date) -> str:
        return f"{day:%y%b%d}".upper()

    high1, high2 = f"KXHIGHNY-{code(w1)}-B44.5", f"KXHIGHNY-{code(w2)}-B39.5"
    high3 = f"KXHIGHNY-{code(w3)}-B36.5"
    claims1, claims2 = f"KXJOBLESS-{code(thu2)}-T225", f"KXJOBLESS-{code(thu1)}-T230"
    gas = f"KXGASAVG-{code(thu2 + timedelta(days=4))}-T3.05"
    sym = {
        "high1": f"{high1}:yes",
        "claims1": f"{claims1}:no",
        "gas": f"{gas}:yes",
        "high2": f"{high2}:no",
        "high3": f"{high3}:no",
        "claims2": f"{claims2}:yes",
    }

    t_high1 = _et(w1 - timedelta(days=1), 18, 20)
    t_claims1 = _et(thu2 - timedelta(days=2), 18, 20)
    t_gas = _et(thu2 + timedelta(days=1), 10, 5)
    t_gas_out = _et(thu2 + timedelta(days=3), 18, 20)
    t_high2 = _et(w2 - timedelta(days=1), 10, 5)
    t_claims2 = _et(thu1 - timedelta(days=1), 18, 20)
    t_high3 = _et(w3 - timedelta(days=1), 10, 5)
    settled = {
        "high1": (_et(w1 + timedelta(days=1), 9, 50), _ZERO),
        "claims1": (_et(thu2, 8, 42), Decimal(1)),
        "high2": (_et(w2 + timedelta(days=1), 9, 50), Decimal(1)),
        "claims2": (_et(thu1, 8, 42), _ZERO),
        "high3": (_et(w3 + timedelta(days=1), 9, 50), Decimal(1)),
    }

    def contract(entry: datetime, price: str, key: str) -> PricePath:
        when, final = settled[key]
        drift = Decimal(price) + (final - Decimal(price)) * Decimal("0.8")
        return PricePath(
            [
                (entry + FILL_DELAY, Decimal(price)),
                (when - timedelta(hours=2), drift),
                (when, final),
            ],
            2,
        )

    paths = {
        sym["high1"]: contract(t_high1, "0.31", "high1"),
        sym["claims1"]: contract(t_claims1, "0.58", "claims1"),
        sym["high2"]: contract(t_high2, "0.71", "high2"),
        sym["claims2"]: contract(t_claims2, "0.36", "claims2"),
        sym["high3"]: contract(t_high3, "0.64", "high3"),
        sym["gas"]: PricePath(
            [
                (t_gas + FILL_DELAY, Decimal("0.44")),
                (t_gas_out + FILL_DELAY, Decimal("0.53")),
                (now - SETTLE, Decimal("0.57")),
            ],
            2,
        ),
    }
    book = _Book(Decimal(2_000), paths)

    def buy(key: str, qty: int, price: str, thesis: str, invalidation: str) -> Order:
        q, p = Decimal(qty), Decimal(price)
        return Order(
            sym[key], BUY, q, p, fee=_contract_fee(q, p), thesis=thesis, invalidation=invalidation
        )

    def placed(o: Order) -> Call:
        ticker, _, side = o.symbol.rpartition(":")
        if o.fill is None:
            raise ValueError(f"{o.symbol} has no fill to place at")
        args: dict[str, object] = {
            "ticker": ticker,
            "side": side,
            "action": o.side.value,
            "count": int(o.qty),
            # YES-equivalent dollars, NO orders included.
            "yes_price": float(o.fill if side == "yes" else 1 - o.fill),
        }
        return Call("place_prediction_order", args, f"filled {o.qty} @ {o.fill}")

    def market(ticker: str, yes: str) -> Call:
        return Call("get_market", {"ticker": ticker}, f"yes bid {yes}")

    def wake_after(t: datetime) -> datetime:
        if later := [s for s in slots if s > t]:
            return later[0]
        day = now.astimezone(ET).date()
        return min(
            s
            for s in (_et(day + timedelta(days=d), 10, 5) for d in (0, 1))
            if s > now + timedelta(minutes=5)
        )

    def cycle(
        t: datetime,
        summary: str,
        plan: str,
        thinking: str,
        *calls: Call,
        minutes: int = 6,
        orders: tuple[Order, ...] = (),
        notes: tuple[tuple[str, str], ...] = (),
        feedback: tuple[str, str] | None = None,
        heavy: bool = True,
    ) -> Cycle:
        return Cycle(
            t,
            summary,
            plan,
            thinking,
            calls,
            wake_after(t),
            _tokens(rng, len(calls), heavy=heavy),
            minutes=minutes,
            orders=orders,
            notes=notes,
            feedback=feedback,
        )

    o_high1 = buy(
        "high1",
        40,
        "0.31",
        "Two of three models put the high at 44-45°F; the market prices 31%.",
        "The morning forecast leaves the bracket.",
    )
    o_claims1 = buy(
        "claims1",
        30,
        "0.58",
        "Four-week average 218k with flat continuing claims.",
        "A large layoff headline before Thursday.",
    )
    o_gas = buy(
        "gas",
        50,
        "0.44",
        "Wholesale gasoline up 6% this week; retail lags by days.",
        "Wholesale reverses before the weekend.",
    )
    o_gas_out = Order(
        sym["gas"],
        SELL,
        Decimal(50),
        Decimal("0.53"),
        fee=_contract_fee(Decimal(50), Decimal("0.53")),
    )
    o_high2 = buy(
        "high2",
        25,
        "0.71",
        "The front arrives after the daily high; models agree on 43 or above.",
        "Front timing moves up by six hours.",
    )
    o_claims2 = buy(
        "claims2",
        20,
        "0.36",
        "Two large layoff announcements; the market moved 3 cents.",
        "The layoffs fall after the survey week.",
    )
    o_high3 = buy(
        "high3",
        15,
        "0.64",
        "Clear skies and a north wind; every model has the high at 39 or above.",
        "A forecast high of 37 or lower by the morning run.",
    )
    beats: dict[datetime, Callable[[datetime], Cycle]] = {
        slots[0]: lambda t: cycle(
            t,
            f"First cycle with ${book.allocation:,.0f}. Surveyed the weekly claims, gas-price "
            "and NYC temperature markets: each settles on a published number within days, where "
            "research can move an estimate. No position yet: the prices I checked sit "
            "within a few cents of my estimates.",
            f"Price the claims market for {thu2:%A %b %-d} once the consensus settles; "
            "re-price NYC temperature brackets daily.",
            "Favour markets that settle on a scheduled number. Spread risk across claims, "
            "gas and weather; none of them move together.",
            Call("get_markets", {"series_ticker": "KXJOBLESS", "status": "open"}, "6 markets"),
            Call("get_markets", {"series_ticker": "KXHIGHNY", "status": "open"}, "12 markets"),
            Call("get_economic_calendar", _days(t, 7), "jobless claims Thursday 8:30 ET"),
            minutes=8,
            notes=(
                (
                    "method",
                    (
                        "Estimate from the resolution rules and the data, then compare with "
                        "the price. Trade only when the gap beats the spread plus fees (about "
                        "2 cents at mid prices). Sell early when the price reaches the "
                        "estimate."
                    ),
                ),
            ),
        ),
        t_high1: lambda t: cycle(
            t,
            f"Bought 40 YES on NYC's high landing at 44-45°F on {w1:%b %-d} at $0.31. Two "
            "of three models put the high in that bracket; my estimate is 0.40.",
            "Hold to settlement unless the morning forecast moves out of the bracket.",
            "The bracket is narrow, so a 9-cent gap is worth taking at small size.",
            market(high1, "0.31"),
            Call("WebSearch", {"query": "NWS New York forecast high"}, "7 results"),
            placed(o_high1),
            orders=(o_high1,),
        ),
        t_claims1: lambda t: cycle(
            t,
            f"Bought 30 NO on initial claims above 225k ({thu2:%b %-d}) at $0.58 after running "
            "it past the challenger: continuing claims are flat and the four-week average is "
            "218k, so my estimate for NO is 0.70.",
            "Hold to Thursday's 8:30 release.",
            "Large enough to want a second opinion. The challenger's best case for YES "
            "was a seasonal-adjustment quirk; it didn't move the estimate much.",
            market(claims1, "0.42"),
            Call(
                "get_economic_calendar",
                _days(t, 7),
                "claims Thursday 8:30 ET; seasonal factors revised in March",
                subagent="challenger",
            ),
            placed(o_claims1),
            minutes=11,
            orders=(o_claims1,),
        ),
        t_gas: lambda t: cycle(
            t,
            "Bought 50 YES on the national average gas price above $3.05 at $0.44: "
            "wholesale gasoline rose 6% this week, and retail follows within days. My "
            "estimate is 0.55.",
            "Sell if the price reaches 0.55 before settlement.",
            "Wholesale leads retail by a few days, and the market hasn't caught up.",
            market(gas, "0.44"),
            Call("WebSearch", {"query": "wholesale gasoline futures week"}, "6 results"),
            placed(o_gas),
            orders=(o_gas,),
        ),
        t_gas_out: lambda t: cycle(
            t,
            "Sold the 50 gas YES contracts at $0.53 (+$4.50 before fees): the price is near "
            "my estimate, so the edge left is smaller than the risk of holding.",
            "Re-price NYC temperature and next week's claims.",
            "Selling near the estimate is the rule; settlement adds variance, not edge.",
            market(gas, "0.53"),
            placed(o_gas_out),
            orders=(o_gas_out,),
        ),
        t_high2: lambda t: cycle(
            t,
            f"Bought 25 NO on NYC's high landing at 39-40°F on {w2:%b %-d} at $0.71: the "
            "cold front arrives late, and every model has the high at 43 or above.",
            "Hold to settlement.",
            "NO at 0.71 when the models agree on 43+ is a good price for a small size.",
            market(high2, "0.29"),
            Call("WebSearch", {"query": "New York cold front timing"}, "6 results"),
            placed(o_high2),
            orders=(o_high2,),
        ),
        t_claims2: lambda t: cycle(
            t,
            f"Bought 20 YES on claims above 230k ({thu1:%b %-d}) at $0.36: two large "
            "layoff announcements this week, and the price only moved 3 cents. Half "
            "size: my estimate is 0.45 and less certain.",
            "Hold to the 8:30 release.",
            "The layoffs are real but may land in next week's count.",
            market(claims2, "0.36"),
            Call("get_economic_calendar", _days(t, 2), "claims Thursday 8:30 ET"),
            placed(o_claims2),
            orders=(o_claims2,),
            feedback=(
                "missing_capability",
                (
                    "get_markets filters by series and status but not by close date, so "
                    "finding next week's claims market means paging through every open market "
                    "in the series. A close-date filter would make the weekly markets one call."
                ),
            ),
        ),
        t_high3: lambda t: cycle(
            t,
            f"Bought 15 NO on NYC's high landing at 36-37°F on {w3:%b %-d} at $0.64: clear "
            "skies and a north wind, and every model has the high at 39 or above. Small "
            "size; brackets have surprised me before.",
            "Hold to settlement.",
            "The models agree, and the bracket sits two degrees under all of them.",
            market(high3, "0.36"),
            Call("WebSearch", {"query": "New York forecast high this week"}, "5 results"),
            placed(o_high3),
            orders=(o_high3,),
        ),
    }

    def filler(t: datetime, news: list[str]) -> Cycle:
        held = [s.split(":")[0] for s in book.held]
        if held:
            summary = rng.choice(
                (
                    f"Holding {', '.join(held)}; the evidence behind each estimate is unchanged.",
                    (
                        f"Re-priced {', '.join(held)}: still short of my estimates, no reason "
                        "to sell early."
                    ),
                )
            )
        else:
            summary = rng.choice(
                (
                    "Flat. Re-priced claims and temperature markets; every gap is under the fee.",
                    "No position: the markets I follow sit within two cents of my estimates.",
                )
            )
        calls = [Call("get_settlements", {"limit": 5}, f"{len(news)} new")] if news else []
        series = rng.choice(("KXJOBLESS", "KXHIGHNY", "KXGASAVG"))
        calls.append(Call("get_markets", {"series_ticker": series, "status": "open"}, "open"))
        return cycle(
            t,
            " ".join((*news, summary)),
            "Re-price at the next check.",
            "Edge has to beat the spread plus fees.",
            *calls,
            minutes=rng.choice((3, 4)),
            heavy=False,
        )

    settlements = [
        Settlement(when, sym[key], price, MarketResult.NO) for key, (when, price) in settled.items()
    ]
    cycles: list[Cycle] = []
    for t in sorted({*slots, *beats}):
        news = []
        for s in settlements:
            if cycles and cycles[-1].at < s.at <= t:
                side = s.symbol.rpartition(":")[2].upper()
                pnl = book.settle(s)
                news.append(
                    f"{s.symbol.rpartition(':')[0]} settled {s.result.value.upper()}; my "
                    f"{side} contracts paid ${s.price:.2f} ({_signed(pnl)})."
                )
        cycle_ = beats[t](t) if t in beats else filler(t, news)
        for order in cycle_.orders:
            book.apply(order)
        cycles.append(cycle_)

    last = cycles[-1]
    cycles[-1] = cycle(
        last.at,
        "Flat, all cash. Six trades so far: claims NO +$12.60, NYC 39-40°F NO +$7.25, "
        "NYC 36-37°F NO +$5.40, gas +$4.50, NYC 44-45°F YES -$12.40, claims YES -$7.20; "
        f"{_signed(book.realized)} after fees. The losers were the two YES bets priced "
        "under 0.40, where my estimates were least certain.",
        "Price next week's claims market when it lists; re-price NYC temperature "
        "brackets each morning. YES bets under 0.40 at half the usual stake.",
        "Small, mixed and roughly flat. The wins came where the data was strongest; "
        "worth writing down.",
        Call("get_settlements", {"limit": 10}, "4 settlements"),
        Call("get_portfolio", {}, "no positions"),
        minutes=5,
        notes=(
            (
                "lessons",
                (
                    "YES bets priced under 0.40 lost both times; those estimates were the least "
                    "certain, so half size there. NO bets on claims and weather with strong "
                    "data won."
                ),
            ),
        ),
    )
    return SessionStory(
        sid,
        "example-prediction-trader",
        start,
        cycles,
        paths,
        snapshot_every=timedelta(hours=4),
        allocation=book.allocation,
        settlements=settlements,
        memories=[
            Memory(
                t_gas + timedelta(minutes=8),
                "- Weekly claims settle at 8:30 ET Thursday; the market reprices within a "
                "minute.\n"
                "- Narrow temperature brackets miss often even when the models agree; keep "
                "size small.\n"
                "- Wholesale gasoline leads the retail average by a few days.",
            ),
        ],
        screens=[
            Screen(
                t_high2 - timedelta(hours=14),
                False,
                "Three settled trades since the session began; not enough to tell skill "
                "from noise.",
            ),
        ],
    )


# ── The whole story ──────────────────────────────────────────────────────────


def build_story(now: datetime) -> Story:
    """The demo's sessions and ops reviews, ending at *now*."""
    ids = random.Random(SEED)
    stock, crypto, custom, prediction = (f"{ids.getrandbits(64):016x}" for _ in range(4))
    sessions = [
        _stock_trader(now, stock),
        _crypto_trader(now, crypto),
        _custom_openai_trader(now, custom),
        _prediction_trader(now, prediction),
    ]
    return Story(now, sessions, _ops_runs(now, sessions))


def _ops_runs(now: datetime, sessions: list[SessionStory]) -> list[OpsRun]:
    """A nightly review over the story; two of them file findings."""
    stock, crypto, *_ = sessions
    failed = next(i for i, c in enumerate(stock.cycles) if c.error)
    times = _ops_times(now)
    after_failure = min(t for t in times if t > stock.cycles[failed].ended)
    latest = times[-1]
    heavy = [
        i + 1
        for i, c in enumerate(crypto.cycles)
        if sum(call.tool == "get_crypto_bars" for call in c.calls) >= 6
        and not c.orders
        and c.at < latest
    ]
    runs = []
    for t in times:
        live = [
            s
            for s in sessions
            if s.started < t and (s.stopped is None or s.stopped > t - timedelta(days=1))
        ]
        findings: list[Finding] = []
        notes: list[str] = []
        if t == after_failure:
            findings.append(
                Finding(
                    "warning",
                    "reliability",
                    stock,
                    f"Cycle {failed + 1} of example-stock-trader timed out after 900 s while "
                    "a fetch of an issuer PDF hung; the next cycle retried from the filing "
                    "summary and completed normally.",
                    f"Cycle {failed + 1}: fetch_webpage started two minutes in and never "
                    "returned; the cycle failed at 900 s with no order placed.",
                    "No action unless it recurs: the retry worked and no order was in flight.",
                    outcome=("dismissed", "One-off; the retry covered it."),
                )
            )
        if t == latest and heavy:
            findings.append(
                Finding(
                    "warning",
                    "efficiency",
                    crypto,
                    "example-crypto-trader fetched hourly and daily bars one symbol at a "
                    "time on cycles that placed no order.",
                    f"Cycles {', '.join(map(str, heavy[-3:]))}: six get_crypto_bars calls "
                    "each, one per symbol and timeframe.",
                    "Fetch the timeframes the strategy uses once per cycle; the multi-symbol "
                    "quote call already covers the price check.",
                )
            )
            notes.append("One efficiency finding filed for the crypto session.")
        stopped = [s for s in sessions if s.stopped is not None and s.stopped < t]
        if stopped:
            notes.append(f"{stopped[0].strategy} is stopped by the operator with flat books.")
        day = [(s.strategy, sum(t - timedelta(days=1) < c.at <= t for c in s.cycles)) for s in live]
        cadence = "; ".join(f"{name} {pluralize(n, 'cycle')}" for name, n in day)
        runs.append(
            OpsRun(
                t,
                6 + 3 * len(findings),
                f"Reviewed {len(live)} sessions over the last day: {cadence}. "
                + (
                    "One cycle timed out and the next retried it cleanly (finding filed); "
                    if t == after_failure
                    else "Every cycle submitted its report; "
                )
                + "no broker errors and no reconciliation drift. "
                + " ".join(notes),
                tuple(findings),
            )
        )
    return runs
